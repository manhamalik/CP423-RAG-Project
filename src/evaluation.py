import argparse
import json
import logging
import os
import re
from collections import Counter

from src import config
from src.rag_pipeline import RAGPipeline


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

IDK_PATTERN = re.compile(
    r"i don'?t know",
    re.IGNORECASE,
)


# Load the evaluation questions
def load_eval_set(
    path: str = config.EVAL_SET_PATH,
) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Check whether any gold chunk was retrieved
def recall_at_k(
    gold_chunk_ids: list,
    retrieved_chunk_ids: list,
):
    if not gold_chunk_ids:
        return None

    return int(
        any(
            chunk_id in retrieved_chunk_ids
            for chunk_id in gold_chunk_ids
        )
    )


hit_rate_at_k = recall_at_k


# Check whether all gold chunks were retrieved
def all_evidence_recall_at_k(
    gold_chunk_ids: list,
    retrieved_chunk_ids: list,
):
    if len(gold_chunk_ids) < 2:
        return None

    return int(
        all(
            chunk_id in retrieved_chunk_ids
            for chunk_id in gold_chunk_ids
        )
    )


# Calculate precision at k
def precision_at_k(
    gold_chunk_ids: list,
    retrieved_chunk_ids: list,
):
    if not gold_chunk_ids:
        return None

    if not retrieved_chunk_ids:
        return 0.0

    hits = sum(
        chunk_id in gold_chunk_ids
        for chunk_id in retrieved_chunk_ids
    )

    return hits / len(retrieved_chunk_ids)


# Find the rank of the first correct chunk
def reciprocal_rank(
    gold_chunk_ids: list,
    retrieved_chunk_ids: list,
):
    if not gold_chunk_ids:
        return None

    for rank, chunk_id in enumerate(
        retrieved_chunk_ids,
        start=1,
    ):
        if chunk_id in gold_chunk_ids:
            return 1.0 / rank

    return 0.0


# Check whether the model says it does not know
def says_idk(answer_text: str) -> bool:
    return bool(
        IDK_PATTERN.search(answer_text)
    )


# Compare the generated answer with the reference answer
def token_f1(
    prediction: str,
    reference: str,
) -> float:
    prediction_tokens = re.findall(
        r"[a-z0-9]+",
        prediction.lower(),
    )

    reference_tokens = re.findall(
        r"[a-z0-9]+",
        reference.lower(),
    )

    if not prediction_tokens or not reference_tokens:
        return 0.0

    prediction_counts = Counter(prediction_tokens)
    reference_counts = Counter(reference_tokens)

    overlap = sum(
        min(
            prediction_counts[token],
            reference_counts[token],
        )
        for token in reference_counts
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return (
        2
        * precision
        * recall
        / (precision + recall)
    )


# Check whether citations came from the retrieved chunks
def citation_validity(
    cited_chunk_ids: list,
    retrieved_chunk_ids: list,
):
    if not cited_chunk_ids:
        return None

    valid = sum(
        chunk_id in retrieved_chunk_ids
        for chunk_id in cited_chunk_ids
    )

    return valid / len(cited_chunk_ids)


# Calculate an average while ignoring missing values
def mean(values):
    values = [
        value
        for value in values
        if value is not None
    ]

    if not values:
        return None

    return sum(values) / len(values)


# Run the full evaluation
def evaluate(
    retriever_type: str = "bm25",
    top_k: int = 5,
    eval_set_path: str = config.EVAL_SET_PATH,
    out_path: str = None,
) -> dict:
    eval_set = load_eval_set(eval_set_path)

    pipeline = RAGPipeline(
        retriever_type=retriever_type,
        top_k=top_k,
    )

    retriever_backend = getattr(
        pipeline.retriever,
        "backend",
        "bm25",
    )

    retriever_model_name = getattr(
        pipeline.retriever,
        "model_name",
        "BM25",
    )

    is_real_dense_model = (
        retriever_backend == "sentence-transformers"
    )

    per_question = []

    for item in eval_set:
        result = pipeline.answer(
            item["question"]
        )

        gold_chunks = item.get(
            "gold_chunk_ids",
            [],
        )

        question_type = item.get(
            "type",
            "factoid",
        )

        model_says_idk = says_idk(
            result["answer"]
        )

        if question_type == "unanswerable":
            correct_idk_behavior = model_says_idk
        else:
            correct_idk_behavior = not model_says_idk

        reference_answer = item.get(
            "reference_answer",
            "",
        )

        row = {
            "id": item.get("id"),
            "question": item["question"],
            "type": question_type,
            "reference_answer": reference_answer,
            "gold_chunk_ids": gold_chunks,
            "system_answer": result["answer"],
            "retrieved_chunk_ids": (
                result["retrieved_chunk_ids"]
            ),
            "retrieved_chunk_texts": (
                result["retrieved_chunk_texts"]
            ),
            "cited_chunk_ids": (
                result["cited_chunk_ids"]
            ),
            "llm_backend": result["llm_backend"],
            "is_real_llm": result["is_real_llm"],
            "recall_at_k": recall_at_k(
                gold_chunks,
                result["retrieved_chunk_ids"],
            ),
            "hit_rate_at_k": hit_rate_at_k(
                gold_chunks,
                result["retrieved_chunk_ids"],
            ),
            "all_evidence_recall_at_k": (
                all_evidence_recall_at_k(
                    gold_chunks,
                    result["retrieved_chunk_ids"],
                )
            ),
            "precision_at_k": precision_at_k(
                gold_chunks,
                result["retrieved_chunk_ids"],
            ),
            "reciprocal_rank": reciprocal_rank(
                gold_chunks,
                result["retrieved_chunk_ids"],
            ),
            "says_idk": model_says_idk,
            "correct_idk_behavior": (
                correct_idk_behavior
            ),
            "citation_validity": citation_validity(
                result["cited_chunk_ids"],
                result["retrieved_chunk_ids"],
            ),
            "token_f1_vs_reference": (
                token_f1(
                    result["answer"],
                    reference_answer,
                )
                if reference_answer
                else None
            ),
            "human_correct": None,
            "human_supported": None,
        }

        per_question.append(row)

    answerable = [
        row
        for row in per_question
        if row["type"] != "unanswerable"
    ]

    unanswerable = [
        row
        for row in per_question
        if row["type"] == "unanswerable"
    ]

    multi_hop = [
        row
        for row in per_question
        if row["type"] == "multi_hop"
    ]

    llm_backend = (
        per_question[0]["llm_backend"]
        if per_question
        else None
    )

    is_real_llm = (
        per_question[0]["is_real_llm"]
        if per_question
        else None
    )

    num_source_documents = len({
        chunk["doc_id"]
        for chunk in pipeline.retriever.chunks
    })

    warning_reasons = []

    if num_source_documents < 50:
        warning_reasons.append(
            f"only {num_source_documents} source documents"
        )

    if not is_real_llm:
        warning_reasons.append(
            "the mock generator was used"
        )

    if (
        retriever_type == "dense"
        and not is_real_dense_model
    ):
        warning_reasons.append(
            "the TF-IDF and SVD fallback was used"
        )

    warning = None

    if warning_reasons:
        warning = (
            "Do not report this run as a final result: "
            + "; ".join(warning_reasons)
            + "."
        )

    summary = {
        "retriever": retriever_type,
        "retriever_backend": retriever_backend,
        "retriever_model_name": retriever_model_name,
        "is_real_pretrained_dense_model": (
            is_real_dense_model
            if retriever_type == "dense"
            else None
        ),
        "llm_backend": llm_backend,
        "is_real_llm": is_real_llm,
        "num_source_documents": (
            num_source_documents
        ),
        "top_k": top_k,
        "num_questions": len(per_question),
        "num_answerable": len(answerable),
        "num_unanswerable": len(unanswerable),
        "num_multi_hop": len(multi_hop),
        "recall_at_k": mean(
            row["recall_at_k"]
            for row in answerable
        ),
        "hit_rate_at_k": mean(
            row["hit_rate_at_k"]
            for row in answerable
        ),
        "multi_hop_all_evidence_recall_at_k": mean(
            row["all_evidence_recall_at_k"]
            for row in multi_hop
        ),
        "mrr": mean(
            row["reciprocal_rank"]
            for row in answerable
        ),
        "precision_at_k": mean(
            row["precision_at_k"]
            for row in answerable
        ),
        "idk_accuracy_unanswerable": mean(
            row["correct_idk_behavior"]
            for row in unanswerable
        ),
        "idk_false_positive_rate_answerable": mean(
            row["says_idk"]
            for row in answerable
        ),
        "citation_validity": mean(
            row["citation_validity"]
            for row in per_question
        ),
        "avg_token_f1_vs_reference": mean(
            row["token_f1_vs_reference"]
            for row in per_question
        ),
        "PROVISIONAL_RESULT_WARNING": warning,
    }

    output = {
        "summary": summary,
        "per_question": per_question,
    }

    if out_path:
        os.makedirs(
            os.path.dirname(out_path),
            exist_ok=True,
        )

        with open(
            out_path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                output,
                f,
                indent=2,
            )

        logger.info(
            "Wrote evaluation results to %s",
            out_path,
        )

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG system.",
    )

    parser.add_argument(
        "--retriever",
        choices=["bm25", "dense"],
        default="bm25",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--eval-set",
        type=str,
        default=config.EVAL_SET_PATH,
    )

    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(
            config.RESULTS_DIR,
            "eval_results.json",
        ),
    )

    args = parser.parse_args()

    output = evaluate(
        retriever_type=args.retriever,
        top_k=args.top_k,
        eval_set_path=args.eval_set,
        out_path=args.out,
    )

    print(
        json.dumps(
            output["summary"],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()