import argparse
import json
import os
import sys


ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, ROOT_DIR)

from src import config
from src.rag_pipeline import LLMClient


NO_CONTEXT_SYSTEM_PROMPT = (
    "You are a knowledgeable assistant. Answer the user's question as best "
    "you can from your own knowledge. If you are not sure, give your best "
    "guess but say you are unsure."
)


def main():
    parser = argparse.ArgumentParser(
        description="Run the no-context diagnostic.",
    )

    parser.add_argument(
        "--output",
        default="diagnostic_results_reproduced.json",
        help="Output filename inside the results folder.",
    )

    args = parser.parse_args()

    with open(
        config.DIAGNOSTIC_SET_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        questions = json.load(f)

    llm = LLMClient()

    print(
        f"LLM backend: {llm.backend} "
        f"(model={llm.model})"
    )

    if llm.backend != "ollama":
        print(
            "Warning: Ollama is unavailable, so the mock generator "
            "is being used for testing.\n"
        )

    results = []

    for item in questions:
        answer = llm.chat(
            NO_CONTEXT_SYSTEM_PROMPT,
            item["question"],
        )

        results.append({
            "id": item["id"],
            "question": item["question"],
            "reference_answer": item["reference_answer"],
            "llm_answer_no_context": answer,
            "human_judged_correct": None,
        })

        print(
            f"[{item['id']}] "
            f"Question: {item['question']}"
        )
        print(
            f"Reference: {item['reference_answer']}"
        )
        print(
            f"LLM answer: {answer}\n"
        )

    os.makedirs(
        config.RESULTS_DIR,
        exist_ok=True,
    )

    if os.path.isabs(args.output):
        output_path = args.output
    else:
        output_path = os.path.join(
            config.RESULTS_DIR,
            args.output,
        )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"Results written to: {output_path}"
    )


if __name__ == "__main__":
    main()