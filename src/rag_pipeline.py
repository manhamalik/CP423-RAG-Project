import argparse
import json
import logging
import re

from src import config
from src.retrieval_bm25 import BM25Retriever
from src.retrieval_dense import DenseRetriever


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for",
    "from", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "what", "when", "where", "which", "who",
    "with",
}


class LLMClient:
    def __init__(
        self,
        model: str = config.OLLAMA_MODEL,
        host: str = config.OLLAMA_HOST,
    ):
        self.model = model
        self.host = host
        self.backend = self._detect_backend()

    # Check whether Ollama is running
    def _detect_backend(self) -> str:
        try:
            import requests

            requests.get(
                self.host,
                timeout=1.5,
            )
            return "ollama"

        except Exception:
            logger.warning(
                "Ollama is not available at %s. "
                "Using the mock generator for testing.",
                self.host,
            )
            return "mock"

    # Send a prompt to Ollama or the mock generator
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if self.backend == "ollama":
            return self._chat_ollama(
                system_prompt,
                user_prompt,
            )

        return self._chat_mock(
            system_prompt,
            user_prompt,
        )

    # Send a request to the Ollama API
    def _chat_ollama(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        import requests

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "stream": False,
            "options": {
                "temperature": config.GENERATION_TEMPERATURE,
                "num_predict": config.GENERATION_MAX_TOKENS,
                "seed": config.RANDOM_SEED,
            },
        }

        response = requests.post(
            f"{self.host}/api/chat",
            json=payload,
            timeout=600,
        )

        response.raise_for_status()
        data = response.json()

        return data.get(
            "message",
            {},
        ).get(
            "content",
            "",
        ).strip()

    # Simple fallback used by the tests
    @staticmethod
    def _chat_mock(
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        question_match = re.search(
            r"Question:\s*(.*?)\nContext:",
            user_prompt,
            re.DOTALL,
        )

        question = (
            question_match.group(1).strip()
            if question_match
            else ""
        )

        question_tokens = {
            token
            for token in re.findall(
                r"[a-z0-9]+",
                question.lower(),
            )
            if token not in STOP_WORDS
        }

        chunk_blocks = re.findall(
            (
                r"\[([^\[\]\s]+::chunk\d+)\]\s*"
                r"(.*?)"
                r"(?=\n\[[^\[\]\s]+::chunk\d+\]|\Z)"
            ),
            user_prompt,
            re.DOTALL,
        )

        if not chunk_blocks:
            return "I don't know"

        best_sentence = None
        best_chunk_id = None
        best_overlap = 0

        for chunk_id, chunk_text in chunk_blocks:
            sentences = re.split(
                r"(?<=[.!?])\s+",
                chunk_text,
            )

            for sentence in sentences:
                sentence_tokens = {
                    token
                    for token in re.findall(
                        r"[a-z0-9]+",
                        sentence.lower(),
                    )
                    if token not in STOP_WORDS
                }

                overlap = len(
                    question_tokens & sentence_tokens
                )

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sentence = sentence.strip()
                    best_chunk_id = chunk_id

        if not best_sentence or best_overlap == 0:
            return "I don't know"

        return f"{best_sentence} [{best_chunk_id}]"


# Put the retrieved chunks into the prompt
def format_context(retrieved: list) -> str:
    lines = []

    for result in retrieved:
        lines.append(
            f"[{result['chunk_id']}] "
            f"{result['chunk']['text']}"
        )

    return "\n".join(lines)


# Build the prompt for the model
def build_user_prompt(
    question: str,
    retrieved: list,
) -> str:
    context = format_context(retrieved)

    return (
        f"Question: {question}\n"
        f"Context:\n{context}\n\n"
        "Answer the question using only the context above. "
        "Cite chunk ids inline like [chunk_id]. "
        "If the context is insufficient, say \"I don't know\"."
    )


class RAGPipeline:
    def __init__(
        self,
        retriever_type: str = "bm25",
        top_k: int = 5,
        llm_client: LLMClient = None,
    ):
        if retriever_type not in ("bm25", "dense"):
            raise ValueError(
                "Retriever must be bm25 or dense."
            )

        self.retriever_type = retriever_type
        self.top_k = top_k

        if retriever_type == "bm25":
            self.retriever = BM25Retriever.load_or_build()
        else:
            self.retriever = DenseRetriever.load_or_build()

        self.llm = llm_client or LLMClient()

    # Retrieve context and generate an answer
    def answer(self, question: str) -> dict:
        retrieved = self.retriever.search(
            question,
            top_k=self.top_k,
        )

        user_prompt = build_user_prompt(
            question,
            retrieved,
        )

        answer_text = self.llm.chat(
            config.RAG_SYSTEM_PROMPT,
            user_prompt,
        )

        cited_chunk_ids = re.findall(
            r"\[([^\[\]\s]+::chunk\d+)\]",
            answer_text,
        )

        retrieved_chunk_texts = []

        for result in retrieved:
            chunk = result["chunk"]

            retrieved_chunk_texts.append({
                "chunk_id": result["chunk_id"],
                "title": chunk.get("title", ""),
                "url": chunk.get("url", ""),
                "text": chunk["text"],
            })

        return {
            "question": question,
            "answer": answer_text,
            "retrieved_chunk_ids": [
                result["chunk_id"]
                for result in retrieved
            ],
            "retrieved_chunk_texts": retrieved_chunk_texts,
            "retrieved_scores": [
                result["score"]
                for result in retrieved
            ],
            "cited_chunk_ids": cited_chunk_ids,
            "retriever": self.retriever_type,
            "llm_backend": self.llm.backend,
            "llm_model": self.llm.model,
            "is_real_llm": self.llm.backend == "ollama",
        }


def main():
    parser = argparse.ArgumentParser(
        description="Ask the RAG system a question.",
    )

    parser.add_argument(
        "--question",
        type=str,
        required=True,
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

    args = parser.parse_args()

    pipeline = RAGPipeline(
        retriever_type=args.retriever,
        top_k=args.top_k,
    )

    result = pipeline.answer(args.question)

    print(
        json.dumps(
            result,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()