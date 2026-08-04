import argparse
import logging
import os
import pickle
import re

from src import config
from src.preprocessing import load_chunks


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+")


# Split text into lowercase words
def tokenize(text: str) -> list:
    return TOKEN_RE.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: list):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]
        self.tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.backend = "bm25_okapi"
        self.model_name = (
            "BM25Okapi (rank_bm25), classical retrieval"
        )

    # Search for the highest scoring chunks
    def search(
        self,
        query: str,
        top_k: int = config.BM25_TOP_K,
    ):
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]

        results = []

        for index in ranked_indexes:
            results.append({
                "chunk_id": self.chunk_ids[index],
                "score": float(scores[index]),
                "chunk": self.chunks[index],
            })

        return results

    # Save the index data
    def save(
        self,
        path: str = config.BM25_INDEX_PATH,
    ):
        os.makedirs(
            os.path.dirname(path),
            exist_ok=True,
        )

        with open(path, "wb") as f:
            pickle.dump(
                {"chunks": self.chunks},
                f,
            )

        logger.info(
            "Saved BM25 index metadata to %s",
            path,
        )

    @classmethod
    def load_or_build(
        cls,
        chunks_path: str = config.CHUNKS_PATH,
    ):
        chunks = load_chunks(chunks_path)
        retriever = cls(chunks)

        logger.info(
            "Built BM25 index over %d chunks",
            len(chunks),
        )

        return retriever


def main():
    parser = argparse.ArgumentParser(
        description="Run a BM25 search.",
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=config.BM25_TOP_K,
    )

    args = parser.parse_args()

    retriever = BM25Retriever.load_or_build()

    results = retriever.search(
        args.query,
        top_k=args.top_k,
    )

    for result in results:
        score = result["score"]
        chunk_id = result["chunk_id"]
        chunk = result["chunk"]
        title = chunk["title"]
        preview = chunk["text"][:200].replace("\n", " ")

        print(
            f"[{score:.3f}] "
            f"{chunk_id} :: {title}"
        )
        print("   ", preview, "...")


if __name__ == "__main__":
    main()