import argparse
import json
import logging
import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.preprocessing import load_chunks


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# Try to load the pretrained model
def _load_sentence_transformer(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)

    except Exception as error:
        logger.warning(
            "Could not load %s: %s",
            model_name,
            error,
        )
        logger.warning(
            "Using the TF-IDF and SVD fallback for testing."
        )
        return None


# Normalize vectors for cosine similarity
def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True,
    )

    norms[norms == 0] = 1.0
    return matrix / norms


# Offline fallback
class _TfidfSvdEmbedder:
    def __init__(
        self,
        dim: int = config.DENSE_FALLBACK_DIM,
        seed: int = config.RANDOM_SEED,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=20000,
            stop_words="english",
        )

        self.dim = dim
        self.seed = seed
        self.svd = None

    def fit(self, texts: list) -> np.ndarray:
        tfidf = self.vectorizer.fit_transform(texts)

        components = min(
            self.dim,
            max(2, min(tfidf.shape) - 1),
        )

        self.svd = TruncatedSVD(
            n_components=components,
            random_state=self.seed,
        )

        embeddings = self.svd.fit_transform(tfidf)
        return _l2_normalize(embeddings)

    def encode(self, texts: list) -> np.ndarray:
        tfidf = self.vectorizer.transform(texts)
        embeddings = self.svd.transform(tfidf)

        return _l2_normalize(embeddings)


class DenseRetriever:
    def __init__(
        self,
        chunks: list,
        model_name: str = config.DENSE_MODEL_NAME,
    ):
        self.chunks = chunks
        self.chunk_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        self.model = _load_sentence_transformer(model_name)
        self.embedder = None

        if self.model is not None:
            self.backend = "sentence-transformers"
            self.model_name = model_name

            embeddings = self.model.encode(
                texts,
                show_progress_bar=False,
            )

            self.embeddings = _l2_normalize(
                np.asarray(embeddings)
            )

        else:
            self.backend = "tfidf_svd_fallback"
            self.model_name = "tfidf+truncated_svd"

            self.embedder = _TfidfSvdEmbedder()
            self.embeddings = self.embedder.fit(texts)

        logger.info(
            "Built dense index with %s over %d chunks",
            self.backend,
            len(chunks),
        )

    # Encode a search query
    def _encode_query(self, query: str) -> np.ndarray:
        if self.backend == "sentence-transformers":
            vector = self.model.encode(
                [query],
                show_progress_bar=False,
            )
            vector = np.asarray(vector)

        else:
            vector = self.embedder.encode([query])

        return _l2_normalize(vector)[0]

    # Search for the closest chunks
    def search(
        self,
        query: str,
        top_k: int = config.DENSE_TOP_K,
    ):
        query_vector = self._encode_query(query)
        scores = self.embeddings @ query_vector
        ranked_indexes = np.argsort(-scores)[:top_k]

        results = []

        for index in ranked_indexes:
            results.append({
                "chunk_id": self.chunk_ids[index],
                "score": float(scores[index]),
                "chunk": self.chunks[index],
            })

        return results

    # Save the embeddings and model information
    def save(
        self,
        embeddings_path: str = config.DENSE_INDEX_PATH,
        meta_path: str = config.DENSE_MODEL_META_PATH,
    ):
        os.makedirs(
            os.path.dirname(embeddings_path),
            exist_ok=True,
        )

        np.savez_compressed(
            embeddings_path,
            embeddings=self.embeddings,
            chunk_ids=np.array(
                self.chunk_ids,
                dtype=object,
            ),
        )

        model_info = {
            "backend": self.backend,
            "model_name": self.model_name,
            "is_real_pretrained_model": (
                self.backend == "sentence-transformers"
            ),
            "num_chunks": len(self.chunks),
            "embedding_dim": int(
                self.embeddings.shape[1]
            ),
        }

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                model_info,
                f,
                indent=2,
            )

        logger.info(
            "Saved dense index to %s",
            embeddings_path,
        )

    @classmethod
    def load_or_build(
        cls,
        chunks_path: str = config.CHUNKS_PATH,
    ):
        chunks = load_chunks(chunks_path)
        return cls(chunks)


def main():
    parser = argparse.ArgumentParser(
        description="Run a dense retrieval search.",
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=config.DENSE_TOP_K,
    )

    args = parser.parse_args()

    retriever = DenseRetriever.load_or_build()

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