import os
import sys


sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    ),
)

from src.retrieval_bm25 import BM25Retriever
from src.retrieval_dense import DenseRetriever


def main():
    print("Building BM25 index...")
    bm25 = BM25Retriever.load_or_build()
    bm25.save()

    print("Building dense index...")
    dense = DenseRetriever.load_or_build()
    dense.save()

    print("Done.")


if __name__ == "__main__":
    main()