import argparse
import json
import os
import random
import subprocess
import sys

import numpy as np


ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, ROOT_DIR)

from src import config
from src.corpus_collection import (
    load_final_corpus,
    load_seed_corpus,
    save_documents,
)
from src.evaluation import evaluate
from src.preprocessing import run as run_preprocessing
from src.retrieval_bm25 import BM25Retriever
from src.retrieval_dense import DenseRetriever


# Set the random seeds
def set_seed(seed: int = config.RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# Create a separate filename for new results
def reproduced_filename(
    base: str,
    corpus_mode: str,
) -> str:
    if corpus_mode == "final":
        return f"{base}_reproduced.json"

    return f"{base}_seed_reproduced.json"


def main():
    parser = argparse.ArgumentParser(
        description="Run the full RAG experiment.",
    )

    parser.add_argument(
        "--corpus-mode",
        choices=["final", "seed"],
        default="final",
        help="Use the final corpus or the small test corpus.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    set_seed()

    os.makedirs(
        config.RESULTS_DIR,
        exist_ok=True,
    )

    print("=" * 72)

    if args.corpus_mode == "final":
        print("FINAL EXPERIMENT")
        print("Using the 506-document final corpus.")
        print("Reviewed result files will not be overwritten.")
    else:
        print("SEED TEST")
        print("Using the small test corpus.")

    print("=" * 72)

    print("\nStep 1 of 5: Loading corpus")

    if args.corpus_mode == "final":
        documents = load_final_corpus()
    else:
        documents = load_seed_corpus()

    save_documents(documents)

    print(
        f"Loaded and saved {len(documents)} documents."
    )

    print("\nStep 2 of 5: Preprocessing")
    run_preprocessing()

    print("\nStep 3 of 5: Building indexes")

    bm25 = BM25Retriever.load_or_build()
    bm25.save()

    dense = DenseRetriever.load_or_build()
    dense.save()

    print(f"BM25 chunks: {len(bm25.chunks)}")
    print(f"Dense chunks: {len(dense.chunks)}")
    print(f"Dense backend: {dense.backend}")

    print("\nStep 4 of 5: Running diagnostic")

    diagnostic_name = reproduced_filename(
        "diagnostic_results",
        args.corpus_mode,
    )

    subprocess.run(
        [
            sys.executable,
            os.path.join(
                "scripts",
                "run_diagnostic.py",
            ),
            "--output",
            diagnostic_name,
        ],
        cwd=ROOT_DIR,
        check=True,
        env=os.environ.copy(),
    )

    print("\nStep 5 of 5: Evaluating both systems")

    summary_table = {}

    for retriever_type in ("bm25", "dense"):
        result_name = reproduced_filename(
            f"eval_results_{retriever_type}",
            args.corpus_mode,
        )

        result_path = os.path.join(
            config.RESULTS_DIR,
            result_name,
        )

        output = evaluate(
            retriever_type=retriever_type,
            top_k=args.top_k,
            out_path=result_path,
        )

        summary_table[retriever_type] = output["summary"]

        print(
            f"\n{retriever_type.upper()} summary:"
        )

        print(
            json.dumps(
                output["summary"],
                indent=2,
            )
        )

    summary_name = reproduced_filename(
        "summary_table",
        args.corpus_mode,
    )

    summary_path = os.path.join(
        config.RESULTS_DIR,
        summary_name,
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary_table,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nPipeline completed.")
    print("New result files were saved in the results folder.")
    print("Reviewed result files were not changed.")


if __name__ == "__main__":
    main()