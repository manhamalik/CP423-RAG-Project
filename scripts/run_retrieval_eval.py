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
from src.evaluation import evaluate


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
        "--output",
        default=None,
        help="Optional output filename inside the results folder.",
    )

    args = parser.parse_args()

    if args.output:
        filename = args.output
    else:
        filename = (
            f"eval_results_"
            f"{args.retriever}_reproduced.json"
        )

    if os.path.isabs(filename):
        output_path = filename
    else:
        output_path = os.path.join(
            config.RESULTS_DIR,
            filename,
        )

    output = evaluate(
        retriever_type=args.retriever,
        top_k=args.top_k,
        out_path=output_path,
    )

    print(
        json.dumps(
            output["summary"],
            indent=2,
        )
    )

    print(
        f"Results written to: {output_path}"
    )


if __name__ == "__main__":
    main()