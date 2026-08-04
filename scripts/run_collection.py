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

from src.corpus_collection import main


if __name__ == "__main__":
    main()