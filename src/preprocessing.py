import argparse
import json
import logging
import os
import re

from src import config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# Clean the text
def clean_text(text: str) -> str:
    text = re.sub(r"\r\n?", "\n", text)

    # Remove markdown links but keep the text
    text = re.sub(
        r"\[([^\]]+)\]\((?:[^)]+)\)",
        r"\1",
        text,
    )

    # Remove markdown images
    text = re.sub(r"!\[[^\]]*\]", "", text)

    # Fix extra spaces and blank lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# Load the raw documents
def load_raw_documents(
    path: str = config.RAW_DOCS_PATH,
) -> list:
    documents = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                documents.append(json.loads(line))

    return documents


# Clean every document
def clean_documents(docs: list) -> list:
    cleaned = []

    for doc in docs:
        doc = dict(doc)
        doc["text"] = clean_text(doc["text"])
        cleaned.append(doc)

    return cleaned


# Split text into overlapping chunks
def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
    min_words: int = config.MIN_CHUNK_WORDS,
) -> list:
    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]

        if len(chunk_words) >= min_words or start == 0:
            chunks.append(" ".join(chunk_words))

        if end == len(words):
            break

        start += step

    return chunks


# Build the chunk records
def build_chunks(docs: list) -> list:
    all_chunks = []

    for doc in docs:
        pieces = chunk_text(doc["text"])

        for index, piece in enumerate(pieces):
            chunk_id = f"{doc['doc_id']}::chunk{index}"

            all_chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "chunk_index": index,
                "title": doc.get("title", ""),
                "source": doc.get("source", ""),
                "url": doc.get("url", ""),
                "section_path": doc.get(
                    "section_path",
                    "",
                ),
                "publication_date": doc.get(
                    "publication_date",
                    "",
                ),
                "text": piece,
                "num_words": len(piece.split()),
            })

    return all_chunks


# Run preprocessing
def run(
    raw_path: str = config.RAW_DOCS_PATH,
    processed_path: str = config.PROCESSED_DOCS_PATH,
    chunks_path: str = config.CHUNKS_PATH,
):
    documents = load_raw_documents(raw_path)

    logger.info(
        "Loaded %d raw documents",
        len(documents),
    )

    cleaned = clean_documents(documents)

    os.makedirs(
        os.path.dirname(processed_path),
        exist_ok=True,
    )

    with open(
        processed_path,
        "w",
        encoding="utf-8",
    ) as f:
        for doc in cleaned:
            f.write(
                json.dumps(
                    doc,
                    ensure_ascii=False,
                )
                + "\n"
            )

    logger.info(
        "Wrote %d cleaned documents to %s",
        len(cleaned),
        processed_path,
    )

    chunks = build_chunks(cleaned)

    os.makedirs(
        os.path.dirname(chunks_path),
        exist_ok=True,
    )

    with open(
        chunks_path,
        "w",
        encoding="utf-8",
    ) as f:
        for chunk in chunks:
            f.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                )
                + "\n"
            )

    average_words = (
        sum(chunk["num_words"] for chunk in chunks)
        / max(len(chunks), 1)
    )

    logger.info(
        "Wrote %d chunks to %s (avg %.1f words/chunk)",
        len(chunks),
        chunks_path,
        average_words,
    )

    return cleaned, chunks


# Load saved chunks
def load_chunks(
    path: str = config.CHUNKS_PATH,
) -> list:
    chunks = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                chunks.append(json.loads(line))

    return chunks


def main():
    parser = argparse.ArgumentParser(
        description="Clean and chunk the raw corpus.",
    )

    parser.add_argument(
        "--raw",
        type=str,
        default=config.RAW_DOCS_PATH,
    )

    parser.add_argument(
        "--processed",
        type=str,
        default=config.PROCESSED_DOCS_PATH,
    )

    parser.add_argument(
        "--chunks",
        type=str,
        default=config.CHUNKS_PATH,
    )

    args = parser.parse_args()

    run(
        args.raw,
        args.processed,
        args.chunks,
    )


if __name__ == "__main__":
    main()