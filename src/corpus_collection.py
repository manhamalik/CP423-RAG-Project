import argparse
import json
import logging
import os
import time
from collections import deque
from urllib.parse import parse_qs, urldefrag, urljoin, urlparse

from src import config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# Load the small test corpus
def load_seed_corpus(seed_path: str = config.SEED_CORPUS_PATH) -> list:
    with open(seed_path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    logger.info(
        "Loaded %d seed documents from %s",
        len(docs),
        seed_path,
    )
    return docs


# Load the final corpus
def load_final_corpus(path: str = config.FINAL_CORPUS_PATH) -> list:
    with open(path, "r", encoding="utf-8") as f:
        docs = json.load(f)

    logger.info(
        "Loaded %d documents from the final corpus (%s)",
        len(docs),
        path,
    )
    return docs


# Find the main content area on the page
def _get_content_root(soup):
    return (
        soup.select_one("#main .content")
        or soup.select_one("div.content")
        or soup
    )


# Clean the page text
def _clean_page_text(soup) -> str:
    root = _get_content_root(soup)

    for tag in root.select(
        "script, style, noscript, img, svg, form, button"
    ):
        tag.decompose()

    lines = [
        line.strip()
        for line in root.get_text("\n", strip=True).splitlines()
        if line.strip()
    ]

    unwanted_lines = {
        "Contact Us:",
        "Academic & Related Dates 2025/2026",
        "Other Calendars",
        "Undergraduate Academic Calendar 2025/2026",
    }

    lines = [
        line
        for line in lines
        if line not in unwanted_lines
    ]

    return "\n".join(lines).strip()


# Get the page title
def _extract_title(soup) -> str:
    root = _get_content_root(soup)

    for heading in root.find_all("h1"):
        title = heading.get_text(" ", strip=True)

        if title and title.lower().rstrip(":") != "contact us":
            return title

    for heading in root.find_all(["h2", "h3"]):
        title = heading.get_text(" ", strip=True)

        if (
            title
            and title.lower().rstrip(":") != "contact us"
            and not title.lower().startswith(
                "undergraduate academic calendar"
            )
        ):
            return title

    if soup.title and soup.title.get_text(strip=True):
        return soup.title.get_text(" ", strip=True)

    return "Untitled"


# Create a document ID from the page URL
def _doc_id_from_url(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)

    parts = [
        parsed.path
        .strip("/")
        .replace("/", "_")
        .replace(".php", "")
    ]

    for key in ("s", "ss", "sp", "d", "p", "y"):
        if key in query:
            parts.append(f"{key}{query[key][0]}")

    return "wlu_" + "_".join(parts)


# Check whether a link belongs in the crawl
def _is_crawlable(url: str) -> bool:
    url = urldefrag(url)[0]
    parsed = urlparse(url)

    if parsed.netloc and parsed.netloc != config.BASE_DOMAIN:
        return False

    query = parse_qs(parsed.query)

    if query.get("cal", [""])[0] != "1":
        return False

    if query.get("y", [""])[0] != "92":
        return False

    return any(
        page_type in parsed.path
        for page_type in (
            "section.php",
            "department.php",
            "program.php",
        )
    )


# Crawl the Laurier academic calendar
def crawl(
    start_urls=None,
    max_pages: int = config.MAX_PAGES_TO_CRAWL,
    out_path: str = config.RAW_DOCS_PATH,
):
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError as error:
        raise RuntimeError(
            "Install the packages in requirements.txt before crawling."
        ) from error

    start_urls = [
        urldefrag(url)[0]
        for url in (start_urls or config.CALENDAR_INDEX_URLS)
    ]

    session = requests.Session()
    session.headers.update({
        "User-Agent": config.USER_AGENT,
    })

    seen = set()
    queue = deque(start_urls)
    documents = []

    os.makedirs(
        os.path.dirname(out_path),
        exist_ok=True,
    )

    with open(out_path, "w", encoding="utf-8") as out_file:
        while queue and len(documents) < max_pages:
            url = urldefrag(queue.popleft())[0]

            if url in seen:
                continue

            seen.add(url)

            try:
                response = session.get(
                    url,
                    timeout=config.REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
            except Exception as error:
                logger.warning(
                    "Failed to fetch %s: %s",
                    url,
                    error,
                )
                continue

            soup = BeautifulSoup(response.text, "lxml")
            query = parse_qs(urlparse(url).query)

            is_content_page = any(
                key in query
                for key in ("sp", "ss", "d", "p")
            )

            if is_content_page:
                title = _extract_title(soup)
                text = _clean_page_text(soup)

                if len(text.split()) >= config.MIN_CHUNK_WORDS:
                    document = {
                        "doc_id": _doc_id_from_url(url),
                        "title": title,
                        "source": (
                            "Wilfrid Laurier University "
                            "Undergraduate Academic Calendar"
                        ),
                        "url": url,
                        "section_path": title,
                        "publication_date": query.get(
                            "y",
                            [""],
                        )[0],
                        "text": text,
                    }

                    out_file.write(
                        json.dumps(
                            document,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    documents.append(document)

                    logger.info(
                        "[%d/%d] Saved: %s",
                        len(documents),
                        max_pages,
                        title,
                    )

            for link_tag in soup.find_all("a", href=True):
                link = urldefrag(
                    urljoin(url, link_tag["href"])
                )[0]

                if _is_crawlable(link) and link not in seen:
                    queue.append(link)

            time.sleep(config.CRAWL_DELAY_SECONDS)

    logger.info(
        "Crawl complete: %d documents saved to %s",
        len(documents),
        out_path,
    )

    return documents


# Save documents as JSONL
def save_documents(
    docs: list,
    out_path: str = config.RAW_DOCS_PATH,
):
    os.makedirs(
        os.path.dirname(out_path),
        exist_ok=True,
    )

    with open(out_path, "w", encoding="utf-8") as f:
        for document in docs:
            f.write(
                json.dumps(
                    document,
                    ensure_ascii=False,
                )
                + "\n"
            )

    logger.info(
        "Saved %d documents to %s",
        len(docs),
        out_path,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Collect the Laurier academic calendar corpus.",
    )

    parser.add_argument(
        "--mode",
        choices=["seed", "final", "crawl"],
        default="final",
        help=(
            "Use the test corpus, final corpus, "
            "or crawl the live website."
        ),
    )

    parser.add_argument(
        "--max-pages",
        type=int,
        default=config.MAX_PAGES_TO_CRAWL,
    )

    parser.add_argument(
        "--out",
        type=str,
        default=config.RAW_DOCS_PATH,
    )

    args = parser.parse_args()

    if args.mode == "seed":
        documents = load_seed_corpus()
        save_documents(documents, args.out)

    elif args.mode == "final":
        documents = load_final_corpus()
        save_documents(documents, args.out)

    else:
        crawl(
            max_pages=args.max_pages,
            out_path=args.out,
        )


if __name__ == "__main__":
    main()