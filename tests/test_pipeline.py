import json
import os
import sys

import pytest


ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, ROOT_DIR)

from src import config
from src import evaluation as ev
from src import preprocessing as pp
from src.rag_pipeline import (
    LLMClient,
    RAGPipeline,
    build_user_prompt,
)
from src.retrieval_bm25 import BM25Retriever, tokenize
from src.retrieval_dense import DenseRetriever


SAMPLE_DOCS = [
    {
        "doc_id": "docA",
        "title": "Grading Policy",
        "source": "Test Corpus",
        "url": "http://example.com/a",
        "section_path": "Grading Policy",
        "publication_date": "2025",
        "text": (
            "The minimum passing grade for an undergraduate course is "
            "50 percent. Students must achieve a cumulative grade point "
            "average of at least 4.00 to remain in good academic standing. "
            "Courses are worth either 0.5 or 1.0 credits depending on the "
            "department offering them. Instructors submit final grades to "
            "the registrar within seven calendar days of the exam. A "
            "student who disputes a final grade may request a formal review "
            "from the department chair within ten business days of the "
            "grade being posted. Repeated courses use the second attempt "
            "for grade point average purposes. Transfer credits are not "
            "included in the cumulative grade point average."
        ),
    },
    {
        "doc_id": "docB",
        "title": "Attendance Policy",
        "source": "Test Corpus",
        "url": "http://example.com/b",
        "section_path": "Attendance Policy",
        "publication_date": "2025",
        "text": (
            "Students are expected to attend at least eighty percent of "
            "scheduled lectures, labs, and tutorials. Instructors may deny "
            "access to the final exam for excessive unexcused absences from "
            "required course components. Attendance sign-in sheets are "
            "circulated during in-person tutorial sessions and are kept on "
            "file by the department for one academic year. Athletes and "
            "students with documented accommodations may request "
            "alternative attendance arrangements from their instructor in "
            "writing. Chronic lateness may also be treated as a form of "
            "absence at the discretion of the course instructor."
        ),
    },
]


# Preprocessing tests
def test_clean_text_strips_markdown_links():
    dirty = (
        "See [Grades](http://x.com/grades) for details.   "
        "\n\n\n\nMore text."
    )

    cleaned = pp.clean_text(dirty)

    assert "[" not in cleaned
    assert "](" not in cleaned
    assert "Grades" in cleaned
    assert "\n\n\n" not in cleaned


def test_chunking_respects_size_and_overlap():
    text = " ".join(
        f"word{i}"
        for i in range(500)
    )

    chunks = pp.chunk_text(
        text,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk.split()) <= 100

    first_words = chunks[0].split()
    second_words = chunks[1].split()

    assert any(
        word in second_words
        for word in first_words[-20:]
    )


def test_build_chunks_preserves_metadata():
    chunks = pp.build_chunks(SAMPLE_DOCS)

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk["doc_id"] in {"docA", "docB"}
        assert chunk["chunk_id"].startswith(
            chunk["doc_id"]
        )
        assert chunk["title"]


# BM25 tests
def test_tokenize_lowercases_and_strips_punctuation():
    tokens = tokenize("Hello, World! GPA=4.00")

    assert "hello" in tokens
    assert "world" in tokens


def test_bm25_retrieves_relevant_chunk():
    chunks = pp.build_chunks(SAMPLE_DOCS)
    retriever = BM25Retriever(chunks)

    results = retriever.search(
        "cumulative grade point average good academic standing",
        top_k=2,
    )

    assert len(results) > 0
    assert results[0]["chunk"]["doc_id"] == "docA"


# Dense retrieval tests
def test_dense_retriever_builds_and_searches():
    chunks = pp.build_chunks(SAMPLE_DOCS)
    retriever = DenseRetriever(chunks)

    results = retriever.search(
        "attendance requirement percent classes",
        top_k=2,
    )

    assert len(results) > 0
    assert results[0]["chunk"]["doc_id"] == "docB"


def test_dense_retriever_reports_a_recognized_backend():
    chunks = pp.build_chunks(SAMPLE_DOCS)
    retriever = DenseRetriever(chunks)

    assert retriever.backend in (
        "sentence-transformers",
        "tfidf_svd_fallback",
    )

    assert retriever.embeddings.shape[0] == len(chunks)
    assert not (retriever.embeddings == 0).all()


# RAG tests
def test_build_user_prompt_includes_chunk_citations():
    chunks = pp.build_chunks(SAMPLE_DOCS)
    retriever = BM25Retriever(chunks)

    retrieved = retriever.search(
        "grade point average standing",
        top_k=2,
    )

    prompt = build_user_prompt(
        "What GPA is required for good standing?",
        retrieved,
    )

    assert "Question:" in prompt

    for result in retrieved:
        assert result["chunk_id"] in prompt


def test_llm_client_mock_fallback_answers_or_idk():
    llm = LLMClient(
        host="http://localhost:1",
    )

    assert llm.backend == "mock"

    chunks = pp.build_chunks(SAMPLE_DOCS)
    retriever = BM25Retriever(chunks)

    retrieved = retriever.search(
        "grade point average standing",
        top_k=2,
    )

    prompt = build_user_prompt(
        "What GPA is required for good standing?",
        retrieved,
    )

    answer = llm.chat(
        "system",
        prompt,
    )

    assert isinstance(answer, str)
    assert len(answer) > 0


def test_llm_client_mock_returns_idk_for_unrelated_question():
    llm = LLMClient(
        host="http://localhost:1",
    )

    chunks = pp.build_chunks(SAMPLE_DOCS)
    retriever = BM25Retriever(chunks)

    retrieved = retriever.search(
        "grade point average standing",
        top_k=2,
    )

    prompt = build_user_prompt(
        "What is the airspeed velocity of an unladen swallow?",
        retrieved,
    )

    answer = llm.chat(
        "system",
        prompt,
    )

    assert "don't know" in answer.lower()


# Evaluation tests
def test_recall_and_mrr():
    gold = ["c2"]
    retrieved = ["c1", "c2", "c3"]

    assert ev.recall_at_k(gold, retrieved) == 1
    assert ev.reciprocal_rank(gold, retrieved) == 0.5
    assert ev.recall_at_k(gold, ["c1", "c3"]) == 0
    assert ev.reciprocal_rank([], retrieved) is None


def test_hit_rate_at_k_is_alias_of_recall_at_k():
    gold = ["c2", "c5"]
    retrieved = ["c1", "c2", "c3"]

    assert ev.hit_rate_at_k(
        gold,
        retrieved,
    ) == ev.recall_at_k(
        gold,
        retrieved,
    ) == 1


def test_all_evidence_recall_at_k_requires_every_gold_chunk():
    assert ev.all_evidence_recall_at_k(
        ["c1", "c2"],
        ["c1", "c2", "c3"],
    ) == 1

    assert ev.all_evidence_recall_at_k(
        ["c1", "c2"],
        ["c1", "c3"],
    ) == 0

    assert ev.all_evidence_recall_at_k(
        ["c1"],
        ["c1"],
    ) is None

    assert ev.all_evidence_recall_at_k(
        [],
        ["c1"],
    ) is None


def test_says_idk_detection():
    assert ev.says_idk(
        "I don't know based on the given context."
    )

    assert not ev.says_idk(
        "The GPA required is 4.00 [chunk1]."
    )


def test_citation_validity():
    assert ev.citation_validity(
        ["c1", "c2"],
        ["c1", "c2", "c3"],
    ) == 1.0

    assert ev.citation_validity(
        ["c1", "c9"],
        ["c1", "c2"],
    ) == 0.5

    assert ev.citation_validity(
        [],
        ["c1"],
    ) is None


# Full pipeline test
def test_end_to_end_seed_corpus():
    from src.corpus_collection import load_seed_corpus

    documents = load_seed_corpus()

    assert len(documents) >= 5

    cleaned = pp.clean_documents(documents)
    chunks = pp.build_chunks(cleaned)

    assert len(chunks) >= len(documents)

    bm25 = BM25Retriever(chunks)

    results = bm25.search(
        "What GPA is required for the Dean's Honour Roll?",
        top_k=3,
    )

    assert len(results) == 3

    assert any(
        "grades" in result["chunk_id"]
        for result in results
    )

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.retriever_type = "bm25"
    pipeline.top_k = 3
    pipeline.retriever = bm25
    pipeline.llm = LLMClient(
        host="http://localhost:1",
    )

    result = pipeline.answer(
        "What minimum GPA is required for the Dean's Honour Roll?"
    )

    assert "answer" in result
    assert len(result["retrieved_chunk_ids"]) == 3


# Check that the evaluation chunks still exist
def test_eval_set_gold_chunk_ids_are_valid_against_final_corpus():
    chunks_path = os.path.join(
        ROOT_DIR,
        "data",
        "chunks",
        "chunks.jsonl",
    )

    if not os.path.exists(chunks_path):
        pytest.skip(
            "Run preprocessing before this test."
        )

    with open(
        chunks_path,
        "r",
        encoding="utf-8",
    ) as f:
        valid_chunk_ids = {
            json.loads(line)["chunk_id"]
            for line in f
            if line.strip()
        }

    with open(
        config.EVAL_SET_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        eval_set = json.load(f)

    assert len(eval_set) >= 10

    type_counts = {}

    for question in eval_set:
        question_type = question["type"]

        type_counts[question_type] = (
            type_counts.get(question_type, 0) + 1
        )

        for chunk_id in question.get(
            "gold_chunk_ids",
            [],
        ):
            assert chunk_id in valid_chunk_ids, (
                f"{question['id']} references a chunk "
                f"that does not exist: {chunk_id}"
            )

    assert type_counts.get("multi_hop", 0) >= 2
    assert type_counts.get("unanswerable", 0) >= 2