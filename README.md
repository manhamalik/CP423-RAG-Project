# CP423 RAG Course Project

This project builds and evaluates a retrieval-augmented generation system for questions about Wilfrid Laurier University's 2025/2026 Undergraduate Academic Calendar.

The system compares:

- BM25 retrieval
- Dense retrieval using `sentence-transformers/all-MiniLM-L6-v2`
- Local answer generation using Llama 3.2 through Ollama

The model is instructed to answer only from the retrieved chunks, include chunk citations, and say `I don't know` when the context is not enough.

## Project setup

| Component | Setting |
|---|---|
| Corpus | Laurier 2025/2026 Undergraduate Academic Calendar |
| Documents | 506 |
| Chunks | 1,387 |
| Chunk size | 200 words |
| Chunk overlap | 40 words |
| BM25 | `rank_bm25.BM25Okapi` |
| Dense model | `sentence-transformers/all-MiniLM-L6-v2` |
| Local LLM | `llama3.2` through Ollama |
| Retrieved chunks | Top 5 |
| Temperature | 0.0 |
| Maximum output | 512 tokens |
| Random seed | 42 |
| Evaluation questions | 15 |
| Diagnostic questions | 10 |

The evaluation set contains 10 factoid questions, 3 multi-hop questions, and 2 unanswerable questions.

## Final results

| Metric | BM25 | Dense |
|---|---:|---:|
| Recall@5 | 0.9231 | 0.7692 |
| MRR | 0.6987 | 0.6795 |
| Precision@5 | 0.2462 | 0.2000 |
| Multi-hop all-evidence Recall@5 | 0.6667 | 0.3333 |
| Human correctness | 0.8667 | 0.9333 |
| Human support | 0.9333 | 0.9333 |
| Unanswerable IDK accuracy | 1.0000 | 1.0000 |

The no-context diagnostic result was 0/10. This means Llama 3.2 could not answer the Laurier-specific questions without retrieval, which helps show that the corpus was useful.

BM25 performed better on the retrieval metrics, while dense retrieval had slightly higher human-judged answer correctness.

## Repository structure

```text
data/       Raw, cleaned, and chunked corpus files
eval/       Diagnostic and evaluation questions
results/    Reviewed BM25, dense, and diagnostic results
scripts/    Commands for running each stage
src/        Main implementation
tests/      Automated tests
```

## Requirements

- Python 3.10 or newer
- Ollama
- Internet access for installing packages and downloading the dense model
- The `llama3.2` Ollama model

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

Install Ollama, then download the model:

```bash
ollama pull llama3.2
```

Make sure Ollama is running before using the full system.

## Ask a question

BM25:

```bash
python -m src.rag_pipeline --retriever bm25 --question "What GPA is required for the Dean's Honour Roll?"
```

Dense retrieval:

```bash
python -m src.rag_pipeline --retriever dense --question "What GPA is required for the Dean's Honour Roll?"
```

## Run the tests

```bash
python -m pytest tests -v
```

Expected result:

```text
17 passed
```

## Run the full experiment

From the repository root:

```bash
python scripts/run_all.py
```

This command:

1. loads the stored final corpus
2. preprocesses and chunks the documents
3. builds both retrieval indexes
4. runs the no-context diagnostic
5. evaluates both RAG systems
6. writes reproduced result files

The reproduced files are saved separately so the manually reviewed result files are not overwritten.

## Run individual stages

Load the final corpus:

```bash
python scripts/run_collection.py --mode final
```

Preprocess and create chunks:

```bash
python scripts/run_preprocessing.py
```

Build the indexes:

```bash
python scripts/run_indexing.py
```

Run the diagnostic:

```bash
python scripts/run_diagnostic.py
```

Evaluate BM25:

```bash
python scripts/run_retrieval_eval.py --retriever bm25
```

Evaluate dense retrieval:

```bash
python scripts/run_retrieval_eval.py --retriever dense
```

## Main files

| File | Purpose |
|---|---|
| `data/raw/laurier_docs_final.json` | Stored final corpus |
| `data/chunks/chunks.jsonl` | Final retrieval chunks |
| `eval/eval_set.json` | Gold evaluation set |
| `eval/diagnostic_questions.json` | No-context questions |
| `results/eval_results_bm25.json` | Reviewed BM25 results |
| `results/eval_results_dense.json` | Reviewed dense results |
| `results/diagnostic_results.json` | Reviewed diagnostic results |
| `scripts/run_all.py` | Full experiment command |
| `src/config.py` | Main settings |
| `tests/test_pipeline.py` | Test suite |

## Reproducibility note

The experiment uses a fixed random seed of 42.

`python scripts/run_all.py` reproduces corpus processing, retrieval, generation, and the automatic metrics. Human correctness, human support, and diagnostic correctness were reviewed manually and are stored in the canonical result files under `results/`.

Exact generated wording may vary if a different Ollama or Llama 3.2 version is used.

## Limitations

- The evaluation set contains 15 questions, so it does not cover every possible Laurier policy question.
- Dense retrieval missed more complete evidence on some multi-hop questions.
- The LLM sometimes produced incomplete answers even when useful evidence was retrieved.
- Some answers did not use the complete required citation format.
- Human evaluation involves judgment, although every label was manually checked against the retrieved chunks.