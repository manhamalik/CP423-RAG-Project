import os


# Paths
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
CHUNKS_DIR = os.path.join(DATA_DIR, "chunks")

INDICES_DIR = os.path.join(ROOT_DIR, "indices")
BM25_INDEX_PATH = os.path.join(INDICES_DIR, "bm25_index.pkl")
DENSE_INDEX_PATH = os.path.join(INDICES_DIR, "dense_embeddings.npz")
DENSE_MODEL_META_PATH = os.path.join(
    INDICES_DIR,
    "dense_model_meta.json",
)

EVAL_DIR = os.path.join(ROOT_DIR, "eval")
EVAL_SET_PATH = os.path.join(EVAL_DIR, "eval_set.json")
DIAGNOSTIC_SET_PATH = os.path.join(
    EVAL_DIR,
    "diagnostic_questions.json",
)

RESULTS_DIR = os.path.join(ROOT_DIR, "results")

RAW_DOCS_PATH = os.path.join(RAW_DIR, "documents.jsonl")
PROCESSED_DOCS_PATH = os.path.join(
    PROCESSED_DIR,
    "documents_clean.jsonl",
)
CHUNKS_PATH = os.path.join(CHUNKS_DIR, "chunks.jsonl")

SEED_CORPUS_PATH = os.path.join(
    RAW_DIR,
    "laurier_docs_seed.json",
)
FINAL_CORPUS_PATH = os.path.join(
    RAW_DIR,
    "laurier_docs_final.json",
)


# Corpus
BASE_DOMAIN = "academic-calendar.wlu.ca"

CALENDAR_INDEX_URLS = [
    "https://academic-calendar.wlu.ca/index_old.php?cal=1&y=92",
]

MAX_PAGES_TO_CRAWL = 1200
REQUEST_TIMEOUT_SECONDS = 15
CRAWL_DELAY_SECONDS = 0.5

USER_AGENT = (
    "CP423-RAG-CourseProject/1.0 "
    "(educational academic-calendar crawler)"
)


# Chunking
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40
MIN_CHUNK_WORDS = 20


# Retrieval
BM25_TOP_K = 5
DENSE_TOP_K = 5
RANDOM_SEED = 42

DENSE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_FALLBACK_DIM = 200


# Ollama
OLLAMA_HOST = os.environ.get(
    "OLLAMA_HOST",
    "http://localhost:11434",
)

OLLAMA_MODEL = os.environ.get(
    "OLLAMA_MODEL",
    "llama3.2",
)

GENERATION_TEMPERATURE = 0.0
GENERATION_MAX_TOKENS = 512


# Prompt
RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about Wilfrid "
    "Laurier University's undergraduate academic policies using ONLY "
    "the provided context passages. Follow these rules strictly:\n"
    "1. Answer only using information contained in the numbered context "
    "chunks below. Do not use outside or prior knowledge.\n"
    "2. Every factual statement must be followed by an inline citation "
    "using the exact full chunk identifier shown in the context, such as "
    "[document_id::chunk0]. Never shorten a citation to [chunk0].\n"
    "3. If the context does not contain enough information to answer the "
    "question, respond with exactly: \"I don't know\". You may briefly "
    "state what information is missing, but do not guess.\n"
    "4. Be concise and factual."
)