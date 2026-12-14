import os

from dotenv import load_dotenv

load_dotenv()

import posthog

posthog.disabled = True
posthog.capture = lambda *args, **kwargs: None

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "local_rag")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai").lower()

DOCS_DIR = os.getenv("DOCS_DIR", "./docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

ALLOWED_EXTS = {".txt", ".md", ".markdown", ".pdf", ".csv", ".json", ".html", ".htm", ".log", ".rst"}

STATIC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static"
)

RERANK_MODEL_NAME = os.getenv("RERANK_MODEL", "")

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "mistral-8x7b-instruct")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:instruct")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "50000"))
CTX_FILL = float(os.getenv("CTX_FILL", "0.45"))
OVERVIEW_MAX_DOCS = int(os.getenv("OVERVIEW_MAX_DOCS", "1000"))

HISTORY_MAX_TURNS = 8

WATCH_DOCS_INTERVAL = int(os.getenv("WATCH_DOCS_INTERVAL", "20"))