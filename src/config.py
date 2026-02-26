"""
config.py - Centralised configuration for Swiggy RAG Application
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

PDF_PATH = os.getenv("PDF_PATH", str(DATA_DIR / "Annual-Report-FY-2023-24.pdf"))

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", 200))

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K_RETRIEVAL = int(os.getenv("TOP_K_RETRIEVAL", 5))

# ── LLM ──────────────────────────────────────────────────────────────────────
LLM_PROVIDER  = os.getenv("LLM_PROVIDER", "openai").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL   = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()
HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

# ── Vector Store ──────────────────────────────────────────────────────────────
VECTOR_STORE = os.getenv("VECTOR_STORE", "faiss").lower()
FAISS_INDEX_PATH  = str(VECTORSTORE_DIR / "faiss_index")
CHROMA_PERSIST_DIR = str(VECTORSTORE_DIR / "chroma_db")

# ── App ───────────────────────────────────────────────────────────────────────
APP_MODE = os.getenv("APP_MODE", "gradio").lower()
