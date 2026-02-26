"""
vector_store.py
Build, save and load the vector store (FAISS or ChromaDB).
"""
import logging
import os
from typing import List

from langchain_core.documents import Document

from config import (
    VECTOR_STORE,
    FAISS_INDEX_PATH,
    CHROMA_PERSIST_DIR,
    TOP_K_RETRIEVAL,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Build
# ─────────────────────────────────────────────────────────────────────────────

def build_vector_store(chunks: List[Document], embedding_model):
    """
    Embed chunks and create a vector store.
    Returns the vector store object.
    """
    logger.info(f"Building {VECTOR_STORE.upper()} vector store with {len(chunks)} chunks …")

    if VECTOR_STORE == "chroma":
        from langchain_community.vectorstores import Chroma
        vs = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=CHROMA_PERSIST_DIR,
            collection_name="swiggy_annual_report",
        )
        vs.persist()
        logger.info(f"ChromaDB persisted at: {CHROMA_PERSIST_DIR}")

    else:  # faiss (default)
        from langchain_community.vectorstores import FAISS
        vs = FAISS.from_documents(chunks, embedding_model)
        vs.save_local(FAISS_INDEX_PATH)
        logger.info(f"FAISS index saved at: {FAISS_INDEX_PATH}")

    return vs


# ─────────────────────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────────────────────

def load_vector_store(embedding_model):
    """
    Load a previously built vector store from disk.
    Raises FileNotFoundError if not found.
    """
    if VECTOR_STORE == "chroma":
        if not os.path.exists(CHROMA_PERSIST_DIR):
            raise FileNotFoundError(
                f"ChromaDB not found at '{CHROMA_PERSIST_DIR}'. "
                "Run build_index.py first."
            )
        from langchain_community.vectorstores import Chroma
        logger.info("Loading ChromaDB …")
        return Chroma(
            persist_directory=CHROMA_PERSIST_DIR,
            embedding_function=embedding_model,
            collection_name="swiggy_annual_report",
        )

    else:  # faiss
        index_file = FAISS_INDEX_PATH + "/index.faiss"
        if not os.path.exists(index_file):
            raise FileNotFoundError(
                f"FAISS index not found at '{FAISS_INDEX_PATH}'. "
                "Run build_index.py first."
            )
        from langchain_community.vectorstores import FAISS
        logger.info("Loading FAISS index …")
        return FAISS.load_local(
            FAISS_INDEX_PATH,
            embedding_model,
            allow_dangerous_deserialization=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────────────────────

def get_retriever(vs, top_k: int = TOP_K_RETRIEVAL):
    """Return a similarity-search retriever from the vector store."""
    return vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )
