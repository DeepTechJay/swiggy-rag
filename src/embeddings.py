"""
embeddings.py
Factory for embedding models (HuggingFace or OpenAI).
"""
import logging
from config import EMBEDDING_PROVIDER, HF_EMBEDDING_MODEL, OPENAI_EMBEDDING_MODEL, OPENAI_API_KEY

logger = logging.getLogger(__name__)


def get_embedding_model():
    """
    Return the configured embedding model.

    Providers:
      - "huggingface" → sentence-transformers/all-MiniLM-L6-v2  (free, local)
      - "openai"      → text-embedding-3-small                  (requires API key)
    """
    if EMBEDDING_PROVIDER == "openai":
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not set. "
                "Either set it in .env or switch EMBEDDING_PROVIDER=huggingface"
            )
        logger.info(f"Using OpenAI embeddings: {OPENAI_EMBEDDING_MODEL}")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=OPENAI_EMBEDDING_MODEL,
            openai_api_key=OPENAI_API_KEY,
        )

    else:  # default: huggingface
        logger.info(f"Using HuggingFace embeddings: {HF_EMBEDDING_MODEL}")
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=HF_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
