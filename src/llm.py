"""
llm.py
Factory for LLM instances (OpenAI, Gemini, Groq).
"""
import logging
from config import (
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    GOOGLE_API_KEY,
    GROQ_API_KEY,
)

logger = logging.getLogger(__name__)


def get_llm(temperature: float = 0.0):
    """
    Return the configured LLM.

    Providers:
      - "openai"  → ChatOpenAI (gpt-4o-mini by default)
      - "gemini"  → ChatGoogleGenerativeAI
      - "groq"    → ChatGroq (llama3-8b-8192)

    temperature=0 ensures deterministic, fact-grounded answers (no creativity).
    """
    if LLM_PROVIDER == "gemini":
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not set in .env")
        logger.info("Using Gemini LLM")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=temperature,
            convert_system_message_to_human=True,
        )

    elif LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not set in .env")
        logger.info("Using Groq LLM (llama3-8b-8192)")
        from langchain_groq import ChatGroq
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=GROQ_API_KEY,
            temperature=temperature,
        )

    else:  # openai (default)
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not set. "
                "Set it in .env or switch LLM_PROVIDER to 'gemini' or 'groq'."
            )
        logger.info(f"Using OpenAI LLM: {OPENAI_MODEL}")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=OPENAI_MODEL,
            openai_api_key=OPENAI_API_KEY,
            temperature=temperature,
        )
