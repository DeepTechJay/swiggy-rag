"""
rag_chain.py
Assembles the full RAG pipeline: retriever + prompt + LLM.
Returns structured answers with supporting context.
"""
import logging
from typing import Dict, Any

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Template  (strictly grounded — no hallucination)
# ─────────────────────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """You are an expert financial analyst assistant specialising in the \
Swiggy Annual Report FY 2023-24.

Your task is to answer the user's question **strictly and only** based on the \
retrieved context passages below. 

Rules you MUST follow:
1. Answer ONLY from the provided context. Do not use any external knowledge.
2. If the answer is NOT present in the context, say exactly:
   "I cannot find information about this in the Swiggy Annual Report FY 2023-24."
3. Do NOT make up numbers, names, or facts.
4. Cite the page number(s) when possible, e.g. (Page 12).
5. Be concise and precise.

─────────────────────────────────────────
RETRIEVED CONTEXT:
{context}
─────────────────────────────────────────

QUESTION: {question}

ANSWER:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Context formatter
# ─────────────────────────────────────────────────────────────────────────────

def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into a single context string with citations."""
    parts = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page_number", "?")
        src  = doc.metadata.get("source", "")
        parts.append(
            f"[Passage {i} | Source: {src} | Page {page}]\n{doc.page_content}"
        )
    return "\n\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# RAG Chain builder
# ─────────────────────────────────────────────────────────────────────────────

def build_rag_chain(retriever, llm):
    """
    Construct and return the RAG chain.
    The chain: question → retrieve → format → prompt → LLM → string answer
    """
    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


# ─────────────────────────────────────────────────────────────────────────────
# Query with context (returns answer + source docs)
# ─────────────────────────────────────────────────────────────────────────────

def query_rag(question: str, retriever, llm) -> Dict[str, Any]:
    """
    Run RAG pipeline for a question.

    Returns:
        {
            "question": str,
            "answer": str,
            "source_documents": List[Document],
            "context_text": str,
        }
    """
    # Retrieve relevant chunks
    source_docs = retriever.invoke(question)
    context_text = format_docs(source_docs)

    # Build prompt input
    prompt_input = RAG_PROMPT.format(context=context_text, question=question)

    # Call LLM
    answer = llm.invoke(prompt_input).content

    return {
        "question": question,
        "answer": answer,
        "source_documents": source_docs,
        "context_text": context_text,
    }
