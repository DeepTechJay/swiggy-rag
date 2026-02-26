"""
document_processor.py
Handles PDF loading, text cleaning, chunking, and metadata enrichment.
"""
import re
import logging
from pathlib import Path
from typing import List

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean extracted PDF text:
    - Remove excessive whitespace / blank lines
    - Fix common PDF extraction artefacts (hyphenation, ligatures)
    - Normalise unicode
    """
    if not text:
        return ""

    # Normalise unicode ligatures common in PDFs
    replacements = {
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb00": "ff",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Remove soft hyphens at line breaks
    text = re.sub(r"-\n([a-z])", r"\1", text)

    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove lines that are only page numbers / headers (very short lines)
    lines = text.split("\n")
    lines = [l for l in lines if not re.match(r"^\s*\d{1,3}\s*$", l)]
    text = "\n".join(lines)

    # Strip excessive spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()

    return text


# ─────────────────────────────────────────────────────────────────────────────
# PDF Loader (page-level, with metadata)
# ─────────────────────────────────────────────────────────────────────────────

def load_pdf(pdf_path: str = PDF_PATH) -> List[Document]:
    """
    Load a PDF with pdfplumber.
    Returns one Document per page with rich metadata:
      - source, page_number, total_pages, has_tables, char_count
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found at '{pdf_path}'.\n"
            "Please place the Swiggy Annual Report PDF at data/Annual-Report-FY-2023-24.pdf"
        )

    docs: List[Document] = []
    logger.info(f"Loading PDF: {path.name}")

    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        logger.info(f"Total pages: {total_pages}")

        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            raw_text = page.extract_text() or ""
            tables = page.extract_tables()

            # Append table content as structured text
            table_text = ""
            if tables:
                for table in tables:
                    for row in table:
                        cleaned_row = [cell if cell else "" for cell in row]
                        table_text += " | ".join(cleaned_row) + "\n"

            combined = raw_text + ("\n\n[TABLE DATA]\n" + table_text if table_text else "")
            cleaned = clean_text(combined)

            if not cleaned:
                continue  # Skip blank pages

            docs.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": path.name,
                        "page_number": page_num,
                        "total_pages": total_pages,
                        "has_tables": bool(tables),
                        "char_count": len(cleaned),
                    },
                )
            )

    logger.info(f"Loaded {len(docs)} non-empty pages from PDF.")
    return docs


# ─────────────────────────────────────────────────────────────────────────────
# Chunker
# ─────────────────────────────────────────────────────────────────────────────

def chunk_documents(docs: List[Document]) -> List[Document]:
    """
    Split page-level Documents into smaller, overlapping chunks.
    Preserves and enriches metadata per chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: List[Document] = []
    for doc in docs:
        splits = splitter.split_documents([doc])
        for idx, split in enumerate(splits):
            split.metadata["chunk_index"] = idx
            split.metadata["chunk_total"] = len(splits)
            chunks.append(split)

    logger.info(
        f"Chunked {len(docs)} pages → {len(chunks)} chunks "
        f"(size≈{CHUNK_SIZE}, overlap≈{CHUNK_OVERLAP})"
    )
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Convenience pipeline
# ─────────────────────────────────────────────────────────────────────────────

def process_document(pdf_path: str = PDF_PATH) -> List[Document]:
    """Full pipeline: load → clean → chunk."""
    pages = load_pdf(pdf_path)
    chunks = chunk_documents(pages)
    return chunks
