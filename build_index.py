"""
build_index.py
One-time script to process the PDF and build the vector store.
Run this BEFORE launching the app.

Usage:
    python build_index.py
    python build_index.py --pdf path/to/report.pdf
"""
import sys
import argparse
import logging
import time

# Make src importable
sys.path.insert(0, "src")

from document_processor import process_document
from embeddings import get_embedding_model
from vector_store import build_vector_store
from config import PDF_PATH, VECTOR_STORE, EMBEDDING_PROVIDER

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build RAG vector index from Swiggy Annual Report")
    parser.add_argument(
        "--pdf",
        default=PDF_PATH,
        help=f"Path to the PDF file (default: {PDF_PATH})",
    )
    args = parser.parse_args()

    start = time.time()

    logger.info("=" * 60)
    logger.info("  Swiggy Annual Report RAG — Index Builder")
    logger.info("=" * 60)
    logger.info(f"PDF          : {args.pdf}")
    logger.info(f"Embeddings   : {EMBEDDING_PROVIDER}")
    logger.info(f"Vector Store : {VECTOR_STORE}")
    logger.info("=" * 60)

    # Step 1: Load + clean + chunk
    logger.info("\n[1/3] Processing PDF …")
    chunks = process_document(args.pdf)
    logger.info(f"      → {len(chunks)} chunks ready")

    # Step 2: Load embedding model
    logger.info("\n[2/3] Loading embedding model …")
    embedding_model = get_embedding_model()

    # Step 3: Build + save vector store
    logger.info("\n[3/3] Building vector store …")
    vs = build_vector_store(chunks, embedding_model)

    elapsed = time.time() - start
    logger.info(f"\n✅  Index built successfully in {elapsed:.1f}s")
    logger.info("    You can now run the app: python app.py")


if __name__ == "__main__":
    main()
