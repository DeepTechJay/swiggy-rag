"""
tests/test_rag.py
Unit tests for the RAG pipeline components.

Run:
    pytest tests/ -v
"""
import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ─────────────────────────────────────────────────────────────────────────────
# Document Processor Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDocumentProcessor:
    def test_clean_text_removes_ligatures(self):
        from document_processor import clean_text
        assert clean_text("pro\ufb01t") == "profit"

    def test_clean_text_removes_blank_lines(self):
        from document_processor import clean_text
        text = "line1\n\n\n\nline2"
        result = clean_text(text)
        assert "\n\n\n" not in result

    def test_clean_text_handles_empty(self):
        from document_processor import clean_text
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_clean_text_normalises_quotes(self):
        from document_processor import clean_text
        result = clean_text("\u2018hello\u2019")
        assert "'" in result

    def test_chunk_documents_produces_chunks(self):
        from document_processor import chunk_documents
        from langchain_core.documents import Document
        docs = [
            Document(
                page_content="A" * 3000,
                metadata={"source": "test.pdf", "page_number": 1, "total_pages": 1,
                          "has_tables": False, "char_count": 3000}
            )
        ]
        chunks = chunk_documents(docs)
        assert len(chunks) > 1, "Long document should produce multiple chunks"

    def test_chunk_metadata_preserved(self):
        from document_processor import chunk_documents
        from langchain_core.documents import Document
        docs = [
            Document(
                page_content="Hello world. " * 200,
                metadata={"source": "report.pdf", "page_number": 5, "total_pages": 170,
                          "has_tables": False, "char_count": 2600}
            )
        ]
        chunks = chunk_documents(docs)
        for chunk in chunks:
            assert chunk.metadata["source"] == "report.pdf"
            assert chunk.metadata["page_number"] == 5
            assert "chunk_index" in chunk.metadata


# ─────────────────────────────────────────────────────────────────────────────
# RAG Chain Tests (mocked)
# ─────────────────────────────────────────────────────────────────────────────

class TestRAGChain:
    def test_format_docs(self):
        from rag_chain import format_docs
        from langchain_core.documents import Document
        docs = [
            Document(
                page_content="Swiggy revenue was ₹11,247 crore.",
                metadata={"source": "Annual-Report.pdf", "page_number": 6}
            )
        ]
        result = format_docs(docs)
        assert "Page 6" in result
        assert "Swiggy revenue" in result

    def test_format_docs_empty(self):
        from rag_chain import format_docs
        assert format_docs([]) == ""

    def test_query_rag_structure(self, monkeypatch):
        """Test that query_rag returns expected keys without real API calls."""
        from langchain_core.documents import Document
        import rag_chain

        # Mock retriever
        class MockRetriever:
            def invoke(self, question):
                return [
                    Document(
                        page_content="Mock context about Swiggy.",
                        metadata={"source": "test.pdf", "page_number": 1}
                    )
                ]

        # Mock LLM
        class MockLLM:
            def invoke(self, prompt):
                class R:
                    content = "Mock answer from context."
                return R()

        result = rag_chain.query_rag("Test question?", MockRetriever(), MockLLM())
        assert "question" in result
        assert "answer" in result
        assert "source_documents" in result
        assert "context_text" in result
        assert result["question"] == "Test question?"
        assert len(result["source_documents"]) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Config Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_chunk_size_positive(self):
        from config import CHUNK_SIZE, CHUNK_OVERLAP
        assert CHUNK_SIZE > 0
        assert CHUNK_OVERLAP >= 0
        assert CHUNK_OVERLAP < CHUNK_SIZE

    def test_top_k_positive(self):
        from config import TOP_K_RETRIEVAL
        assert TOP_K_RETRIEVAL > 0

    def test_vectorstore_dir_exists(self):
        from config import VECTORSTORE_DIR
        assert VECTORSTORE_DIR.exists()
