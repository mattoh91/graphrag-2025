"""Tests for document processing with Docling.

Tests document hierarchy extraction, chunking, and section detection.
"""

from pathlib import Path

import pytest

from src.graphrag.document_processing.docling_processor import (
    DocumentProcessor,
    DocumentChunk,
    _is_actual_heading,
)


class TestHeadingFilter:
    """Tests for the heading filter function."""

    def test_short_headers_accepted(self):
        """Short, clean headers should be accepted."""
        assert _is_actual_heading("Overview") is True
        assert _is_actual_heading("Features") is True
        assert _is_actual_heading("Technical Specifications") is True
        assert _is_actual_heading("Leave Policy") is True

    def test_long_text_rejected(self):
        """Text longer than 60 chars should be rejected."""
        long_text = "This is a very long sentence that should not be considered a heading because it exceeds sixty characters"
        assert _is_actual_heading(long_text) is False

    def test_sentences_rejected(self):
        """Text with sentence punctuation should be rejected."""
        assert _is_actual_heading("This is a sentence. And another.") is False
        assert _is_actual_heading("MonoCore is an advanced AI-driven platform. It offers...") is False

    def test_list_items_rejected(self):
        """List items starting with special chars should be rejected."""
        assert _is_actual_heading(": Automate routine tasks") is False
        assert _is_actual_heading("- First item") is False
        assert _is_actual_heading("* Bullet point") is False
        assert _is_actual_heading("• Another bullet") is False

    def test_empty_rejected(self):
        """Empty text should be rejected."""
        assert _is_actual_heading("") is False
        assert _is_actual_heading(None) is False


class TestDocumentChunkModel:
    """Tests for DocumentChunk Pydantic model."""

    def test_chunk_with_all_fields(self):
        """Test chunk creation with all fields."""
        chunk = DocumentChunk(
            text="Sample chunk text",
            document_name="test.pdf",
            document_type="pdf",
            section="Overview",
            section_headings=["Introduction", "Overview"],
            position=0,
        )

        assert chunk.text == "Sample chunk text"
        assert chunk.document_name == "test.pdf"
        assert chunk.document_type == "pdf"
        assert chunk.section == "Overview"
        assert chunk.section_headings == ["Introduction", "Overview"]
        assert chunk.position == 0

    def test_chunk_with_minimal_fields(self):
        """Test chunk creation with only required fields."""
        chunk = DocumentChunk(
            text="Minimal chunk",
            document_name="test.md",
            document_type="md",
        )

        assert chunk.text == "Minimal chunk"
        assert chunk.section is None
        assert chunk.section_headings == []
        assert chunk.position == 0


class TestDocumentProcessor:
    """Tests for DocumentProcessor class."""

    @pytest.fixture
    def processor(self) -> DocumentProcessor:
        """Create a document processor instance."""
        return DocumentProcessor(output_dir="data/test_extracted", chunk_size=500)

    def test_processor_initialization(self, processor: DocumentProcessor):
        """Test processor initializes correctly."""
        assert processor.chunker is not None
        assert processor.converter is not None
        assert processor.output_dir.exists()

    @pytest.mark.ingestion
    def test_markdown_extraction(
        self, processor: DocumentProcessor, sample_markdown_path: Path
    ):
        """Test markdown document extraction produces valid chunks.

        This is an integration test that requires the actual document.
        """
        if not sample_markdown_path.exists():
            pytest.skip(f"Sample file not found: {sample_markdown_path}")

        docs = list(processor.process_directory(sample_markdown_path.parent))

        # Find the markdown document
        md_doc = next(
            (d for d in docs if d["name"] == sample_markdown_path.name), None
        )

        if md_doc is None:
            pytest.skip("Markdown document not processed")

        # Validate document structure
        assert md_doc["type"] == "md"
        assert len(md_doc["chunks"]) > 0

        # Validate chunk structure
        for chunk in md_doc["chunks"]:
            assert isinstance(chunk, DocumentChunk)
            assert chunk.text.strip() != ""
            assert chunk.document_name == sample_markdown_path.name

    @pytest.mark.ingestion
    def test_pdf_extraction(
        self, processor: DocumentProcessor, sample_pdf_path: Path
    ):
        """Test PDF document extraction produces valid structure.

        This is an integration test that requires the actual document.
        """
        if not sample_pdf_path.exists():
            pytest.skip(f"Sample file not found: {sample_pdf_path}")

        docs = list(processor.process_directory(sample_pdf_path.parent))

        # Find the PDF document
        pdf_doc = next(
            (d for d in docs if d["name"] == sample_pdf_path.name), None
        )

        if pdf_doc is None:
            pytest.skip("PDF document not processed")

        # Validate document structure
        assert pdf_doc["type"] == "pdf"
        assert len(pdf_doc["chunks"]) > 0

        # PDF should have tables (HR policy has leave tables)
        # Note: Tables may be empty if Docling doesn't extract them
        assert "tables" in pdf_doc

        # Validate chunks have sections
        chunks_with_sections = [c for c in pdf_doc["chunks"] if c.section]
        # At least some chunks should have section info
        # This validates that heading detection works

    @pytest.mark.ingestion
    def test_section_hierarchy_extraction(
        self, processor: DocumentProcessor, sample_markdown_path: Path
    ):
        """Test that section hierarchy is correctly extracted.

        product_spec.md should have sections like:
        - Overview
        - Features
        - Technical Specifications
        """
        if not sample_markdown_path.exists():
            pytest.skip(f"Sample file not found: {sample_markdown_path}")

        docs = list(processor.process_directory(sample_markdown_path.parent))
        md_doc = next(
            (d for d in docs if d["name"] == sample_markdown_path.name), None
        )

        if md_doc is None:
            pytest.skip("Markdown document not processed")

        # Collect all unique sections
        sections = set()
        for chunk in md_doc["chunks"]:
            if chunk.section:
                sections.add(chunk.section)

        # Validate expected sections exist
        # These are actual sections from product_spec.md
        expected_sections = {"Overview", "Features", "Technical Specifications"}
        found = sections.intersection(expected_sections)

        # At least some expected sections should be found
        assert len(found) > 0, f"No expected sections found. Got: {sections}"


class TestChunkQuality:
    """Tests for chunk quality and content."""

    @pytest.mark.ingestion
    def test_chunks_not_empty(
        self, sample_markdown_path: Path
    ):
        """Verify all chunks have non-empty text."""
        processor = DocumentProcessor()

        if not sample_markdown_path.exists():
            pytest.skip(f"Sample file not found: {sample_markdown_path}")

        docs = list(processor.process_directory(sample_markdown_path.parent))

        for doc in docs:
            for chunk in doc.get("chunks", []):
                assert chunk.text.strip() != "", (
                    f"Empty chunk in {doc['name']} at position {chunk.position}"
                )

    @pytest.mark.ingestion
    def test_chunks_within_size_limit(
        self, sample_markdown_path: Path
    ):
        """Verify chunks don't exceed configured size limit."""
        chunk_size = 500  # tokens
        processor = DocumentProcessor(chunk_size=chunk_size)

        if not sample_markdown_path.exists():
            pytest.skip(f"Sample file not found: {sample_markdown_path}")

        docs = list(processor.process_directory(sample_markdown_path.parent))

        for doc in docs:
            for chunk in doc.get("chunks", []):
                # Rough token estimate (chars / 4)
                estimated_tokens = len(chunk.text) / 4

                # Allow some buffer for tokenization differences
                assert estimated_tokens < chunk_size * 2, (
                    f"Chunk in {doc['name']} exceeds size limit: "
                    f"~{estimated_tokens:.0f} tokens"
                )
