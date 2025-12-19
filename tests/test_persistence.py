"""Tests for persistence layer and JSON output schemas.

Tests that processed documents are saved with correct schemas.
"""

import json
import tempfile
from pathlib import Path

import pytest

from src.graphrag.document_processing.persistence import (
    ensure_data_dirs,
    save_enriched_chunks,
    save_table_metadata,
    save_image_metadata,
    save_document_metadata,
    load_enriched_chunks,
    load_table_metadata,
    load_image_metadata,
    _sanitize_filename,
)
from src.graphrag.document_processing.chunk_enricher import EnrichedChunk
from src.graphrag.document_processing.table_processor import TableMetadata, ColumnSchema
from src.graphrag.document_processing.image_processor import ImageMetadata

# Import validate_schema from conftest (pytest makes it available)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from conftest import validate_schema


class TestSanitizeFilename:
    """Tests for filename sanitization."""

    def test_removes_extension(self):
        """Should remove file extensions."""
        assert _sanitize_filename("document.pdf") == "document"
        assert _sanitize_filename("file.csv") == "file"

    def test_replaces_spaces(self):
        """Should replace spaces with underscores."""
        assert _sanitize_filename("my document.pdf") == "my_document"
        assert _sanitize_filename("team directory") == "team_directory"

    def test_replaces_special_chars(self):
        """Should replace special characters."""
        # Note: / is a path separator, so only the last segment is returned
        assert _sanitize_filename("file:with*special?chars") == "file_with_special_chars"


class TestEnsureDataDirs:
    """Tests for data directory creation."""

    def test_creates_all_subdirs(self, tmp_path: Path, monkeypatch):
        """Should create all required subdirectories."""
        # Patch DATA_DIR to use temp directory
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        dirs = ensure_data_dirs()

        assert (tmp_path / "chunks").exists()
        assert (tmp_path / "tables").exists()
        assert (tmp_path / "images" / "raw").exists()
        assert (tmp_path / "images" / "json").exists()
        assert (tmp_path / "documents").exists()


class TestSaveEnrichedChunks:
    """Tests for saving enriched chunks."""

    def test_saves_chunks_with_correct_schema(
        self, tmp_path: Path, monkeypatch, expected_chunk_schema: dict
    ):
        """Saved chunks should match expected schema."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        # Create sample chunks
        chunks = [
            EnrichedChunk(
                text="Sample text content",
                document_name="test.pdf",
                document_type="pdf",
                section="Overview",
                position=0,
                contextual_summary="This chunk describes an overview.",
            ),
            EnrichedChunk(
                text="More content here",
                document_name="test.pdf",
                document_type="pdf",
                section="Features",
                position=1,
                contextual_summary="This chunk describes features.",
            ),
        ]

        # Save chunks
        save_path = save_enriched_chunks(chunks, "test.pdf")

        # Verify files created
        assert save_path.exists()
        assert (save_path / "manifest.json").exists()
        assert (save_path / "chunk_000.json").exists()
        assert (save_path / "chunk_001.json").exists()

        # Validate chunk schema
        with open(save_path / "chunk_000.json") as f:
            chunk_data = json.load(f)

        errors = validate_schema(chunk_data, expected_chunk_schema)
        assert len(errors) == 0, f"Schema validation errors: {errors}"

    def test_loads_saved_chunks(self, tmp_path: Path, monkeypatch):
        """Should be able to load previously saved chunks."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        chunks = [
            EnrichedChunk(
                text="Test content",
                document_name="loadtest.pdf",
                document_type="pdf",
                section=None,
                position=0,
                contextual_summary="Summary",
            ),
        ]

        save_enriched_chunks(chunks, "loadtest.pdf")
        loaded = load_enriched_chunks("loadtest.pdf")

        assert loaded is not None
        assert len(loaded) == 1
        assert loaded[0]["text"] == "Test content"


class TestSaveTableMetadata:
    """Tests for saving table metadata."""

    def test_saves_table_with_correct_schema(
        self, tmp_path: Path, monkeypatch, expected_table_schema: dict
    ):
        """Saved table should match expected schema."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        # Create sample table
        table = TableMetadata(
            name="team_directory",
            source_file="team_directory.csv",
            columns=[
                ColumnSchema(name="Name", dtype="string", description="Employee name"),
                ColumnSchema(name="Level", dtype="string", description="Seniority level"),
                ColumnSchema(name="Manager", dtype="string", description="Manager name"),
            ],
            row_count=15,
            data_json='[{"Name": "Alice", "Level": "Senior", "Manager": "Bob"}]',
            summary="Employee directory with organizational hierarchy.",
        )

        # Save table
        save_path = save_table_metadata(table)

        # Verify file created
        assert save_path.exists()

        # Validate schema
        with open(save_path) as f:
            table_data = json.load(f)

        errors = validate_schema(table_data, expected_table_schema)
        assert len(errors) == 0, f"Schema validation errors: {errors}"

        # Validate column structure
        assert len(table_data["columns"]) == 3
        assert all("name" in col for col in table_data["columns"])
        assert all("dtype" in col for col in table_data["columns"])
        assert all("description" in col for col in table_data["columns"])

    def test_loads_saved_table(self, tmp_path: Path, monkeypatch):
        """Should be able to load previously saved table."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        table = TableMetadata(
            name="test_table",
            source_file="test.csv",
            columns=[
                ColumnSchema(name="Col1", dtype="string", description="First column"),
            ],
            row_count=5,
            data_json='[{"Col1": "value"}]',
            summary="Test table",
        )

        save_table_metadata(table)
        loaded = load_table_metadata("test_table")

        assert loaded is not None
        assert loaded["name"] == "test_table"
        assert loaded["row_count"] == 5


class TestSaveImageMetadata:
    """Tests for saving image metadata."""

    def test_saves_image_with_correct_schema(
        self, tmp_path: Path, monkeypatch, expected_image_schema: dict
    ):
        """Saved image metadata should match expected schema."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        # Create sample image metadata
        image = ImageMetadata(
            path="/path/to/daily_active_users.png",
            source_document="product_spec.md",
            summary="Line chart showing monthly active users from 2020-2023.",
            extracted_data='{"2021": 15000, "2022": 25000}',
        )

        # Save without copying (no source file)
        meta_path, raw_path = save_image_metadata(image, copy_source=False)

        # Verify file created
        assert meta_path.exists()

        # Validate schema
        with open(meta_path) as f:
            image_data = json.load(f)

        errors = validate_schema(image_data, expected_image_schema)
        assert len(errors) == 0, f"Schema validation errors: {errors}"

    def test_loads_saved_image(self, tmp_path: Path, monkeypatch):
        """Should be able to load previously saved image metadata."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        image = ImageMetadata(
            path="/path/to/test.png",
            source_document="test.md",
            summary="Test image description",
            extracted_data=None,
        )

        save_image_metadata(image, copy_source=False)
        loaded = load_image_metadata("test")

        assert loaded is not None
        assert loaded["summary"] == "Test image description"


class TestSaveDocumentMetadata:
    """Tests for saving document metadata."""

    def test_saves_document_with_correct_schema(
        self, tmp_path: Path, monkeypatch, expected_document_schema: dict
    ):
        """Saved document metadata should match expected schema."""
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        # Save document metadata
        save_path = save_document_metadata(
            name="NexusTech HR policy.pdf",
            doc_type="pdf",
            path="/documents/NexusTech HR policy.pdf",
            chunk_count=25,
            table_count=3,
            image_count=0,
            summary="HR policy document covering leave, benefits, and conduct.",
        )

        # Verify file created
        assert save_path.exists()

        # Validate schema
        with open(save_path) as f:
            doc_data = json.load(f)

        errors = validate_schema(doc_data, expected_document_schema)
        assert len(errors) == 0, f"Schema validation errors: {errors}"


class TestIntegrationWithSampleDocs:
    """Integration tests using actual sample documents."""

    @pytest.mark.ingestion
    def test_csv_table_schema(
        self, sample_csv_path: Path, expected_table_schema: dict, tmp_path: Path, monkeypatch
    ):
        """Test that CSV processing produces correct table schema."""
        if not sample_csv_path.exists():
            pytest.skip(f"Sample file not found: {sample_csv_path}")

        import pandas as pd
        import src.graphrag.document_processing.persistence as persistence
        monkeypatch.setattr(persistence, "DATA_DIR", tmp_path)

        # Load CSV and create table metadata (without LLM enrichment)
        df = pd.read_csv(sample_csv_path)

        columns = [
            ColumnSchema(
                name=col,
                dtype=str(df[col].dtype),
                description=f"Column {col}",
            )
            for col in df.columns
        ]

        table = TableMetadata(
            name=sample_csv_path.stem,
            source_file=str(sample_csv_path),
            columns=columns,
            row_count=len(df),
            data_json=df.to_json(orient="records"),
            summary="Team directory table",
        )

        save_path = save_table_metadata(table)

        with open(save_path) as f:
            table_data = json.load(f)

        errors = validate_schema(table_data, expected_table_schema)
        assert len(errors) == 0, f"Schema validation errors: {errors}"

        # Verify expected columns exist (team_directory.csv has EmployeeName column)
        column_names = [c["name"] for c in table_data["columns"]]
        assert "EmployeeName" in column_names or "Name" in column_names
