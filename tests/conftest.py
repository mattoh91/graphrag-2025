"""Pytest fixtures for GraphRAG tests."""

import json
from pathlib import Path

import pytest


# Sample documents directory
DOCUMENTS_DIR = Path(__file__).parent.parent / "documents"


@pytest.fixture
def documents_dir() -> Path:
    """Return the documents directory path."""
    return DOCUMENTS_DIR


@pytest.fixture
def sample_pdf_path(documents_dir: Path) -> Path:
    """Return path to sample PDF."""
    return documents_dir / "NexusTech HR policy.pdf"


@pytest.fixture
def sample_csv_path(documents_dir: Path) -> Path:
    """Return path to sample CSV (team directory)."""
    return documents_dir / "team_directory.csv"


@pytest.fixture
def sample_competitor_csv_path(documents_dir: Path) -> Path:
    """Return path to competitor analysis CSV."""
    return documents_dir / "competitor analysis.csv"


@pytest.fixture
def sample_markdown_path(documents_dir: Path) -> Path:
    """Return path to sample markdown."""
    return documents_dir / "product_spec.md"


@pytest.fixture
def sample_image_path(documents_dir: Path) -> Path:
    """Return path to sample image."""
    return documents_dir / "daily_active_users.png"


@pytest.fixture
def expected_chunk_schema() -> dict:
    """Expected schema for persisted chunk JSON."""
    return {
        "position": int,
        "text": str,
        "contextual_summary": str,
        "full_text": str,
        "section": (str, type(None)),
        "document_name": str,
        "document_type": str,
    }


@pytest.fixture
def expected_table_schema() -> dict:
    """Expected schema for persisted table JSON."""
    return {
        "name": str,
        "source_file": str,
        "row_count": int,
        "summary": str,
        "columns": list,  # List of ColumnSchema dicts
        "data_json": str,
    }


@pytest.fixture
def expected_image_schema() -> dict:
    """Expected schema for persisted image JSON."""
    return {
        "name": str,
        "source_document": str,
        "original_path": str,
        "raw_path": (str, type(None)),
        "summary": str,
        "extracted_data": (str, type(None)),
    }


@pytest.fixture
def expected_document_schema() -> dict:
    """Expected schema for persisted document metadata JSON."""
    return {
        "name": str,
        "type": str,
        "original_path": str,
        "chunk_count": int,
        "table_count": int,
        "image_count": int,
        "summary": (str, type(None)),
    }


def validate_schema(data: dict, schema: dict) -> list[str]:
    """Validate that data matches expected schema.

    Args:
        data: Dictionary to validate
        schema: Expected schema where values are types or tuples of types

    Returns:
        List of validation errors (empty if valid)
    """
    errors = []

    for key, expected_type in schema.items():
        if key not in data:
            errors.append(f"Missing key: {key}")
            continue

        value = data[key]

        # Handle tuple of types (for optional fields)
        if isinstance(expected_type, tuple):
            if not isinstance(value, expected_type):
                errors.append(
                    f"Key '{key}' has type {type(value).__name__}, "
                    f"expected one of {expected_type}"
                )
        else:
            if not isinstance(value, expected_type):
                errors.append(
                    f"Key '{key}' has type {type(value).__name__}, "
                    f"expected {expected_type.__name__}"
                )

    return errors
