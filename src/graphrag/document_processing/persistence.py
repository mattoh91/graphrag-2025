"""Persistence layer for saving processed artifacts to data/ directory.

Saves intermediate artifacts for:
- Debugging and inspection
- Re-ingestion without re-calling LLMs
- Portability (share processed data)
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from .chunk_enricher import EnrichedChunk
from .table_processor import TableMetadata
from .image_processor import ImageMetadata

logger = logging.getLogger(__name__)

# Default data directory
DATA_DIR = Path("data")


def ensure_data_dirs() -> dict[str, Path]:
    """Create data directory structure if it doesn't exist.

    Returns:
        Dict with paths to each subdirectory
    """
    dirs = {
        "chunks": DATA_DIR / "chunks",
        "tables": DATA_DIR / "tables",
        "images_raw": DATA_DIR / "images" / "raw",
        "images_json": DATA_DIR / "images" / "json",
        "documents": DATA_DIR / "documents",
    }

    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    return dirs


def save_enriched_chunks(
    chunks: list[EnrichedChunk],
    document_name: str,
) -> Path:
    """Save enriched chunks to data/chunks/{document_name}/.

    Args:
        chunks: List of enriched chunks with contextual summaries
        document_name: Name of the source document

    Returns:
        Path to the saved chunks directory
    """
    dirs = ensure_data_dirs()

    # Create document-specific directory
    doc_dir = dirs["chunks"] / _sanitize_filename(document_name)
    doc_dir.mkdir(parents=True, exist_ok=True)

    # Save each chunk as JSON
    for i, chunk in enumerate(chunks):
        chunk_data = {
            "position": chunk.position,
            "text": chunk.text,
            "contextual_summary": chunk.contextual_summary,
            "full_text": chunk.full_text,
            "section": chunk.section,
            "document_name": chunk.document_name,
            "document_type": chunk.document_type,
            "page_numbers": chunk.page_numbers,
        }

        chunk_path = doc_dir / f"chunk_{i:03d}.json"
        with open(chunk_path, "w", encoding="utf-8") as f:
            json.dump(chunk_data, f, indent=2, ensure_ascii=False)

    # Save manifest
    manifest = {
        "document_name": document_name,
        "chunk_count": len(chunks),
        "chunks": [f"chunk_{i:03d}.json" for i in range(len(chunks))],
    }
    with open(doc_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Saved {len(chunks)} chunks to {doc_dir}")
    return doc_dir


def save_table_metadata(table: TableMetadata) -> Path:
    """Save table metadata to data/tables/{table_name}.json.

    Args:
        table: Enriched table metadata

    Returns:
        Path to the saved table file
    """
    dirs = ensure_data_dirs()

    table_data = {
        "name": table.name,
        "source_file": table.source_file,
        "row_count": table.row_count,
        "summary": table.summary,
        "columns": [col.model_dump() for col in table.columns],
        "data_json": table.data_json,
    }

    table_path = dirs["tables"] / f"{_sanitize_filename(table.name)}.json"
    with open(table_path, "w", encoding="utf-8") as f:
        json.dump(table_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved table metadata to {table_path}")
    return table_path


def save_image_metadata(
    image: ImageMetadata,
    copy_source: bool = True,
) -> tuple[Path, Path | None]:
    """Save image metadata to data/images/json/ and raw image to data/images/raw/.

    Note: Images get VLM-generated summaries (describing visual content),
    NOT contextual summaries. Contextual summaries are for text chunks
    that need document context for retrieval. Images are self-contained -
    the VLM summary captures what's IN the image, and the source_document
    field links it to its parent document.

    The JSON metadata includes a `raw_path` field that references the
    corresponding raw image file, enabling retrieval → VLM generation flow.

    Args:
        image: Enriched image metadata with VLM summary
        copy_source: Whether to copy the source image file

    Returns:
        Tuple of (metadata_path, raw_image_path or None)
    """
    dirs = ensure_data_dirs()

    # Extract filename from path
    source_path = Path(image.path)
    image_name = source_path.stem
    sanitized_name = _sanitize_filename(image_name)

    # Copy raw image first (so we know the path for JSON)
    raw_path = None
    if copy_source and source_path.exists():
        raw_path = dirs["images_raw"] / source_path.name
        shutil.copy2(source_path, raw_path)
        logger.info(f"Copied raw image to {raw_path}")

    # Save metadata JSON with reference to raw image
    image_data = {
        "name": image_name,
        "source_document": image.source_document,
        "original_path": image.path,
        "raw_path": str(raw_path) if raw_path else None,  # Key reference to raw image
        "summary": image.summary,  # VLM-generated description
        "extracted_data": image.extracted_data,  # Chart/graph data if applicable
    }

    meta_path = dirs["images_json"] / f"{sanitized_name}.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(image_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved image metadata to {meta_path}")
    return meta_path, raw_path


def save_document_metadata(
    name: str,
    doc_type: str,
    path: str,
    chunk_count: int,
    table_count: int,
    image_count: int,
    summary: str | None = None,
) -> Path:
    """Save document-level metadata to data/documents/{doc_name}.json.

    Args:
        name: Document filename
        doc_type: Document type (pdf, csv, md, image)
        path: Original file path
        chunk_count: Number of chunks extracted
        table_count: Number of tables extracted
        image_count: Number of images extracted
        summary: Optional document summary

    Returns:
        Path to the saved metadata file
    """
    dirs = ensure_data_dirs()

    doc_data = {
        "name": name,
        "type": doc_type,
        "original_path": path,
        "chunk_count": chunk_count,
        "table_count": table_count,
        "image_count": image_count,
        "summary": summary,
    }

    doc_path = dirs["documents"] / f"{_sanitize_filename(name)}.json"
    with open(doc_path, "w", encoding="utf-8") as f:
        json.dump(doc_data, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved document metadata to {doc_path}")
    return doc_path


def load_enriched_chunks(document_name: str) -> list[dict] | None:
    """Load previously saved chunks for a document.

    Args:
        document_name: Name of the source document

    Returns:
        List of chunk dicts or None if not found
    """
    dirs = ensure_data_dirs()
    doc_dir = dirs["chunks"] / _sanitize_filename(document_name)

    manifest_path = doc_dir / "manifest.json"
    if not manifest_path.exists():
        return None

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    chunks = []
    for chunk_file in manifest["chunks"]:
        chunk_path = doc_dir / chunk_file
        with open(chunk_path, "r", encoding="utf-8") as f:
            chunks.append(json.load(f))

    return chunks


def load_table_metadata(table_name: str) -> dict | None:
    """Load previously saved table metadata.

    Args:
        table_name: Name of the table

    Returns:
        Table metadata dict or None if not found
    """
    dirs = ensure_data_dirs()
    table_path = dirs["tables"] / f"{_sanitize_filename(table_name)}.json"

    if not table_path.exists():
        return None

    with open(table_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_image_metadata(image_name: str) -> dict | None:
    """Load previously saved image metadata.

    The returned dict includes `raw_path` which can be used to load
    the actual image bytes for VLM processing.

    Args:
        image_name: Name of the image (without extension)

    Returns:
        Image metadata dict with raw_path, or None if not found
    """
    dirs = ensure_data_dirs()
    meta_path = dirs["images_json"] / f"{_sanitize_filename(image_name)}.json"

    if not meta_path.exists():
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all_documents() -> list[dict]:
    """Load all saved document metadata from data/documents/.

    Returns:
        List of document metadata dicts
    """
    dirs = ensure_data_dirs()
    docs_dir = dirs["documents"]

    documents = []
    for doc_path in docs_dir.glob("*.json"):
        with open(doc_path, "r", encoding="utf-8") as f:
            documents.append(json.load(f))

    logger.info(f"Loaded {len(documents)} documents from {docs_dir}")
    return documents


def load_all_chunks() -> dict[str, list[dict]]:
    """Load all saved chunks grouped by document.

    Returns:
        Dict mapping document_name -> list of chunk dicts
    """
    dirs = ensure_data_dirs()
    chunks_dir = dirs["chunks"]

    all_chunks = {}
    for doc_dir in chunks_dir.iterdir():
        if not doc_dir.is_dir():
            continue

        manifest_path = doc_dir / "manifest.json"
        if not manifest_path.exists():
            continue

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        doc_name = manifest["document_name"]
        chunks = []

        for chunk_file in manifest["chunks"]:
            chunk_path = doc_dir / chunk_file
            with open(chunk_path, "r", encoding="utf-8") as f:
                chunks.append(json.load(f))

        all_chunks[doc_name] = chunks

    logger.info(f"Loaded chunks for {len(all_chunks)} documents")
    return all_chunks


def load_all_tables() -> list[dict]:
    """Load all saved table metadata from data/tables/.

    Returns:
        List of table metadata dicts
    """
    dirs = ensure_data_dirs()
    tables_dir = dirs["tables"]

    tables = []
    for table_path in tables_dir.glob("*.json"):
        with open(table_path, "r", encoding="utf-8") as f:
            tables.append(json.load(f))

    logger.info(f"Loaded {len(tables)} tables from {tables_dir}")
    return tables


def load_all_images() -> list[dict]:
    """Load all saved image metadata from data/images/json/.

    Returns:
        List of image metadata dicts (including raw_path for image bytes)
    """
    dirs = ensure_data_dirs()
    images_dir = dirs["images_json"]

    images = []
    for image_path in images_dir.glob("*.json"):
        with open(image_path, "r", encoding="utf-8") as f:
            images.append(json.load(f))

    logger.info(f"Loaded {len(images)} images from {images_dir}")
    return images


def _sanitize_filename(name: str) -> str:
    """Sanitize a string for use as filename.

    Args:
        name: Original name

    Returns:
        Sanitized filename
    """
    # Remove extension if present
    name = Path(name).stem

    # Replace problematic characters
    for char in ['/', '\\', ':', '*', '?', '"', '<', '>', '|', ' ']:
        name = name.replace(char, '_')

    return name
