"""Main document processor using Docling for PDF/CSV/MD parsing."""

import logging
from pathlib import Path
from typing import Iterator

import tiktoken
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.base_models import InputFormat
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from pydantic import BaseModel

logger = logging.getLogger(__name__)


def _is_actual_heading(text: str) -> bool:
    """Filter to identify actual section headers vs content text.

    HybridChunker returns ALL ancestor text from the document tree,
    including paragraphs and list items. This filters to actual headers.
    """
    if not text:
        return False
    # Actual headers are short (< 60 chars), don't start with special chars,
    # and don't contain sentence-like patterns
    if len(text) > 60:
        return False
    if text.startswith((":", "-", "*", "•")):
        return False
    if ". " in text:  # Contains sentence punctuation
        return False
    return True


class DocumentChunk(BaseModel):
    """A chunk of document content with metadata."""

    text: str
    document_name: str
    document_type: str
    section: str | None = None
    section_headings: list[str] = []  # Full heading hierarchy from HybridChunker
    position: int = 0
    page_numbers: list[int] = []  # Pages this chunk spans (from provenance)


class ExtractedTable(BaseModel):
    """Extracted table from a document."""

    data: list[dict]
    source_document: str
    table_index: int


class ExtractedImage(BaseModel):
    """Extracted image from a document."""

    path: str
    source_document: str
    image_index: int


class DocumentProcessor:
    """Process documents using Docling.

    Extracts:
    - Text chunks with section hierarchy
    - Tables as structured data
    - Images for VLM processing
    """

    def __init__(self, output_dir: str = "data/extracted", chunk_size: int = 500):
        """Initialize document processor.

        Args:
            output_dir: Directory to save extracted images
            chunk_size: Target chunk size in tokens (default 500)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # OpenAI tokenizer wrapper (matches text-embedding-3-small)
        tokenizer = OpenAITokenizer(
            tokenizer=tiktoken.get_encoding("cl100k_base"),
            max_tokens=chunk_size,
        )

        # HybridChunker with proper tokenizer object
        self.chunker = HybridChunker(tokenizer=tokenizer)

        # Configure Docling pipeline
        pipeline_options = PdfPipelineOptions(
            do_table_structure=True,
            do_ocr=True,
            generate_picture_images=True,
            table_structure_options={
                "do_cell_matching": True,
                "mode": "accurate",
            },
        )

        # Docling 2.50.0+: Wrap PdfPipelineOptions with PdfFormatOption
        # Note: CSV excluded - handled by dedicated standalone loop in main.py
        self.converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.MD,
                InputFormat.DOCX,
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            },
        )

    def process_document(self, file_path: str | Path) -> dict:
        """Process a single document.

        Args:
            file_path: Path to document file

        Returns:
            Dictionary with chunks, tables, and images
        """
        file_path = Path(file_path)
        logger.info(f"Processing document: {file_path.name}")

        result = self.converter.convert(str(file_path))
        doc = result.document

        return {
            "name": file_path.name,
            "type": file_path.suffix.lstrip(".").lower(),
            "chunks": list(self._extract_chunks(doc, file_path.name)),
            "tables": list(self._extract_tables(doc, file_path.name)),
            "images": list(self._extract_images(doc, file_path.name)),
        }

    def process_directory(self, directory: str | Path) -> Iterator[dict]:
        """Process all documents in a directory.

        Args:
            directory: Path to directory containing documents

        Yields:
            Processed document dictionaries
        """
        directory = Path(directory)
        supported_extensions = {".pdf", ".md", ".docx"}

        for file_path in directory.iterdir():
            if file_path.suffix.lower() in supported_extensions:
                try:
                    yield self.process_document(file_path)
                except Exception as e:
                    logger.error(f"Failed to process {file_path.name}: {e}")

    def _extract_chunks(
        self, doc, document_name: str
    ) -> Iterator[DocumentChunk]:
        """Extract text chunks from document using HybridChunker.

        Args:
            doc: Docling document object
            document_name: Name of source document

        Yields:
            DocumentChunk objects with proper ~500 token chunks
        """
        position = 0

        # Use HybridChunker for proper semantic chunking
        for chunk in self.chunker.chunk(doc):
            text = chunk.text.strip() if chunk.text else ""
            if text:
                # Get headings from chunk metadata - filter to actual headers only
                raw_headings = (
                    list(chunk.meta.headings)
                    if chunk.meta and chunk.meta.headings
                    else []
                )
                headings = [h for h in raw_headings if _is_actual_heading(h)]

                # Extract page numbers from provenance metadata
                page_numbers = []
                if chunk.meta and hasattr(chunk.meta, 'doc_items'):
                    page_numbers = sorted(
                        set(
                            prov.page_no
                            for item in chunk.meta.doc_items
                            for prov in item.prov
                            if hasattr(prov, "page_no") and prov.page_no is not None
                        )
                    )

                yield DocumentChunk(
                    text=text,
                    document_name=document_name,
                    document_type=Path(document_name).suffix.lstrip("."),
                    section=headings[-1] if headings else None,
                    section_headings=headings,
                    position=position,
                    page_numbers=page_numbers,
                )
                position += 1

        logger.info(f"Extracted {position} chunks from {document_name}")

    def _extract_tables(
        self, doc, document_name: str
    ) -> Iterator[ExtractedTable]:
        """Extract tables from document.

        Args:
            doc: Docling document object
            document_name: Name of source document

        Yields:
            ExtractedTable objects
        """
        # Docling 2.x: use doc.tables property directly
        for table_index, table_item in enumerate(doc.tables):
            table_data = self._table_to_dicts(table_item)
            if table_data:
                yield ExtractedTable(
                    data=table_data,
                    source_document=document_name,
                    table_index=table_index,
                )

    def _extract_images(
        self, doc, document_name: str
    ) -> Iterator[ExtractedImage]:
        """Extract images from document.

        Args:
            doc: Docling document object
            document_name: Name of source document

        Yields:
            ExtractedImage objects
        """
        # Docling 2.x: use doc.pictures property + get_image() method
        for image_index, picture_item in enumerate(doc.pictures):
            doc_stem = Path(document_name).stem
            image_filename = f"{doc_stem}_image_{image_index}.png"
            image_path = self.output_dir / image_filename

            try:
                # Docling 2.x: use get_image() method
                image = picture_item.get_image(doc)
                if image:
                    image.save(str(image_path))
                    yield ExtractedImage(
                        path=str(image_path),
                        source_document=document_name,
                        image_index=image_index,
                    )
            except Exception as e:
                logger.warning(f"Failed to extract image {image_index}: {e}")

    def _table_to_dicts(self, table_item) -> list[dict]:
        """Convert Docling table item to list of dictionaries.

        Args:
            table_item: Docling table item from doc.tables

        Returns:
            List of row dictionaries
        """
        try:
            # Docling 2.x: table item has export_to_dataframe() directly
            df = table_item.export_to_dataframe()
            return df.to_dict(orient="records")
        except Exception as e:
            logger.warning(f"Failed to convert table: {e}")
            return []
