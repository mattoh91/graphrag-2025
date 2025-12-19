"""Contextual chunk enrichment using Anthropic-style contextual retrieval."""

import logging

from pydantic_ai import Agent

from ..config import ModelConfig, get_config
from ..dependencies import create_text_agent
from .docling_processor import DocumentChunk

logger = logging.getLogger(__name__)

# Lazy-initialized text agent
_text_agent: Agent | None = None


def _get_text_agent(config: ModelConfig | None = None) -> Agent:
    """Get or create the text agent."""
    global _text_agent
    if _text_agent is None:
        _text_agent = create_text_agent(config or get_config())
    return _text_agent


class EnrichedChunk:
    """A chunk with contextual summary for improved retrieval."""

    def __init__(
        self,
        text: str,
        document_name: str,
        document_type: str,
        section: str | None,
        position: int,
        contextual_summary: str,
        page_numbers: list[int] | None = None,
    ):
        self.text = text
        self.document_name = document_name
        self.document_type = document_type
        self.section = section
        self.position = position
        self.contextual_summary = contextual_summary
        self.page_numbers = page_numbers or []

    @property
    def full_text(self) -> str:
        """Get text with contextual summary prepended."""
        return f"{self.contextual_summary}\n\n{self.text}"


class ChunkEnricher:
    """Enrich document chunks with contextual summaries.

    Based on Anthropic's Contextual Retrieval approach:
    https://www.anthropic.com/news/contextual-retrieval

    Each chunk gets a 1-2 sentence context that situates it within
    the overall document, improving retrieval accuracy.
    """

    def __init__(self, config: ModelConfig):
        """Initialize chunk enricher.

        Args:
            config: Model configuration
        """
        self.config = config
        self.text_agent = _get_text_agent(config)

    async def enrich_chunk(
        self,
        chunk: DocumentChunk,
        document_context: str,
        section_hierarchy: list[str] | None = None,
    ) -> EnrichedChunk:
        """Generate contextual summary for a chunk.

        Args:
            chunk: Document chunk to enrich
            document_context: Beginning of document for context (first ~2000 chars)
            section_hierarchy: List of section headers leading to this chunk

        Returns:
            EnrichedChunk with contextual summary
        """
        section_path = " > ".join(section_hierarchy) if section_hierarchy else ""

        prompt = f"""<document>
{document_context[:2000]}
</document>

Here is the chunk we want to situate within the document:
<chunk>
{chunk.text}
</chunk>

Document: {chunk.document_name}
Section path: {section_path}

Give a short succinct context (1-2 sentences) to situate this chunk within the overall document for improving search retrieval.
Answer only with the context, no preamble."""

        result = await self.text_agent.run(prompt)
        contextual_summary = result.output

        return EnrichedChunk(
            text=chunk.text,
            document_name=chunk.document_name,
            document_type=chunk.document_type,
            section=chunk.section,
            position=chunk.position,
            contextual_summary=contextual_summary.strip(),
            page_numbers=chunk.page_numbers if hasattr(chunk, 'page_numbers') else [],
        )

    async def enrich_chunks(
        self,
        chunks: list[DocumentChunk],
        document_context: str,
    ) -> list[EnrichedChunk]:
        """Enrich multiple chunks from the same document.

        Args:
            chunks: List of chunks to enrich
            document_context: Beginning of document for context

        Returns:
            List of EnrichedChunks
        """
        enriched = []
        total = len(chunks)

        for i, chunk in enumerate(chunks):
            logger.info(f"Enriching chunk {i + 1}/{total}")

            # Use section_headings directly from chunk (from HybridChunker)
            # NO ACCUMULATION - each chunk has its own correct hierarchy
            section_hierarchy = (
                chunk.section_headings
                if hasattr(chunk, "section_headings") and chunk.section_headings
                else []
            )

            enriched_chunk = await self.enrich_chunk(
                chunk=chunk,
                document_context=document_context,
                section_hierarchy=section_hierarchy,
            )
            enriched.append(enriched_chunk)

        logger.info(f"Enrichment complete: {total} chunks processed")
        return enriched


async def enrich_document_chunks(
    chunks: list[DocumentChunk],
    document_text: str,
    config: ModelConfig | None = None,
) -> list[EnrichedChunk]:
    """Convenience function to enrich all chunks from a document.

    Args:
        chunks: List of DocumentChunks
        document_text: Full document text (first part used for context)
        config: Model configuration (uses default if not provided)

    Returns:
        List of EnrichedChunks
    """
    if config is None:
        config = get_config()
    enricher = ChunkEnricher(config)
    return await enricher.enrich_chunks(chunks, document_text)
