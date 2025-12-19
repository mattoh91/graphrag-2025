"""Image processor for VLM-based image description and data extraction."""

import json
import logging
from pathlib import Path

from pydantic import BaseModel
from pydantic_ai import Agent, BinaryContent

from ..config import ModelConfig, get_config
from ..dependencies import create_vision_agent

logger = logging.getLogger(__name__)

# Lazy-initialized vision agent
_vision_agent: Agent | None = None


def _get_vision_agent(config: ModelConfig | None = None) -> Agent:
    """Get or create the vision agent."""
    global _vision_agent
    if _vision_agent is None:
        _vision_agent = create_vision_agent(config or get_config())
    return _vision_agent


class ImageMetadata(BaseModel):
    """Enriched image metadata with LLM-generated descriptions."""

    path: str
    source_document: str
    summary: str  # LLM-generated description
    extracted_data: str | None = None  # Structured data from charts/diagrams


def _get_media_type(image_path: Path) -> str:
    """Determine media type from file extension."""
    suffix = image_path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/png")


class ImageProcessor:
    """Process and enrich images with VLM-generated descriptions.

    Uses GPT-5.1 (multimodal) via Pydantic AI to:
    - Generate detailed image descriptions
    - Extract data from charts/graphs
    - Identify text in images
    """

    def __init__(self, config: ModelConfig):
        """Initialize image processor.

        Args:
            config: Model configuration
        """
        self.config = config
        self.vision_agent = _get_vision_agent(config)

    async def process_image(
        self,
        image_path: str | Path,
        source_document: str,
    ) -> ImageMetadata:
        """Process and describe an image.

        Args:
            image_path: Path to image file
            source_document: Name of source document

        Returns:
            Enriched ImageMetadata
        """
        image_path = Path(image_path)

        # Read image bytes
        with open(image_path, "rb") as f:
            image_bytes = f.read()

        media_type = _get_media_type(image_path)

        # Generate description and extract data using Pydantic AI
        prompt = f"""Analyze this image from document: {source_document}

Provide:
1. A detailed description of what the image shows
2. If it's a chart/graph: extract all data points, labels, and trends
3. If it's a diagram: describe the structure and relationships
4. Any text visible in the image

Format your response as JSON:
{{
    "description": "detailed description",
    "is_chart": true/false,
    "extracted_data": {{}} or null,
    "visible_text": ["text1", "text2"] or []
}}

Be thorough in extracting data from charts - include all axis labels, values, and data points."""

        # Use Pydantic AI native BinaryContent
        result = await self.vision_agent.run([
            prompt,
            BinaryContent(data=image_bytes, media_type=media_type),
        ])
        response = result.output

        try:
            parsed = json.loads(response)

            # Build summary from description
            summary = parsed.get("description", "Image content not analyzed")

            # Add visible text to summary
            visible_text = parsed.get("visible_text", [])
            if visible_text:
                summary += f"\n\nVisible text: {', '.join(visible_text)}"

            # Extract structured data if chart
            extracted_data = None
            if parsed.get("is_chart") and parsed.get("extracted_data"):
                extracted_data = json.dumps(parsed["extracted_data"])

            return ImageMetadata(
                path=str(image_path),
                source_document=source_document,
                summary=summary,
                extracted_data=extracted_data,
            )

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse image analysis: {e}")

            # Fallback to basic description
            return ImageMetadata(
                path=str(image_path),
                source_document=source_document,
                summary=response,  # Use raw response as summary
                extracted_data=None,
            )

    async def extract_chart_data(
        self,
        image_path: str | Path,
        query: str,
    ) -> str:
        """Extract specific data from a chart image.

        Args:
            image_path: Path to chart image
            query: Question about the chart data

        Returns:
            Answer based on chart analysis
        """
        image_path = Path(image_path)

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        media_type = _get_media_type(image_path)

        prompt = f"""Based on this chart/graph image, answer the following question:

Question: {query}

Analyze the chart carefully and provide a precise answer based on the data shown.
If the chart shows time series data, identify the correct value for the requested time period.
If the answer requires calculation or comparison, show your reasoning."""

        # Use Pydantic AI native BinaryContent
        result = await self.vision_agent.run([
            prompt,
            BinaryContent(data=image_bytes, media_type=media_type),
        ])
        return result.output


async def process_image_file(
    file_path: str | Path,
    source_document: str,
    config: ModelConfig | None = None,
) -> ImageMetadata:
    """Convenience function to process an image file directly.

    Args:
        file_path: Path to image file
        source_document: Name of source document (or "standalone" for standalone images)
        config: Model configuration (uses default if not provided)

    Returns:
        Enriched ImageMetadata
    """
    if config is None:
        config = get_config()
    processor = ImageProcessor(config)
    return await processor.process_image(file_path, source_document)
