"""Image query tool using vision LLM for chart/diagram analysis."""

import json
import logging
from pathlib import Path

import logfire
from pydantic_ai import Agent, BinaryContent, RunContext

from ..config import get_config
from ..dependencies import GraphRAGDependencies, create_vision_agent

logger = logging.getLogger(__name__)

# Create vision agent at module level (lazy initialization)
_vision_agent: Agent | None = None


def _get_vision_agent() -> Agent:
    """Get or create the vision agent."""
    global _vision_agent
    if _vision_agent is None:
        _vision_agent = create_vision_agent(get_config())
    return _vision_agent


async def image_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    image_id: str | None = None,
    image_name: str | None = None,
) -> str:
    """Answer questions about images/charts using vision LLM.

    This tool can analyze images, extract data from charts, and answer
    questions about visual content using GPT-5.1's multimodal capabilities.

    Args:
        ctx: Run context with dependencies
        query: Question about the image
        image_id: Image node ID from graph (optional)
        image_name: Image filename to search for (optional)

    Returns:
        Answer based on image analysis
    """
    with logfire.span("image_query", query=query, image_id=image_id):
        # Find image in Neo4j
        image_data = await _find_image(ctx, image_id, image_name, query)

        if not image_data:
            return (
                "No matching image found. Available image topics can be found "
                "by using graph_query to search for Image nodes."
            )

        image_path = image_data["path"]
        existing_summary = image_data.get("summary", "")
        extracted_data = image_data.get("extracted_data")

        # Check if we can answer from pre-extracted data
        if extracted_data:
            can_answer = await _can_answer_from_data(
                ctx, query, extracted_data
            )
            if can_answer:
                return f"From pre-extracted image data: {can_answer}"

        # Load image as bytes
        try:
            image_path = Path(image_path)
            with open(image_path, "rb") as f:
                image_bytes = f.read()
        except FileNotFoundError:
            return f"Image file not found at: {image_path}"

        # Determine media type from extension
        suffix = image_path.suffix.lower()
        media_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(suffix, "image/png")

        # Build prompt
        prompt = f"""Analyze this image and answer the question.

Previous analysis of this image: {existing_summary}

Question: {query}

Provide a precise answer based on the visual data. If it's a chart or graph:
- Identify the exact data point requested
- Note the axis labels and units
- If calculating, show your reasoning

Answer:"""

        # Use Pydantic AI native BinaryContent for vision
        vision_agent = _get_vision_agent()
        result = await vision_agent.run([
            prompt,
            BinaryContent(data=image_bytes, media_type=media_type),
        ])

        return result.output


async def _find_image(
    ctx: RunContext[GraphRAGDependencies],
    image_id: str | None,
    image_name: str | None,
    query: str,
) -> dict | None:
    """Find image in Neo4j by ID, name, or query relevance.

    Args:
        ctx: Run context
        image_id: Direct image ID
        image_name: Image filename
        query: Query for semantic matching

    Returns:
        Image data dict or None
    """
    # Try direct ID lookup
    if image_id:
        cypher = """
        MATCH (i:Image {id: $id})
        RETURN i.path as path, i.summary as summary, i.extracted_data as extracted_data
        """
        async with ctx.deps.neo4j_driver.session() as session:
            result = await session.run(cypher, id=image_id)
            record = await result.single()
            if record:
                return dict(record)

    # Try name lookup
    if image_name:
        cypher = """
        MATCH (i:Image)
        WHERE i.name CONTAINS $name OR i.path CONTAINS $name
        RETURN i.path as path, i.summary as summary, i.extracted_data as extracted_data
        LIMIT 1
        """
        async with ctx.deps.neo4j_driver.session() as session:
            result = await session.run(cypher, name=image_name)
            record = await result.single()
            if record:
                return dict(record)

    # Try semantic search based on query
    cypher = """
    MATCH (i:Image)
    WHERE i.summary CONTAINS $keyword
    RETURN i.path as path, i.summary as summary, i.extracted_data as extracted_data
    LIMIT 1
    """

    # Extract key terms from query for matching
    keywords = ["chart", "graph", "image", "active", "user", "sales", "data"]
    for keyword in keywords:
        if keyword.lower() in query.lower():
            async with ctx.deps.neo4j_driver.session() as session:
                result = await session.run(cypher, keyword=keyword)
                record = await result.single()
                if record:
                    return dict(record)

    # Fallback: return first image
    cypher = """
    MATCH (i:Image)
    RETURN i.path as path, i.summary as summary, i.extracted_data as extracted_data
    LIMIT 1
    """
    async with ctx.deps.neo4j_driver.session() as session:
        result = await session.run(cypher)
        record = await result.single()
        if record:
            return dict(record)

    return None


async def _can_answer_from_data(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    extracted_data: str,
) -> str | None:
    """Check if query can be answered from pre-extracted data.

    Args:
        ctx: Run context
        query: User query
        extracted_data: JSON string of extracted chart data

    Returns:
        Answer string if possible, None otherwise
    """
    try:
        data = json.loads(extracted_data)
    except json.JSONDecodeError:
        return None

    # Use Pydantic AI agent to check if data can answer query
    prompt = f"""Can this pre-extracted data answer the question?

Question: {query}

Extracted data: {json.dumps(data, indent=2)}

If yes, provide the answer. If no, respond with exactly "NO".
"""

    # Use text agent for this (no vision needed)
    from ..dependencies import create_text_agent

    text_agent = create_text_agent(ctx.deps.config)
    result = await text_agent.run(prompt)
    response = result.output

    if response.strip().upper() == "NO":
        return None

    return response


async def list_images(
    ctx: RunContext[GraphRAGDependencies],
) -> str:
    """List all available images in the knowledge graph.

    Args:
        ctx: Run context

    Returns:
        List of images with summaries
    """
    query = """
    MATCH (i:Image)
    OPTIONAL MATCH (i)<-[:HAS_IMAGE]-(d:Document)
    RETURN i.name as name, i.summary as summary, d.name as source
    """

    async with ctx.deps.neo4j_driver.session() as session:
        result = await session.run(query)
        records = await result.data()

    if not records:
        return "No images found in the knowledge graph."

    formatted = ["Available images:"]
    for r in records:
        formatted.append(
            f"\n- {r['name']}\n"
            f"  Source: {r.get('source', 'standalone')}\n"
            f"  Summary: {r['summary'][:200]}..."
        )

    return "\n".join(formatted)
