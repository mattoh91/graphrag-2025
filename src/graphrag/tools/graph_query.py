"""Graph query tool using Neo4j hybrid search.

Uses HybridCypherRetriever from neo4j-graphrag package for true hybrid search
combining vector similarity and fulltext (BM25) search with linear score fusion.
"""

import ast
import asyncio
import json
import logging
import re
from typing import Any

import logfire
import nest_asyncio
from neo4j_graphrag.embeddings import Embedder
from neo4j_graphrag.retrievers import HybridCypherRetriever
from neo4j_graphrag.types import HybridSearchRanker
from pydantic_ai import RunContext

from ..dependencies import GraphRAGDependencies, get_embedding

logger = logging.getLogger(__name__)

# Enable nested event loops for sync/async compatibility
# Required because HybridCypherRetriever.search() is sync but we're in async context
nest_asyncio.apply()


# =============================================================================
# Reciprocal Rank Fusion (RRF) Implementation
# =============================================================================


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    id_key: str = "id",
    k: int = 60,
) -> list[dict]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    RRF Formula: score(d) = Σ 1 / (k + rank(d))

    This method is more robust than linear score combination because it doesn't
    require score normalization and handles different score distributions well.

    Args:
        ranked_lists: List of result lists, each sorted by relevance (best first)
        id_key: Key to use for identifying unique items
        k: Constant to prevent high ranks from dominating (default 60)

    Returns:
        Fused list sorted by RRF score (highest first)
    """
    rrf_scores: dict[str, float] = {}
    items_by_id: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            item_id = item.get(id_key) or str(hash(str(item)))
            rrf_scores[item_id] = rrf_scores.get(item_id, 0) + 1 / (k + rank)
            # Keep the item with more data (prefer chunk data over table/image)
            if item_id not in items_by_id or len(str(item)) > len(str(items_by_id[item_id])):
                items_by_id[item_id] = item

    # Sort by RRF score descending
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    # Add RRF score to items
    results = []
    for item_id in sorted_ids:
        item = items_by_id[item_id].copy()
        item["rrf_score"] = rrf_scores[item_id]
        results.append(item)

    return results


def linear_score_fusion(
    ranked_lists: list[list[dict]],
    id_key: str = "id",
    alpha: float = 0.7,
) -> list[dict]:
    """Fuse multiple ranked result lists using linear score combination.

    For results appearing in multiple lists, scores are combined.
    For results in only one list, score is weighted by alpha or (1-alpha).

    Args:
        ranked_lists: List of result lists, each with 'combined_score' field
        id_key: Key to use for identifying unique items
        alpha: Weight for primary (chunk) scores vs secondary (table/image)

    Returns:
        Fused list sorted by combined score (highest first)
    """
    combined_scores: dict[str, float] = {}
    items_by_id: dict[str, dict] = {}
    appearance_count: dict[str, int] = {}

    for list_idx, ranked_list in enumerate(ranked_lists):
        for item in ranked_list:
            item_id = item.get(id_key) or str(hash(str(item)))
            score = item.get("combined_score", 0) or item.get("relevance_score", 0) or 0

            # Track appearances
            appearance_count[item_id] = appearance_count.get(item_id, 0) + 1

            # Accumulate scores
            combined_scores[item_id] = combined_scores.get(item_id, 0) + score

            # Keep the item with more data
            if item_id not in items_by_id or len(str(item)) > len(str(items_by_id[item_id])):
                items_by_id[item_id] = item

    # Normalize by appearance count for fairness
    for item_id in combined_scores:
        if appearance_count[item_id] > 1:
            combined_scores[item_id] /= appearance_count[item_id]

    # Sort by combined score descending
    sorted_ids = sorted(combined_scores.keys(), key=lambda x: combined_scores[x], reverse=True)

    # Add linear score to items
    results = []
    for item_id in sorted_ids:
        item = items_by_id[item_id].copy()
        item["linear_score"] = combined_scores[item_id]
        # Use linear_score as rrf_score for consistent formatting
        item["rrf_score"] = combined_scores[item_id]
        results.append(item)

    return results


async def _search_tables_hybrid(
    driver,
    query: str,
    query_embedding: list[float],
    top_k: int = 5,
    alpha: float = 0.7,
) -> list[dict]:
    """Search Tables using hybrid approach (vector + fulltext).

    Args:
        driver: Neo4j async driver
        query: Search query for fulltext
        query_embedding: Query embedding for vector search
        top_k: Number of results to return
        alpha: Weight for vector score (1-alpha for fulltext)

    Returns:
        List of table results with scores
    """
    # Vector search on tables
    vector_query = """
    CALL db.index.vector.queryNodes('table_embeddings', $top_k, $embedding)
    YIELD node, score
    MATCH (doc:Document)-[:HAS_TABLE]->(node)
    RETURN
        node.id AS id,
        'table' AS result_type,
        node.name AS name,
        node.summary AS summary,
        node.columns_json AS columns_json,
        node.data_json AS data_json,
        doc.name AS source_document,
        score AS vector_score
    """

    # Fulltext search on tables
    fulltext_query = """
    CALL db.index.fulltext.queryNodes('table_fulltext', $search_text)
    YIELD node, score
    MATCH (doc:Document)-[:HAS_TABLE]->(node)
    RETURN
        node.id AS id,
        'table' AS result_type,
        node.name AS name,
        node.summary AS summary,
        node.columns_json AS columns_json,
        node.data_json AS data_json,
        doc.name AS source_document,
        score AS fulltext_score
    LIMIT $top_k
    """

    async with driver.session() as session:
        # Run vector search
        vector_results = await session.run(
            vector_query, embedding=query_embedding, top_k=top_k
        )
        vector_records = await vector_results.data()

        # Run fulltext search
        fulltext_results = await session.run(
            fulltext_query, search_text=query, top_k=top_k
        )
        fulltext_records = await fulltext_results.data()

    # Merge results using linear combination (similar to HybridRetriever)
    # First, normalize scores within each list
    merged: dict[str, dict] = {}

    for record in vector_records:
        item_id = record["id"]
        merged[item_id] = {
            **record,
            "vector_score": record.get("vector_score", 0),
            "fulltext_score": 0,
        }

    for record in fulltext_records:
        item_id = record["id"]
        if item_id in merged:
            merged[item_id]["fulltext_score"] = record.get("fulltext_score", 0)
        else:
            merged[item_id] = {
                **record,
                "vector_score": 0,
                "fulltext_score": record.get("fulltext_score", 0),
            }

    # Calculate combined score
    results = []
    for item in merged.values():
        v_score = item.get("vector_score", 0) or 0
        f_score = item.get("fulltext_score", 0) or 0
        item["combined_score"] = alpha * v_score + (1 - alpha) * f_score
        results.append(item)

    # Sort by combined score
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:top_k]


async def _search_images_hybrid(
    driver,
    query: str,
    query_embedding: list[float],
    top_k: int = 5,
    alpha: float = 0.7,
) -> list[dict]:
    """Search Images using hybrid approach (vector + fulltext).

    Args:
        driver: Neo4j async driver
        query: Search query for fulltext
        query_embedding: Query embedding for vector search
        top_k: Number of results to return
        alpha: Weight for vector score (1-alpha for fulltext)

    Returns:
        List of image results with scores
    """
    # Vector search on images
    vector_query = """
    CALL db.index.vector.queryNodes('image_embeddings', $top_k, $embedding)
    YIELD node, score
    MATCH (doc:Document)-[:HAS_IMAGE]->(node)
    RETURN
        node.id AS id,
        'image' AS result_type,
        node.name AS name,
        node.summary AS summary,
        node.path AS path,
        node.extracted_data AS extracted_data,
        doc.name AS source_document,
        score AS vector_score
    """

    # Fulltext search on images
    fulltext_query = """
    CALL db.index.fulltext.queryNodes('image_fulltext', $search_text)
    YIELD node, score
    MATCH (doc:Document)-[:HAS_IMAGE]->(node)
    RETURN
        node.id AS id,
        'image' AS result_type,
        node.name AS name,
        node.summary AS summary,
        node.path AS path,
        node.extracted_data AS extracted_data,
        doc.name AS source_document,
        score AS fulltext_score
    LIMIT $top_k
    """

    async with driver.session() as session:
        # Run vector search
        vector_results = await session.run(
            vector_query, embedding=query_embedding, top_k=top_k
        )
        vector_records = await vector_results.data()

        # Run fulltext search
        fulltext_results = await session.run(
            fulltext_query, search_text=query, top_k=top_k
        )
        fulltext_records = await fulltext_results.data()

    # Merge results using linear combination
    merged: dict[str, dict] = {}

    for record in vector_records:
        item_id = record["id"]
        merged[item_id] = {
            **record,
            "vector_score": record.get("vector_score", 0),
            "fulltext_score": 0,
        }

    for record in fulltext_records:
        item_id = record["id"]
        if item_id in merged:
            merged[item_id]["fulltext_score"] = record.get("fulltext_score", 0)
        else:
            merged[item_id] = {
                **record,
                "vector_score": 0,
                "fulltext_score": record.get("fulltext_score", 0),
            }

    # Calculate combined score
    results = []
    for item in merged.values():
        v_score = item.get("vector_score", 0) or 0
        f_score = item.get("fulltext_score", 0) or 0
        item["combined_score"] = alpha * v_score + (1 - alpha) * f_score
        results.append(item)

    # Sort by combined score
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:top_k]


def escape_lucene_query(query: str) -> str:
    """Escape Lucene special characters in query string.

    Lucene query parser interprets certain characters as syntax.
    This escapes them to allow literal matching.

    Args:
        query: Raw query string

    Returns:
        Query string with special characters escaped
    """
    # Lucene special characters: + - && || ! ( ) { } [ ] ^ " ~ * ? : \ /
    special_chars = r'[+\-&|!(){}[\]^"~*?:\\/]'
    return re.sub(special_chars, r'\\\g<0>', query)


def _parse_record_string(record_str: str) -> dict:
    """Parse Neo4j Record string representation into dict.

    HybridCypherRetriever returns content as string like:
    <Record chunk_text='...' context='...' relevance_score=0.98 entities=['a', 'b'] ...>

    Args:
        record_str: String representation of Neo4j Record

    Returns:
        Dict with key-value pairs extracted from the Record string
    """
    result = {}

    # Remove <Record and trailing >
    inner = record_str[8:-1].strip() if record_str.startswith('<Record ') else record_str

    # Pattern to match key=value pairs
    # Handles: strings 'value', numbers 0.98, lists ['a', 'b'], dicts {...}, None
    pattern = r"(\w+)=("
    pattern += r"'(?:[^'\\]|\\.)*'"  # single-quoted strings (with escapes)
    pattern += r"|\"(?:[^\"\\]|\\.)*\""  # double-quoted strings (with escapes)
    pattern += r"|\[.*?\]"  # lists
    pattern += r"|\{.*?\}"  # dicts
    pattern += r"|None"  # None
    pattern += r"|[\d.]+)"  # numbers

    for match in re.finditer(pattern, inner):
        key = match.group(1)
        value = match.group(2)
        try:
            result[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            # Strip quotes if present
            result[key] = value.strip("'\"")

    return result


class OpenRouterEmbeddings(Embedder):
    """Custom embeddings adapter for OpenRouter API.

    Wraps our async get_embedding function to work with neo4j-graphrag's
    synchronous Embedder interface.
    """

    def __init__(self, client: Any, config: Any):
        """Initialize with OpenRouter client and config.

        Args:
            client: httpx.AsyncClient for OpenRouter API
            config: ModelConfig with embedding settings
        """
        self.client = client
        self.config = config
        self._loop = None

    def embed_query(self, text: str) -> list[float]:
        """Generate embedding for a query string.

        Note: This is called synchronously by HybridCypherRetriever,
        so we use nest_asyncio to allow nested event loops.

        Args:
            text: Query text to embed

        Returns:
            List of embedding floats
        """
        # With nest_asyncio.apply(), we can safely call run_until_complete
        # even when there's already a running event loop
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(
            get_embedding(text, self.client, self.config)
        )


def _build_retrieval_query(traverse_depth: int, entity_type_filter: str = "") -> str:
    """Build the Cypher retrieval query for graph traversal after hybrid search.

    The HybridCypherRetriever handles the vector+fulltext search internally.
    This query specifies what to return from the matched nodes (referred to as 'node').

    Args:
        traverse_depth: Number of relationship hops to traverse
        entity_type_filter: Optional WHERE clause for entity types

    Returns:
        Cypher query string for retrieval_query parameter
    """
    return f"""
    // Get mentioned entities from the matched chunk (node)
    OPTIONAL MATCH (node)-[:MENTIONS]->(e:Entity)
    {entity_type_filter}

    // Traverse entity relationships
    OPTIONAL MATCH (e)-[:REPORTS_TO|WORKS_ON|MANAGES|MEMBER_OF|COLLABORATES_WITH|RELATED_TO*1..{traverse_depth}]-(related:Entity)

    // Get source document, tables, and images
    OPTIONAL MATCH (node)<-[:HAS_CHUNK]-(doc:Document)
    OPTIONAL MATCH (doc)-[:HAS_TABLE]->(t:Table)
    OPTIONAL MATCH (doc)-[:HAS_IMAGE]->(img:Image)

    // Follow RELATES_TO to get cross-document context (semantic similarity)
    OPTIONAL MATCH (doc)-[:RELATES_TO]->(related_doc:Document)
    OPTIONAL MATCH (related_doc)-[:HAS_TABLE]->(related_table:Table)

    // Return enriched results including cross-document tables
    RETURN
        node.text AS chunk_text,
        node.contextual_summary AS context,
        score AS relevance_score,
        node.section AS section,
        node.page_numbers AS page_numbers,
        collect(DISTINCT e.name) AS entities,
        collect(DISTINCT related.name) AS related_entities,
        doc.name AS source_document,
        doc.summary AS doc_summary,
        collect(DISTINCT {{name: t.name, summary: t.summary}}) AS related_tables,
        collect(DISTINCT {{name: img.name, summary: img.summary, path: img.path}}) AS related_images,
        collect(DISTINCT {{name: related_table.name, summary: related_table.summary, from_doc: related_doc.name}}) AS cross_doc_tables
    """


def extract_citations_from_records(records: list) -> list[str]:
    """Extract citation strings from query result records.

    Args:
        records: List of RetrieverResultItem or dicts from neo4j-graphrag

    Returns:
        List of unique citation strings like "[Document.pdf, Page 1, Section: X]"
    """
    citations = []
    for item in records:
        # Extract content - may be dict or string
        content = item.content if hasattr(item, 'content') else item
        if isinstance(content, str) and content.startswith('<Record '):
            content = _parse_record_string(content)

        if isinstance(content, dict):
            pages = content.get('page_numbers', []) or []
            section = content.get('section', '')
            source_doc = content.get('source_document', 'Unknown')

            citation_parts = [source_doc]
            if pages:
                if len(pages) == 1:
                    citation_parts.append(f"Page {pages[0]}")
                else:
                    citation_parts.append(f"Pages {pages[0]}-{pages[-1]}")
            if section:
                citation_parts.append(f"Section: {section}")
            citation = "[" + ", ".join(citation_parts) + "]"
            if citation not in citations:
                citations.append(citation)

    return citations


async def graph_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    entity_types: list[str] | None = None,
    traverse_depth: int | None = None,
) -> str:
    """Execute hybrid search on Chunks, Tables, and Images with RRF fusion.

    This enhanced retrieval:
    1. Searches Chunks using HybridCypherRetriever (vector + fulltext + graph traversal)
    2. Searches Tables using hybrid (vector + fulltext on summary)
    3. Searches Images using hybrid (vector + fulltext on summary)
    4. Fuses all results using Reciprocal Rank Fusion (RRF)

    Also stores extracted citations on ctx.deps.last_citations for use by orchestrator.

    Args:
        ctx: Run context with dependencies
        query: Natural language query
        entity_types: Optional filter by entity types (PERSON, PRODUCT, etc.)
        traverse_depth: How many relationship hops to traverse (uses config if not specified)

    Returns:
        Retrieved context including entities, relationships, tables, and images
    """
    if traverse_depth is None:
        traverse_depth = ctx.deps.config.traverse_depth

    with logfire.span("graph_query", query=query, traverse_depth=traverse_depth):
        # Build entity type filter if specified
        type_filter = ""
        if entity_types:
            types_list = ", ".join(f"'{t}'" for t in entity_types)
            type_filter = f"WHERE e.type IN [{types_list}]"

        # Get query embedding for Table and Image searches
        query_embedding = await get_embedding(
            query, ctx.deps.openrouter_client, ctx.deps.config
        )

        escaped_query = escape_lucene_query(query)
        alpha = ctx.deps.config.hybrid_alpha
        top_k = ctx.deps.config.top_k

        # =====================================================================
        # 1. Search Chunks using HybridCypherRetriever
        # =====================================================================
        chunk_results = []
        try:
            embedder = OpenRouterEmbeddings(
                client=ctx.deps.openrouter_client,
                config=ctx.deps.config,
            )
            retrieval_query = _build_retrieval_query(traverse_depth, type_filter)

            retriever = HybridCypherRetriever(
                driver=ctx.deps.neo4j_sync_driver,
                vector_index_name="chunk_embeddings",
                fulltext_index_name="chunk_fulltext",
                embedder=embedder,
                retrieval_query=retrieval_query,
            )

            results = retriever.search(
                query_text=escaped_query,
                top_k=top_k,
                alpha=alpha,
                ranker=HybridSearchRanker.LINEAR,
            )
            chunk_results = results.items if hasattr(results, 'items') else []
            logger.info(f"Chunk search returned {len(chunk_results)} results")
        except Exception as e:
            logger.warning(f"Chunk hybrid search failed: {e}")

        # =====================================================================
        # 2. Search Tables using hybrid (vector + fulltext)
        # =====================================================================
        table_results = []
        try:
            table_results = await _search_tables_hybrid(
                ctx.deps.neo4j_driver,
                escaped_query,
                query_embedding,
                top_k=top_k,
                alpha=alpha,
            )
            logger.info(f"Table search returned {len(table_results)} results")
        except Exception as e:
            logger.warning(f"Table hybrid search failed: {e}")

        # =====================================================================
        # 3. Search Images using hybrid (vector + fulltext)
        # =====================================================================
        image_results = []
        try:
            image_results = await _search_images_hybrid(
                ctx.deps.neo4j_driver,
                escaped_query,
                query_embedding,
                top_k=top_k,
                alpha=alpha,
            )
            logger.info(f"Image search returned {len(image_results)} results")
        except Exception as e:
            logger.warning(f"Image hybrid search failed: {e}")

        # =====================================================================
        # 4. Convert chunk results to dict format for RRF fusion
        # =====================================================================
        chunk_dicts = []
        for item in chunk_results:
            content = item.content if hasattr(item, 'content') else str(item)
            if isinstance(content, str) and content.startswith('<Record '):
                content = _parse_record_string(content)
            if isinstance(content, dict):
                content["id"] = content.get("source_document", "") + "_" + str(content.get("section", ""))
                content["result_type"] = "chunk"
                chunk_dicts.append(content)

        # =====================================================================
        # 5. Fuse results using configured method (linear or rrf)
        # =====================================================================
        all_ranked_lists = [chunk_dicts, table_results, image_results]
        # Filter out empty lists
        all_ranked_lists = [lst for lst in all_ranked_lists if lst]

        if not all_ranked_lists:
            return "No relevant context found in the knowledge graph."

        fusion_method = ctx.deps.config.fusion_method.lower()
        if fusion_method == "rrf":
            rrf_k = ctx.deps.config.rrf_k
            fused_results = reciprocal_rank_fusion(all_ranked_lists, id_key="id", k=rrf_k)
            logger.info(f"RRF fusion (k={rrf_k}) produced {len(fused_results)} total results")
        else:
            # Default to linear fusion
            fused_results = linear_score_fusion(all_ranked_lists, id_key="id", alpha=alpha)
            logger.info(f"Linear fusion (alpha={alpha}) produced {len(fused_results)} total results")

        # Limit to top_k results
        fused_results = fused_results[:top_k]

        # =====================================================================
        # 6. Extract citations and format results
        # =====================================================================
        citations = []
        for item in fused_results:
            result_type = item.get("result_type", "chunk")
            source_doc = item.get("source_document", "Unknown")

            if result_type == "chunk":
                pages = item.get("page_numbers", []) or []
                section = item.get("section", "")
                citation_parts = [source_doc]
                if pages:
                    if len(pages) == 1:
                        citation_parts.append(f"Page {pages[0]}")
                    else:
                        citation_parts.append(f"Pages {pages[0]}-{pages[-1]}")
                if section:
                    citation_parts.append(f"Section: {section}")
            elif result_type == "table":
                citation_parts = [source_doc, f"Table: {item.get('name', 'Unknown')}"]
            elif result_type == "image":
                citation_parts = [source_doc, f"Image: {item.get('name', 'Unknown')}"]
            else:
                citation_parts = [source_doc]

            citation = "[" + ", ".join(citation_parts) + "]"
            if citation not in citations:
                citations.append(citation)

        if hasattr(ctx.deps, '__dict__'):
            ctx.deps.last_citations = citations

        # Format results for LLM consumption
        return _format_fused_results(fused_results)


async def _vector_only_fallback(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    traverse_depth: int,
    type_filter: str,
) -> str:
    """Fallback to vector-only search if hybrid retriever fails.

    This can happen if fulltext index doesn't exist or other issues.
    """
    query_embedding = await get_embedding(
        query,
        ctx.deps.openrouter_client,
        ctx.deps.config,
    )

    retrieval_query = f"""
    CALL db.index.vector.queryNodes('chunk_embeddings', $top_k, $embedding)
    YIELD node, score as relevance_score

    OPTIONAL MATCH (node)-[:MENTIONS]->(e:Entity)
    {type_filter}

    OPTIONAL MATCH (e)-[:REPORTS_TO|WORKS_ON|MANAGES|MEMBER_OF|COLLABORATES_WITH|RELATED_TO*1..{traverse_depth}]-(related:Entity)

    OPTIONAL MATCH (node)<-[:HAS_CHUNK]-(doc:Document)
    OPTIONAL MATCH (doc)-[:HAS_TABLE]->(t:Table)
    OPTIONAL MATCH (doc)-[:HAS_IMAGE]->(img:Image)

    RETURN
        node.text AS chunk_text,
        node.contextual_summary AS context,
        relevance_score,
        node.section AS section,
        node.page_numbers AS page_numbers,
        collect(DISTINCT e.name) AS entities,
        collect(DISTINCT related.name) AS related_entities,
        doc.name AS source_document,
        doc.summary AS doc_summary,
        collect(DISTINCT {{name: t.name, summary: t.summary}}) AS related_tables,
        collect(DISTINCT {{name: img.name, summary: img.summary, path: img.path}}) AS related_images
    ORDER BY relevance_score DESC
    """

    async with ctx.deps.neo4j_driver.session() as session:
        result = await session.run(
            retrieval_query,
            embedding=query_embedding,
            top_k=ctx.deps.config.top_k,
        )
        records = await result.data()

    if not records:
        return "No relevant context found in the knowledge graph."

    # Extract and store citations for orchestrator
    citations = extract_citations_from_records(records)
    if hasattr(ctx.deps, '__dict__'):
        ctx.deps.last_citations = citations

    return _format_results_dict(records)


def _format_results(records: list) -> str:
    """Format HybridCypherRetriever results for LLM consumption.

    Args:
        records: List of RetrieverResultItem from neo4j-graphrag

    Returns:
        Formatted string with context information
    """
    formatted_results = []

    for item in records:
        # Extract content - may be dict or string
        content = item.content if hasattr(item, 'content') else str(item)
        metadata = item.metadata if hasattr(item, 'metadata') else {}

        # Handle None metadata
        if metadata is None:
            metadata = {}

        # Parse content if it's a string
        if isinstance(content, str):
            # Check for Neo4j Record string format: <Record key='value' ...>
            if content.startswith('<Record '):
                content = _parse_record_string(content)
            else:
                # Try parsing as Python literal
                try:
                    content = ast.literal_eval(content)
                except (ValueError, SyntaxError):
                    # Content is plain text
                    formatted_results.append(f"---\n{content}\nScore: {metadata.get('score', 'N/A')}")
                    continue

        if isinstance(content, dict):
            score = metadata.get('score', content.get('relevance_score', 0))
            score_str = f"{score:.3f}" if isinstance(score, (int, float)) else str(score)

            # Build citation string
            pages = content.get('page_numbers', []) or []
            section = content.get('section', '')
            source_doc = content.get('source_document', 'Unknown')

            citation_parts = [source_doc]
            if pages:
                if len(pages) == 1:
                    citation_parts.append(f"Page {pages[0]}")
                else:
                    citation_parts.append(f"Pages {pages[0]}-{pages[-1]}")
            if section:
                citation_parts.append(f"Section: {section}")
            citation = "[" + ", ".join(citation_parts) + "]"

            formatted = f"""
---
Citation: {citation}
Relevance Score: {score_str}

Content:
{content.get('chunk_text', '')}

Context: {content.get('context', '')}

Entities mentioned: {', '.join(content.get('entities', [])) or 'None'}
Related entities: {', '.join(content.get('related_entities', [])) or 'None'}
"""
            # Add related tables
            related_tables = content.get('related_tables', [])
            if related_tables and any(t.get('name') for t in related_tables if isinstance(t, dict)):
                table_info = [f"{t['name']}: {t.get('summary', '')[:100]}..." for t in related_tables if isinstance(t, dict) and t.get('name')]
                if table_info:
                    formatted += f"\nRelated tables: {'; '.join(table_info)}"

            # Add related images
            related_images = content.get('related_images', [])
            if related_images and any(img.get('name') for img in related_images if isinstance(img, dict)):
                image_info = [f"{img['name']}: {img.get('summary', '')[:100]}..." for img in related_images if isinstance(img, dict) and img.get('name')]
                if image_info:
                    formatted += f"\nRelated images: {'; '.join(image_info)}"

            formatted_results.append(formatted)

    return "\n".join(formatted_results) if formatted_results else "No relevant context found."


def _format_results_dict(records: list[dict]) -> str:
    """Format raw dict results (from fallback) for LLM consumption."""
    formatted_results = []

    for r in records:
        # Build citation string
        pages = r.get('page_numbers', []) or []
        section = r.get('section', '')
        source_doc = r.get('source_document', 'Unknown')

        citation_parts = [source_doc]
        if pages:
            if len(pages) == 1:
                citation_parts.append(f"Page {pages[0]}")
            else:
                citation_parts.append(f"Pages {pages[0]}-{pages[-1]}")
        if section:
            citation_parts.append(f"Section: {section}")
        citation = "[" + ", ".join(citation_parts) + "]"

        formatted = f"""
---
Citation: {citation}
Relevance Score: {r.get('relevance_score', 0):.3f}

Content:
{r.get('chunk_text', '')}

Context: {r.get('context', '')}

Entities mentioned: {', '.join(r.get('entities', [])) or 'None'}
Related entities: {', '.join(r.get('related_entities', [])) or 'None'}
"""
        related_tables = r.get('related_tables', [])
        if related_tables and any(t.get('name') for t in related_tables):
            table_info = [f"{t['name']}: {t['summary'][:100]}..." for t in related_tables if t.get('name')]
            formatted += f"\nRelated tables: {'; '.join(table_info)}"

        related_images = r.get('related_images', [])
        if related_images and any(img.get('name') for img in related_images):
            image_info = [f"{img['name']}: {img['summary'][:100]}..." for img in related_images if img.get('name')]
            formatted += f"\nRelated images: {'; '.join(image_info)}"

        formatted_results.append(formatted)

    return "\n".join(formatted_results)


def _format_fused_results(results: list[dict]) -> str:
    """Format RRF-fused results (chunks, tables, images) for LLM consumption.

    Args:
        results: List of fused results with result_type field

    Returns:
        Formatted string with context information for all result types
    """
    formatted_results = []

    for r in results:
        result_type = r.get("result_type", "chunk")
        source_doc = r.get("source_document", "Unknown")
        rrf_score = r.get("rrf_score", 0)

        if result_type == "chunk":
            # Format chunk result
            pages = r.get("page_numbers", []) or []
            section = r.get("section", "")

            citation_parts = [source_doc]
            if pages:
                if len(pages) == 1:
                    citation_parts.append(f"Page {pages[0]}")
                else:
                    citation_parts.append(f"Pages {pages[0]}-{pages[-1]}")
            if section:
                citation_parts.append(f"Section: {section}")
            citation = "[" + ", ".join(citation_parts) + "]"

            formatted = f"""
---
[CHUNK] Citation: {citation}
RRF Score: {rrf_score:.4f}

Content:
{r.get('chunk_text', '')}

Context: {r.get('context', '')}

Entities mentioned: {', '.join(r.get('entities', [])) or 'None'}
Related entities: {', '.join(r.get('related_entities', [])) or 'None'}
"""
            # Add related tables from graph traversal
            related_tables = r.get("related_tables", [])
            if related_tables and any(t.get("name") for t in related_tables if isinstance(t, dict)):
                table_info = [f"{t['name']}: {t.get('summary', '')[:100]}..." for t in related_tables if isinstance(t, dict) and t.get("name")]
                if table_info:
                    formatted += f"\nRelated tables: {'; '.join(table_info)}"

            # Add cross-document tables
            cross_doc_tables = r.get("cross_doc_tables", [])
            if cross_doc_tables and any(t.get("name") for t in cross_doc_tables if isinstance(t, dict)):
                table_info = [f"{t['name']} (from {t.get('from_doc', 'Unknown')}): {t.get('summary', '')[:80]}..." for t in cross_doc_tables if isinstance(t, dict) and t.get("name")]
                if table_info:
                    formatted += f"\nCross-document tables: {'; '.join(table_info)}"

        elif result_type == "table":
            # Format table result
            citation = f"[{source_doc}, Table: {r.get('name', 'Unknown')}]"

            # Truncate data to first 3 rows for context efficiency
            data_preview = "No data available"
            data_json_str = r.get('data_json', '')
            if data_json_str:
                try:
                    data = json.loads(data_json_str)
                    total_rows = len(data)
                    preview_data = data[:3]
                    data_preview = json.dumps(preview_data, indent=2)
                    data_preview += f"\n... ({total_rows} total rows)"
                except json.JSONDecodeError:
                    data_preview = data_json_str[:500]

            formatted = f"""
---
[TABLE] Citation: {citation}
RRF Score: {rrf_score:.4f}

Table Name: {r.get('name', 'Unknown')}
Summary: {r.get('summary', 'No summary available')}

Columns: {r.get('columns_json', 'N/A')}

Data (first 3 rows):
{data_preview}
"""

        elif result_type == "image":
            # Format image result
            citation = f"[{source_doc}, Image: {r.get('name', 'Unknown')}]"

            formatted = f"""
---
[IMAGE] Citation: {citation}
RRF Score: {rrf_score:.4f}

Image Name: {r.get('name', 'Unknown')}
Path: {r.get('path', 'Unknown')}
Summary: {r.get('summary', 'No summary available')}

Extracted Data:
{r.get('extracted_data', 'No extracted data available')}
"""

        else:
            # Unknown type - generic format
            formatted = f"""
---
[{result_type.upper()}] Source: {source_doc}
RRF Score: {rrf_score:.4f}
Data: {str(r)[:500]}
"""

        formatted_results.append(formatted)

    return "\n".join(formatted_results) if formatted_results else "No relevant context found."


async def fulltext_search(
    ctx: RunContext[GraphRAGDependencies],
    search_term: str,
) -> str:
    """Execute full-text keyword search on chunks.

    Use this for exact keyword matches when semantic search isn't needed.

    Args:
        ctx: Run context with dependencies
        search_term: Keyword(s) to search for

    Returns:
        Matching chunks with context
    """
    with logfire.span("fulltext_search", term=search_term):
        query = """
        CALL db.index.fulltext.queryNodes('chunk_fulltext', $term)
        YIELD node, score
        MATCH (node)<-[:HAS_CHUNK]-(doc:Document)
        RETURN
            node.text AS text,
            node.contextual_summary AS context,
            doc.name AS source,
            score
        ORDER BY score DESC
        LIMIT $limit
        """

        async with ctx.deps.neo4j_driver.session() as session:
            result = await session.run(
                query,
                term=search_term,
                limit=ctx.deps.config.top_k,
            )
            records = await result.data()

        if not records:
            return f"No results found for: {search_term}"

        # Extract and store citations for orchestrator
        citations = extract_citations_from_records(records)
        if hasattr(ctx.deps, '__dict__'):
            ctx.deps.last_citations = citations

        formatted = []
        for r in records:
            formatted.append(
                f"[{r['source']} - score: {r['score']:.2f}]\n{r['text']}\nContext: {r['context']}"
            )

        return "\n\n---\n\n".join(formatted)
