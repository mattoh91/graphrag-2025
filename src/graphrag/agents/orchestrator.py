"""Orchestrator agent implementing Plan-Execute-Verify pattern."""

import json
import logging

import logfire
from pydantic import BaseModel, field_validator
from pydantic_ai import Agent, RunContext

from ..config import ModelConfig, get_config
from ..dependencies import GraphRAGDependencies, create_json_agent
from ..tools.graph_query import graph_query, fulltext_search
from ..tools.table_query import table_query, list_tables
from ..tools.image_query import image_query, list_images
from .memory import ConversationMemory

logger = logging.getLogger(__name__)

# Configure Logfire - show console output only in DEBUG mode
_config = get_config()
logfire.configure(console=_config.log_level.upper() == "DEBUG")
logfire.instrument_pydantic_ai()

# Lazy-initialized JSON agent for planning/verification
_json_agent: Agent | None = None


def _get_json_agent() -> Agent:
    """Get or create the JSON agent."""
    global _json_agent
    if _json_agent is None:
        _json_agent = create_json_agent(get_config())
    return _json_agent


# =============================================================================
# Data Models
# =============================================================================


class SubQuery(BaseModel):
    """A decomposed sub-query with tool assignment."""

    query: str
    tool: str  # "execute_graph_query" | "execute_table_query" | "execute_image_query"
    reasoning: str


class QueryPlan(BaseModel):
    """Decomposed query plan with graph-first enforcement."""

    original_query: str
    sub_queries: list[SubQuery]
    requires_aggregation: bool = False

    @field_validator("sub_queries")
    @classmethod
    def first_must_be_graph(cls, v: list[SubQuery]) -> list[SubQuery]:
        """Enforce graph-first: initial sub-query must always be execute_graph_query.

        This ensures we always retrieve context from the knowledge graph
        before using specialized tools like execute_table_query or execute_image_query.
        """
        if not v:
            raise ValueError("At least one sub-query required")
        if v[0].tool != "execute_graph_query":
            raise ValueError(
                "First sub-query must be execute_graph_query to retrieve context. "
                "Graph query provides entity and relationship context needed "
                "for subsequent table or image queries."
            )
        return v


class ExecutionResult(BaseModel):
    """Result from executing a sub-query."""

    sub_query: str
    tool_used: str
    result: str
    success: bool = True


class VerifiedAnswer(BaseModel):
    """Final verified answer with sources and confidence."""

    answer: str
    sources: list[str]
    confidence: float  # 0.0 - 1.0
    reasoning: str
    suggested_followup: str = "none"  # "image_query|table_query|graph_query|none"
    followup_hint: str = ""  # e.g., "chart X shows yearly data"


# =============================================================================
# Orchestrator Agent
# =============================================================================


# Initialize orchestrator agent
orchestrator = Agent(
    "openrouter:openai/gpt-5.1",  # Will be overridden by config
    deps_type=GraphRAGDependencies,
    output_type=VerifiedAnswer,
    system_prompt="""You are a GraphRAG orchestrator that answers questions using a knowledge graph.

Follow the Plan-Execute-Verify pattern:

1. PLAN: Decompose the query into sub-queries using plan_query tool
   - CRITICAL: First sub-query MUST be execute_graph_query (validator enforced)
   - Graph query retrieves entities, relationships, and context
   - Subsequent queries can be any tool based on graph results

2. EXECUTE: Run sub-queries in order
   - execute_graph_query: Hybrid search (vector + keyword + graph traversal)
   - execute_table_query: SQL-like queries on structured tables
   - execute_image_query: Visual question answering on charts/images

3. VERIFY: Cross-check answer against retrieved sources
   - Ensure answer is grounded in the context
   - Cite sources in your response
   - Assign confidence based on evidence quality

Available tools:
- plan_query: Decompose complex queries into sub-queries
- execute_graph_query: Search knowledge graph (ALWAYS use first)
- execute_table_query: Query structured tables
- execute_image_query: Analyze images/charts
- memory_lookup: Check conversation history

IMPORTANT: Always start with execute_graph_query to get context, even for simple questions.

CITATION FORMAT: Reference sources inline using [Document Name, Page X] format.
Do NOT add a separate "Sources:" section - this is handled automatically.
""",
)

# =============================================================================
# Tools
# =============================================================================


@orchestrator.tool
async def plan_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
) -> QueryPlan:
    """Decompose a query into executable sub-queries.

    The planner analyzes the query and creates an ordered list of
    sub-queries with appropriate tool assignments. The first sub-query
    must always be graph_query (enforced by Pydantic validator).

    Args:
        ctx: Run context with dependencies
        query: The user's original question

    Returns:
        QueryPlan with ordered sub-queries
    """
    with logfire.span("plan_query", query=query):
        planner_prompt = f"""Decompose this query into executable sub-queries.

Query: {query}

Available tools:
- execute_graph_query: Search knowledge graph for entities, relationships, text chunks
- execute_table_query: Query structured tables (CSV data) with SQL-like operations
- execute_image_query: Analyze images, charts, and diagrams

Rules:
1. FIRST sub-query MUST be execute_graph_query (required)
2. Use execute_table_query for numerical data, aggregations, comparisons
3. Use execute_image_query for visual content, charts, graphs
4. Order matters - later queries can use earlier results
5. If uncertain about tables/images, execute_graph_query results will guide follow-up

Return JSON:
{{
    "original_query": "{query}",
    "sub_queries": [
        {{"query": "search for X", "tool": "execute_graph_query", "reasoning": "why"}},
        {{"query": "find Y in table", "tool": "execute_table_query", "reasoning": "why"}}
    ],
    "requires_aggregation": true/false
}}
"""

        json_agent = _get_json_agent()
        result = await json_agent.run(planner_prompt)
        response = result.output

        plan_data = json.loads(response)
        return QueryPlan.model_validate(plan_data)


@orchestrator.tool
async def execute_graph_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    entity_types: list[str] | None = None,
) -> str:
    """Execute hybrid search on the knowledge graph.

    Combines vector similarity, full-text search, and graph traversal.

    Args:
        ctx: Run context
        query: Natural language query
        entity_types: Optional filter (PERSON, PRODUCT, ORGANIZATION, ROLE)

    Returns:
        Retrieved context with entities and relationships
    """
    return await graph_query(ctx, query, entity_types)


@orchestrator.tool
async def execute_table_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    table_name: str,
) -> str:
    """Query structured table data.

    Converts natural language to pandas operations.

    Args:
        ctx: Run context
        query: Natural language question about the table
        table_name: Name of table to query

    Returns:
        Query results
    """
    return await table_query(ctx, query, table_name)


@orchestrator.tool
async def execute_image_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    image_name: str | None = None,
) -> str:
    """Analyze images/charts using vision LLM.

    Args:
        ctx: Run context
        query: Question about the image
        image_name: Optional image filename

    Returns:
        Answer based on image analysis
    """
    return await image_query(ctx, query, image_name=image_name)


@orchestrator.tool
async def memory_lookup(
    ctx: RunContext[GraphRAGDependencies],
    reference: str,
) -> str:
    """Look up previous conversation turns.

    Args:
        ctx: Run context
        reference: Reference like "first", "last", "previous"

    Returns:
        Referenced conversation turn or summary
    """
    # Check for summary request
    if "summary" in reference.lower() or "all" in reference.lower():
        return ctx.deps.conversation_memory.summarize()

    # Try to find specific reference
    result = ctx.deps.conversation_memory.find_referenced_answer(reference)
    if result:
        return result

    return (
        f"Could not find conversation reference: {reference}. "
        f"Conversation has {len(ctx.deps.conversation_memory)} turns."
    )


@orchestrator.tool
async def verify_answer(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    proposed_answer: str,
    sources: list[str],
) -> VerifiedAnswer:
    """Verify the proposed answer against sources.

    Cross-checks that the answer is grounded in the retrieved context
    and assigns a confidence score.

    Args:
        ctx: Run context
        query: Original question
        proposed_answer: Generated answer to verify
        sources: Source texts used

    Returns:
        Verified answer with confidence score
    """
    with logfire.span("verify_answer", query=query):
        # Include conversation history if available (for memory-based questions)
        memory_context = ""
        if ctx.deps.conversation_memory and len(ctx.deps.conversation_memory) > 0:
            memory_context = f"""
Conversation History (for verifying references to previous questions/answers):
{ctx.deps.conversation_memory.get_context_for_prompt()}
"""

        verify_prompt = f"""Verify this answer against the sources.

Question: {query}
Proposed Answer: {proposed_answer}
{memory_context}
Sources:
{chr(10).join(f'- {s[:500]}' for s in sources[:5])}

Evaluation criteria:
1. Is the answer factually grounded in the sources?
2. Are all claims supported by evidence?
3. Is there any contradiction with the sources?
4. If the answer is incomplete, what tool could help find missing information?

Return JSON:
{{
    "is_correct": true/false,
    "confidence": 0.0-1.0,
    "reasoning": "explanation",
    "corrected_answer": "if incorrect, provide corrected version WITH inline citations",
    "suggested_followup": "execute_image_query|execute_table_query|execute_graph_query|none",
    "followup_hint": "specific hint for the followup query, e.g., 'chart X shows the data'"
}}

IMPORTANT: The corrected_answer MUST include inline citations in [Document Name, Section: X] format, referencing the sources provided above.

For suggested_followup:
- "execute_image_query": if sources mention a chart/image that could contain the answer
- "execute_table_query": if sources mention a table/CSV with relevant data
- "execute_graph_query": if a broader search might help
- "none": if no followup would help
"""

        json_agent = _get_json_agent()
        agent_result = await json_agent.run(verify_prompt)
        response = agent_result.output

        result = json.loads(response)

        # Use corrected answer if provided
        final_answer = proposed_answer
        if not result.get("is_correct") and result.get("corrected_answer"):
            final_answer = result["corrected_answer"]

        # Use extracted citations if available, otherwise fall back to truncated sources
        final_sources = ctx.deps.last_citations if ctx.deps.last_citations else [s[:200] for s in sources[:5]]

        # Note: Normalization moved to answer_question() since tool return values
        # are just context for the LLM - the agent generates its own VerifiedAnswer output
        return VerifiedAnswer(
            answer=final_answer,
            sources=final_sources,
            confidence=result.get("confidence", 0.5),
            reasoning=result.get("reasoning", ""),
            suggested_followup=result.get("suggested_followup", "none"),
            followup_hint=result.get("followup_hint", ""),
        )


def _normalize_citations(answer: str, sources: list[str]) -> tuple[str, list[str]]:
    """Replace inline citations with numbered references.

    Finds citation patterns like [doc.pdf, Section: X] in the answer
    and replaces them with [1], [2], etc. Handles both separate brackets
    and semicolon-separated citations within one bracket.

    Args:
        answer: Answer text with inline citations
        sources: Fallback sources if no citations found in answer

    Returns:
        Tuple of (normalized_answer, numbered_sources)
    """
    import re

    with logfire.span("normalize_citations"):
        logfire.info("Input", answer=answer, sources=sources)

        # First, split combined citations (semicolon-separated) into separate brackets
        # Pattern matches [citation1; citation2] where each part contains a file extension
        def split_combined_citations(text: str) -> str:
            """Split [a.md, X; b.md, Y] into [a.md, X][b.md, Y]."""
            combined_pattern = r'\[([^\[\]]+\.(pdf|csv|png|md|txt|docx)[^\[\]]*;\s*[^\[\]]+)\]'

            def split_match(match):
                content = match.group(1)
                # Split on semicolon followed by space and a word (start of next citation)
                parts = re.split(r';\s*(?=\w)', content)
                return ''.join(f'[{p.strip()}]' for p in parts if p.strip())

            return re.sub(combined_pattern, split_match, text, flags=re.IGNORECASE)

        # Pre-process answer to split combined citations
        normalized = split_combined_citations(answer)

        # Find individual citation patterns like [document.pdf, Page 1, Section: X]
        citation_pattern = r'\[([^\[\]]+\.(pdf|csv|png|md|txt|docx)[^\[\]]*)\]'

        found_citations = re.findall(citation_pattern, normalized, re.IGNORECASE)
        unique_citations = []
        for match in found_citations:
            citation_text = match[0]
            if citation_text not in unique_citations:
                unique_citations.append(citation_text)

        logfire.info("Regex matches", found_citations=found_citations, unique_citations=unique_citations)

        # Replace full citations with numbered references
        for i, citation_text in enumerate(unique_citations):
            normalized = normalized.replace(f"[{citation_text}]", f"[{i + 1}]")

        # Build numbered source list from found citations
        if unique_citations:
            numbered_sources = [f"[{i + 1}] {c}" for i, c in enumerate(unique_citations)]
        else:
            # Fallback: no citations found, number the original sources
            numbered_sources = [f"[{i + 1}] {s}" for i, s in enumerate(sources)]

        logfire.info("Output", normalized_answer=normalized, numbered_sources=numbered_sources)
        return normalized, numbered_sources


# =============================================================================
# Main Entry Point
# =============================================================================


async def answer_question(
    query: str,
    deps: GraphRAGDependencies,
) -> dict:
    """Main entry point for answering questions.

    This function orchestrates the full Plan-Execute-Verify pipeline with retry logic.
    If confidence is below threshold, retries with failure context.

    Args:
        query: User's question
        deps: GraphRAG dependencies

    Returns:
        Dictionary with answer, contexts, and metadata
    """
    with logfire.span("answer_question", query=query):
        # Get clean message history for conversation context
        message_history = deps.conversation_memory.get_message_history()

        failure_context = ""
        answer = None

        # Retry loop for low confidence answers
        for retry in range(deps.config.max_retries + 1):
            # Build query with failure context if retrying
            augmented_query = query
            if failure_context:
                augmented_query = f"{query}\n\n[Previous attempt had low confidence: {failure_context}]"
                logfire.info(f"Retry {retry}: {failure_context}")

            # Run orchestrator with message history
            result = await orchestrator.run(
                augmented_query,
                deps=deps,
                message_history=message_history,
            )
            answer = result.output

            # Check if confidence meets threshold
            if answer.confidence >= deps.config.min_confidence:
                logfire.info(f"Answer accepted with confidence {answer.confidence:.2f}")
                break

            # Capture failure context for next iteration
            failure_context = f"{answer.reasoning}"
            if answer.suggested_followup != "none":
                failure_context += f". Try using {answer.suggested_followup}"
                if answer.followup_hint:
                    failure_context += f": {answer.followup_hint}"

        # Normalize citations AFTER agent returns (tool return values are just context)
        normalized_answer, normalized_sources = _normalize_citations(
            answer.answer, answer.sources
        )

        # Update conversation memory with normalized answer
        deps.conversation_memory.add_turn(
            query=query,
            answer=normalized_answer,
            sources=normalized_sources,
        )

        return {
            "answer": normalized_answer,
            "contexts": normalized_sources,
            "confidence": answer.confidence,
            "reasoning": answer.reasoning,
            "suggested_followup": answer.suggested_followup,
            "followup_hint": answer.followup_hint,
        }
