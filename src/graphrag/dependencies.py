"""Shared dependencies for GraphRAG agents and tools."""

from dataclasses import dataclass, field
from functools import lru_cache

import httpx
import pandas as pd
from neo4j import AsyncDriver, Driver
from pydantic_ai import Agent

from .config import ModelConfig


@dataclass
class GraphRAGDependencies:
    """Dependencies injected into all agents and tools.

    This class holds all shared state and clients needed by the GraphRAG system.
    It's injected into Pydantic AI agents via the deps_type parameter.
    """

    # Neo4j async driver for graph operations
    neo4j_driver: AsyncDriver

    # Neo4j sync driver for HybridCypherRetriever (requires sync driver)
    neo4j_sync_driver: Driver

    # HTTP client for OpenRouter API calls (embeddings only)
    openrouter_client: httpx.AsyncClient

    # Configuration with model hyperparameters
    config: ModelConfig

    # Conversation history for memory queries
    conversation_memory: list[dict] = field(default_factory=list)

    # Cache for loaded pandas DataFrames (table name -> DataFrame)
    table_cache: dict[str, pd.DataFrame] = field(default_factory=dict)

    # Last extracted citations from graph_query (populated by graph_query tool)
    last_citations: list[str] = field(default_factory=list)


async def get_embedding(
    text: str,
    client: httpx.AsyncClient,
    config: ModelConfig,
) -> list[float]:
    """Generate embedding via OpenRouter API.

    Note: Pydantic AI doesn't handle embeddings, so we use HTTP directly.

    Args:
        text: Text to embed
        client: HTTP client for API calls
        config: Configuration with model settings

    Returns:
        List of floats representing the embedding vector
    """
    response = await client.post(
        f"{config.openrouter_base_url}/embeddings",
        json={
            "model": config.embedding_model,
            "input": text,
        },
        headers={
            "Authorization": f"Bearer {config.openrouter_api_key}",
            "HTTP-Referer": "https://github.com/mattoh91/turbo-memory",
            "X-Title": "GraphRAG",
        },
    )
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


# =============================================================================
# Pydantic AI Agents (using native API)
# =============================================================================


def create_text_agent(config: ModelConfig) -> Agent:
    """Create a text-only agent for general reasoning tasks.

    Args:
        config: Model configuration

    Returns:
        Configured Pydantic AI Agent
    """
    return Agent(
        f"openrouter:{config.reasoning_model}",
        system_prompt="You are a helpful assistant. Respond concisely and accurately.",
    )


def create_vision_agent(config: ModelConfig) -> Agent:
    """Create a vision-capable agent for image analysis.

    Uses the same model as text (modern LLMs are multimodal).

    Args:
        config: Model configuration

    Returns:
        Configured Pydantic AI Agent for vision tasks
    """
    return Agent(
        f"openrouter:{config.reasoning_model}",
        system_prompt="""You are an image analysis expert. When analyzing images:
1. Provide detailed descriptions of visual content
2. For charts/graphs: extract all data points, labels, and trends
3. For diagrams: describe structure and relationships
4. Identify any visible text
Be precise and thorough.""",
    )


def create_json_agent(config: ModelConfig) -> Agent:
    """Create an agent that outputs structured JSON.

    Args:
        config: Model configuration

    Returns:
        Configured Pydantic AI Agent for JSON output
    """
    return Agent(
        f"openrouter:{config.reasoning_model}",
        system_prompt="You are a helpful assistant. Always respond with valid JSON.",
    )


@lru_cache
def get_agents(reasoning_model: str) -> dict[str, Agent]:
    """Get cached agent instances.

    Args:
        reasoning_model: Model string for caching

    Returns:
        Dictionary of agent instances
    """
    from .config import get_config

    config = get_config()
    return {
        "text": create_text_agent(config),
        "vision": create_vision_agent(config),
        "json": create_json_agent(config),
    }
