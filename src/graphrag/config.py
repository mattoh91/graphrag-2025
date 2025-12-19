"""Configuration module with model hyperparameters as environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelConfig(BaseSettings):
    """Configurable model names and settings as hyperparameters.

    All settings can be overridden via environment variables.
    Example: REASONING_MODEL=openai/gpt-4o
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ==========================================================================
    # OpenRouter Configuration
    # ==========================================================================
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # ==========================================================================
    # Model Selection (Hyperparameters)
    # ==========================================================================

    # Embedding model via OpenRouter
    # Note: Neo4j vector indexes support max 2048 dimensions
    # text-embedding-3-small uses 1536 dims (within limit)
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Router model for intent classification (fast, cheap)
    router_model: str = "openai/gpt-4o-mini"

    # Reasoning model for planning, verification, and vision
    # GPT-5.1 is multimodal - handles both text and images
    reasoning_model: str = "openai/gpt-5.1"

    # ==========================================================================
    # Neo4j Configuration
    # ==========================================================================
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    # ==========================================================================
    # Processing Configuration
    # ==========================================================================

    # Chunk settings
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Retrieval settings
    top_k: int = 5
    traverse_depth: int = 2

    # Memory settings
    max_conversation_turns: int = 10

    # Retry settings for PEV loop
    min_confidence: float = 0.7  # Minimum confidence to accept answer
    max_retries: int = 3  # Max retry attempts on low confidence (4 total PEV cycles)

    # ==========================================================================
    # Hybrid Search Configuration
    # ==========================================================================

    # Score weighting for hybrid search (0.0 = fulltext only, 1.0 = vector only)
    # Default 0.7 = 70% vector score + 30% fulltext score
    hybrid_alpha: float = 0.7

    # Fusion method for combining results from Chunks, Tables, Images
    # "linear" = weighted score combination (uses hybrid_alpha)
    # "rrf" = Reciprocal Rank Fusion (uses rrf_k)
    fusion_method: str = "linear"

    # RRF k parameter - constant to prevent high ranks from dominating
    # Formula: RRF_score(d) = Σ 1/(k + rank(d))
    # Higher k = more uniform weighting across ranks
    rrf_k: int = 60

    # ==========================================================================
    # Document Relationship Discovery
    # ==========================================================================

    # Minimum cosine similarity to create RELATES_TO between documents
    # Based on embedding similarity between tables/images and chunks
    relationship_threshold: float = 0.7

    # ==========================================================================
    # Graph Generation Method
    # ==========================================================================

    # "semantic" = hardcoded schema + embedding similarity (default)
    # "auto" = Neo4j SimpleKGPipeline with LLM entity/relationship extraction
    graph_method: str = "semantic"

    # Auto pipeline: Create lexical graph (Document→Chunk structure)
    # False = layer on existing semantic graph (default, recommended)
    # True = standalone mode, creates own Document→Chunk nodes
    auto_create_lexical_graph: bool = False

    # ==========================================================================
    # Logging Configuration
    # ==========================================================================

    # Log level: DEBUG, INFO, WARNING, ERROR
    # DEBUG enables verbose logging and logfire console output
    log_level: str = "WARNING"


@lru_cache
def get_config() -> ModelConfig:
    """Get cached configuration instance."""
    return ModelConfig()
