"""Neo4j graph schema definitions and index creation."""

import logging
from neo4j import AsyncDriver

logger = logging.getLogger(__name__)

# Graph schema documentation
GRAPH_SCHEMA = """
# Neo4j Graph Schema for GraphRAG

## Node Types

(:Document {
    id: String,           // UUID
    name: String,         // "NexusTech HR policy.pdf"
    type: String,         // "pdf" | "csv" | "md" | "image"
    path: String,         // Relative file path
    summary: String       // LLM-generated document summary
})

(:Chunk {
    id: String,
    text: String,
    embedding: List<Float>,  // 1532-dim for text-embedding-3-small
    position: Integer,       // Order within document
    section: String,         // Section header
    contextual_summary: String  // Anthropic-style contextual retrieval
})

(:Entity {
    id: String,
    name: String,         // "Alice Johnson", "MonoCore"
    type: String,         // "PERSON" | "PRODUCT" | "ORGANIZATION" | "ROLE" | "PROJECT" | "TEAM"
    properties: String,   // JSON of additional attributes
    seniority: String,    // "Executive" | "Senior" | "Mid" | "Junior" (PERSON only)
    title: String         // Job title (PERSON only)
})

(:Table {
    id: String,
    name: String,         // "team_directory"
    source_document: String,
    columns_json: String,   // JSON schema with column descriptions & types
    data_json: String,      // Full table data as JSON
    summary: String,        // LLM-generated table summary
    row_count: Integer,
    embedding: List<Float>  // 1536-dim for similarity search
})

(:Image {
    id: String,
    name: String,
    source_document: String,
    path: String,          // Path to image file
    summary: String,       // LLM-generated image description
    extracted_data: String, // Structured data from charts/diagrams
    embedding: List<Float>  // 1536-dim for similarity search
})

## Relationships

// Document structure
(:Document)-[:HAS_CHUNK {position: Integer}]->(:Chunk)
(:Document)-[:HAS_TABLE]->(:Table)
(:Document)-[:HAS_IMAGE]->(:Image)
(:Document)-[:RELATES_TO {type: String, context: String}]->(:Document)

// Entity relationships
(:Chunk)-[:MENTIONS]->(:Entity)
(:Entity)-[:RELATED_TO {relation_type: String}]->(:Entity)
(:Entity)-[:APPEARS_IN]->(:Table)
(:Entity)-[:APPEARS_IN]->(:Image)

// Hierarchical relationships (dynamically extracted)
(:Entity {type: "PERSON"})-[:REPORTS_TO]->(:Entity {type: "PERSON"})
(:Entity {type: "PERSON"})-[:WORKS_ON]->(:Entity {type: "PROJECT"})
(:Entity {type: "PERSON"})-[:MANAGES]->(:Entity)  // Can manage TEAM, PROJECT, or PERSON
(:Entity {type: "PERSON"})-[:MEMBER_OF]->(:Entity {type: "TEAM" | "ORGANIZATION"})
(:Entity {type: "PERSON"})-[:COLLABORATES_WITH]->(:Entity {type: "PERSON"})

// Table-Entity relationships
(:Table)-[:CONTAINS_ENTITY]->(:Entity)

// Chunk adjacency (for context expansion)
(:Chunk)-[:NEXT]->(:Chunk)
(:Chunk)-[:PREV]->(:Chunk)
"""

# Index creation queries
INDEXES = [
    # Vector index for semantic search on chunks
    """
    CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
    FOR (c:Chunk) ON (c.embedding)
    OPTIONS {indexConfig: {
        `vector.dimensions`: 1536,
        `vector.similarity_function`: 'cosine'
    }}
    """,
    # Vector index for semantic search on tables
    """
    CREATE VECTOR INDEX table_embeddings IF NOT EXISTS
    FOR (t:Table) ON (t.embedding)
    OPTIONS {indexConfig: {
        `vector.dimensions`: 1536,
        `vector.similarity_function`: 'cosine'
    }}
    """,
    # Vector index for semantic search on images
    """
    CREATE VECTOR INDEX image_embeddings IF NOT EXISTS
    FOR (i:Image) ON (i.embedding)
    OPTIONS {indexConfig: {
        `vector.dimensions`: 1536,
        `vector.similarity_function`: 'cosine'
    }}
    """,
    # Full-text index for keyword search on chunks
    """
    CREATE FULLTEXT INDEX chunk_fulltext IF NOT EXISTS
    FOR (c:Chunk) ON EACH [c.text, c.contextual_summary]
    """,
    # Full-text index for entity names
    """
    CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS
    FOR (e:Entity) ON EACH [e.name]
    """,
    # Full-text index for table summaries (enables keyword search on tables)
    """
    CREATE FULLTEXT INDEX table_fulltext IF NOT EXISTS
    FOR (t:Table) ON EACH [t.summary]
    """,
    # Full-text index for image summaries (enables keyword search on images)
    """
    CREATE FULLTEXT INDEX image_fulltext IF NOT EXISTS
    FOR (i:Image) ON EACH [i.summary]
    """,
    # Standard indexes for common queries
    "CREATE INDEX document_name IF NOT EXISTS FOR (d:Document) ON (d.name)",
    "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
    "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
    "CREATE INDEX table_name IF NOT EXISTS FOR (t:Table) ON (t.name)",
]

# Constraint queries
CONSTRAINTS = [
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
    "CREATE CONSTRAINT table_id IF NOT EXISTS FOR (t:Table) REQUIRE t.id IS UNIQUE",
    "CREATE CONSTRAINT image_id IF NOT EXISTS FOR (i:Image) REQUIRE i.id IS UNIQUE",
]


async def create_indexes(driver: AsyncDriver) -> None:
    """Create all indexes and constraints in Neo4j.

    Args:
        driver: Neo4j async driver
    """
    async with driver.session() as session:
        # Create constraints first
        for constraint in CONSTRAINTS:
            try:
                await session.run(constraint)
                logger.info(f"Created constraint: {constraint[:50]}...")
            except Exception as e:
                # Constraint may already exist
                logger.debug(f"Constraint skipped (may exist): {e}")

        # Create indexes
        for index in INDEXES:
            try:
                await session.run(index)
                logger.info(f"Created index: {index[:50]}...")
            except Exception as e:
                # Index may already exist
                logger.debug(f"Index skipped (may exist): {e}")

    logger.info("Schema setup complete")


async def clear_database(driver: AsyncDriver) -> None:
    """Clear all data from the database (use with caution).

    Args:
        driver: Neo4j async driver
    """
    async with driver.session() as session:
        await session.run("MATCH (n) DETACH DELETE n")
        logger.warning("Database cleared")
