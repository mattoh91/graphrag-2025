"""Auto-generate knowledge graph using Neo4j's SimpleKGPipeline.

This module provides an alternative to the semantic pipeline that uses
Neo4j's experimental SimpleKGPipeline for LLM-based entity and relationship
extraction without a hardcoded schema.
"""

import logging
import uuid
from pathlib import Path
from typing import Any

import httpx
from neo4j import AsyncDriver

from ..config import ModelConfig
from ..dependencies import get_embedding
from ..document_processing.table_processor import TableMetadata
from ..document_processing.image_processor import ImageMetadata

logger = logging.getLogger(__name__)


class AutoGraphPipeline:
    """Auto-generate graph using Neo4j's SimpleKGPipeline.

    Uses LLM to extract entities and relationships without hardcoded schema.
    Tags all relationships with type='auto' for selective purging.

    The pipeline:
    1. Creates Document node for each file
    2. Uses SimpleKGPipeline to extract entities/relationships from text
    3. Creates Table and Image nodes separately (SimpleKGPipeline doesn't know about them)
    4. Links Tables and Images to Documents
    5. Tags all relationships as type='auto'
    """

    def __init__(
        self,
        driver: AsyncDriver,
        client: httpx.AsyncClient,
        config: ModelConfig,
    ):
        """Initialize auto pipeline.

        Args:
            driver: Neo4j async driver
            client: HTTP client for API calls
            config: Model configuration
        """
        self.driver = driver
        self.client = client
        self.config = config

        # Lazy import to avoid errors if experimental features not available
        self._pipeline = None

    def _get_pipeline(self):
        """Lazy-initialize the SimpleKGPipeline."""
        if self._pipeline is None:
            try:
                from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
                from neo4j_graphrag.experimental.components.lexical_graph import LexicalGraphConfig
                from neo4j_graphrag.llm import OpenAILLM
                from neo4j_graphrag.embeddings import OpenAIEmbeddings

                # Configure LLM via OpenRouter (OpenAI-compatible)
                llm = OpenAILLM(
                    model_name=self.config.reasoning_model.replace("openai/", ""),
                    model_params={
                        "temperature": 0,
                    },
                    base_url=self.config.openrouter_base_url,
                    api_key=self.config.openrouter_api_key,
                )

                # Configure embeddings via OpenRouter
                embedder = OpenAIEmbeddings(
                    model=self.config.embedding_model.replace("openai/", ""),
                    base_url=self.config.openrouter_base_url,
                    api_key=self.config.openrouter_api_key,
                )

                # Create pipeline - note: SimpleKGPipeline uses sync driver
                # We need to use the sync version for the pipeline
                from neo4j import GraphDatabase

                sync_driver = GraphDatabase.driver(
                    self.config.neo4j_uri,
                    auth=(self.config.neo4j_user, self.config.neo4j_password),
                )

                # Conditionally create lexical graph based on config
                # False (default) = layer on semantic graph, True = standalone mode
                lexical_config = (
                    LexicalGraphConfig() if self.config.auto_create_lexical_graph else None
                )

                self._pipeline = SimpleKGPipeline(
                    llm=llm,
                    driver=sync_driver,
                    embedder=embedder,
                    from_pdf=False,
                    lexical_graph_config=lexical_config,
                )
                self._sync_driver = sync_driver

            except ImportError as e:
                logger.error(
                    f"Failed to import SimpleKGPipeline: {e}. "
                    "Install neo4j-graphrag with experimental features: "
                    "pip install 'neo4j-graphrag[experimental]'"
                )
                raise

        return self._pipeline

    async def create_document(
        self,
        name: str,
        doc_type: str,
        path: str,
    ) -> str:
        """Create a Document node for auto pipeline.

        Uses MERGE to allow merging with semantic pipeline documents.

        Args:
            name: Document filename
            doc_type: Document type (pdf, csv, md, image)
            path: File path

        Returns:
            Document node ID
        """
        doc_id = str(uuid.uuid4())

        query = """
        MERGE (d:Document {name: $name})
        ON CREATE SET
            d.id = $id,
            d.type = $type,
            d.path = $path,
            d.method = 'auto'
        ON MATCH SET
            d.method = CASE
                WHEN d.method IS NULL THEN 'auto'
                WHEN d.method = 'semantic' THEN 'both'
                ELSE d.method
            END
        RETURN d.id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                id=doc_id,
                name=name,
                type=doc_type,
                path=path,
            )
            record = await result.single()

        logger.info(f"Created/merged Document node (auto): {name}")
        return record["d.id"]

    async def process_document_text(
        self,
        text: str,
        doc_name: str,
    ) -> dict:
        """Process document text using SimpleKGPipeline.

        Args:
            text: Document text content
            doc_name: Document filename for metadata

        Returns:
            Dict with pipeline result
        """
        pipeline = self._get_pipeline()

        logger.info(f"Running SimpleKGPipeline on: {doc_name}")

        # SimpleKGPipeline.run() is synchronous
        # Run it in a thread to avoid blocking
        import asyncio

        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: pipeline.run(text=text),
        )

        logger.info(f"SimpleKGPipeline completed for: {doc_name}")
        return {"doc_name": doc_name, "result": result}

    async def create_table(
        self,
        table: TableMetadata,
        document_id: str,
    ) -> str:
        """Create a Table node with embedding.

        Uses MERGE to allow merging with semantic pipeline.

        Args:
            table: Table metadata
            document_id: Parent document node ID

        Returns:
            Table node ID
        """
        import json

        table_id = str(uuid.uuid4())

        # Convert columns to JSON
        columns_json = json.dumps(
            [col.model_dump() for col in table.columns]
        )

        # Generate embedding
        embedding = await get_embedding(
            table.summary,
            self.client,
            self.config,
        )

        query = """
        MATCH (d:Document {id: $doc_id})
        MERGE (t:Table {name: $name, source_document: $source_document})
        ON CREATE SET
            t.id = $id,
            t.columns_json = $columns_json,
            t.data_json = $data_json,
            t.summary = $summary,
            t.row_count = $row_count,
            t.embedding = $embedding
        MERGE (d)-[r:HAS_TABLE]->(t)
        SET r.type = 'auto'
        RETURN t.id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                doc_id=document_id,
                id=table_id,
                name=table.name,
                source_document=table.source_file,
                columns_json=columns_json,
                data_json=table.data_json,
                summary=table.summary,
                row_count=table.row_count,
                embedding=embedding,
            )
            record = await result.single()

        logger.info(f"Created Table node (auto): {table.name}")
        return record["t.id"]

    async def create_image(
        self,
        image: ImageMetadata,
        document_id: str,
    ) -> str:
        """Create an Image node with embedding.

        Uses MERGE to allow merging with semantic pipeline.

        Args:
            image: Image metadata
            document_id: Parent document node ID

        Returns:
            Image node ID
        """
        image_id = str(uuid.uuid4())

        # Generate embedding
        embedding = await get_embedding(
            image.summary,
            self.client,
            self.config,
        )

        query = """
        MATCH (d:Document {id: $doc_id})
        MERGE (i:Image {path: $path})
        ON CREATE SET
            i.id = $id,
            i.name = $name,
            i.source_document = $source_document,
            i.summary = $summary,
            i.extracted_data = $extracted_data,
            i.embedding = $embedding
        MERGE (d)-[r:HAS_IMAGE]->(i)
        SET r.type = 'auto'
        RETURN i.id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                doc_id=document_id,
                id=image_id,
                name=image.path.split("/")[-1],
                source_document=image.source_document,
                path=image.path,
                summary=image.summary,
                extracted_data=image.extracted_data,
                embedding=embedding,
            )
            record = await result.single()

        logger.info(f"Created Image node (auto): {image.path}")
        return record["i.id"]

    async def tag_auto_relationships(self, doc_name: str) -> int:
        """Tag all untagged relationships from a document as type='auto'.

        Args:
            doc_name: Document name to tag relationships for

        Returns:
            Number of relationships tagged
        """
        # Tag Document->Chunk relationships
        query = """
        MATCH (d:Document {name: $doc_name})-[r]->()
        WHERE r.type IS NULL
        SET r.type = 'auto'
        RETURN count(r) AS tagged
        """

        async with self.driver.session() as session:
            result = await session.run(query, doc_name=doc_name)
            record = await result.single()
            tagged = record["tagged"] if record else 0

        if tagged > 0:
            logger.info(f"Tagged {tagged} relationships as 'auto' for: {doc_name}")

        return tagged

    async def link_document_to_chunks(self, doc_name: str) -> int:
        """Link document to chunks created by SimpleKGPipeline.

        SimpleKGPipeline creates Chunk nodes but may not link them to our
        Document nodes. This method ensures the linkage.

        Args:
            doc_name: Document name

        Returns:
            Number of chunks linked
        """
        # SimpleKGPipeline creates Document nodes with 'path' from file_path
        # We need to link chunks that reference this document
        query = """
        MATCH (d:Document {name: $doc_name})
        MATCH (c:Chunk)
        WHERE NOT (d)-[:HAS_CHUNK]->(c)
        AND c.text CONTAINS $doc_name
        MERGE (d)-[r:HAS_CHUNK]->(c)
        SET r.type = 'auto'
        RETURN count(r) AS linked
        """

        async with self.driver.session() as session:
            result = await session.run(query, doc_name=doc_name)
            record = await result.single()
            linked = record["linked"] if record else 0

        if linked > 0:
            logger.info(f"Linked {linked} chunks to document: {doc_name}")

        return linked

    async def close(self) -> None:
        """Close the sync driver if created."""
        if hasattr(self, "_sync_driver") and self._sync_driver:
            self._sync_driver.close()
