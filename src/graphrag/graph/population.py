"""Neo4j graph population from processed documents."""

import json
import logging
import uuid
from typing import Any

import httpx
from neo4j import AsyncDriver
from pydantic_ai import Agent

from ..config import ModelConfig, get_config
from ..dependencies import get_embedding, create_json_agent
from ..document_processing.chunk_enricher import EnrichedChunk
from ..document_processing.table_processor import TableMetadata
from ..document_processing.image_processor import ImageMetadata

logger = logging.getLogger(__name__)

# Lazy-initialized JSON agent
_json_agent: Agent | None = None


def _get_json_agent(config: ModelConfig | None = None) -> Agent:
    """Get or create the JSON agent."""
    global _json_agent
    if _json_agent is None:
        _json_agent = create_json_agent(config or get_config())
    return _json_agent


class GraphPopulator:
    """Populate Neo4j graph with processed document data.

    Creates nodes and relationships for:
    - Documents with summaries
    - Chunks with embeddings and contextual summaries
    - Tables with enriched metadata
    - Images with VLM descriptions
    - Entities extracted from content
    """

    def __init__(
        self,
        driver: AsyncDriver,
        client: httpx.AsyncClient,
        config: ModelConfig,
    ):
        """Initialize graph populator.

        Args:
            driver: Neo4j async driver
            client: HTTP client for OpenRouter API calls (for embeddings)
            config: Model configuration
        """
        self.driver = driver
        self.client = client
        self.config = config
        self.json_agent = _get_json_agent(config)

    async def create_document(
        self,
        name: str,
        doc_type: str,
        path: str,
        summary: str | None = None,
    ) -> str:
        """Create a Document node.

        Args:
            name: Document filename
            doc_type: Document type (pdf, csv, md, image)
            path: File path
            summary: Optional LLM-generated summary

        Returns:
            Document node ID
        """
        doc_id = str(uuid.uuid4())

        # Generate summary if not provided
        if not summary:
            summary = f"Document: {name}"

        query = """
        MERGE (d:Document {name: $name})
        ON CREATE SET
            d.id = $id,
            d.type = $type,
            d.path = $path,
            d.summary = $summary,
            d.method = 'semantic'
        ON MATCH SET
            d.type = $type,
            d.path = $path,
            d.summary = $summary,
            d.method = CASE WHEN d.method = 'auto' THEN 'both' ELSE d.method END
        RETURN d.id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                id=doc_id,
                name=name,
                type=doc_type,
                path=path,
                summary=summary,
            )
            record = await result.single()

        logger.info(f"Merged Document node: {name}")
        return record["d.id"]

    async def create_chunk(
        self,
        chunk: EnrichedChunk,
        document_id: str,
    ) -> str:
        """Create a Chunk node with embedding.

        Args:
            chunk: Enriched chunk with contextual summary
            document_id: Parent document node ID

        Returns:
            Chunk node ID
        """
        chunk_id = str(uuid.uuid4())

        # Generate embedding for the full text (context + chunk)
        embedding = await get_embedding(
            chunk.full_text,
            self.client,
            self.config,
        )

        query = """
        MATCH (d:Document {id: $doc_id})
        CREATE (c:Chunk {
            id: $id,
            text: $text,
            embedding: $embedding,
            position: $position,
            section: $section,
            contextual_summary: $contextual_summary,
            page_numbers: $page_numbers
        })
        CREATE (d)-[:HAS_CHUNK {position: $position}]->(c)
        RETURN c.id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                doc_id=document_id,
                id=chunk_id,
                text=chunk.text,
                embedding=embedding,
                position=chunk.position,
                section=chunk.section,
                contextual_summary=chunk.contextual_summary,
                page_numbers=chunk.page_numbers,
            )
            record = await result.single()

        return record["c.id"]

    async def create_chunk_adjacency(self, chunk_ids: list[str]) -> None:
        """Create NEXT/PREV relationships between chunks.

        Args:
            chunk_ids: Ordered list of chunk IDs
        """
        if len(chunk_ids) < 2:
            return

        query = """
        MATCH (c1:Chunk {id: $id1})
        MATCH (c2:Chunk {id: $id2})
        CREATE (c1)-[:NEXT]->(c2)
        CREATE (c2)-[:PREV]->(c1)
        """

        async with self.driver.session() as session:
            for i in range(len(chunk_ids) - 1):
                await session.run(
                    query,
                    id1=chunk_ids[i],
                    id2=chunk_ids[i + 1],
                )

    async def delete_document_chunks(self, document_name: str) -> int:
        """Delete existing chunks for a document before re-ingestion.

        This enables idempotent re-ingestion by removing old chunks
        (and their relationships) before creating new ones.

        Args:
            document_name: Name of the document whose chunks to delete

        Returns:
            Number of chunks deleted
        """
        query = """
        MATCH (d:Document {name: $name})-[:HAS_CHUNK]->(c:Chunk)
        WITH c
        DETACH DELETE c
        RETURN count(c) AS deleted_count
        """

        async with self.driver.session() as session:
            result = await session.run(query, name=document_name)
            record = await result.single()

        deleted = record["deleted_count"] if record else 0
        if deleted > 0:
            logger.info(f"Deleted {deleted} existing chunks for document: {document_name}")
        return deleted

    async def create_table(
        self,
        table: TableMetadata,
        document_id: str,
    ) -> str:
        """Create a Table node with embedding for similarity search.

        Args:
            table: Enriched table metadata
            document_id: Parent document node ID

        Returns:
            Table node ID
        """
        table_id = str(uuid.uuid4())

        # Convert columns to JSON
        columns_json = json.dumps(
            [col.model_dump() for col in table.columns]
        )

        # Generate embedding for the table summary (for cross-document similarity)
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
        ON MATCH SET
            t.columns_json = $columns_json,
            t.data_json = $data_json,
            t.summary = $summary,
            t.row_count = $row_count,
            t.embedding = $embedding
        MERGE (d)-[:HAS_TABLE]->(t)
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

        logger.info(f"Merged Table node: {table.name}")
        return record["t.id"]

    async def create_image(
        self,
        image: ImageMetadata,
        document_id: str,
    ) -> str:
        """Create an Image node with embedding for similarity search.

        Args:
            image: Enriched image metadata
            document_id: Parent document node ID

        Returns:
            Image node ID
        """
        image_id = str(uuid.uuid4())

        # Generate embedding for the image summary (for cross-document similarity)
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
        ON MATCH SET
            i.summary = $summary,
            i.extracted_data = $extracted_data,
            i.embedding = $embedding
        MERGE (d)-[:HAS_IMAGE]->(i)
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

        logger.info(f"Merged Image node: {image.path}")
        return record["i.id"]

    async def create_entity(
        self,
        name: str,
        entity_type: str,
        properties: dict[str, Any] | None = None,
    ) -> str:
        """Create or get an Entity node.

        Args:
            name: Entity name
            entity_type: Entity type (PERSON, PRODUCT, ORGANIZATION, ROLE, PROJECT, TEAM)
            properties: Additional properties as dict (e.g., seniority, title)

        Returns:
            Entity node ID
        """
        props = properties or {}
        properties_json = json.dumps(props)

        # Extract seniority and title for PERSON entities (stored as separate fields)
        seniority = props.get("seniority", "")
        title = props.get("title", "")

        # Use MERGE to avoid duplicates, set seniority/title as individual properties
        query = """
        MERGE (e:Entity {name: $name, type: $type})
        ON CREATE SET e.id = $id, e.properties = $properties, e.seniority = $seniority, e.title = $title
        ON MATCH SET e.properties = $properties, e.seniority = $seniority, e.title = $title
        RETURN e.id
        """

        async with self.driver.session() as session:
            result = await session.run(
                query,
                id=str(uuid.uuid4()),
                name=name,
                type=entity_type,
                properties=properties_json,
                seniority=seniority,
                title=title,
            )
            record = await result.single()

        return record["e.id"]

    async def create_reports_to(
        self,
        person_name: str,
        manager_name: str,
    ) -> None:
        """Create REPORTS_TO relationship between two people.

        Args:
            person_name: Name of the person
            manager_name: Name of their manager
        """
        query = """
        MATCH (p:Entity {name: $person_name, type: 'PERSON'})
        MATCH (m:Entity {name: $manager_name, type: 'PERSON'})
        MERGE (p)-[:REPORTS_TO]->(m)
        """

        async with self.driver.session() as session:
            await session.run(
                query,
                person_name=person_name,
                manager_name=manager_name,
            )

    async def create_works_on(
        self,
        person_name: str,
        project_name: str,
    ) -> None:
        """Create WORKS_ON relationship between person and project.

        Args:
            person_name: Name of the person
            project_name: Name of the project
        """
        query = """
        MATCH (p:Entity {name: $person_name, type: 'PERSON'})
        MERGE (proj:Entity {name: $project_name, type: 'PROJECT'})
        ON CREATE SET proj.id = $proj_id
        MERGE (p)-[:WORKS_ON]->(proj)
        """

        async with self.driver.session() as session:
            await session.run(
                query,
                person_name=person_name,
                project_name=project_name,
                proj_id=str(uuid.uuid4()),
            )

    async def link_chunk_to_entity(
        self,
        chunk_id: str,
        entity_id: str,
    ) -> None:
        """Create MENTIONS relationship from chunk to entity.

        Args:
            chunk_id: Chunk node ID
            entity_id: Entity node ID
        """
        query = """
        MATCH (c:Chunk {id: $chunk_id})
        MATCH (e:Entity {id: $entity_id})
        MERGE (c)-[:MENTIONS]->(e)
        """

        async with self.driver.session() as session:
            await session.run(
                query,
                chunk_id=chunk_id,
                entity_id=entity_id,
            )

    async def extract_entities_from_chunk(
        self,
        chunk: EnrichedChunk,
        chunk_id: str,
        document_id: str | None = None,
        known_documents: list[str] | None = None,
        current_document_name: str | None = None,
    ) -> list[str]:
        """Extract named entities, relationships, and document relationships from a chunk using LLM.

        Args:
            chunk: The chunk to extract entities from
            chunk_id: The chunk's node ID
            document_id: The parent document's node ID (for creating doc relationships)
            known_documents: List of known document names in the corpus
            current_document_name: Name of the current document (to filter self-relationships)

        Returns:
            List of created entity IDs
        """
        # Build document context for the prompt (exclude current document)
        doc_context = ""
        if known_documents:
            other_docs = [d for d in known_documents if d != current_document_name]
            if other_docs:
                doc_context = f"\nOther documents in this corpus (identify relationships to these): {', '.join(other_docs)}\n"

        prompt = f"""Extract named entities, relationships, AND document relationships from this text.

Text: {chunk.text}
{doc_context}
Return JSON:
{{
    "entities": [
        {{
            "name": "Alice Johnson",
            "type": "PERSON",
            "properties": {{
                "seniority": "Executive|Senior|Mid|Junior",
                "title": "job title if mentioned"
            }}
        }}
    ],
    "relationships": [
        {{
            "source": "Alice Johnson",
            "target": "Bob Smith",
            "type": "REPORTS_TO|WORKS_ON|MANAGES|MEMBER_OF|COLLABORATES_WITH",
            "properties": {{"context": "brief description"}}
        }}
    ],
    "document_relationships": [
        {{
            "related_document": "team_directory.csv",
            "relation_type": "topical|procedural|structural|supplementary",
            "context": "Brief description of how documents are related"
        }}
    ]
}}

Entity types:
- PERSON: Individual people names (include seniority/title if mentioned)
- PRODUCT: Product or service names
- ORGANIZATION: Company or team names
- ROLE: Job titles or positions
- PROJECT: Project names
- TEAM: Team or department names

Relationship types:
- REPORTS_TO: Person reports to another person
- WORKS_ON: Person works on project/product
- MANAGES: Person manages team/project/person
- MEMBER_OF: Person is member of team/organization
- COLLABORATES_WITH: Person collaborates with another person

Document relation types (only if this text relates to another known document):
- topical: Documents cover related topics/subjects
- procedural: Documents describe related processes or workflows
- structural: Documents share organizational structure
- supplementary: One document provides additional detail for the other

Only include clearly identifiable entities, relationships, and document relationships."""

        agent_result = await self.json_agent.run(prompt)
        response = agent_result.output

        entity_ids = []

        try:
            parsed = json.loads(response)

            # Create entities
            entity_name_to_id = {}
            for entity in parsed.get("entities", []):
                properties = entity.get("properties", {})
                entity_id = await self.create_entity(
                    name=entity["name"],
                    entity_type=entity["type"],
                    properties=properties,
                )
                await self.link_chunk_to_entity(chunk_id, entity_id)
                entity_ids.append(entity_id)
                entity_name_to_id[entity["name"]] = entity_id

            # Create relationships
            for rel in parsed.get("relationships", []):
                await self.create_entity_relationship(
                    source_name=rel["source"],
                    target_name=rel["target"],
                    rel_type=rel["type"],
                    properties=rel.get("properties", {}),
                )

            # Create document relationships (skip self-relationships)
            if document_id:
                for doc_rel in parsed.get("document_relationships", []):
                    target_name = doc_rel.get("related_document", "")
                    # Skip self-relationships
                    if current_document_name and target_name == current_document_name:
                        continue
                    await self.create_document_relationship(
                        source_doc_id=document_id,
                        target_doc_name=target_name,
                        relation_type=doc_rel.get("relation_type", "topical"),
                        context=doc_rel.get("context", ""),
                    )

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse entities: {e}")

        return entity_ids

    async def create_entity_relationship(
        self,
        source_name: str,
        target_name: str,
        rel_type: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """Create a relationship between two entities.

        Args:
            source_name: Name of source entity
            target_name: Name of target entity
            rel_type: Relationship type (REPORTS_TO, WORKS_ON, etc.)
            properties: Optional relationship properties
        """
        properties_json = json.dumps(properties or {})

        # Dynamic relationship creation using APOC or Cypher
        query = f"""
        MATCH (source:Entity {{name: $source_name}})
        MATCH (target:Entity {{name: $target_name}})
        MERGE (source)-[r:{rel_type}]->(target)
        SET r.properties = $properties
        """

        try:
            async with self.driver.session() as session:
                await session.run(
                    query,
                    source_name=source_name,
                    target_name=target_name,
                    properties=properties_json,
                )
        except Exception as e:
            logger.warning(f"Failed to create relationship {source_name}-[{rel_type}]->{target_name}: {e}")

    async def create_document_relationship(
        self,
        source_doc_id: str,
        target_doc_name: str,
        relation_type: str,
        context: str,
    ) -> None:
        """Create RELATES_TO relationship between documents.

        Args:
            source_doc_id: Source document node ID
            target_doc_name: Target document name
            relation_type: Type of relationship (topical, procedural, structural, supplementary)
            context: Brief description of how documents are related
        """
        query = """
        MATCH (source:Document {id: $source_id})
        MATCH (target:Document {name: $target_name})
        MERGE (source)-[r:RELATES_TO]->(target)
        SET r.type = $relation_type, r.context = $context
        """

        try:
            async with self.driver.session() as session:
                await session.run(
                    query,
                    source_id=source_doc_id,
                    target_name=target_doc_name,
                    relation_type=relation_type,
                    context=context,
                )
            logger.info(f"Created document relationship: {source_doc_id} -[RELATES_TO:{relation_type}]-> {target_doc_name}")
        except Exception as e:
            logger.warning(f"Failed to create document relationship to {target_doc_name}: {e}")
