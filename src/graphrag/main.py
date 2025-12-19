"""Main entry point for GraphRAG system."""

# Load .env BEFORE any imports that use logfire
from dotenv import load_dotenv
load_dotenv()

import asyncio
import logging
from pathlib import Path

import httpx
import logfire
from neo4j import AsyncDriver, AsyncGraphDatabase, GraphDatabase, NotificationDisabledCategory

from .agents.memory import ConversationMemory
from .agents.orchestrator import answer_question
from .agents.router import classify_intent
from .dependencies import GraphRAGDependencies
from .config import get_config
from .document_processing.chunk_enricher import enrich_document_chunks
from .document_processing.docling_processor import DocumentProcessor
from .document_processing.image_processor import process_image_file
from .document_processing.persistence import (
    save_enriched_chunks,
    save_table_metadata,
    save_image_metadata,
    save_document_metadata,
    load_all_documents,
    load_all_chunks,
    load_all_tables,
    load_all_images,
)
from .document_processing.table_processor import process_csv_file
from .graph.population import GraphPopulator
from .graph.auto_pipeline import AutoGraphPipeline
from .graph.schema import create_indexes

# Configure logging based on LOG_LEVEL env var
_config = get_config()
_log_level = getattr(logging, _config.log_level.upper(), logging.WARNING)

logging.basicConfig(
    level=_log_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Configure Logfire - show console output only in DEBUG mode
logfire.configure(
    service_name="graphrag",
    console=_config.log_level.upper() == "DEBUG",
)


async def discover_document_relationships(
    driver: AsyncDriver,
    threshold: float = 0.7,
) -> None:
    """Auto-discover RELATES_TO relationships using embedding similarity.

    Finds tables and images with embeddings similar to chunks from other documents
    and creates RELATES_TO relationships between their parent documents.

    Args:
        driver: Neo4j async driver
        threshold: Minimum cosine similarity to create relationship (default 0.7)
    """
    # Query for Table <-> Chunk similarity
    table_query = """
    MATCH (t:Table)<-[:HAS_TABLE]-(doc1:Document)
    MATCH (c:Chunk)<-[:HAS_CHUNK]-(doc2:Document)
    WHERE doc1 <> doc2 AND t.embedding IS NOT NULL AND c.embedding IS NOT NULL
    WITH doc1, doc2, t, c, vector.similarity.cosine(t.embedding, c.embedding) AS score
    WHERE score > $threshold
    WITH doc1, doc2, MAX(score) AS max_score
    MERGE (doc1)-[r:RELATES_TO]->(doc2)
    SET r.type = 'semantic', r.score = max_score
    RETURN doc1.name AS source, doc2.name AS target, max_score AS score
    """

    # Query for Image <-> Chunk similarity
    image_query = """
    MATCH (i:Image)<-[:HAS_IMAGE]-(doc1:Document)
    MATCH (c:Chunk)<-[:HAS_CHUNK]-(doc2:Document)
    WHERE doc1 <> doc2 AND i.embedding IS NOT NULL AND c.embedding IS NOT NULL
    WITH doc1, doc2, i, c, vector.similarity.cosine(i.embedding, c.embedding) AS score
    WHERE score > $threshold
    WITH doc1, doc2, MAX(score) AS max_score
    MERGE (doc1)-[r:RELATES_TO]->(doc2)
    SET r.type = 'semantic', r.score = max_score
    RETURN doc1.name AS source, doc2.name AS target, max_score AS score
    """

    total_discovered = 0

    async with driver.session() as session:
        # Discover table-based relationships
        result = await session.run(table_query, threshold=threshold)
        records = await result.data()

        for record in records:
            logger.info(
                f"Discovered (table): {record['source']} -> {record['target']} "
                f"(score: {record['score']:.3f})"
            )
        total_discovered += len(records)

        # Discover image-based relationships
        result = await session.run(image_query, threshold=threshold)
        records = await result.data()

        for record in records:
            logger.info(
                f"Discovered (image): {record['source']} -> {record['target']} "
                f"(score: {record['score']:.3f})"
            )
        total_discovered += len(records)

    if total_discovered:
        logger.info(f"Discovered {total_discovered} document relationships")
    else:
        logger.info("No document relationships discovered above threshold")


async def generate_graph(method: str = "semantic", threshold: float = None, purge: bool = False) -> None:
    """Generate graph relationships from ingested documents.

    Args:
        method: 'semantic' (embedding similarity) or 'auto' (LLM extraction)
        threshold: Similarity threshold for semantic method (default from config)
        purge: If True, delete existing relationships of this type first
    """
    if method == "semantic":
        await generate_semantic_graph(threshold=threshold, purge=purge)
    elif method == "auto":
        await generate_auto_graph(purge=purge)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'semantic' or 'auto'.")


async def generate_semantic_graph(threshold: float = None, purge: bool = False) -> None:
    """Load graph from /data/ and generate RELATES_TO relationships.

    Always loads nodes from /data/ first, then discovers relationships
    between documents based on embedding similarity.

    Args:
        threshold: Similarity threshold (uses config default if None)
        purge: If True, delete existing semantic relationships first
    """
    import time

    # Always load from /data/ first
    await load_graph_from_data()

    config = get_config()
    threshold = threshold if threshold is not None else config.relationship_threshold

    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )

    start_time = time.time()
    logger.info(f"Creating semantic relationships (threshold={threshold}, purge={purge})")
    print(f"Creating semantic relationships (threshold={threshold}, purge={purge})")

    if purge:
        async with neo4j_driver.session() as session:
            result = await session.run(
                "MATCH ()-[r:RELATES_TO {type: 'semantic'}]->() DELETE r RETURN count(r) AS deleted"
            )
            record = await result.single()
            deleted = record["deleted"] if record else 0
            logger.info(f"Purged {deleted} existing semantic relationships")
            print(f"Purged {deleted} existing semantic relationships")

    await discover_document_relationships(neo4j_driver, threshold=threshold)

    elapsed = time.time() - start_time
    logger.info(f"Semantic graph generation completed in {elapsed:.2f}s")
    print(f"Semantic graph generation completed in {elapsed:.2f}s")

    await neo4j_driver.close()


async def generate_auto_graph(purge: bool = False) -> None:
    """Generate entities and relationships via LLM extraction.

    Layers LLM extraction on existing nodes. If --purge, rebuilds graph
    from /data/ first.

    Args:
        purge: If True, rebuild from /data/ and delete existing auto relationships
    """
    import time

    # If purge, rebuild graph from /data/ first
    if purge:
        await load_graph_from_data()

    config = get_config()

    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )

    start_time = time.time()
    logger.info(f"Starting auto graph generation (purge={purge})")
    print(f"Starting auto graph generation (purge={purge})")

    if purge:
        async with neo4j_driver.session() as session:
            # Delete auto-tagged relationships
            result = await session.run(
                "MATCH ()-[r {type: 'auto'}]->() DELETE r RETURN count(r) AS deleted"
            )
            record = await result.single()
            deleted = record["deleted"] if record else 0
            logger.info(f"Purged {deleted} existing auto relationships")
            print(f"Purged {deleted} existing auto relationships")

    # Query all documents and their chunks from Neo4j
    async with neo4j_driver.session() as session:
        result = await session.run("""
            MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk)
            RETURN d.name AS doc_name, collect(c.text) AS chunks
            ORDER BY d.name
        """)
        docs = await result.data()

    if not docs:
        print("No documents with chunks found. Run 'ingest' first.")
        await neo4j_driver.close()
        return

    print(f"Found {len(docs)} documents to process")

    # Run SimpleKGPipeline on each document's chunks
    async with httpx.AsyncClient(timeout=120.0) as client:
        auto_pipeline = AutoGraphPipeline(neo4j_driver, client, config)

        for doc in docs:
            doc_name = doc["doc_name"]
            chunks = doc["chunks"]
            full_text = "\n\n".join(chunks)

            if not full_text.strip():
                continue

            print(f"Processing: {doc_name} ({len(chunks)} chunks)")
            logger.info(f"Running auto extraction on: {doc_name}")

            try:
                await auto_pipeline.process_document_text(
                    text=full_text,
                    doc_name=doc_name,
                )
                await auto_pipeline.tag_auto_relationships(doc_name)
            except Exception as e:
                logger.error(f"Auto extraction failed for {doc_name}: {e}")
                print(f"Warning: Auto extraction failed for {doc_name}: {e}")

        await auto_pipeline.close()

    elapsed = time.time() - start_time
    logger.info(f"Auto graph generation completed in {elapsed:.2f}s")
    print(f"Auto graph generation completed in {elapsed:.2f}s")

    await neo4j_driver.close()


async def ingest_documents(documents_dir: str = "documents"):
    """Ingest documents into the knowledge graph.

    Creates Document, Chunk, Table, and Image nodes with embeddings.
    Does NOT create relationships - use 'generate-graph' command for that.

    Args:
        documents_dir: Path to directory containing documents
    """
    logger.info(f"Starting document ingestion from: {documents_dir}")
    print(f"Starting document ingestion from: {documents_dir}")

    await ingest_with_semantic_pipeline(documents_dir)


async def ingest_with_semantic_pipeline(documents_dir: str = "documents"):
    """Parse and enrich documents, save to /data/ directory.

    This phase does NOT require Neo4j. It:
    - Parses documents with Docling
    - Enriches chunks with keywords and summaries
    - Saves all metadata to /data/ (chunks, tables, images, documents)

    Use 'generate-graph' command to load into Neo4j after this.

    Args:
        documents_dir: Path to directory containing documents
    """
    config = get_config()
    documents_path = Path(documents_dir)

    logger.info(f"Starting document parsing from: {documents_path}")

    doc_processor = DocumentProcessor()

    # Collect all document names for cross-document relationship detection
    all_doc_names = [
        f.name for f in documents_path.iterdir()
        if f.is_file() and not f.name.startswith(".")
    ]
    logger.info(f"Known documents: {all_doc_names}")

    # Process each document
    for doc_data in doc_processor.process_directory(documents_path):
        logger.info(f"Processing: {doc_data['name']}")

        with logfire.span("ingest_document", name=doc_data["name"]):
            # Build document context for enrichment
            doc_context = "\n".join(
                chunk.text for chunk in doc_data["chunks"][:5]
            )

            # Enrich chunks with keywords and summaries
            enriched_chunks = await enrich_document_chunks(
                chunks=doc_data["chunks"],
                document_text=doc_context,
                config=config,
            )

            # Persist chunks to data/
            save_enriched_chunks(enriched_chunks, doc_data["name"])

            # Process tables
            table_count = 0
            for table in doc_data["tables"]:
                table_meta = await process_csv_file(
                    file_path=documents_path / doc_data["name"],
                    config=config,
                ) if doc_data["type"] == "csv" else None

                if table_meta:
                    save_table_metadata(table_meta)
                    table_count += 1

            # Process images
            image_count = 0
            for image in doc_data["images"]:
                image_meta = await process_image_file(
                    file_path=image.path,
                    source_document=doc_data["name"],
                    config=config,
                )
                save_image_metadata(image_meta)
                image_count += 1

            # Persist document metadata
            save_document_metadata(
                name=doc_data["name"],
                doc_type=doc_data["type"],
                path=str(documents_path / doc_data["name"]),
                chunk_count=len(enriched_chunks),
                table_count=table_count,
                image_count=image_count,
            )

            logger.info(
                f"Parsed {doc_data['name']}: "
                f"{len(enriched_chunks)} chunks, "
                f"{table_count} tables, "
                f"{image_count} images"
            )

    # Process standalone CSV files
    for csv_path in documents_path.glob("*.csv"):
        logger.info(f"Processing CSV: {csv_path.name}")

        with logfire.span("ingest_csv", name=csv_path.name):
            table_meta = await process_csv_file(
                file_path=csv_path,
                config=config,
            )

            save_table_metadata(table_meta)

            save_document_metadata(
                name=csv_path.name,
                doc_type="csv",
                path=str(csv_path),
                chunk_count=0,
                table_count=1,
                image_count=0,
                summary=table_meta.summary,
            )

            logger.info(f"Parsed CSV: {csv_path.name}")

    # Process standalone images
    for img_path in documents_path.glob("*.png"):
        logger.info(f"Processing image: {img_path.name}")

        with logfire.span("ingest_image", name=img_path.name):
            image_meta = await process_image_file(
                file_path=img_path,
                source_document="standalone",
                config=config,
            )

            save_image_metadata(image_meta)

            save_document_metadata(
                name=img_path.name,
                doc_type="image",
                path=str(img_path),
                chunk_count=0,
                table_count=0,
                image_count=1,
                summary=image_meta.summary,
            )

            logger.info(f"Parsed image: {img_path.name}")

    logger.info("Document parsing complete")
    print("Document parsing complete. Data saved to /data/.")
    print("Run 'generate-graph' to load into Neo4j and create relationships.")


async def load_graph_from_data():
    """Load graph from persisted /data/ files into Neo4j.

    This phase requires Neo4j to be running. It:
    - Reads documents, chunks, tables, images from /data/
    - Creates nodes with embeddings in Neo4j
    - Extracts entities from chunks

    Run 'ingest' first to populate /data/, then this command.
    """
    import time

    config = get_config()

    # Check if data directory has content
    documents = load_all_documents()
    if not documents:
        print("No documents found in /data/. Run 'ingest' first.")
        return

    chunks_by_doc = load_all_chunks()
    tables = load_all_tables()
    images = load_all_images()

    print(f"Found {len(documents)} documents, {len(tables)} tables, {len(images)} images")
    total_chunks = sum(len(chunks) for chunks in chunks_by_doc.values())
    print(f"Total chunks: {total_chunks}")

    # Initialize Neo4j
    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )

    # Create indexes
    await create_indexes(neo4j_driver)

    start_time = time.time()
    logger.info("Starting graph population from /data/")
    print("Loading graph into Neo4j...")

    async with httpx.AsyncClient(timeout=120.0) as client:
        populator = GraphPopulator(neo4j_driver, client, config)

        # Collect all document names for cross-document relationship detection
        all_doc_names = [doc["name"] for doc in documents]

        # Process each document
        for doc in documents:
            doc_name = doc["name"]
            logger.info(f"Loading: {doc_name}")

            with logfire.span("load_document", name=doc_name):
                # Create document node
                doc_id = await populator.create_document(
                    name=doc_name,
                    doc_type=doc["type"],
                    path=doc["original_path"],
                    summary=doc.get("summary"),
                )

                # Load and create chunks
                chunks = chunks_by_doc.get(doc_name, [])
                if chunks:
                    # Delete existing chunks for idempotent re-loading
                    await populator.delete_document_chunks(doc_name)

                    chunk_ids = []
                    for chunk_data in chunks:
                        # Convert dict back to EnrichedChunk-like object for populator
                        from .document_processing.chunk_enricher import EnrichedChunk

                        chunk = EnrichedChunk(
                            position=chunk_data["position"],
                            text=chunk_data["text"],
                            contextual_summary=chunk_data["contextual_summary"],
                            section=chunk_data.get("section"),
                            document_name=chunk_data.get("document_name", ""),
                            document_type=chunk_data.get("document_type", ""),
                            page_numbers=chunk_data.get("page_numbers", []),
                        )

                        chunk_id = await populator.create_chunk(chunk, doc_id)
                        chunk_ids.append(chunk_id)

                        # Extract entities and document relationships from chunk
                        await populator.extract_entities_from_chunk(
                            chunk,
                            chunk_id,
                            document_id=doc_id,
                            known_documents=all_doc_names,
                            current_document_name=doc_name,
                        )

                    # Create chunk adjacency
                    await populator.create_chunk_adjacency(chunk_ids)

                logger.info(f"Loaded {doc_name}: {len(chunks)} chunks")

        # Create tables with document associations
        for table_data in tables:
            # Find parent document
            doc_name = table_data.get("source_file", "").split("/")[-1]
            if doc_name.endswith(".csv"):
                doc_name = doc_name  # CSV files are their own document

            # Get document ID
            doc_id = None
            for doc in documents:
                if doc["name"] == doc_name or doc["name"] == table_data.get("source_file"):
                    async with neo4j_driver.session() as session:
                        result = await session.run(
                            "MATCH (d:Document {name: $name}) RETURN d.id AS id",
                            name=doc["name"],
                        )
                        record = await result.single()
                        if record:
                            doc_id = record["id"]
                    break

            if doc_id:
                from .document_processing.table_processor import TableMetadata, ColumnSchema

                columns = [
                    ColumnSchema(**col) for col in table_data.get("columns", [])
                ]
                table_meta = TableMetadata(
                    name=table_data["name"],
                    source_file=table_data["source_file"],
                    row_count=table_data["row_count"],
                    summary=table_data["summary"],
                    columns=columns,
                    data_json=table_data.get("data_json", ""),
                )
                await populator.create_table(table_meta, doc_id)
                logger.info(f"Loaded table: {table_data['name']}")

        # Create images with document associations
        for image_data in images:
            doc_name = image_data.get("source_document", "standalone")

            # Get document ID
            doc_id = None
            for doc in documents:
                if doc["name"] == doc_name or (doc_name == "standalone" and doc["name"] == image_data.get("name", "") + ".png"):
                    async with neo4j_driver.session() as session:
                        result = await session.run(
                            "MATCH (d:Document {name: $name}) RETURN d.id AS id",
                            name=doc["name"],
                        )
                        record = await result.single()
                        if record:
                            doc_id = record["id"]
                    break

            if doc_id:
                from .document_processing.image_processor import ImageMetadata

                image_meta = ImageMetadata(
                    path=image_data.get("original_path", ""),
                    source_document=image_data["source_document"],
                    summary=image_data["summary"],
                    extracted_data=image_data.get("extracted_data"),
                )
                await populator.create_image(image_meta, doc_id)
                logger.info(f"Loaded image: {image_data['name']}")

    elapsed = time.time() - start_time
    await neo4j_driver.close()

    logger.info(f"Graph population complete in {elapsed:.2f}s")
    print(f"Graph loaded into Neo4j in {elapsed:.2f}s")
    print("Run 'generate-graph' to create relationships.")


async def ingest_with_auto_pipeline(documents_dir: str = "documents"):
    """Ingest documents using Neo4j's SimpleKGPipeline (auto schema discovery).

    This method uses:
    - Neo4j's SimpleKGPipeline for LLM-based entity/relationship extraction
    - Schema discovered dynamically from content
    - All relationships tagged with type='auto'
    - Can be merged with semantic pipeline (run one after the other)

    Args:
        documents_dir: Path to directory containing documents
    """
    config = get_config()
    documents_path = Path(documents_dir)

    logger.info(f"Starting auto pipeline ingestion from: {documents_path}")
    print(f"Starting auto pipeline ingestion from: {documents_path}")

    # Initialize Neo4j
    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )

    # Create indexes (same as semantic pipeline)
    await create_indexes(neo4j_driver)

    async with httpx.AsyncClient(timeout=120.0) as client:
        auto_pipeline = AutoGraphPipeline(neo4j_driver, client, config)
        doc_processor = DocumentProcessor()

        # Process each document
        for doc_data in doc_processor.process_directory(documents_path):
            logger.info(f"Processing (auto): {doc_data['name']}")
            print(f"Processing: {doc_data['name']}")

            with logfire.span("ingest_document_auto", name=doc_data["name"]):
                # Create document node
                doc_id = await auto_pipeline.create_document(
                    name=doc_data["name"],
                    doc_type=doc_data["type"],
                    path=str(documents_path / doc_data["name"]),
                )

                # Combine all chunk text for SimpleKGPipeline
                full_text = "\n\n".join(
                    chunk.text for chunk in doc_data["chunks"]
                )

                # Run SimpleKGPipeline on the text
                if full_text.strip():
                    try:
                        await auto_pipeline.process_document_text(
                            text=full_text,
                            doc_name=doc_data["name"],
                        )
                    except Exception as e:
                        logger.error(f"SimpleKGPipeline failed for {doc_data['name']}: {e}")
                        print(f"Warning: Auto extraction failed for {doc_data['name']}: {e}")

                # Process tables (SimpleKGPipeline doesn't handle these)
                table_count = 0
                for table in doc_data["tables"]:
                    table_meta = await process_csv_file(
                        file_path=documents_path / doc_data["name"],
                        config=config,
                    ) if doc_data["type"] == "csv" else None

                    if table_meta:
                        save_table_metadata(table_meta)
                        await auto_pipeline.create_table(table_meta, doc_id)
                        table_count += 1

                # Process images (SimpleKGPipeline doesn't handle these)
                image_count = 0
                for image in doc_data["images"]:
                    image_meta = await process_image_file(
                        file_path=image.path,
                        source_document=doc_data["name"],
                        config=config,
                    )
                    save_image_metadata(image_meta)
                    await auto_pipeline.create_image(image_meta, doc_id)
                    image_count += 1

                # Tag all untagged relationships as 'auto'
                await auto_pipeline.tag_auto_relationships(doc_data["name"])

                # Persist document metadata
                save_document_metadata(
                    name=doc_data["name"],
                    doc_type=doc_data["type"],
                    path=str(documents_path / doc_data["name"]),
                    chunk_count=len(doc_data["chunks"]),
                    table_count=table_count,
                    image_count=image_count,
                )

                logger.info(
                    f"Ingested (auto) {doc_data['name']}: "
                    f"{len(doc_data['chunks'])} chunks processed, "
                    f"{table_count} tables, "
                    f"{image_count} images"
                )

        # Process standalone CSV files
        for csv_path in documents_path.glob("*.csv"):
            logger.info(f"Processing CSV (auto): {csv_path.name}")

            with logfire.span("ingest_csv_auto", name=csv_path.name):
                doc_id = await auto_pipeline.create_document(
                    name=csv_path.name,
                    doc_type="csv",
                    path=str(csv_path),
                )

                table_meta = await process_csv_file(
                    file_path=csv_path,
                    config=config,
                )

                save_table_metadata(table_meta)
                await auto_pipeline.create_table(table_meta, doc_id)

                save_document_metadata(
                    name=csv_path.name,
                    doc_type="csv",
                    path=str(csv_path),
                    chunk_count=0,
                    table_count=1,
                    image_count=0,
                    summary=table_meta.summary,
                )

                logger.info(f"Ingested CSV (auto): {csv_path.name}")

        # Process standalone images
        for img_path in documents_path.glob("*.png"):
            logger.info(f"Processing image (auto): {img_path.name}")

            with logfire.span("ingest_image_auto", name=img_path.name):
                doc_id = await auto_pipeline.create_document(
                    name=img_path.name,
                    doc_type="image",
                    path=str(img_path),
                )

                image_meta = await process_image_file(
                    file_path=img_path,
                    source_document="standalone",
                    config=config,
                )

                save_image_metadata(image_meta)
                await auto_pipeline.create_image(image_meta, doc_id)

                save_document_metadata(
                    name=img_path.name,
                    doc_type="image",
                    path=str(img_path),
                    chunk_count=0,
                    table_count=0,
                    image_count=1,
                    summary=image_meta.summary,
                )

                logger.info(f"Ingested image (auto): {img_path.name}")

        # Close the auto pipeline (sync driver)
        await auto_pipeline.close()

    await neo4j_driver.close()
    logger.info("Auto pipeline ingestion complete")
    print("Auto pipeline ingestion complete")


async def query(question: str) -> dict:
    """Answer a question using the GraphRAG system.

    Args:
        question: User's question

    Returns:
        Answer dict with answer, contexts, confidence
    """
    config = get_config()

    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )
    neo4j_sync_driver = GraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )

    async with httpx.AsyncClient(timeout=120.0) as client:
        deps = GraphRAGDependencies(
            neo4j_driver=neo4j_driver,
            neo4j_sync_driver=neo4j_sync_driver,
            openrouter_client=client,
            config=config,
            conversation_memory=ConversationMemory(max_turns=config.max_conversation_turns),
        )

        with logfire.span("query", question=question):
            result = await answer_question(question, deps)

    await neo4j_driver.close()
    neo4j_sync_driver.close()
    return result


async def interactive_session():
    """Run an interactive Q&A session."""
    # Reduce console logging - use Logfire for detailed traces
    logging.getLogger().setLevel(logging.WARNING)

    config = get_config()

    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )
    neo4j_sync_driver = GraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
        notifications_disabled_categories=[NotificationDisabledCategory.UNRECOGNIZED],
    )

    # ANSI color codes for CLI
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    RESET = "\033[0m"

    print("\n" + "=" * 60)
    print("GraphRAG Interactive Session")
    print("=" * 60)
    print("Type 'quit' or 'exit' to end the session.")
    print("Type 'clear' to clear conversation memory.")
    print("=" * 60 + "\n")

    async with httpx.AsyncClient(timeout=120.0) as client:
        deps = GraphRAGDependencies(
            neo4j_driver=neo4j_driver,
            neo4j_sync_driver=neo4j_sync_driver,
            openrouter_client=client,
            config=config,
            conversation_memory=ConversationMemory(max_turns=config.max_conversation_turns),
        )

        while True:
            try:
                # Print prompt separately - input() doesn't render ANSI on some terminals
                print(f"\n{BLUE}You:{RESET} ", end="", flush=True)
                question = input().strip()

                if not question:
                    continue

                if question.lower() in ("quit", "exit"):
                    print("Goodbye!")
                    break

                if question.lower() == "clear":
                    deps.conversation_memory.clear()
                    print("Conversation memory cleared.")
                    continue

                with logfire.span("interactive_query", question=question):
                    # Route based on intent
                    intent = await classify_intent(question)

                    if intent.intent == "chat":
                        result = {"answer": intent.response, "confidence": 1.0}
                    else:
                        result = await answer_question(question, deps)

                print(f"\n{GREEN}Assistant:{RESET} {result['answer']}")

                # Show sources/citations
                if result.get("contexts"):
                    print("\nSources:")
                    for ctx in result["contexts"]:
                        print(f"  - {ctx}")

                if result.get("confidence") and result["confidence"] < 1.0:
                    print(f"\n[Confidence: {result['confidence']:.2f}]")

                if result.get("reasoning"):
                    print(f"[Reasoning: {result['reasoning']}]")

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                logger.error(f"Error: {e}")
                print(f"Error: {e}")

    await neo4j_driver.close()
    neo4j_sync_driver.close()


def main():
    """CLI entry point."""
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m src.graphrag.main ingest [documents_dir]")
        print("  python -m src.graphrag.main generate-graph [--method=semantic|auto] [--threshold=0.7] [--purge]")
        print("  python -m src.graphrag.main query 'your question'")
        print("  python -m src.graphrag.main interactive")
        print("")
        print("Workflow:")
        print("  1. ingest         - Parse documents, save to /data/ (no Neo4j required)")
        print("  2. generate-graph - Load /data/ into Neo4j + create relationships")
        print("")
        print("Graph methods:")
        print("  semantic (default) - Loads from /data/, creates RELATES_TO via embedding similarity")
        print("  auto               - Layers LLM extraction on existing nodes")
        print("  auto --purge       - Rebuilds from /data/, then LLM extraction")
        print("")
        print("Options:")
        print("  --threshold=0.7    - Similarity threshold (semantic only)")
        print("  --purge            - Rebuild graph from /data/ before creating relationships")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest":
        # Parse positional argument only
        docs_dir = "documents"
        for arg in sys.argv[2:]:
            if not arg.startswith("--"):
                docs_dir = arg
        asyncio.run(ingest_documents(docs_dir))

    elif command == "generate-graph":
        # Parse optional arguments
        method = "semantic"
        threshold = None
        purge = False
        for arg in sys.argv[2:]:
            if arg.startswith("--method="):
                method = arg.split("=")[1]
            elif arg.startswith("--threshold="):
                threshold = float(arg.split("=")[1])
            elif arg == "--purge":
                purge = True
        asyncio.run(generate_graph(method=method, threshold=threshold, purge=purge))

    elif command == "query":
        if len(sys.argv) < 3:
            print("Usage: python -m graphrag.main query 'your question'")
            sys.exit(1)
        question = sys.argv[2]
        result = asyncio.run(query(question))
        print(f"\nAnswer: {result['answer']}")
        print(f"\nConfidence: {result['confidence']:.2f}")
        if result.get("contexts"):
            print("\nSources:")
            for ctx in result["contexts"]:
                print(f"  - {ctx}")

    elif command == "interactive":
        asyncio.run(interactive_session())

    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
