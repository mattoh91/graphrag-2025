"""Test script for hybrid retrieval (vector + fulltext search).

Run with: LOGFIRE_SEND_TO_LOGFIRE=false .venv/bin/python tests/test_hybrid_retriever.py
"""

import asyncio
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


async def test_hybrid_retriever_has_fulltext():
    """Verify hybrid retriever includes fulltext search results."""
    print("\n" + "=" * 60)
    print("TEST: Hybrid Retriever Includes Fulltext Search")
    print("=" * 60)

    from neo4j import AsyncGraphDatabase, GraphDatabase
    import httpx
    from src.graphrag.config import get_config
    from src.graphrag.dependencies import GraphRAGDependencies
    from src.graphrag.agents.memory import ConversationMemory
    from src.graphrag.tools.graph_query import graph_query

    config = get_config()

    # Check if we have data
    driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
    )

    async with driver.session() as session:
        result = await session.run("MATCH (c:Chunk) RETURN count(c) as cnt")
        record = await result.single()
        chunk_count = record["cnt"]

    if chunk_count == 0:
        print("\n⚠️  No chunks in database. Run ingest first:")
        print("   python -m src.graphrag.main ingest documents/")
        await driver.close()
        return False

    print(f"\nFound {chunk_count} chunks in database")

    # Search for specific keywords that should be found via fulltext
    test_queries = [
        "NexusTech",  # Company name from HR policy
        "vacation policy",  # HR policy content
        "product specification",  # From product_spec.md
    ]

    sync_driver = GraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
    )

    async with httpx.AsyncClient(timeout=120.0) as client:
        deps = GraphRAGDependencies(
            neo4j_driver=driver,
            neo4j_sync_driver=sync_driver,
            openrouter_client=client,
            config=config,
            conversation_memory=ConversationMemory(),
        )

        # Create a mock RunContext
        class MockContext:
            def __init__(self, deps):
                self.deps = deps

        ctx = MockContext(deps)

        results_found = 0
        for query in test_queries:
            print(f"\nSearching for: '{query}'")
            try:
                results = await graph_query(ctx, query)
                if results:
                    print(f"  ✅ Found {len(results)} results")
                    # Show first result snippet
                    first = results[0]
                    text_preview = first.get('text', first.get('summary', ''))[:100]
                    print(f"  First result: {text_preview}...")
                    results_found += 1
                else:
                    print(f"  ⚠️  No results found")
            except Exception as e:
                print(f"  ❌ Error: {e}")

    await driver.close()
    sync_driver.close()

    if results_found > 0:
        print(f"\n✅ TEST PASSED: Hybrid retriever returned results for {results_found}/{len(test_queries)} queries")
        return True
    else:
        print("\n❌ TEST FAILED: No results found for any query")
        return False


if __name__ == "__main__":
    asyncio.run(test_hybrid_retriever_has_fulltext())
