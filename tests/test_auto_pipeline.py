"""Test script for auto pipeline graph generation.

Run with: LOGFIRE_SEND_TO_LOGFIRE=false .venv/bin/python tests/test_auto_pipeline.py

Note: This test requires running auto ingestion first:
   python -m src.graphrag.main ingest documents/ --method=auto
"""

import asyncio
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


async def test_auto_pipeline():
    """Verify auto pipeline creates entities with type='auto'."""
    print("\n" + "=" * 60)
    print("TEST: Auto Pipeline Graph Generation")
    print("=" * 60)

    from neo4j import AsyncGraphDatabase
    from src.graphrag.config import get_config

    config = get_config()
    driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
    )

    # Check for auto-tagged relationships
    async with driver.session() as session:
        # Check relationships with type='auto'
        result = await session.run(
            "MATCH ()-[r]->() WHERE r.type = 'auto' RETURN count(r) as cnt"
        )
        record = await result.single()
        auto_rels = record["cnt"]

        # Check documents with method='auto' or 'both'
        result = await session.run(
            "MATCH (d:Document) WHERE d.method IN ['auto', 'both'] RETURN count(d) as cnt"
        )
        record = await result.single()
        auto_docs = record["cnt"]

        # Check for any SimpleKGPipeline-created nodes (they may have __Entity__ label)
        result = await session.run(
            "MATCH (n:__Entity__) RETURN count(n) as cnt"
        )
        record = await result.single()
        kg_entities = record["cnt"]

    await driver.close()

    print(f"\nAuto pipeline stats:")
    print(f"  Relationships with type='auto': {auto_rels}")
    print(f"  Documents with method='auto'/'both': {auto_docs}")
    print(f"  SimpleKGPipeline entities (__Entity__): {kg_entities}")

    if auto_rels == 0 and auto_docs == 0 and kg_entities == 0:
        print("\n⚠️  No auto pipeline artifacts found. Run:")
        print("   python -m src.graphrag.main ingest documents/ --method=auto")
        return False

    print("\n✅ TEST PASSED: Auto pipeline created graph artifacts")
    return True


if __name__ == "__main__":
    asyncio.run(test_auto_pipeline())
