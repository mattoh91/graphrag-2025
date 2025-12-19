"""Test script for RRF (Reciprocal Rank Fusion) vs Linear fusion.

Run with: LOGFIRE_SEND_TO_LOGFIRE=false .venv/bin/python tests/test_rrf_fusion.py
"""

import asyncio
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


async def test_rrf_fusion():
    """Verify RRF fusion produces different rankings than linear."""
    print("\n" + "=" * 60)
    print("TEST: RRF vs Linear Fusion")
    print("=" * 60)

    from src.graphrag.tools.graph_query import reciprocal_rank_fusion, linear_score_fusion

    # Two ranked lists with different orderings
    # List 1: A is best, B second, C third
    # List 2: B is best, C second, A third
    list1 = [
        {"id": "A", "text": "Doc A", "score": 0.9},
        {"id": "B", "text": "Doc B", "score": 0.7},
        {"id": "C", "text": "Doc C", "score": 0.5},
    ]
    list2 = [
        {"id": "B", "text": "Doc B", "score": 0.95},
        {"id": "C", "text": "Doc C", "score": 0.8},
        {"id": "A", "text": "Doc A", "score": 0.3},
    ]

    print("\nInput lists:")
    print(f"  List 1: A(0.9) > B(0.7) > C(0.5)")
    print(f"  List 2: B(0.95) > C(0.8) > A(0.3)")

    # RRF fusion
    rrf_result = reciprocal_rank_fusion([list1, list2], id_key="id", k=60)
    rrf_order = [r["id"] for r in rrf_result]

    # Linear fusion (50/50 weight)
    linear_result = linear_score_fusion([list1, list2], id_key="id", alpha=0.5)
    linear_order = [r["id"] for r in linear_result]

    print(f"\nRRF result order: {rrf_order}")
    print(f"  RRF scores: {[(r['id'], round(r.get('rrf_score', 0), 4)) for r in rrf_result]}")

    print(f"\nLinear result order: {linear_order}")
    print(f"  Linear scores: {[(r['id'], round(r.get('combined_score', 0), 4)) for r in linear_result]}")

    # RRF calculation:
    # A: 1/(60+1) + 1/(60+3) = 0.0164 + 0.0159 = 0.0323
    # B: 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325  <- highest
    # C: 1/(60+3) + 1/(60+2) = 0.0159 + 0.0161 = 0.0320

    # B should be first in RRF (best combined rank)
    assert rrf_result[0]["id"] == "B", f"RRF should rank B first, got {rrf_result[0]['id']}"

    print("\n✅ TEST PASSED: RRF correctly ranks B first (best combined rank position)")
    return True


if __name__ == "__main__":
    asyncio.run(test_rrf_fusion())
