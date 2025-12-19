"""Evaluation runner with Logfire integration."""

import asyncio
import logging

import httpx
import logfire
from neo4j import AsyncGraphDatabase
from pydantic_evals import Dataset

from ..agents.orchestrator import GraphRAGDependencies, answer_question
from ..agents.memory import ConversationMemory
from ..config import get_config
from .dataset import EVAL_CASES
from .evaluators import (
    RAGASAnswerRelevancyEvaluator,
    RAGASContextPrecisionEvaluator,
    RAGASFaithfulnessEvaluator,
)

logger = logging.getLogger(__name__)

# Configure Logfire for evaluation
logfire.configure(service_name="graphrag-eval")


async def run_graphrag_evaluation():
    """Run full evaluation suite and log results to Logfire.

    This function:
    1. Loads the evaluation dataset (synthetic test cases)
    2. Runs each case through the GraphRAG system
    3. Evaluates using RAGAS metrics
    4. Logs everything to Logfire for analysis

    Returns:
        Evaluation report
    """
    config = get_config()

    # Initialize dependencies
    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
    )

    async with httpx.AsyncClient(timeout=120.0) as client:
        deps = GraphRAGDependencies(
            neo4j_driver=neo4j_driver,
            openrouter_client=client,
            config=config,
            conversation_memory=ConversationMemory(max_turns=config.max_conversation_turns),
        )

        # Create wrapper function for evaluation
        async def answer_fn(inputs: str) -> dict:
            """Wrapper that matches Pydantic Evals expected signature."""
            return await answer_question(inputs, deps)

        # Create dataset with evaluators
        dataset = Dataset(
            cases=EVAL_CASES,
            evaluators=[
                RAGASFaithfulnessEvaluator(),
                RAGASAnswerRelevancyEvaluator(),
                RAGASContextPrecisionEvaluator(),
            ],
        )

        # Run evaluation with Logfire tracing
        with logfire.span("graphrag_evaluation"):
            report = await dataset.evaluate(answer_fn)

        # Print summary to console
        report.print(include_input=True, include_output=True)

        # Log summary metrics
        logfire.info(
            "Evaluation complete",
            total_cases=len(EVAL_CASES),
            passed=report.passed,
            failed=report.failed,
        )

    await neo4j_driver.close()
    return report


async def run_single_evaluation(query: str, expected: str | None = None):
    """Run evaluation on a single query for debugging.

    Args:
        query: Question to test
        expected: Expected answer (optional)

    Returns:
        Evaluation result
    """
    config = get_config()

    neo4j_driver = AsyncGraphDatabase.driver(
        config.neo4j_uri,
        auth=(config.neo4j_user, config.neo4j_password),
    )

    async with httpx.AsyncClient(timeout=120.0) as client:
        deps = GraphRAGDependencies(
            neo4j_driver=neo4j_driver,
            openrouter_client=client,
            config=config,
        )

        with logfire.span("single_evaluation", query=query):
            result = await answer_question(query, deps)

        print(f"\nQuery: {query}")
        print(f"Answer: {result['answer']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Contexts: {len(result['contexts'])} sources")

        if expected:
            # Simple string match check
            is_correct = expected.lower() in result["answer"].lower()
            print(f"Expected: {expected}")
            print(f"Match: {'YES' if is_correct else 'NO'}")

    await neo4j_driver.close()
    return result


def main():
    """CLI entry point for running evaluation."""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--single":
        # Single query mode
        if len(sys.argv) < 3:
            print("Usage: python -m graphrag.evaluation.run_eval --single 'your query'")
            sys.exit(1)
        query = sys.argv[2]
        expected = sys.argv[3] if len(sys.argv) > 3 else None
        asyncio.run(run_single_evaluation(query, expected))
    else:
        # Full evaluation
        asyncio.run(run_graphrag_evaluation())


if __name__ == "__main__":
    main()
