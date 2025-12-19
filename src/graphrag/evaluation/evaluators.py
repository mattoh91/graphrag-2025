"""Custom evaluators wrapping RAGAS metrics for Pydantic Evals."""

from dataclasses import dataclass

from pydantic_evals.evaluators import Evaluator, EvaluatorContext
from ragas import evaluate as ragas_evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)


@dataclass
class RAGASFaithfulnessEvaluator(Evaluator):
    """Pydantic Evals wrapper for RAGAS Faithfulness metric.

    Faithfulness measures whether the answer is grounded in the
    retrieved context. High faithfulness = answer only uses info
    from the provided context.
    """

    async def evaluate(self, ctx: EvaluatorContext) -> float:
        """Evaluate faithfulness of the response.

        Args:
            ctx: Evaluator context with inputs and outputs

        Returns:
            Faithfulness score (0.0 - 1.0)
        """
        output = ctx.output  # {"answer": str, "contexts": list[str]}

        sample = SingleTurnSample(
            user_input=ctx.inputs,
            response=output["answer"],
            retrieved_contexts=output["contexts"],
        )

        dataset = EvaluationDataset(samples=[sample])
        results = ragas_evaluate(dataset=dataset, metrics=[Faithfulness()])

        return results.to_pandas()["faithfulness"].iloc[0]


@dataclass
class RAGASContextPrecisionEvaluator(Evaluator):
    """Pydantic Evals wrapper for RAGAS Context Precision metric.

    Context Precision measures whether the retrieved documents are
    relevant to the question. High precision = most retrieved docs
    are useful for answering.
    """

    async def evaluate(self, ctx: EvaluatorContext) -> float:
        """Evaluate context precision.

        Args:
            ctx: Evaluator context with inputs and outputs

        Returns:
            Context precision score (0.0 - 1.0)
        """
        output = ctx.output

        sample = SingleTurnSample(
            user_input=ctx.inputs,
            response=output["answer"],
            retrieved_contexts=output["contexts"],
            reference=ctx.expected_output,  # Needed for precision
        )

        dataset = EvaluationDataset(samples=[sample])
        results = ragas_evaluate(dataset=dataset, metrics=[ContextPrecision()])

        return results.to_pandas()["context_precision"].iloc[0]


@dataclass
class RAGASContextRecallEvaluator(Evaluator):
    """Pydantic Evals wrapper for RAGAS Context Recall metric.

    Context Recall measures whether all information needed to answer
    the question was retrieved. High recall = we got all relevant docs.
    """

    async def evaluate(self, ctx: EvaluatorContext) -> float:
        """Evaluate context recall.

        Args:
            ctx: Evaluator context with inputs and outputs

        Returns:
            Context recall score (0.0 - 1.0)
        """
        output = ctx.output

        sample = SingleTurnSample(
            user_input=ctx.inputs,
            response=output["answer"],
            retrieved_contexts=output["contexts"],
            reference=ctx.expected_output,
        )

        dataset = EvaluationDataset(samples=[sample])
        results = ragas_evaluate(dataset=dataset, metrics=[ContextRecall()])

        return results.to_pandas()["context_recall"].iloc[0]


@dataclass
class RAGASAnswerRelevancyEvaluator(Evaluator):
    """Pydantic Evals wrapper for RAGAS Answer Relevancy metric.

    Answer Relevancy measures whether the answer addresses the
    question asked. High relevancy = answer is on-topic.
    """

    async def evaluate(self, ctx: EvaluatorContext) -> float:
        """Evaluate answer relevancy.

        Args:
            ctx: Evaluator context with inputs and outputs

        Returns:
            Answer relevancy score (0.0 - 1.0)
        """
        output = ctx.output

        sample = SingleTurnSample(
            user_input=ctx.inputs,
            response=output["answer"],
            retrieved_contexts=output["contexts"],
        )

        dataset = EvaluationDataset(samples=[sample])
        results = ragas_evaluate(dataset=dataset, metrics=[AnswerRelevancy()])

        return results.to_pandas()["answer_relevancy"].iloc[0]


# Combined evaluator for comprehensive evaluation
@dataclass
class RAGASCombinedEvaluator(Evaluator):
    """Combined evaluator running all RAGAS metrics."""

    async def evaluate(self, ctx: EvaluatorContext) -> dict[str, float]:
        """Run all RAGAS metrics and return combined results.

        Args:
            ctx: Evaluator context

        Returns:
            Dictionary of metric name -> score
        """
        output = ctx.output

        sample = SingleTurnSample(
            user_input=ctx.inputs,
            response=output["answer"],
            retrieved_contexts=output["contexts"],
            reference=ctx.expected_output,
        )

        dataset = EvaluationDataset(samples=[sample])

        results = ragas_evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                AnswerRelevancy(),
                ContextPrecision(),
                ContextRecall(),
            ],
        )

        df = results.to_pandas()
        return {
            "faithfulness": df["faithfulness"].iloc[0],
            "answer_relevancy": df["answer_relevancy"].iloc[0],
            "context_precision": df["context_precision"].iloc[0],
            "context_recall": df["context_recall"].iloc[0],
        }
