"""Evaluation dataset with synthetic test cases.

CRITICAL: These test cases are SYNTHETIC and do NOT use questions from REPORT.md.
Using REPORT.md questions would constitute data leakage.
"""

from pydantic_evals import Case

# Synthetic test cases - NOT from REPORT.md
# These cover similar query types but use different entities/questions
EVAL_CASES = [
    # Simple entity lookup
    Case(
        name="entity_lookup_product",
        inputs="What programming languages does MonoCore use?",
        expected_output="Python, JavaScript",
        metadata={"type": "simple", "source": "product_spec.md"},
    ),
    # Relationship traversal (similar pattern but different entity)
    Case(
        name="relationship_traversal",
        inputs="Who does Bob Smith report to?",
        expected_output="Karen Miller",
        metadata={"type": "multi_hop", "source": "team_directory.csv"},
    ),
    # Table aggregation (different question than REPORT.md)
    Case(
        name="table_aggregation_company",
        inputs="What is CircuitHive's total sales figure?",
        expected_output="28,699,450",
        metadata={"type": "tabular", "source": "competitor_analysis.csv"},
    ),
    # Simple definition
    Case(
        name="definition_query",
        inputs="What is NexusTech Solutions?",
        expected_output="A technology company",
        metadata={"type": "simple", "source": "product_spec.md"},
    ),
    # Multi-hop with role
    Case(
        name="multi_hop_role",
        inputs="What department does the Data Science team belong to?",
        expected_output="Engineering",
        metadata={"type": "multi_hop", "source": "team_directory.csv"},
    ),
    # Table comparison (different from REPORT.md question)
    Case(
        name="table_comparison",
        inputs="Which company has the highest employee count?",
        expected_output="TechGiant Corp",
        metadata={"type": "tabular", "source": "competitor_analysis.csv"},
    ),
]

# Categories for evaluation reporting
EVAL_CATEGORIES = {
    "simple": "Simple entity lookup or definition questions",
    "multi_hop": "Questions requiring relationship traversal",
    "tabular": "Questions requiring table queries",
    "visual": "Questions about images/charts",
    "memory": "Questions about conversation history",
}
