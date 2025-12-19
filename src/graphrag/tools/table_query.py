"""Table query tool using natural language to pandas conversion."""

import json
import logging

import logfire
import pandas as pd
from pydantic_ai import Agent, RunContext

from ..config import get_config
from ..dependencies import GraphRAGDependencies, create_text_agent

logger = logging.getLogger(__name__)

# Lazy-initialized text agent
_text_agent: Agent | None = None


def _get_text_agent() -> Agent:
    """Get or create the text agent."""
    global _text_agent
    if _text_agent is None:
        _text_agent = create_text_agent(get_config())
    return _text_agent


async def table_query(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    table_name: str,
) -> str:
    """Query structured table data using natural language.

    This tool converts natural language questions to pandas operations,
    executes them safely, and returns formatted results.

    Args:
        ctx: Run context with dependencies
        query: Natural language question about the table
        table_name: Name of the table to query (from graph metadata)

    Returns:
        Query results as formatted text
    """
    with logfire.span("table_query", query=query, table=table_name):
        # Load table if not cached
        if table_name not in ctx.deps.table_cache:
            df = await _load_table_from_neo4j(ctx, table_name)
            if df is None:
                return f"Table '{table_name}' not found in the knowledge graph."
            ctx.deps.table_cache[table_name] = df
        else:
            df = ctx.deps.table_cache[table_name]

        # Generate pandas code from natural language
        pandas_code = await _generate_pandas_code(
            ctx=ctx,
            query=query,
            table_name=table_name,
            df=df,
        )

        # Execute safely
        try:
            # Create execution environment with df and pd available
            local_vars = {"df": df, "pd": pd}

            # Use exec() for multi-line code support
            # Include safe builtins that pandas code commonly needs
            safe_builtins = {
                "float": float,
                "int": int,
                "str": str,
                "len": len,
                "sum": sum,
                "min": min,
                "max": max,
                "range": range,
                "list": list,
                "dict": dict,
                "tuple": tuple,
                "bool": bool,
                "abs": abs,
                "round": round,
                "sorted": sorted,
                "enumerate": enumerate,
                "zip": zip,
                "True": True,
                "False": False,
                "None": None,
            }
            exec(pandas_code, {"pd": pd, "__builtins__": safe_builtins}, local_vars)

            # Get result - LLM should assign to 'result' variable
            if "result" in local_vars:
                result = local_vars["result"]
            else:
                # Fallback: get last assigned variable (excluding df, pd)
                new_vars = [k for k in local_vars if k not in ("df", "pd")]
                result = local_vars[new_vars[-1]] if new_vars else local_vars["df"]

            # Format result based on type
            if isinstance(result, pd.DataFrame):
                return f"Query result from {table_name}:\n{result.to_string()}"
            elif isinstance(result, pd.Series):
                return f"Query result from {table_name}:\n{result.to_string()}"
            else:
                return f"Query result from {table_name}: {result}"

        except Exception as e:
            logger.warning(f"Pandas execution failed: {e}")
            return (
                f"Query execution failed: {e}\n"
                f"Table columns: {df.columns.tolist()}\n"
                f"Generated code: {pandas_code}"
            )


async def _load_table_from_neo4j(
    ctx: RunContext[GraphRAGDependencies],
    table_name: str,
) -> pd.DataFrame | None:
    """Load table data from Neo4j.

    Args:
        ctx: Run context
        table_name: Table name to load

    Returns:
        DataFrame or None if not found
    """
    query = """
    MATCH (t:Table)
    WHERE t.name = $name OR t.name CONTAINS $name
    RETURN t.data_json, t.columns_json, t.name
    LIMIT 1
    """

    async with ctx.deps.neo4j_driver.session() as session:
        result = await session.run(query, name=table_name)
        record = await result.single()

    if not record:
        return None

    # Parse JSON data
    data = json.loads(record["t.data_json"])
    return pd.DataFrame(data)


async def _generate_pandas_code(
    ctx: RunContext[GraphRAGDependencies],
    query: str,
    table_name: str,
    df: pd.DataFrame,
) -> str:
    """Generate pandas code from natural language query.

    Args:
        ctx: Run context
        query: Natural language question
        table_name: Table name
        df: DataFrame for schema info

    Returns:
        Pandas code string
    """
    with logfire.span("generate_pandas_code", query=query, table_name=table_name):
        # Build column info
        column_info = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            sample = df[col].head(3).tolist()
            column_info.append(f"  - {col} ({dtype}): sample values {sample}")

        prompt = f"""Convert this question to a pandas query expression.

Question: {query}

Table: {table_name}
Columns:
{chr(10).join(column_info)}

Row count: {len(df)}

Rules:
1. Return ONLY the pandas code, no explanation
2. Use df.query() or df[condition] syntax for filtering
3. Use .groupby().agg() for aggregations
4. Use .sum(), .mean(), .min(), .max() for calculations
5. The DataFrame is already loaded as 'df'
6. IMPORTANT: Assign your final answer to a variable called 'result'

Examples:
- "How many rows?" -> result = len(df)
- "Total sales" -> result = df['sales'].sum()
- "Average by region" -> result = df.groupby('region')['value'].mean()
- "Rows where sales > 1000" -> result = df[df['sales'] > 1000]
- "Which has lowest X?" -> result = df.loc[df['X'].idxmin()]

Return only the code:"""

        text_agent = _get_text_agent()
        result = await text_agent.run(prompt)
        response = result.output

        # Clean up response - remove markdown code blocks if present
        code = response.strip()
        if code.startswith("```"):
            code = code.split("\n", 1)[1]  # Remove first line
        if code.endswith("```"):
            code = code.rsplit("\n", 1)[0]  # Remove last line
        if code.startswith("python"):
            code = code[6:].strip()

        logfire.info("Generated pandas code", pandas_code=code)
        return code


async def list_tables(
    ctx: RunContext[GraphRAGDependencies],
) -> str:
    """List all available tables in the knowledge graph.

    Args:
        ctx: Run context

    Returns:
        List of table names with summaries
    """
    query = """
    MATCH (t:Table)
    RETURN t.name, t.summary, t.row_count, t.source_document
    """

    async with ctx.deps.neo4j_driver.session() as session:
        result = await session.run(query)
        records = await result.data()

    if not records:
        return "No tables found in the knowledge graph."

    formatted = ["Available tables:"]
    for r in records:
        formatted.append(
            f"\n- {r['t.name']} ({r['t.row_count']} rows)\n"
            f"  Source: {r['t.source_document']}\n"
            f"  Summary: {r['t.summary']}"
        )

    return "\n".join(formatted)
