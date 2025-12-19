"""Table processor for enriching tables with LLM-generated metadata."""

import json
import logging
from pathlib import Path

import pandas as pd
from pydantic import BaseModel
from pydantic_ai import Agent

from ..config import ModelConfig, get_config
from ..dependencies import create_json_agent, create_text_agent

logger = logging.getLogger(__name__)

# Lazy-initialized agents
_text_agent: Agent | None = None
_json_agent: Agent | None = None


def _get_text_agent(config: ModelConfig | None = None) -> Agent:
    """Get or create the text agent."""
    global _text_agent
    if _text_agent is None:
        _text_agent = create_text_agent(config or get_config())
    return _text_agent


def _get_json_agent(config: ModelConfig | None = None) -> Agent:
    """Get or create the JSON agent."""
    global _json_agent
    if _json_agent is None:
        _json_agent = create_json_agent(config or get_config())
    return _json_agent


class ColumnSchema(BaseModel):
    """Schema for a table column."""

    name: str
    dtype: str  # "string" | "integer" | "float" | "date" | "boolean"
    description: str  # LLM-generated description


class TableMetadata(BaseModel):
    """Enriched table metadata with LLM-generated summaries."""

    name: str
    source_file: str
    columns: list[ColumnSchema]
    row_count: int
    data_json: str  # JSON string of table data
    summary: str  # LLM-generated summary


class TableProcessor:
    """Process and enrich tables with LLM-generated metadata.

    Converts raw table data to enriched JSON format with:
    - Column type inference
    - Column description generation
    - Table summary generation
    """

    def __init__(self, config: ModelConfig):
        """Initialize table processor.

        Args:
            config: Model configuration
        """
        self.config = config
        self.text_agent = _get_text_agent(config)
        self.json_agent = _get_json_agent(config)

    async def process_table(
        self,
        table_data: list[dict],
        source_file: str,
    ) -> TableMetadata:
        """Process and enrich a table.

        Args:
            table_data: List of row dictionaries
            source_file: Name of source file

        Returns:
            Enriched TableMetadata
        """
        if not table_data:
            raise ValueError("Empty table data")

        # Convert to DataFrame for analysis
        df = pd.DataFrame(table_data)

        # Infer column types
        columns = self._infer_column_schemas(df)

        # Generate column descriptions via LLM
        columns = await self._generate_column_descriptions(
            columns, df, source_file
        )

        # Generate table summary via LLM
        summary = await self._generate_table_summary(columns, df, source_file)

        return TableMetadata(
            name=Path(source_file).stem,
            source_file=source_file,
            columns=columns,
            row_count=len(df),
            data_json=df.to_json(orient="records"),
            summary=summary,
        )

    def _infer_column_schemas(self, df: pd.DataFrame) -> list[ColumnSchema]:
        """Infer column types from DataFrame.

        Args:
            df: pandas DataFrame

        Returns:
            List of ColumnSchema with inferred types
        """
        schemas = []

        for col in df.columns:
            dtype = str(df[col].dtype)

            # Map pandas dtype to simple type
            if "int" in dtype:
                simple_type = "integer"
            elif "float" in dtype:
                simple_type = "float"
            elif "bool" in dtype:
                simple_type = "boolean"
            elif "datetime" in dtype:
                simple_type = "date"
            else:
                simple_type = "string"

            schemas.append(
                ColumnSchema(
                    name=col,
                    dtype=simple_type,
                    description="",  # Will be filled by LLM
                )
            )

        return schemas

    async def _generate_column_descriptions(
        self,
        columns: list[ColumnSchema],
        df: pd.DataFrame,
        source_file: str,
    ) -> list[ColumnSchema]:
        """Generate LLM descriptions for columns.

        Args:
            columns: Column schemas to enrich
            df: DataFrame for context
            source_file: Source file name

        Returns:
            Column schemas with descriptions
        """
        prompt = f"""Analyze this table from {source_file} and provide a brief description for each column.

Columns: {[c.name for c in columns]}
Column types: {[(c.name, c.dtype) for c in columns]}
Sample rows (first 3):
{df.head(3).to_string()}

Respond in JSON format:
{{"columns": [{{"name": "column_name", "description": "brief description"}}]}}
"""

        agent_result = await self.json_agent.run(prompt)
        response = agent_result.output

        try:
            parsed = json.loads(response)
            descriptions = {
                c["name"]: c["description"] for c in parsed.get("columns", [])
            }

            # Update column descriptions
            for col in columns:
                if col.name in descriptions:
                    col.description = descriptions[col.name]

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse column descriptions: {e}")

        return columns

    async def _generate_table_summary(
        self,
        columns: list[ColumnSchema],
        df: pd.DataFrame,
        source_file: str,
    ) -> str:
        """Generate LLM summary of the table.

        Args:
            columns: Column schemas
            df: DataFrame
            source_file: Source file name

        Returns:
            Table summary string
        """
        prompt = f"""Summarize this table in 2-3 sentences. Include:
- What data it contains
- Key columns and their purpose
- Notable patterns or value ranges

Table: {source_file}
Columns: {[(c.name, c.dtype, c.description) for c in columns]}
Row count: {len(df)}
Sample data (first 5 rows):
{df.head(5).to_string()}

Provide only the summary, no preamble."""

        result = await self.text_agent.run(prompt)
        return result.output


async def process_csv_file(
    file_path: str | Path,
    config: ModelConfig | None = None,
) -> TableMetadata:
    """Convenience function to process a CSV file directly.

    Args:
        file_path: Path to CSV file
        config: Model configuration (uses default if not provided)

    Returns:
        Enriched TableMetadata
    """
    if config is None:
        config = get_config()
    file_path = Path(file_path)
    df = pd.read_csv(file_path)
    table_data = df.to_dict(orient="records")

    processor = TableProcessor(config)
    return await processor.process_table(table_data, file_path.name)
