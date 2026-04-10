"""Prefect orchestration module for the Finance Intelligence Platform.

Defines Prefect tasks and a flow that wire together the ingestion and
transformation pipeline stages into a single, observable, retriable run.
"""

import pandas as pd
from prefect import flow, task

from pipeline.ingestion import run_ingestion
from pipeline.transformation import run_transformation
from utils.logger import get_logger

logger = get_logger(__name__)


@task(name="Data Ingestion", retries=3, retry_delay_seconds=30)
def ingest_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prefect task that executes the full data ingestion stage.

    Wraps :func:`pipeline.ingestion.run_ingestion` as a Prefect task.
    Prefect will automatically retry this task up to 3 times with a
    30-second delay between attempts to handle transient API failures
    (e.g. FRED rate limits, Yahoo Finance timeouts).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A two-element tuple:
            - **macro_df** — long-format macroeconomic indicator data.
            - **etf_df**   — long-format ETF OHLCV price data.

    Raises:
        Exception: Any unhandled exception from ``run_ingestion`` after
            all retry attempts are exhausted will propagate to the flow.

    Example:
        >>> macro_df, etf_df = ingest_data()
        >>> print(macro_df.shape, etf_df.shape)
        (N, 6) (M, 8)
    """
    logger.info("Task 'Data Ingestion' started.")
    macro_df, etf_df = run_ingestion()
    logger.info(
        "Task 'Data Ingestion' complete. "
        "Macro rows: %d | ETF rows: %d.",
        len(macro_df),
        len(etf_df),
    )
    return macro_df, etf_df


@task(name="Transform and Load")
def transform_and_load(macro_df: pd.DataFrame, etf_df: pd.DataFrame) -> None:
    """Prefect task that cleans ingested data and loads it into DuckDB.

    Wraps :func:`pipeline.transformation.run_transformation` as a Prefect
    task. Receives the raw DataFrames produced by :func:`ingest_data`,
    cleans them, and persists them to the configured DuckDB database.

    Args:
        macro_df (pd.DataFrame): Raw macro indicators DataFrame as
            returned by :func:`ingest_data`.
        etf_df (pd.DataFrame): Raw ETF prices DataFrame as returned by
            :func:`ingest_data`.

    Returns:
        None

    Raises:
        Exception: Any unhandled exception from ``run_transformation``
            will propagate to the flow and mark the run as failed.

    Example:
        >>> transform_and_load(macro_df, etf_df)
        # Logs: "Task 'Transform and Load' complete."
    """
    logger.info("Task 'Transform and Load' started.")
    run_transformation(macro_df, etf_df)
    logger.info("Task 'Transform and Load' complete.")


@flow(name="Finance Intelligence Pipeline")
def run_pipeline() -> None:
    """Prefect flow that orchestrates the end-to-end data pipeline.

    Executes the two pipeline stages in sequence:
    1. :func:`ingest_data`   — fetch data from FRED and Yahoo Finance.
    2. :func:`transform_and_load` — clean and persist data to DuckDB.

    Any exception raised by a task is caught, logged at ERROR level, and
    re-raised so that Prefect marks the flow run as ``Failed`` and the
    exit code is non-zero.

    Returns:
        None

    Raises:
        Exception: Re-raises any task-level exception after logging it,
            allowing Prefect to record the flow run as failed.

    Example:
        >>> run_pipeline()
        # Full pipeline executes; results stored in data/processed/finance.db
    """
    logger.info("=== Finance Intelligence Pipeline flow started ===")

    try:
        macro_df, etf_df = ingest_data()
        transform_and_load(macro_df, etf_df)
        logger.info("=== Finance Intelligence Pipeline flow complete ===")

    except Exception as exc:
        logger.error(
            "Pipeline flow encountered an error: %s", exc, exc_info=True
        )
        raise


if __name__ == "__main__":
    run_pipeline()
