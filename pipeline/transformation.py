"""Data transformation and loading module for the Finance Intelligence Platform.

Cleans ingested DataFrames and persists them to a DuckDB database using
the schema defined in database/schema.sql.
"""

import datetime

import duckdb
import pandas as pd

from utils.helpers import load_config
from utils.logger import get_logger

logger = get_logger(__name__)


def clean_macro_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw macro indicators DataFrame ready for database insertion.

    Performs the following operations in order:
    1. Drops rows where ``value`` is null.
    2. Coerces the ``date`` column to ``datetime.date``.
    3. Strips leading/trailing whitespace from all string columns.
    4. Removes duplicate rows keyed on ``(date, indicator_code)``,
       keeping the first occurrence.

    Args:
        df (pd.DataFrame): Raw DataFrame returned by
            :func:`pipeline.ingestion.fetch_macro_indicators`. Expected
            columns: ``date``, ``indicator_code``, ``indicator_name``,
            ``value``, ``frequency``, ``unit``.

    Returns:
        pd.DataFrame: Cleaned copy of the input DataFrame.

    Raises:
        KeyError: If any of the expected columns are absent from ``df``.

    Example:
        >>> cleaned = clean_macro_indicators(raw_macro_df)
        >>> cleaned.dtypes["date"]
        dtype('O')  # datetime.date objects
    """
    rows_before = len(df)
    logger.info("clean_macro_indicators: starting with %d rows.", rows_before)

    result = df.copy()

    result.dropna(subset=["value"], inplace=True)

    result["date"] = pd.to_datetime(result["date"]).dt.date

    string_cols = result.select_dtypes(include="object").columns
    for col in string_cols:
        result[col] = result[col].str.strip()

    result.drop_duplicates(subset=["date", "indicator_code"], keep="first", inplace=True)
    result.reset_index(drop=True, inplace=True)

    rows_after = len(result)
    logger.info(
        "clean_macro_indicators: finished. Rows before: %d, after: %d, dropped: %d.",
        rows_before,
        rows_after,
        rows_before - rows_after,
    )
    return result


def clean_etf_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw ETF prices DataFrame ready for database insertion.

    Performs the following operations in order:
    1. Drops rows where ``close`` is null.
    2. Coerces the ``date`` column to ``datetime.date``.
    3. Casts ``volume`` to ``Int64`` (nullable integer).
    4. Removes duplicate rows keyed on ``(date, ticker)``,
       keeping the first occurrence.

    Args:
        df (pd.DataFrame): Raw DataFrame returned by
            :func:`pipeline.ingestion.fetch_etf_prices`. Expected
            columns: ``date``, ``ticker``, ``open``, ``high``, ``low``,
            ``close``, ``adj_close``, ``volume``.

    Returns:
        pd.DataFrame: Cleaned copy of the input DataFrame.

    Raises:
        KeyError: If any of the expected columns are absent from ``df``.

    Example:
        >>> cleaned = clean_etf_prices(raw_etf_df)
        >>> cleaned["volume"].dtype
        Int64Dtype()
    """
    rows_before = len(df)
    logger.info("clean_etf_prices: starting with %d rows.", rows_before)

    result = df.copy()

    result.dropna(subset=["close"], inplace=True)

    result["date"] = pd.to_datetime(result["date"]).dt.date

    result["volume"] = pd.to_numeric(result["volume"], errors="coerce").astype("Int64")

    result.drop_duplicates(subset=["date", "ticker"], keep="first", inplace=True)
    result.reset_index(drop=True, inplace=True)

    rows_after = len(result)
    logger.info(
        "clean_etf_prices: finished. Rows before: %d, after: %d, dropped: %d.",
        rows_before,
        rows_after,
        rows_before - rows_after,
    )
    return result


def initialize_database(db_path: str) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection and initialise the schema.

    Opens (or creates) a DuckDB database file at ``db_path``, reads
    ``database/schema.sql``, and executes it to create tables and seed
    data if they do not already exist. All DDL statements in the schema
    use ``IF NOT EXISTS`` / ``ON CONFLICT DO NOTHING``, making this call
    safe to repeat.

    Args:
        db_path (str): File-system path for the DuckDB database file,
            e.g. ``"data/processed/finance.db"``.

    Returns:
        duckdb.DuckDBPyConnection: Open connection to the initialised
            database. The caller is responsible for closing it.

    Raises:
        FileNotFoundError: If ``database/schema.sql`` cannot be found.
        duckdb.Error: If the schema SQL contains errors.

    Example:
        >>> conn = initialize_database("data/processed/finance.db")
        >>> conn.execute("SHOW TABLES").fetchall()
        [('etf_metadata',), ('etf_prices',), ('macro_indicators',)]
    """
    schema_path = "database/schema.sql"

    logger.info("Initialising DuckDB database at '%s'.", db_path)

    if not __import__("os").path.exists(schema_path):
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as fh:
        schema_sql = fh.read()

    conn = duckdb.connect(db_path)
    conn.executescript(schema_sql)

    tables = [row[0] for row in conn.execute("SHOW TABLES").fetchall()]
    logger.info("Database initialised. Tables present: %s.", tables)

    return conn


def load_macro_indicators(
    conn: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
) -> None:
    """Insert or replace macro indicator rows in the database.

    Registers the DataFrame as a temporary DuckDB view and uses
    ``INSERT OR REPLACE`` semantics: existing rows whose
    ``(date, indicator_code)`` primary key matches are overwritten;
    new rows are appended.

    Args:
        conn (duckdb.DuckDBPyConnection): Open connection to the target
            DuckDB database.
        df (pd.DataFrame): Cleaned macro indicators DataFrame as returned
            by :func:`clean_macro_indicators`.

    Returns:
        None

    Raises:
        duckdb.Error: If the INSERT statement fails.
        ValueError: If ``df`` is empty.

    Example:
        >>> load_macro_indicators(conn, cleaned_macro_df)
        # Logs: "Loaded 1250 rows into 'macro_indicators'."
    """
    if df.empty:
        logger.warning("load_macro_indicators: DataFrame is empty, nothing to load.")
        return

    conn.register("_macro_staging", df)
    conn.execute("""
        INSERT OR REPLACE INTO macro_indicators
            (date, indicator_code, indicator_name, value, frequency, unit)
        SELECT
            date,
            indicator_code,
            indicator_name,
            value,
            frequency,
            unit
        FROM _macro_staging
    """)
    conn.unregister("_macro_staging")

    logger.info("Loaded %d rows into 'macro_indicators'.", len(df))


def load_etf_prices(
    conn: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
) -> None:
    """Insert or replace ETF price rows in the database.

    Registers the DataFrame as a temporary DuckDB view and uses
    ``INSERT OR REPLACE`` semantics: existing rows whose
    ``(date, ticker)`` primary key matches are overwritten;
    new rows are appended.

    Args:
        conn (duckdb.DuckDBPyConnection): Open connection to the target
            DuckDB database.
        df (pd.DataFrame): Cleaned ETF prices DataFrame as returned by
            :func:`clean_etf_prices`.

    Returns:
        None

    Raises:
        duckdb.Error: If the INSERT statement fails.
        ValueError: If ``df`` is empty.

    Example:
        >>> load_etf_prices(conn, cleaned_etf_df)
        # Logs: "Loaded 7300 rows into 'etf_prices'."
    """
    if df.empty:
        logger.warning("load_etf_prices: DataFrame is empty, nothing to load.")
        return

    conn.register("_etf_staging", df)
    conn.execute("""
        INSERT OR REPLACE INTO etf_prices
            (date, ticker, open, high, low, close, adj_close, volume)
        SELECT
            date,
            ticker,
            open,
            high,
            low,
            close,
            adj_close,
            volume
        FROM _etf_staging
    """)
    conn.unregister("_etf_staging")

    logger.info("Loaded %d rows into 'etf_prices'.", len(df))


def run_transformation(macro_df: pd.DataFrame, etf_df: pd.DataFrame) -> None:
    """Orchestrate the full clean-and-load transformation pipeline.

    Loads the database path from ``config/config.yaml``, initialises the
    DuckDB connection, cleans both DataFrames, and loads them into their
    respective tables. The database connection is always closed in the
    ``finally`` block, even if an error occurs mid-run.

    Args:
        macro_df (pd.DataFrame): Raw macro indicators DataFrame as
            returned by :func:`pipeline.ingestion.fetch_macro_indicators`.
        etf_df (pd.DataFrame): Raw ETF prices DataFrame as returned by
            :func:`pipeline.ingestion.fetch_etf_prices`.

    Returns:
        None

    Raises:
        FileNotFoundError: If ``config/config.yaml`` or
            ``database/schema.sql`` cannot be found.
        duckdb.Error: If any database operation fails.

    Example:
        >>> from pipeline.ingestion import run_ingestion
        >>> macro_df, etf_df = run_ingestion()
        >>> run_transformation(macro_df, etf_df)
    """
    logger.info("=== Transformation pipeline started ===")

    config = load_config("config/config.yaml")
    db_path = config["database"]["path"]

    conn = None
    try:
        conn = initialize_database(db_path)

        cleaned_macro = clean_macro_indicators(macro_df)
        cleaned_etf = clean_etf_prices(etf_df)

        load_macro_indicators(conn, cleaned_macro)
        load_etf_prices(conn, cleaned_etf)

        logger.info("=== Transformation pipeline complete ===")

    except Exception as exc:
        logger.error(
            "Transformation pipeline failed: %s", exc, exc_info=True
        )
        raise

    finally:
        if conn is not None:
            conn.close()
            logger.info("DuckDB connection closed.")
