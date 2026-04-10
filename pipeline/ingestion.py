"""Data ingestion module for the Finance Intelligence Platform.

Fetches macroeconomic indicator data from the FRED API and sector ETF
price data from Yahoo Finance, returning both as tidy pandas DataFrames.
"""

import pandas as pd
import yfinance as yf
from fredapi import Fred

from utils.helpers import load_config, load_env_variables
from utils.logger import get_logger

logger = get_logger(__name__)


def fetch_macro_indicators(
    fred_client: Fred,
    indicators: dict,
    start_date: str,
) -> pd.DataFrame:
    """Fetch macroeconomic time-series data from the FRED API.

    Iterates over each indicator in ``indicators``, fetches the series
    starting from ``start_date``, and combines the results into a single
    DataFrame in long (tidy) format. If an individual indicator fails to
    fetch, the error is logged and the loop continues with the remaining
    indicators.

    Args:
        fred_client (Fred): An authenticated ``fredapi.Fred`` instance.
        indicators (dict): Mapping of FRED series codes to metadata dicts.
            Each metadata dict must contain:
            - ``name`` (str): Human-readable indicator name.
            - ``frequency`` (str): Reporting frequency, e.g. ``"monthly"``.
            - ``unit`` (str): Unit of measurement, e.g. ``"percent"``.
        start_date (str): Earliest date to fetch data for, in
            ``YYYY-MM-DD`` format.

    Returns:
        pd.DataFrame: Long-format DataFrame with columns:
            ``date``, ``indicator_code``, ``indicator_name``,
            ``value``, ``frequency``, ``unit``.
            Returns an empty DataFrame with those columns if every
            indicator fetch fails.

    Raises:
        TypeError: If ``fred_client`` is not a ``Fred`` instance or
            ``indicators`` is not a dict.

    Example:
        >>> from fredapi import Fred
        >>> client = Fred(api_key="your_key")
        >>> indicators = {
        ...     "CPIAUCSL": {
        ...         "name": "Consumer Price Index",
        ...         "frequency": "monthly",
        ...         "unit": "index_1982_84_100",
        ...     }
        ... }
        >>> df = fetch_macro_indicators(client, indicators, "2010-01-01")
        >>> df.columns.tolist()
        ['date', 'indicator_code', 'indicator_name', 'value', 'frequency', 'unit']
    """
    empty_columns = [
        "date", "indicator_code", "indicator_name", "value", "frequency", "unit"
    ]
    records = []

    for code, meta in indicators.items():
        try:
            logger.info("Fetching FRED indicator: %s (%s).", code, meta["name"])
            series = fred_client.get_series(code, observation_start=start_date)

            indicator_df = series.reset_index()
            indicator_df.columns = ["date", "value"]
            indicator_df["indicator_code"] = code
            indicator_df["indicator_name"] = meta["name"]
            indicator_df["frequency"] = meta["frequency"]
            indicator_df["unit"] = meta["unit"]

            records.append(indicator_df)
            logger.info(
                "Fetched %d rows for indicator '%s'.", len(indicator_df), code
            )

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Failed to fetch indicator '%s': %s", code, exc, exc_info=True
            )
            continue

    if not records:
        logger.warning("No macro indicator data was fetched.")
        return pd.DataFrame(columns=empty_columns)

    result = pd.concat(records, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"]).dt.date
    result = result[empty_columns]

    logger.info(
        "Macro indicators fetch complete. Total rows: %d, indicators: %d.",
        len(result),
        result["indicator_code"].nunique(),
    )
    return result


def fetch_etf_prices(tickers: list, start_date: str) -> pd.DataFrame:
    """Fetch daily OHLCV price data for a list of ETF tickers from Yahoo Finance.

    Downloads all tickers in a single ``yfinance.download`` call for
    efficiency, then reshapes the result into a long-format DataFrame
    with one row per (date, ticker) pair.

    Args:
        tickers (list): List of ETF ticker symbols, e.g. ``["XLF", "XLE"]``.
        start_date (str): Earliest date to fetch data for, in
            ``YYYY-MM-DD`` format.

    Returns:
        pd.DataFrame: Long-format DataFrame with columns:
            ``date``, ``ticker``, ``open``, ``high``, ``low``,
            ``close``, ``adj_close``, ``volume``.
            Returns an empty DataFrame with those columns if the
            download fails.

    Raises:
        ValueError: If ``tickers`` is an empty list.

    Example:
        >>> df = fetch_etf_prices(["XLF", "XLK"], "2020-01-01")
        >>> df.columns.tolist()
        ['date', 'ticker', 'open', 'high', 'low', 'close', 'adj_close', 'volume']
        >>> df["ticker"].unique()
        array(['XLF', 'XLK'], dtype=object)
    """
    empty_columns = [
        "date", "ticker", "open", "high", "low", "close", "adj_close", "volume"
    ]

    if not tickers:
        raise ValueError("'tickers' must not be empty.")

    logger.info(
        "Fetching ETF price data for %d tickers: %s.", len(tickers), tickers
    )

    try:
        raw = yf.download(
            tickers=tickers,
            start=start_date,
            auto_adjust=False,
            progress=False,
            threads=True,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("yfinance download failed: %s", exc, exc_info=True)
        return pd.DataFrame(columns=empty_columns)

    if raw.empty:
        logger.warning("yfinance returned no data for tickers: %s.", tickers)
        return pd.DataFrame(columns=empty_columns)

    # yfinance returns a MultiIndex column when multiple tickers are requested.
    # Normalise to a flat long-format DataFrame regardless of ticker count.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns.names = ["field", "ticker"]
        long = raw.stack(level="ticker", future_stack=True).reset_index()
    else:
        # Single ticker — add the ticker column manually
        long = raw.reset_index()
        long["ticker"] = tickers[0]

    long.columns = [col.lower().replace(" ", "_") for col in long.columns]

    column_map = {
        "adj close": "adj_close",
        "adj_close": "adj_close",
    }
    long.rename(columns=column_map, inplace=True)

    long["date"] = pd.to_datetime(long["date"]).dt.date

    result = long[empty_columns].copy()
    result.dropna(subset=["close"], inplace=True)
    result.reset_index(drop=True, inplace=True)

    logger.info(
        "ETF price fetch complete. Total rows: %d, tickers: %d.",
        len(result),
        result["ticker"].nunique(),
    )
    return result


def run_ingestion() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orchestrate a full ingestion run for macro indicators and ETF prices.

    Loads configuration from ``config/config.yaml`` and environment
    variables from ``.env``, initialises the FRED API client, then
    calls :func:`fetch_macro_indicators` and :func:`fetch_etf_prices`.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: A two-element tuple:
            - **macro_df** — long-format macroeconomic indicator data.
            - **etf_df**   — long-format ETF OHLCV price data.

    Raises:
        FileNotFoundError: If ``config/config.yaml`` cannot be found.
        ValueError: If required environment variables are missing.

    Example:
        >>> macro_df, etf_df = run_ingestion()
        >>> print(macro_df.shape, etf_df.shape)
        (N, 6) (M, 8)
    """
    logger.info("=== Ingestion pipeline started ===")

    config = load_config("config/config.yaml")
    env = load_env_variables()

    data_cfg = config["data"]
    tickers = data_cfg["tickers"]
    indicators = data_cfg["fred_indicators"]
    start_date = data_cfg["start_date"]

    logger.info(
        "Config loaded. Tickers: %s | Indicators: %s | Start date: %s.",
        tickers,
        list(indicators.keys()),
        start_date,
    )

    fred_client = Fred(api_key=env["fred_api_key"])
    logger.info("FRED client initialised.")

    macro_df = fetch_macro_indicators(fred_client, indicators, start_date)
    etf_df = fetch_etf_prices(tickers, start_date)

    logger.info(
        "=== Ingestion pipeline complete. "
        "Macro rows: %d | ETF rows: %d ===",
        len(macro_df),
        len(etf_df),
    )

    return macro_df, etf_df
