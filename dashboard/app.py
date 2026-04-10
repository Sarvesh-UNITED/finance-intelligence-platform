"""Streamlit dashboard for the Finance Intelligence Platform.

Provides three interactive sections:
1. Pipeline Control  — trigger ingestion, transformation, and embedding runs.
2. Analytics         — explore macro indicator and ETF price data with charts.
3. AI Query          — ask natural-language questions answered via RAG.
"""

import datetime

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from ai.embeddings import run_embeddings
from ai.rag import query_rag
from pipeline.orchestration import run_pipeline
from utils.helpers import load_config
from utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit call in the script
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Finance Intelligence Platform",
    page_icon="📈",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def get_db_connection() -> duckdb.DuckDBPyConnection:
    """Return a read-only DuckDB connection to the configured database.

    Loads the database path from ``config/config.yaml`` and opens the
    file in read-only mode so the dashboard cannot accidentally modify
    data that was written by the pipeline.

    Returns:
        duckdb.DuckDBPyConnection: Open read-only connection. The caller
            is responsible for closing it (or using it as a context
            manager).

    Raises:
        FileNotFoundError: If ``config/config.yaml`` cannot be found.
        duckdb.IOException: If the database file does not exist at the
            configured path (i.e. the pipeline has not been run yet).

    Example:
        >>> conn = get_db_connection()
        >>> conn.execute("SHOW TABLES").fetchall()
        [('etf_metadata',), ('etf_prices',), ('macro_indicators',)]
    """
    config = load_config("config/config.yaml")
    db_path = config["database"]["path"]
    return duckdb.connect(db_path, read_only=True)


# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    """Render the Pipeline Control sidebar.

    Displays a button that, when clicked, runs the full ingestion,
    transformation, and embedding pipeline in sequence. Pipeline
    success or failure is surfaced via ``st.success`` / ``st.error``.
    The timestamp of the last successful run is persisted in
    ``st.session_state`` and displayed below the button.

    Returns:
        None
    """
    with st.sidebar:
        st.title("Pipeline Control")
        st.markdown("---")

        if st.button("🔄 Run Full Pipeline", use_container_width=True):
            with st.spinner("Running pipeline — this may take a few minutes..."):
                try:
                    logger.info("Dashboard: full pipeline triggered by user.")
                    macro_df, etf_df = run_pipeline()
                    run_embeddings(macro_df, etf_df)
                    st.session_state["last_pipeline_run"] = datetime.datetime.now()
                    st.success("Pipeline completed successfully.")
                    logger.info("Dashboard: pipeline completed successfully.")
                except Exception as exc:
                    st.error(f"Pipeline failed: {exc}")
                    logger.error("Dashboard: pipeline failed: %s", exc, exc_info=True)

        if "last_pipeline_run" in st.session_state:
            run_time = st.session_state["last_pipeline_run"].strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            st.caption(f"Last run: {run_time}")
        else:
            st.caption("Pipeline has not been run this session.")


def render_macro_tab() -> None:
    """Render the Macro Indicators analytics tab.

    Queries ``macro_indicators`` from DuckDB, provides a multiselect
    filter by indicator code, draws a Plotly line chart of values over
    time (one line per indicator), and shows a summary statistics table
    beneath the chart.

    Displays ``st.warning`` if the table is empty (pipeline not yet run).

    Returns:
        None
    """
    try:
        conn = get_db_connection()
        macro_df = conn.execute(
            "SELECT date, indicator_code, indicator_name, value, unit "
            "FROM macro_indicators ORDER BY date"
        ).df()
        conn.close()
    except Exception as exc:
        st.warning(f"Could not load macro data: {exc}")
        logger.warning("Dashboard: macro query failed: %s", exc)
        return

    if macro_df.empty:
        st.warning("No data found. Please run the pipeline first.")
        return

    macro_df["date"] = pd.to_datetime(macro_df["date"])

    all_indicators = sorted(macro_df["indicator_code"].unique().tolist())
    selected = st.multiselect(
        "Filter by Indicator",
        options=all_indicators,
        default=all_indicators,
        key="macro_multiselect",
    )

    if not selected:
        st.info("Select at least one indicator to display the chart.")
        return

    filtered = macro_df[macro_df["indicator_code"].isin(selected)]

    fig = px.line(
        filtered,
        x="date",
        y="value",
        color="indicator_code",
        labels={"date": "Date", "value": "Value", "indicator_code": "Indicator"},
        title="Macroeconomic Indicators Over Time",
    )
    fig.update_layout(legend_title_text="Indicator", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Summary Statistics")
    summary = (
        filtered.groupby(["indicator_code", "indicator_name", "unit"])["value"]
        .agg(["min", "max", "mean", "std"])
        .round(4)
        .reset_index()
    )
    summary.columns = [
        "Code", "Name", "Unit", "Min", "Max", "Mean", "Std Dev"
    ]
    st.dataframe(summary, use_container_width=True, hide_index=True)


def render_etf_tab() -> None:
    """Render the ETF Prices analytics tab.

    Queries ``etf_prices`` from DuckDB, provides a multiselect filter
    by ticker, draws a Plotly line chart of adjusted close prices over
    time, and shows a Plotly bar chart of daily trading volume beneath.

    Displays ``st.warning`` if the table is empty (pipeline not yet run).

    Returns:
        None
    """
    try:
        conn = get_db_connection()
        etf_df = conn.execute(
            "SELECT date, ticker, open, high, low, close, adj_close, volume "
            "FROM etf_prices ORDER BY date"
        ).df()
        conn.close()
    except Exception as exc:
        st.warning(f"Could not load ETF data: {exc}")
        logger.warning("Dashboard: ETF query failed: %s", exc)
        return

    if etf_df.empty:
        st.warning("No data found. Please run the pipeline first.")
        return

    etf_df["date"] = pd.to_datetime(etf_df["date"])

    all_tickers = sorted(etf_df["ticker"].unique().tolist())
    selected = st.multiselect(
        "Filter by Ticker",
        options=all_tickers,
        default=all_tickers,
        key="etf_multiselect",
    )

    if not selected:
        st.info("Select at least one ticker to display the charts.")
        return

    filtered = etf_df[etf_df["ticker"].isin(selected)]

    price_fig = px.line(
        filtered,
        x="date",
        y="adj_close",
        color="ticker",
        labels={"date": "Date", "adj_close": "Adjusted Close ($)", "ticker": "Ticker"},
        title="ETF Adjusted Close Price Over Time",
    )
    price_fig.update_layout(legend_title_text="Ticker", hovermode="x unified")
    st.plotly_chart(price_fig, use_container_width=True)

    st.subheader("Daily Trading Volume")
    vol_fig = px.bar(
        filtered,
        x="date",
        y="volume",
        color="ticker",
        barmode="group",
        labels={"date": "Date", "volume": "Volume", "ticker": "Ticker"},
        title="ETF Daily Trading Volume",
    )
    vol_fig.update_layout(legend_title_text="Ticker")
    st.plotly_chart(vol_fig, use_container_width=True)


def render_analytics() -> None:
    """Render the Analytics section with Macro Indicators and ETF Prices tabs.

    Splits the main content area into two tabs and delegates rendering
    to :func:`render_macro_tab` and :func:`render_etf_tab` respectively.

    Returns:
        None
    """
    st.header("📊 Analytics")
    tab_macro, tab_etf = st.tabs(["Macro Indicators", "ETF Prices"])

    with tab_macro:
        render_macro_tab()

    with tab_etf:
        render_etf_tab()


def render_ai_query() -> None:
    """Render the AI Query section powered by RAG.

    Presents a text input and an Ask button. On submission, calls
    :func:`ai.rag.query_rag` with the user's question and displays
    the answer in an ``st.info`` box. Example questions are shown as
    captions to help users understand the scope of the assistant.

    Returns:
        None
    """
    st.header("🤖 Ask AI About Your Data")
    st.markdown(
        "Ask a natural-language question about the macroeconomic indicators "
        "or ETF prices stored in the database."
    )

    question = st.text_input(
        "Your question",
        placeholder="e.g. What was the federal funds rate trend in 2022?",
        key="ai_question_input",
        label_visibility="collapsed",
    )

    st.caption(
        "Example questions: "
        "\"What was the CPI trend over the last 3 years?\" · "
        "\"How did XLK perform compared to XLF?\" · "
        "\"What is the current unemployment rate?\" · "
        "\"Describe the M2 money supply changes since 2020.\""
    )

    if st.button("Ask", key="ai_ask_button"):
        if not question.strip():
            st.warning("Please enter a question before clicking Ask.")
            return

        with st.spinner("Retrieving context and generating answer..."):
            try:
                logger.info("Dashboard: RAG query submitted: '%s'.", question)
                answer = query_rag(question)
                st.info(answer)
                logger.info("Dashboard: RAG answer returned successfully.")
            except Exception as exc:
                st.error(f"Failed to generate an answer: {exc}")
                logger.error(
                    "Dashboard: RAG query failed: %s", exc, exc_info=True
                )


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point that assembles and renders the full Streamlit dashboard.

    Renders the page header, sidebar pipeline controls, main analytics
    section, and the AI query section in order.

    Returns:
        None
    """
    st.title("📈 Finance Intelligence Platform")
    st.markdown("*Macroeconomic Intelligence powered by AI*")
    st.markdown("---")

    render_sidebar()
    render_analytics()
    st.markdown("---")
    render_ai_query()


if __name__ == "__main__":
    main()
