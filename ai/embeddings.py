"""Embedding generation and vector store management for the Finance Intelligence Platform.

Converts cleaned financial DataFrames into human-readable text documents,
generates sentence embeddings, and persists them in a ChromaDB collection
for downstream retrieval-augmented generation (RAG).
"""

import math

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

from utils.helpers import load_config
from utils.logger import get_logger

logger = get_logger(__name__)

_COLLECTION_NAME = "finance_data"
_BATCH_SIZE = 100


def initialize_vector_store(persist_path: str) -> chromadb.Collection:
    """Create a persistent ChromaDB client and return the finance collection.

    Opens (or creates) a ChromaDB database at ``persist_path`` and
    retrieves the collection named ``finance_data``, creating it if it
    does not yet exist. Using ``get_or_create_collection`` makes this
    call idempotent — safe to call on every pipeline run.

    Args:
        persist_path (str): File-system path where ChromaDB should
            persist its data, e.g. ``"data/processed/chroma_db"``.

    Returns:
        chromadb.Collection: The ``finance_data`` collection, ready for
            upserts and queries.

    Raises:
        Exception: Propagates any ChromaDB initialisation error.

    Example:
        >>> collection = initialize_vector_store("data/processed/chroma_db")
        >>> collection.name
        'finance_data'
    """
    logger.info("Initialising ChromaDB vector store at '%s'.", persist_path)

    client = chromadb.PersistentClient(path=persist_path)
    collection = client.get_or_create_collection(name=_COLLECTION_NAME)

    logger.info(
        "Vector store ready. Collection '%s' contains %d document(s).",
        _COLLECTION_NAME,
        collection.count(),
    )
    return collection


def prepare_macro_documents(df: pd.DataFrame) -> list[dict]:
    """Convert a macro indicators DataFrame into a list of text documents.

    Each row is serialised into a human-readable sentence that captures
    the indicator value in context, making it suitable for semantic search
    and retrieval.

    Document format::

        "On {date}, {indicator_name} was {value} {unit}.
         This is a {frequency} indicator."

    Args:
        df (pd.DataFrame): Cleaned macro indicators DataFrame. Expected
            columns: ``date``, ``indicator_code``, ``indicator_name``,
            ``value``, ``unit``, ``frequency``.

    Returns:
        list[dict]: One dict per row, each containing:
            - ``id`` (str): Unique document identifier formatted as
              ``"{indicator_code}_{date}"``.
            - ``text`` (str): Human-readable document string.
            - ``metadata`` (dict): Keys — ``date``, ``indicator_code``,
              ``indicator_name``, ``value``, ``unit``.

    Raises:
        KeyError: If any expected column is missing from ``df``.

    Example:
        >>> docs = prepare_macro_documents(cleaned_macro_df)
        >>> docs[0]["id"]
        'CPIAUCSL_2010-01-01'
        >>> docs[0]["text"]
        'On 2010-01-01, Consumer Price Index was 217.488 index_1982_84_100. This is a monthly indicator.'
    """
    documents = []

    for _, row in df.iterrows():
        doc_id = f"{row['indicator_code']}_{row['date']}"
        text = (
            f"On {row['date']}, {row['indicator_name']} was "
            f"{row['value']} {row['unit']}. "
            f"This is a {row['frequency']} indicator."
        )
        metadata = {
            "date": str(row["date"]),
            "indicator_code": str(row["indicator_code"]),
            "indicator_name": str(row["indicator_name"]),
            "value": float(row["value"]),
            "unit": str(row["unit"]),
        }
        documents.append({"id": doc_id, "text": text, "metadata": metadata})

    logger.info("Prepared %d macro indicator document(s).", len(documents))
    return documents


def prepare_etf_documents(df: pd.DataFrame) -> list[dict]:
    """Convert an ETF prices DataFrame into a list of text documents.

    Each row is serialised into a human-readable OHLCV summary sentence
    that captures price action in natural language, making it suitable
    for semantic search and retrieval.

    Document format::

        "On {date}, {ticker} ETF opened at {open}, reached a high of
         {high}, low of {low}, and closed at {close} with volume of
         {volume}."

    Args:
        df (pd.DataFrame): Cleaned ETF prices DataFrame. Expected
            columns: ``date``, ``ticker``, ``open``, ``high``, ``low``,
            ``close``, ``adj_close``, ``volume``.

    Returns:
        list[dict]: One dict per row, each containing:
            - ``id`` (str): Unique document identifier formatted as
              ``"{ticker}_{date}"``.
            - ``text`` (str): Human-readable document string.
            - ``metadata`` (dict): Keys — ``date``, ``ticker``, ``open``,
              ``high``, ``low``, ``close``, ``volume``.

    Raises:
        KeyError: If any expected column is missing from ``df``.

    Example:
        >>> docs = prepare_etf_documents(cleaned_etf_df)
        >>> docs[0]["id"]
        'XLF_2010-01-04'
        >>> docs[0]["text"]
        'On 2010-01-04, XLF ETF opened at 14.2, reached a high of 14.35, low of 14.1, and closed at 14.28 with volume of 18500000.'
    """
    documents = []

    for _, row in df.iterrows():
        doc_id = f"{row['ticker']}_{row['date']}"
        text = (
            f"On {row['date']}, {row['ticker']} ETF opened at {row['open']}, "
            f"reached a high of {row['high']}, low of {row['low']}, "
            f"and closed at {row['close']} with volume of {row['volume']}."
        )
        metadata = {
            "date": str(row["date"]),
            "ticker": str(row["ticker"]),
            "open": float(row["open"]) if pd.notna(row["open"]) else None,
            "high": float(row["high"]) if pd.notna(row["high"]) else None,
            "low": float(row["low"]) if pd.notna(row["low"]) else None,
            "close": float(row["close"]),
            "volume": int(row["volume"]) if pd.notna(row["volume"]) else None,
        }
        documents.append({"id": doc_id, "text": text, "metadata": metadata})

    logger.info("Prepared %d ETF price document(s).", len(documents))
    return documents


def embed_and_store(
    collection: chromadb.Collection,
    documents: list[dict],
    model: SentenceTransformer,
) -> None:
    """Generate embeddings for documents and upsert them into ChromaDB.

    Splits ``documents`` into batches of ``_BATCH_SIZE`` (100) to avoid
    exhausting memory when encoding large datasets. Uses
    ``collection.upsert`` so that re-running the pipeline with
    overlapping document IDs updates existing records rather than
    raising a duplicate-key error.

    Args:
        collection (chromadb.Collection): Target ChromaDB collection
            as returned by :func:`initialize_vector_store`.
        documents (list[dict]): Document list as returned by
            :func:`prepare_macro_documents` or
            :func:`prepare_etf_documents`. Each dict must have keys
            ``id``, ``text``, and ``metadata``.
        model (SentenceTransformer): Loaded sentence-transformers model
            used to encode document texts into dense vectors.

    Returns:
        None

    Raises:
        ValueError: If ``documents`` is empty.
        Exception: Propagates any ChromaDB or encoding error.

    Example:
        >>> embed_and_store(collection, macro_docs, embedding_model)
        # Logs progress per batch and total documents stored.
    """
    if not documents:
        logger.warning("embed_and_store: received empty document list, skipping.")
        return

    total = len(documents)
    num_batches = math.ceil(total / _BATCH_SIZE)

    logger.info(
        "Embedding and storing %d document(s) in %d batch(es) of up to %d.",
        total,
        num_batches,
        _BATCH_SIZE,
    )

    for batch_idx in range(num_batches):
        start = batch_idx * _BATCH_SIZE
        end = min(start + _BATCH_SIZE, total)
        batch = documents[start:end]

        texts = [doc["text"] for doc in batch]
        ids = [doc["id"] for doc in batch]
        metadatas = [doc["metadata"] for doc in batch]

        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(
            "Batch %d/%d stored (%d documents, ids %d–%d).",
            batch_idx + 1,
            num_batches,
            len(batch),
            start,
            end - 1,
        )

    logger.info(
        "embed_and_store complete. Total documents in collection: %d.",
        collection.count(),
    )


def run_embeddings(macro_df: pd.DataFrame, etf_df: pd.DataFrame) -> None:
    """Orchestrate the full embedding and vector-store population pipeline.

    Loads the vector store path and embedding model name from
    ``config/config.yaml``, initialises ChromaDB and the
    SentenceTransformer model, prepares document lists from both
    DataFrames, and stores the resulting embeddings.

    Args:
        macro_df (pd.DataFrame): Cleaned macro indicators DataFrame as
            returned by :func:`pipeline.transformation.clean_macro_indicators`.
        etf_df (pd.DataFrame): Cleaned ETF prices DataFrame as returned
            by :func:`pipeline.transformation.clean_etf_prices`.

    Returns:
        None

    Raises:
        FileNotFoundError: If ``config/config.yaml`` cannot be found.
        Exception: Propagates any vector store or model loading error.

    Example:
        >>> from pipeline.ingestion import run_ingestion
        >>> from pipeline.transformation import clean_macro_indicators, clean_etf_prices
        >>> macro_df, etf_df = run_ingestion()
        >>> run_embeddings(clean_macro_indicators(macro_df), clean_etf_prices(etf_df))
    """
    logger.info("=== Embedding pipeline started ===")

    config = load_config("config/config.yaml")
    vector_store_path = config["vector_store"]["path"]
    embedding_model_name = config["model"]["embedding_model"]

    collection = initialize_vector_store(vector_store_path)

    logger.info("Loading embedding model '%s'.", embedding_model_name)
    model = SentenceTransformer(embedding_model_name)
    logger.info("Embedding model loaded.")

    macro_docs = prepare_macro_documents(macro_df)
    etf_docs = prepare_etf_documents(etf_df)

    embed_and_store(collection, macro_docs, model)
    embed_and_store(collection, etf_docs, model)

    total_embedded = len(macro_docs) + len(etf_docs)
    logger.info(
        "=== Embedding pipeline complete. Total documents embedded: %d ===",
        total_embedded,
    )
