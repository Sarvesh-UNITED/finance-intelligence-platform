"""Retrieval-Augmented Generation (RAG) pipeline for the Finance Intelligence Platform.

RAG is a technique that improves LLM answers by first retrieving factual
context from a curated knowledge base and injecting it into the prompt,
rather than relying solely on the model's pretrained weights. This prevents
hallucination of financial figures and keeps answers grounded in actual data.

How this module fits into the project
--------------------------------------
1. The embedding pipeline (ai/embeddings.py) has already converted the
   cleaned DuckDB data into text documents and stored their vector
   representations in ChromaDB.
2. When a user asks a question via the Streamlit dashboard, this module:
   a. Embeds the question into the same vector space used during ingestion.
   b. Retrieves the most semantically similar documents from ChromaDB.
   c. Passes those documents as context to the LLM (ai/llm.py).
   d. Returns the grounded answer to the caller.

The public entry point is :func:`query_rag`, which the dashboard calls
with a plain question string and receives a plain answer string back.
"""

import chromadb
from sentence_transformers import SentenceTransformer

from ai.llm import run_llm_query
from utils.helpers import load_config
from utils.logger import get_logger

logger = get_logger(__name__)

_COLLECTION_NAME = "finance_data"
_NO_DATA_RESPONSE = (
    "No relevant data found in the database. "
    "Please run the pipeline first."
)

# Maps common question keywords to their FRED indicator codes.
# Used to build a ChromaDB metadata filter so retrieval is scoped to
# the most relevant indicator rather than mixing all series together.
INDICATOR_KEYWORDS = {
    "inflation": "CPIAUCSL",
    "cpi": "CPIAUCSL",
    "interest rate": "FEDFUNDS",
    "federal funds": "FEDFUNDS",
    "unemployment": "UNRATE",
    "gdp": "GDP",
    "money supply": "M2SL",
    "m2": "M2SL",
}


def initialize_retriever() -> tuple[chromadb.Collection, SentenceTransformer]:
    """Load the ChromaDB collection and embedding model for query-time retrieval.

    Reads the vector store path and embedding model name from
    ``config/config.yaml``, connects to the persistent ChromaDB client,
    fetches the ``finance_data`` collection, and loads the
    SentenceTransformer model that was used to build the index.

    It is important that the same embedding model is used at query time
    as at indexing time — mismatched models produce incomparable vector
    spaces and degrade retrieval quality.

    Returns:
        tuple[chromadb.Collection, SentenceTransformer]: A two-element
            tuple:
            - **collection** — the ``finance_data`` ChromaDB collection.
            - **model** — the loaded SentenceTransformer embedding model.

    Raises:
        FileNotFoundError: If ``config/config.yaml`` cannot be found.
        chromadb.errors.InvalidCollectionException: If the
            ``finance_data`` collection does not exist (i.e. the
            embedding pipeline has not been run yet).

    Example:
        >>> collection, model = initialize_retriever()
        >>> collection.name
        'finance_data'
    """
    config = load_config("config/config.yaml")

    vector_store_path = config["vector_store"]["path"]
    embedding_model_name = config["model"]["embedding_model"]

    logger.info(
        "Initialising retriever. Vector store: '%s', model: '%s'.",
        vector_store_path,
        embedding_model_name,
    )

    client = chromadb.PersistentClient(path=vector_store_path)
    collection = client.get_collection(name=_COLLECTION_NAME)

    logger.info(
        "ChromaDB collection '%s' loaded. Documents in index: %d.",
        _COLLECTION_NAME,
        collection.count(),
    )

    logger.info("Loading embedding model '%s'.", embedding_model_name)
    model = SentenceTransformer(embedding_model_name)
    logger.info("Embedding model loaded. Retriever ready.")

    return collection, model


def retrieve_relevant_chunks(
    collection: chromadb.Collection,
    model: SentenceTransformer,
    question: str,
    n_results: int = 15,
    where_filter: dict = None,
) -> list[str]:
    """Embed a question and retrieve the most semantically similar documents.

    Converts ``question`` into a dense vector using ``model``, then
    queries ``collection`` for the ``n_results`` nearest neighbours in
    the embedding space. An optional ``where_filter`` can restrict
    retrieval to documents whose metadata matches a specific condition
    (e.g. a particular indicator code), improving precision for
    keyword-matched questions. The raw document strings (not the
    metadata) are returned so they can be inserted directly into the
    LLM prompt.

    Args:
        collection (chromadb.Collection): Populated ChromaDB collection
            as returned by :func:`initialize_retriever`.
        model (SentenceTransformer): Embedding model as returned by
            :func:`initialize_retriever`. Must be the same model used
            when the index was built.
        question (str): The user's natural-language question.
        n_results (int, optional): Number of top-matching documents to
            retrieve. Defaults to ``15``. Capped automatically if the
            collection holds fewer documents than ``n_results``.
        where_filter (dict, optional): ChromaDB metadata filter dict,
            e.g. ``{"indicator_code": {"$eq": "CPIAUCSL"}}``. When
            provided, only documents whose metadata satisfies the filter
            are considered. Defaults to ``None`` (no filter).

    Returns:
        list[str]: Ordered list of document text strings, most similar
            first. Returns an empty list if the collection is empty.

    Raises:
        ValueError: If ``question`` is empty.

    Example:
        >>> collection, model = initialize_retriever()
        >>> chunks = retrieve_relevant_chunks(collection, model, "What was CPI in 2022?")
        >>> len(chunks) <= 15
        True
        >>> isinstance(chunks[0], str)
        True
    """
    if not question.strip():
        raise ValueError("'question' must not be empty.")

    doc_count = collection.count()
    if doc_count == 0:
        logger.warning(
            "Collection '%s' is empty. Cannot retrieve chunks for question: '%s'.",
            _COLLECTION_NAME,
            question,
        )
        return []

    # Cap n_results to the actual collection size to avoid a ChromaDB error
    # when the collection holds fewer documents than requested.
    effective_n = min(n_results, doc_count)

    logger.info(
        "Retrieving top-%d chunk(s) for question: '%s'. Filter: %s.",
        effective_n,
        question,
        where_filter,
    )

    query_embedding = model.encode(question, show_progress_bar=False).tolist()

    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": effective_n,
        "include": ["documents"],
    }
    if where_filter is not None:
        query_kwargs["where"] = where_filter

    results = collection.query(**query_kwargs)

    # results["documents"] is a list of lists (one per query vector).
    # We issued a single query, so we take index 0.
    chunks = results["documents"][0]

    logger.info(
        "Retrieved %d chunk(s) from collection '%s'.",
        len(chunks),
        _COLLECTION_NAME,
    )
    return chunks


def _detect_indicator_filter(question: str) -> dict | None:
    """Detect a FRED indicator keyword in the question and return a metadata filter.

    Scans the lowercased question for any key in ``INDICATOR_KEYWORDS``.
    Multi-word keywords (e.g. ``"interest rate"``) are checked before
    single-word ones because a longer match is more specific. Returns
    ``None`` if no macro keyword is found, which signals that retrieval
    should be unfiltered (e.g. for ETF-focused questions).

    Args:
        question (str): The user's natural-language question.

    Returns:
        dict | None: A ChromaDB ``where`` filter dict such as
            ``{"indicator_code": {"$eq": "FEDFUNDS"}}``, or ``None`` if
            no keyword matched.
    """
    lowered = question.lower()

    # Sort by keyword length descending so longer phrases are matched first.
    for keyword in sorted(INDICATOR_KEYWORDS, key=len, reverse=True):
        if keyword in lowered:
            matched_code = INDICATOR_KEYWORDS[keyword]
            logger.info(
                "Keyword '%s' detected in question — applying filter for '%s'.",
                keyword,
                matched_code,
            )
            return {"indicator_code": {"$eq": matched_code}}

    logger.info("No indicator keyword detected. Retrieval will be unfiltered.")
    return None


def query_rag(question: str) -> str:
    """Answer a financial question using retrieval-augmented generation.

    This is the single public entry point called by the Streamlit
    dashboard. It wires together the three RAG stages:

    1. **Retrieve** — detect any indicator keyword in the question to
       build an optional metadata filter, embed the question, and fetch
       the most relevant context chunks from ChromaDB.
    2. **Augment** — inject the retrieved chunks into a structured
       prompt alongside the question.
    3. **Generate** — call the Groq API and return the grounded answer.

    If the vector store is empty (the pipeline has not been run yet), a
    clear instructional message is returned instead of attempting to
    query the LLM with no context.

    Args:
        question (str): The user's natural-language question about
            macroeconomic indicators or ETF price data.

    Returns:
        str: The LLM-generated answer grounded in retrieved context, or
            an instructional fallback message if no data is available.

    Raises:
        ValueError: If ``question`` is empty.
        FileNotFoundError: If ``config/config.yaml`` cannot be found.

    Example:
        >>> answer = query_rag("What was the unemployment rate in mid-2022?")
        >>> isinstance(answer, str)
        True
    """
    if not question.strip():
        raise ValueError("'question' must not be empty.")

    logger.info("RAG query received: '%s'.", question)

    where_filter = _detect_indicator_filter(question)

    collection, model = initialize_retriever()
    chunks = retrieve_relevant_chunks(
        collection, model, question, where_filter=where_filter
    )

    if not chunks:
        logger.warning(
            "No chunks retrieved for question: '%s'. "
            "Returning no-data response.",
            question,
        )
        return _NO_DATA_RESPONSE

    answer = run_llm_query(question, chunks)

    logger.info("RAG query complete. Answer length: %d characters.", len(answer))
    return answer
