"""LLM inference module for the Finance Intelligence Platform.

Wraps the HuggingFace Inference API to provide text generation for the
retrieval-augmented generation (RAG) pipeline. Prompt construction and
answer generation are kept separate so each concern can be tested and
swapped independently.
"""

from huggingface_hub import InferenceClient

from utils.helpers import load_config, load_env_variables
from utils.logger import get_logger

logger = get_logger(__name__)

_FALLBACK_RESPONSE = (
    "I was unable to generate an answer at this time due to an API error. "
    "Please try again later."
)


def initialize_llm_client() -> InferenceClient:
    """Initialise and return a HuggingFace InferenceClient.

    Loads the API token from the ``.env`` file and the target model name
    from ``config/config.yaml``, then constructs an authenticated
    ``InferenceClient`` pointed at that model.

    Returns:
        InferenceClient: Authenticated client ready for text-generation
            calls against the configured model.

    Raises:
        ValueError: If the ``HUGGINGFACE_API_TOKEN`` environment variable
            is missing or empty.
        FileNotFoundError: If ``config/config.yaml`` cannot be found.

    Example:
        >>> client = initialize_llm_client()
        >>> type(client)
        <class 'huggingface_hub.inference._client.InferenceClient'>
    """
    env = load_env_variables()
    config = load_config("config/config.yaml")

    model_name = config["model"]["llm_model"]
    token = env["huggingface_api_token"]

    logger.info("Initialising InferenceClient with model '%s'.", model_name)

    client = InferenceClient(model=model_name, token=token)

    logger.info("InferenceClient ready.")
    return client


def build_rag_prompt(question: str, context_chunks: list[str]) -> str:
    """Construct a structured RAG prompt for the financial analyst assistant.

    Assembles a prompt that instructs the model to answer strictly from
    the supplied context, prevents hallucination by explicitly forbidding
    invented figures, and provides a safe fallback instruction when the
    context is insufficient.

    Prompt structure::

        You are a financial analyst assistant. Answer the question using
        ONLY the provided context data.
        If the answer cannot be found in the context, say "I don't have
        enough data to answer this question."
        Do not make up numbers or facts.

        Context:
        1. <chunk>
        2. <chunk>
        ...

        Question: <question>

        Answer:

    Args:
        question (str): The user's natural-language question about the
            financial data.
        context_chunks (list[str]): Ordered list of retrieved text
            passages that form the factual grounding for the answer.
            Typically the top-k results from a ChromaDB similarity query.

    Returns:
        str: The fully assembled prompt string ready to pass to the LLM.

    Raises:
        ValueError: If ``question`` is empty or ``context_chunks`` is
            empty.

    Example:
        >>> chunks = ["On 2023-01-01, FEDFUNDS was 4.33 percent."]
        >>> prompt = build_rag_prompt("What was the federal funds rate in January 2023?", chunks)
        >>> prompt.startswith("You are a financial analyst assistant.")
        True
    """
    if not question.strip():
        raise ValueError("'question' must not be empty.")
    if not context_chunks:
        raise ValueError("'context_chunks' must not be empty.")

    numbered_context = "\n".join(
        f"{i + 1}. {chunk}" for i, chunk in enumerate(context_chunks)
    )

    prompt = (
        "You are a financial analyst assistant. Answer the question using "
        "ONLY the provided context data.\n"
        "If the answer cannot be found in the context, say "
        "\"I don't have enough data to answer this question.\"\n"
        "Do not make up numbers or facts.\n\n"
        f"Context:\n{numbered_context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    # Approximate token count using whitespace split (1 token ≈ 1 word for
    # English text). This avoids a tokenizer dependency just for logging.
    approx_tokens = len(prompt.split())
    logger.info(
        "RAG prompt built. Approximate token count: %d, context chunks: %d.",
        approx_tokens,
        len(context_chunks),
    )

    return prompt


def generate_answer(
    client: InferenceClient,
    prompt: str,
    max_tokens: int = 512,
) -> str:
    """Call the HuggingFace Inference API and return the generated answer.

    Sends ``prompt`` to the model via ``client.text_generation`` and
    returns the stripped response text. If the API call raises any
    exception (network error, rate limit, model unavailable), the error
    is logged and a safe fallback string is returned so the application
    remains functional.

    Args:
        client (InferenceClient): Authenticated client as returned by
            :func:`initialize_llm_client`.
        prompt (str): Fully assembled prompt string as returned by
            :func:`build_rag_prompt`.
        max_tokens (int, optional): Maximum number of new tokens the
            model may generate. Defaults to ``512``.

    Returns:
        str: Generated answer text, stripped of leading/trailing
            whitespace. Returns a fallback message string if the API
            call fails.

    Raises:
        No exceptions are raised; all errors are caught and logged.

    Example:
        >>> answer = generate_answer(client, prompt)
        >>> isinstance(answer, str)
        True
    """
    logger.info("Sending prompt to LLM. max_tokens=%d.", max_tokens)

    try:
        response = client.text_generation(
            prompt,
            max_new_tokens=max_tokens,
            # temperature=0.1 keeps the model close to its highest-probability
            # token predictions, producing factual, consistent answers.
            # Higher values (e.g. 0.8) increase creativity but risk the model
            # fabricating financial figures — unacceptable for this use case.
            temperature=0.1,
            do_sample=True,
        )
        answer = response.strip()

    except Exception as exc:  # noqa: BLE001
        logger.error(
            "LLM API call failed: %s. Returning fallback response.", exc, exc_info=True
        )
        return _FALLBACK_RESPONSE

    logger.info("LLM response received. Response length: %d characters.", len(answer))
    return answer


def run_llm_query(question: str, context_chunks: list[str]) -> str:
    """Single entry point for running a RAG query through the LLM.

    Initialises the inference client, constructs the prompt from the
    supplied question and retrieved context, calls the model, and
    returns the generated answer. This is the function the RAG pipeline
    calls to avoid coupling callers to the individual setup steps.

    Args:
        question (str): The user's natural-language question about the
            financial data.
        context_chunks (list[str]): Ordered list of retrieved text
            passages returned by a ChromaDB similarity search.

    Returns:
        str: The LLM-generated answer, or a fallback message if
            generation fails.

    Raises:
        ValueError: If ``question`` is empty or ``context_chunks`` is
            empty (propagated from :func:`build_rag_prompt`).
        FileNotFoundError: If ``config/config.yaml`` cannot be found
            (propagated from :func:`initialize_llm_client`).

    Example:
        >>> context = ["On 2023-06-01, UNRATE was 3.6 percent. This is a monthly indicator."]
        >>> answer = run_llm_query("What was the unemployment rate in June 2023?", context)
        >>> print(answer)
        The unemployment rate in June 2023 was 3.6 percent.
    """
    logger.info("run_llm_query called. Question: '%s'.", question)

    client = initialize_llm_client()
    prompt = build_rag_prompt(question, context_chunks)
    answer = generate_answer(client, prompt)

    logger.info("run_llm_query complete.")
    return answer
