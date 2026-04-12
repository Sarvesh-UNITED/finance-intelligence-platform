"""Shared utility functions used across the Finance Intelligence Platform pipeline."""

import os
import re
from datetime import datetime

import yaml
from dotenv import load_dotenv

from utils.logger import get_logger

logger = get_logger(__name__)

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_config(config_path: str) -> dict:
    """Load and return the contents of a YAML configuration file.

    Args:
        config_path (str): Absolute or relative path to the YAML config file.

    Returns:
        dict: Parsed configuration as a Python dictionary.

    Raises:
        FileNotFoundError: If no file exists at ``config_path``.
        yaml.YAMLError: If the file exists but contains invalid YAML.

    Example:
        >>> config = load_config("config/config.yaml")
        >>> print(config["project"]["name"])
        Finance Intelligence Platform
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    logger.info("Configuration loaded from '%s'.", config_path)
    return config


def load_env_variables() -> dict:
    """Load required environment variables from the .env file.

    Uses ``python-dotenv`` to read the .env file located in the current
    working directory, then extracts and validates the application keys.

    Returns:
        dict: Dictionary with the following keys:
            - ``fred_api_key`` (str): API key for the FRED data service.
            - ``huggingface_api_token`` (str): Token for the HuggingFace Hub.
            - ``groq_api_key`` (str): API key for the Groq inference service.

    Raises:
        ValueError: If any required environment variable is missing or empty.

    Example:
        >>> env = load_env_variables()
        >>> print(env["fred_api_key"])
        abc123...
    """
    load_dotenv()

    required = {
        "fred_api_key": "FRED_API_KEY",
        "huggingface_api_token": "HUGGINGFACE_API_TOKEN",
        "groq_api_key": "GROQ_API_KEY",
    }

    result = {}
    missing = []

    for key, env_var in required.items():
        value = os.getenv(env_var, "").strip()
        if not value:
            missing.append(env_var)
        else:
            result[key] = value

    if missing:
        raise ValueError(
            f"Missing or empty environment variable(s): {', '.join(missing)}. "
            "Ensure they are set in your .env file."
        )

    logger.info("Environment variables loaded successfully.")
    return result


def validate_date_format(date_str: str) -> bool:
    """Validate that a string matches the YYYY-MM-DD date format.

    Checks both the pattern structure and whether the date is a real
    calendar date (e.g. rejects '2024-02-30').

    Args:
        date_str (str): The date string to validate.

    Returns:
        bool: ``True`` if ``date_str`` is a valid YYYY-MM-DD date,
            ``False`` otherwise.

    Raises:
        TypeError: If ``date_str`` is not a string.

    Example:
        >>> validate_date_format("2010-01-01")
        True
        >>> validate_date_format("01-01-2010")
        False
        >>> validate_date_format("2024-02-30")
        False
    """
    if not isinstance(date_str, str):
        raise TypeError(f"Expected a string, got {type(date_str).__name__}.")

    if not _DATE_PATTERN.match(date_str):
        return False

    try:
        datetime.strptime(date_str, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def ensure_directory(path: str) -> None:
    """Create a directory at the given path if it does not already exist.

    Intermediate parent directories are created as needed. If the directory
    already exists the function exits silently without raising an error.

    Args:
        path (str): Absolute or relative path of the directory to create.

    Returns:
        None

    Raises:
        OSError: If the directory cannot be created due to permission or
            filesystem errors.

    Example:
        >>> ensure_directory("data/processed")
        >>> ensure_directory("logs")
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        logger.info("Directory created: '%s'.", path)
    else:
        logger.debug("Directory already exists, skipping creation: '%s'.", path)
