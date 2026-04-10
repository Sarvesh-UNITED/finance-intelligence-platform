"""Centralized logging configuration for the Finance Intelligence Platform."""

import logging
import os
from logging.handlers import RotatingFileHandler

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "app.log")
LOG_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
MAX_BYTES = 5 * 1024 * 1024  # 5MB
BACKUP_COUNT = 3


def _ensure_log_dir() -> None:
    """Create the logs directory if it does not already exist."""
    os.makedirs(LOG_DIR, exist_ok=True)


def _build_console_handler() -> logging.StreamHandler:
    """Create and return a formatted console (stdout) handler.

    Returns:
        logging.StreamHandler: Handler that writes log records to the console.
    """
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    return handler


def _build_file_handler() -> RotatingFileHandler:
    """Create and return a rotating file handler writing to logs/app.log.

    The handler rotates the log file once it reaches 5 MB, keeping up to
    3 compressed backup files.

    Returns:
        RotatingFileHandler: Handler that writes log records to a rotating file.
    """
    _ensure_log_dir()
    handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    return handler


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that writes to both console and a rotating file.

    Calling this function multiple times with the same ``name`` returns the
    same logger instance without adding duplicate handlers.

    Args:
        name (str): Typically ``__name__`` of the calling module, used to
            identify the source of log records.

    Returns:
        logging.Logger: Logger configured with a console handler and a
            rotating file handler.

    Example:
        >>> from utils.logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("Pipeline started.")
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    logger.addHandler(_build_console_handler())
    logger.addHandler(_build_file_handler())
    logger.propagate = False

    return logger
