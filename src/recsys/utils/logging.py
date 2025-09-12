"""Structured logging helpers shared across the pipeline."""

from __future__ import annotations

import logging
import os
import sys

_DEF_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger that writes to stdout once.

    The log level is controlled by the ``RECSYS_LOG_LEVEL`` environment
    variable (default ``INFO``) so containers can tune verbosity without code
    changes.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = os.getenv("RECSYS_LOG_LEVEL", "INFO").upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_DEF_FMT))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
