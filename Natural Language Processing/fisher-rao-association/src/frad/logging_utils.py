"""Small logging helper so library and CLI share one format."""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def setup_logging(level: str = "INFO", force: bool = False) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger("frad")
    if _CONFIGURED and not force:
        logger.setLevel(level.upper())
        return logger
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    _CONFIGURED = True
    return logger


def get_logger(name: str = "frad") -> logging.Logger:
    return logging.getLogger(name if name.startswith("frad") else f"frad.{name}")
