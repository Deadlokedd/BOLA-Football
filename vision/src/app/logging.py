"""Centralised logging configuration for the vision package."""

from __future__ import annotations

import logging
import warnings

_LOG_FORMAT = "%(message)s"
_NOISY_LOGGERS = (
    "mmengine",
    "mmengine.runner",
    "mmengine.runner.checkpoint",
    "mmpose",
    "mmdet",
    "mmcv",
)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure the root logger for local CLI runs."""
    logging.basicConfig(
        level=level,
        format=_LOG_FORMAT,
        force=True,
    )
    for logger_name in _NOISY_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.ERROR)
        logging.getLogger(logger_name).propagate = False
    warnings.filterwarnings(
        "ignore",
        message=r"torch\.meshgrid:.*",
        category=UserWarning,
    )


def log_step(logger: logging.Logger, title: str) -> None:
    """Emit a clean step header."""
    logger.info("")
    logger.info("== %s ==", title)
