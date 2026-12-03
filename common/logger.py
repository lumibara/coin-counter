"""
Centralized logging configuration for the coin-counter pipeline.
"""

import logging
import sys

from .paths import get_coin_counter_pipeline_log_path


def setup_logger(name: str, level: int = logging.INFO):
    """
    All modules in the coin-counter pipeline should use this logger.

    Logs go to:
    - Console (stdout)
    - File: coin-counter/logs/coin_counter_pipeline_<YYYY-MM-DD_HH-MM-SS>.log,
      one per process
    """
    logger = logging.getLogger(name)

    if logger.hasHandlers():
        logger.setLevel(level)
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler - single log file for the whole pipeline
    log_path = get_coin_counter_pipeline_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# Phase banner helper
def log_phase_start(logger: logging.Logger, phase_name: str, description: str = ""):
    """
    Print a clear, prominent banner in the log when a major pipeline phase begins.
    """
    separator = "=" * 90

    logger.info(separator)
    logger.info(f"# PHASE: {phase_name.upper()}")
    if description:
        logger.info(description)
    logger.info(separator)
    logger.info("")
