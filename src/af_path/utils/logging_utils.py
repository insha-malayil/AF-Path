# Adapted from AF-ClaSeq (https://github.com/enmingxing244/AF_ClaSeq),
# Copyright (c) 2024 enmingxing244, MIT License (see THIRD_PARTY_NOTICES).
"""Logging utilities for AF-Path pipelines.

Provides get_logger() and setup_logger() for the af_path package, and setup_logging()
(stdout + DEBUG log file) for the SMwST coordinator script.
"""

import os
import logging
import sys
from pathlib import Path
from typing import Optional, Union

# Names of loggers already configured by setup_logger (prevents duplicate handlers)
CONFIGURED_LOGGERS = set()

def setup_logger(
    name: str = "af_path",
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    propagate: bool = True,
    add_console_handler: bool = True,
) -> logging.Logger:
    """
    Set up and return a logger with the given name.

    Args:
        name: Logger name, ideally hierarchical (e.g., 'af_path.module_name')
        log_file: Path to log file (if None, no file handler will be added)
        level: Logging level
        propagate: Whether to propagate logs to parent loggers
        add_console_handler: Whether to add a console handler

    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)

    # Only configure each logger once to avoid duplicate handlers
    if name in CONFIGURED_LOGGERS:
        return logger

    logger.setLevel(level)
    logger.propagate = propagate

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if add_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    CONFIGURED_LOGGERS.add(name)

    return logger


def setup_logging(
    log_dir: str, name: str = "af_path", log_file: str = "driver.log"
) -> logging.Logger:
    """Configure logging to stdout (INFO) AND a persistent DEBUG log file.

    Parameters
    ----------
    log_dir : directory for the log file
    name : logger name
    log_file : log file name within log_dir

    Returns
    -------
    logging.Logger
    """
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(os.path.join(log_dir, log_file))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def get_logger(module_name: str) -> logging.Logger:
    """
    Get a logger for a specific module that inherits from the main af_path logger.

    Args:
        module_name: The module's ``__name__`` (e.g. 'af_path.sampling.pipeline'), used as is;
            a name outside the package (e.g. 'run_node_selection') is prefixed with "af_path."

    Returns:
        A logger with appropriate name
    """
    if module_name == "af_path" or module_name.startswith("af_path."):
        return logging.getLogger(module_name)
    return logging.getLogger(f"af_path.{module_name}")
