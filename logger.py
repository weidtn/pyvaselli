#!/usr/bin/env python3
import logging
import sys


def setup_logging(level=logging.DEBUG):
    """Centralized logger configuration"""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)

    # Formatter - add thread name and milliseconds
    formatter = logging.Formatter(
        "\033[1m[%(asctime)s.%(msecs)03d][%(threadName)s][%(levelname).1s]\033[0m "
        "%(name)s:%(lineno)d - %(message)s",
        datefmt="%H:%M:%S",
    )
    console.setFormatter(formatter)

    root_logger.addHandler(console)

    # Special handling for noisy libraries
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.INFO)

    return root_logger
