# utils/logger.py

import logging
import sys

# Store configured logger names to avoid re-configuring
_configured_loggers = set()

def setup_logger(name: str = "mcp_app", level: int = logging.INFO) -> logging.Logger:
    """
    Sets up and returns a logger. Avoids adding duplicate handlers.

    This function is idempotent: calling it multiple times with the same name
    will not add more handlers.

    Args:
        name (str): The name of the logger.
        level (int): The minimum logging level.

    Returns:
        A configured logging.Logger instance.
    """
    # Use the name to check if we've already configured this logger
    if name in _configured_loggers:
        return logging.getLogger(name)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False # Prevent logs from being passed to the root logger

    # Use sys.stdout for output, which is common for modern containerized apps
    console_handler = logging.StreamHandler(sys.stdout)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
    )
    console_handler.setFormatter(formatter)

    # Ensure no handlers are added if one already exists for any reason
    if not logger.handlers:
        logger.addHandler(console_handler)

    _configured_loggers.add(name)
    return logger