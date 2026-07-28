import logging
import sys

def setup_logging():

    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s: %(message)s [%(name)s at line %(lineno)d]',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG) # Logs Level
    console_handler.setFormatter(formatter)

    # Root Logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    
    # Create Handler only once
    if not root_logger.handlers:
        root_logger.addHandler(console_handler)

    # Avoid warning messages from AI libraries
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)

    # Unify logs from API handler
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(logger_name)
        uvicorn_logger.handlers = [] # Clear format
        uvicorn_logger.propagate = True # Send log to our handler