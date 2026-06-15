# ==============================================================================
# logger_exception.py
# ==============================================================================

import sys
import logging
import os
from datetime import datetime

class CustomException(Exception):
    def __init__(self, error, error_detail: sys):
        # If it's already a CustomException, don't wrap it again!
        if isinstance(error, CustomException):
            self.message = error.message
        else:
            _, _, exc_tb = error_detail.exc_info()
            file_name = exc_tb.tb_frame.f_code.co_filename if exc_tb else "Unknown"
            line_number = exc_tb.tb_lineno if exc_tb else 0
            
            # Keep it concise to prevent broken logging blocks
            self.message = f"CUSTOM EXCEPTION -> File: {file_name} | Line: {line_number} | Error: {str(error)}"

        super().__init__(self.message)

    def __str__(self):
        return self.message


LOG_FILE = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
LOG_PATH = os.path.join(os.getcwd(), "artifacts", "logs")
os.makedirs(LOG_PATH, exist_ok=True)
LOG_FILE_PATH = os.path.join(LOG_PATH, LOG_FILE)

LOG_FORMAT = (
    "============================================================\n"
    "TIME     : %(asctime)s\n"
    "LEVEL    : %(levelname)s\n"
    "MODULE   : %(name)s\n"
    "LINE     : %(lineno)d\n"
    "MESSAGE  : %(message)s\n"
    "============================================================"
)

logger = logging.getLogger("CustomerChurn")
logger.setLevel(logging.INFO)

# Clear existing handlers to prevent duplicate output logs
if logger.hasHandlers():
    logger.handlers.clear()

file_handler = logging.FileHandler(LOG_FILE_PATH)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT))

stream_handler = logging.StreamHandler()
stream_handler.setFormatter(logging.Formatter(LOG_FORMAT))

logger.addHandler(file_handler)
logger.addHandler(stream_handler)