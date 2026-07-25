# from sentence_transformers import SentenceTransformer
from datetime import datetime

from log import create_logger


logger = create_logger(__name__)
today = datetime.now().strftime('%Y%m%d')


logger.info(f"Starting the application on {today}")