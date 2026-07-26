import functions.config # execute basic config before importing other modules
from functions.embeddings import query_chunks
from log import create_logger


logger = create_logger(__name__)


if __name__ == "__main__":
    query = "What is the capital of Australia?"
    results = query_chunks(query=query, top_k=3)