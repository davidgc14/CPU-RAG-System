from .documents_processing import get_chunks_from_documents

from sentence_transformers import SentenceTransformer
import numpy as np
from faiss import IndexFlatIP, normalize_L2

import os
from log import create_logger


logger = create_logger(__name__)

project_root = os.environ['PROJECT_ROOT']
num_chunks = int(os.environ['NUM_CHUNKS']) 

# Load embedding model
cache_dir = os.path.join(project_root, 'cache')
if not os.path.exists(cache_dir):
    logger.error(f"Cache directory '{cache_dir}' does not exist. Please create it and try again.")
    raise FileNotFoundError(f"Cache directory '{cache_dir}' does not exist. Please create it and try again.")


try:
    model = SentenceTransformer(
        'paraphrase-multilingual-MiniLM-L12-v2', 
        device='cpu', 
        cache_folder=cache_dir, 
        trust_remote_code=True, 
    )
    logger.debug("SentenceTransformer model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading SentenceTransformer model: {e}")
    raise e


##################################
####### VECTOR PROCESSING ########
##################################

chunks, texts = get_chunks_from_documents()  # Get the list of text chunks

embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
embeddings = np.array(embeddings).astype("float32")

logger.debug(f"Generated embeddings for {len(texts)} texts.")

normalize_L2(embeddings) # Normalize the embeddings to unit length

index = IndexFlatIP(embeddings.shape[1])  # Using Inner Product (IP)
index.add(embeddings)

logger.debug(f"FAISS index created with {index.ntotal} vectors of dimension {index.d}.")

    


##################################
######## QUERY PROCESSING ########
##################################

def query_index(index=index, query=None, top_k=None):
    """
    Query the FAISS index with a given text and return the top_k most similar chunks.
    """
    query_embedding = model.encode([query], show_progress_bar=False, normalize_embeddings=True)
    query_embedding = np.array(query_embedding).astype("float32")

    normalize_L2(query_embedding)  # Normalize the query embedding to unit length

    distances, indices = index.search(query_embedding, top_k)

    logger.debug(f"Query: '{query}' returned {len(indices[0])} results.")

    return distances[0], indices[0]


def query_chunks(query, top_k=num_chunks):
    """
    Query the FAISS index and return the top_k most similar chunks along with their distances.
    """
    distances, indices = query_index(query=query, top_k=top_k)
    results = []
    for distance, index in zip(distances, indices):
        results.append({
            "distance": distance,
            "filename": chunks[index]['filename'],
            "text": texts[index]
        })
        logger.debug(f"Result - Distance: {round(distance, 2)}, FileName: {chunks[index]['filename']}, Index: {index}")  # Log first 50 characters of the text
    
    return results