import logging
import os

import numpy as np
from faiss import IndexFlatIP, normalize_L2
from sentence_transformers import SentenceTransformer

from .documents_processing import get_chunks_from_documents



logger = logging.getLogger(__name__)


project_root = os.getenv('PROJECT_ROOT', os.getcwd())
num_chunks = int(os.getenv('NUM_CHUNKS', '4'))
model_name = os.getenv(
    'EMBEDDING_MODEL',
    'sentence-transformers/multilingual-e5-small',
)
cache_dir = os.path.join(project_root, 'cache') 

# Load embedding model
cache_dir = os.path.join(cache_dir, 'embedding')
os.makedirs(cache_dir, exist_ok=True)

try:
    model = SentenceTransformer(
        model_name, 
        device='cpu', 
        cache_folder=cache_dir, 
        trust_remote_code=True, 
    )
    logger.debug(f"Embedding model {model_name} loaded successfully.")
except Exception as e:
    logger.error(f"Error loading SentenceTransformer model {model_name}: {e}")
    raise RuntimeError(f"Unable to load generative model: {e}") from e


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
        logger.debug(f"Result - Distance: {str(round(distance, 2))}, FileName: {chunks[index]['filename']}, Index: {index}, Text: {texts[index][:40]}...") 
    
    return results