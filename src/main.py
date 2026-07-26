from sentence_transformers import SentenceTransformer
from datetime import datetime
# import pandas as pd
import numpy as np
from faiss import IndexFlatIP, normalize_L2

import os
from log import create_logger


logger = create_logger(__name__)
today = datetime.now().strftime('%Y%m%d')


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# Load embedding model
try:
    cache_dir = os.path.join(project_root, 'cache')
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device='cpu', cache_folder=cache_dir, trust_remote_code=True)
    logger.debug("SentenceTransformer model loaded successfully.")
except Exception as e:
    logger.error(f"Error loading SentenceTransformer model: {e}")
    raise e


####################################
##### DOCUMENT MANAGEMENT FUNC #####
####################################


def get_documents_path():
    documents_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "documents"
    )

    logger.debug(f"Documents path: {documents_path}")

    return documents_path


def load_documents_from_directory():
    """
    Load all text documents from the specified directory and return them as a list of dictionaries.
    Each dictionary contains the filename and the content of the document split into sentences.
    """

    directory_path = get_documents_path()

    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, 'r') as f:
                content = f.read()
                documents.append({
                    "filename": filename,
                    "content": content
                })

    logger.debug(f"Loaded {len(documents)} documents from {directory_path}")

    for doc in documents:
        logger.debug(f"Loaded document: {doc['filename']} with length {len(doc['content'])} characters")

    return documents



def chunk_strategy(text):
    logger.debug(f"Chunking strategy: Splitting text into sentences.")
    sentences = text.split('.')
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
    return sentences

def get_individual_chunks(documents):
    """
    Split each document into individual chunks (sentences) and return a list of all chunks.
    Each chunk is represented as a dictionary containing the filename and the chunk content.
    """
    chunks = []

    for doc in documents:
        chunk = chunk_strategy(doc['content'])
        for text_unit in chunk:
            chunks.append({
                "filename": doc['filename'],
                "chunk": text_unit
            })

    logger.debug(f"Total chunks created: {len(chunks)}")
    texts = [chunk['chunk'] for chunk in chunks]

    return chunks, texts



##################################
####### VECTOR PROCESSING ########
##################################

def build_vector_index(texts):
    """
    Generate embeddings for a list of texts using the SentenceTransformer model.
    """
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    embeddings = np.array(embeddings).astype("float32")

    logger.debug(f"Generated embeddings for {len(texts)} texts.")

    normalize_L2(embeddings) # Normalize the embeddings to unit length

    index = IndexFlatIP(embeddings.shape[1])  # Using Inner Product (IP)
    index.add(embeddings)

    logger.debug(f"FAISS index created with {index.ntotal} vectors of dimension {index.d}.")

    return index #, embeddings
    


##################################
######## QUERY PROCESSING ########
##################################

def query_index(index, query, top_k=3):
    """
    Query the FAISS index with a given text and return the top_k most similar chunks.
    """
    query_embedding = model.encode([query], show_progress_bar=False, normalize_embeddings=True)
    query_embedding = np.array(query_embedding).astype("float32")

    normalize_L2(query_embedding)  # Normalize the query embedding to unit length

    distances, indices = index.search(query_embedding, top_k)

    logger.debug(f"Query: '{query}' returned {len(indices[0])} results.")

    return distances[0], indices[0]


def user_loop(index, chunks):
    """
    Interactive loop for user to input queries and retrieve similar chunks from the index.
    """
    while True:
        query = input("Enter your query (or type 'exit' to quit): ")
        if query.lower() == 'exit':
            logger.debug("User exited the query loop.")
            break

        distances, indices = query_index(index, query)

        logger.debug(f"Query: '{query}' returned {len(indices)} results.")
        for i, idx in enumerate(indices):
            chunk_info = chunks[idx]
            logger.info(f"{i + 1}. Distance: {distances[i]:.4f}. Filename: {chunk_info['filename']}, Chunk: {chunk_info['chunk'][:50]}...")
        print("\n")


##################################
########## MAIN WORKFLOW  ########
##################################

def main():
    logger.info("Starting application...")
    documents = load_documents_from_directory()
    logger.info(f"Loaded {len(documents)} documents.")

    chunks, texts = get_individual_chunks(documents)

    index = build_vector_index(texts)
    logger.info(f"FAISS index built with {index.ntotal} vectors.")

    user_loop(index, chunks)
    logger.info("Application finished.")


if __name__ == "__main__":
    main()