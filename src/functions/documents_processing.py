import os
from log import create_logger

logger = create_logger(__name__)

project_root = os.environ['PROJECT_ROOT'] 



####################################
##### DOCUMENT MANAGEMENT FUNC #####
####################################


def get_documents_path():
    documents_path = os.path.join(project_root, 'documents')
    if not os.path.exists(documents_path):
        logger.error(f"Documents directory '{documents_path}' does not exist. Please create it and try again.")
        raise FileNotFoundError(f"Documents directory '{documents_path}' does not exist. Please create it and try again.")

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
    sentences = text.split('.')
    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
    return sentences


def get_individual_chunks(documents):
    """
    Split each document into individual chunks (sentences) and return a list of all chunks.
    Each chunk is represented as a dictionary containing the filename and the chunk content.
    """
    chunks = []

    logger.debug(f"Current chunking strategy: Splitting text into sentences.")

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


###############################
###### MAIN FUNCTION ##########
###############################

def get_chunks_from_documents():
    documents = load_documents_from_directory()
    chunks, texts = get_individual_chunks(documents)
    return chunks, texts