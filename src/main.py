# from sentence_transformers import SentenceTransformer
from datetime import datetime

from log import create_logger


logger = create_logger(__name__)
today = datetime.now().strftime('%Y%m%d')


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
    


