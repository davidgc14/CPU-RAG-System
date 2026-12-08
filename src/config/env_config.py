import logging
import os

logger = logging.getLogger(__name__)



# Define main folder path
project_root = os.path.abspath(__file__)
while not os.path.basename(project_root) == 'src':
    project_root = os.path.dirname(project_root)
project_root = os.path.dirname(project_root)


os.environ['PROJECT_ROOT'] = project_root
logger.debug(f"Project root set to: {project_root}")

# Minimize messages from Hugging face
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


# Define number of chunks to retrieve for each query
os.environ['NUM_CHUNKS'] = '3'

# Define embedding model to use
os.environ['EMBEDDING_MODEL'] = 'intfloat/multilingual-e5-small'

# Define generative model parameters
os.environ['REPO_ID'] = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
os.environ['GENERATIVE_MODEL'] = "qwen2.5-0.5b-instruct-q4_k_m.gguf"

# Define cache folder
cache_dir = os.path.join(project_root, 'cache')
os.environ['CACHE_ROOT'] = cache_dir
os.makedirs(cache_dir, exist_ok=True)