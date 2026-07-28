from pathlib import Path
import os


# ============================================================
# Project paths
# ============================================================

def find_project_root(marker="Dockerfile") -> Path:
    current = Path(__file__).resolve()

    while current != current.parent:
        if (current / marker).exists():
            return current

        current = current.parent

    raise RuntimeError(
        f"Could not find project root using marker {marker}"
    )

PROJECT_ROOT = find_project_root()

SRC_ROOT = PROJECT_ROOT / "src"

MODELS_ROOT = PROJECT_ROOT / "models"

DOCUMENTS_ROOT = PROJECT_ROOT / "documents"

VECTOR_STORE_ROOT = PROJECT_ROOT / "vectors"


# ============================================================
# Hugging Face configuration
# ============================================================

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

# ============================================================
# Embedding model
# ============================================================

EMBEDDING_FOLDER = MODELS_ROOT / "embedding"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


# ============================================================
# Generative model
# ============================================================

GENERATIVE_FOLDER = MODELS_ROOT / "LLM"

GENERATIVE_REPO = os.getenv(
    "GENERATIVE_REPO",
    "bartowski/Qwen2.5-3B-Instruct-GGUF"
)


GENERATIVE_MODEL = os.getenv(
    "GENERATIVE_MODEL",
    "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
)


# ============================================================
# RAG parameters
# ============================================================

NUM_CHUNKS = int(
    os.getenv(
        "NUM_CHUNKS",
        "3"
    )
)