# Privacy-First RAG System

A retrieval-augmented generation system that runs entirely locally on CPU. The system indexes plain-text documents, builds embeddings with SentenceTransformers, stores vectors in a FAISS index, and uses a local GGUF LLM to answer queries using only the retrieved context. No external API calls are made, and no data leaves the machine. Everything with less than 1GB of RAM.

![Demo GIF](assets/demo.gif)

[Jump into the live demo](https://cpu-rag-system.streamlit.app/)

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Quick start (local)](#quick-start-local)
- [Deployment (Streamlit Community Cloud)](#deployment-streamlit-community-cloud)
- [Configuration and environment variables](#configuration-and-environment-variables)
- [Models and cache](#models-and-cache)
- [Documents (corpus)](#documents-corpus)
- [Interfaces](#interfaces)
- [Guardrails](#guardrails)
- [Logs](#logs)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)

## Overview

The pipeline is straightforward:

1. Plain-text documents in `documents/` are split into chunks.
2. Each chunk is embedded with a SentenceTransformers model and normalised.
3. The vectors are added to a FAISS index (`IndexFlatIP`).
4. At query time, the question is embedded with the same model, the top `NUM_CHUNKS` most similar chunks are retrieved, and the chunks are passed to the local LLM as context.
5. The LLM is instructed to answer using *only* the retrieved context.

The primary interface is a Streamlit web app. A FastAPI module and a small CLI are also included for programmatic access and testing.

## Features

- **Fully offline.** Local embeddings and a local GGUF model; no external API calls.
- **CPU-only.** Runs on free-tier hosting; no GPU required.
- **Grounded answers.** The model is constrained to the retrieved context and instructed to refuse when the answer is not present.
- **Source attribution.** Retrieved chunks are shown alongside the answer with similarity scores.
- **Multilingual embeddings.** `paraphrase-multilingual-MiniLM-L12-v2` covers 50+ languages.
- **Suggested questions.** The Streamlit UI offers one-click sample questions adapted to the current corpus.
- **Configurable via environment variables** set in `src/config/env_config.py`.

## Project structure

```
CPU-RAG-System/
├── app.py                       # Streamlit app (primary interface)                    
├── requirements.txt
├── packages.txt                 # System packages (Streamlit Cloud)
├── documents/                   # Plain .txt corpus
│   ├── text-1.txt
│   ├── text-2.txt
│   └── ...
├── cache/                       # Model cache (gitignored)
├── logs/                        # Legacy; not used by the current logger
└── src/
    ├── config/
    │   ├── env_config.py        # Env vars and paths
    │   └── log_config.py        # Console logging setup
    ├── modules/
    │   ├── documents_processing.py
    │   ├── embeddings.py
    │   └── generative_model.py
    └── main.py                  # CLI entry point (optional)
```

## Requirements

- Python 3.11.
- ~1 GB of RAM for the reduced public demo (more with larger models or corpora).
- ~1.5 GB of disk for the model cache on first run (GGUF + embeddings).

## Quick start

```bash
# 1. Clone the repository
git clone https://github.com/davidgc14/CPU-RAG-System.git
cd CPU-RAG-System

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your documents
#    Place plain .txt files in documents/ (sample corpus is already included).

# 5. Run the Streamlit app
streamlit run app.py
```

The app will be available at `http://localhost:8501`. On first run, the embeddings model and the GGUF model are downloaded to `cache/`. This can take a few minutes depending on network speed.


## Configuration and environment variables

All runtime settings are set in `src/config/env_config.py`, which is imported once at startup. The defaults are:

| Variable | Default | Purpose |
|---|---|---|
| `PROJECT_ROOT` | auto-detected | Project root directory |
| `CACHE_ROOT` | `PROJECT_ROOT/cache` | Model cache directory |
| `NUM_CHUNKS` | `3` | Number of chunks retrieved per query |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Hugging Face embeddings model |
| `REPO_ID` | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | HF repo containing the GGUF file |
| `GENERATIVE_MODEL` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | GGUF filename to load |
| `HF_HUB_DISABLE_PROGRESS_BARS` | `1` | Silences Hugging Face download bars |

To override a value, edit `src/config/env_config.py` directly. The configuration module does not read from `.env` or from `st.secrets`, so the file is the single source of truth.

## Models and cache

- **Embeddings:** `intfloat/multilingual-e5-small` (multilingual, ~470 MB on disk).
- **Generative model:** `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, file `qwen2.5-0.5b-instruct-q4_k_m.gguf` (~1 GB).
- **Cache location:** `cache/` inside the project root. The folder is created automatically on first run.
- **Persistence:** on local runs, the cache persists between executions. On Streamlit Cloud, the filesystem is ephemeral and models are re-downloaded on every cold start.

To clear the cache and force a re-download, stop the app and delete the `cache/` directory.

## Documents (corpus)

- Place plain `.txt` files in `documents/`. The project reads all `*.txt` files at startup, chunks them, embeds them, and builds the FAISS index in memory.
- The repository ships with a sample corpus of **Fake Corporation Limited**, a fictional company. The five documents are business-legal and administrative artefacts designed to exercise the RAG on multi-document reasoning:
  - `text-1.txt` — Employee handbook excerpt.
  - `text-2.txt` — Master Services Agreement with a client.
  - `text-3.txt` — Data Protection and Privacy Policy.
  - `text-4.txt` — Procurement and Vendor Management Policy.
  - `text-5.txt` — Board meeting minutes.

To use your own corpus, replace the contents of `documents/` and restart the app. The index is rebuilt from scratch on every process start.

## Interfaces

### Streamlit UI (primary)

![Demo screenshot](assets/screenshot.png)

```bash
streamlit run app.py
```

The app shows suggested questions (chips), a free-text input, and the answer with its retrieved sources. 

### FastAPI (optional)

`main.py` exposes a single endpoint:

```bash
python src/main.py
# POST http://localhost:8000/ask  {"question": "..."}
# -> {"answer": "..."}
```

The FastAPI layer is useful for programmatic access or embedding the system into another service. It is not used by the public demo.

## Guardrails

The LLM is instructed via the system prompt to:

- Use **only** the provided context.
- Never use external knowledge.
- Reply with a fixed refusal when the answer is not in the context:
  > *I don't have enough information to answer this question.*

Because the model is small, occasional hallucinations are still possible. The demo is intended to illustrate the pipeline, not to be a production-grade assistant.

## Logs

The application now logs **only to stdout** (console). There is no file logging. This is by design, because Streamlit Cloud captures stdout in its log viewer.


## Reduced demo note

The public demo uses the same pipeline as the local version but with a reduced configuration:

- The LLM is quantised to Q4, which fits within the free-tier RAM budget.
- The corpus is a five-document sample (Fake Corporation), not a production corpus.
- The embedding model is a small multilingual model.

The code supports larger models and larger corpora without modification; only the environment variables in `src/config/env_config.py` need to change.

## Roadmap

- Dockerisation (in progress; not yet implemented in the repository).
- Multi-query retrieval (expand the user question into several sub-queries before ranking).
- Cross-encoder reranking of retrieved chunks.
- Hybrid retrieval (BM25 + dense).

---

For more details on the internals, inspect the source files under `src/`.