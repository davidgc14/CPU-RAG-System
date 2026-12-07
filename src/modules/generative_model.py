import logging
import os

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from .embeddings import query_chunks



logger = logging.getLogger(__name__)


cache_dir = os.path.join(os.getenv('CACHE_ROOT', '/tmp/cache'), 'LLM')
repo_id = os.getenv('REPO_ID', 'TheBloke/Qwen2.5-0.5B-Instruct-GGUF')
model_name = os.getenv('GENERATIVE_MODEL', 'qwen2.5-0.5b-instruct-q4_k_m.gguf')


try:
    logger.debug("Downloading generative model or loading from cache.")
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=model_name,
        cache_dir=cache_dir
    )

    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_threads=2,
        verbose=False,
    )
    logger.debug(f"Model {model_name} loaded successfully.")
except Exception as e:
    logger.error(f"Unable to load Generative model. Message: {e}")
    raise RuntimeError(f"Unable to load generative model: {e}") from e



def generate_context(question):
    results = query_chunks(question)
    context = "\n".join(row["text"] for row in results)
    return context, results


def answer_question(question, model=llm, max_tokens=128, temperature=0.2,
                    return_sources=False):
    logger.info(f"User query: {question}")
    context, results = generate_context(question)

    prompt = [{
        "role": "system",
        "content": (
            "You are a RAG assistant.\n"
            "Use ONLY the provided context.\n"
            "Never use external knowledge.\n"
            "Answer in less than 50 words.\n"
            "If the answer is not in the context, reply exactly:\n"
            "\"I don't have enough information to answer this question.\""
        )
    }, {
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion:\n{question}"
    }]

    response = model.create_chat_completion(
        messages=prompt, max_tokens=max_tokens, temperature=temperature,
    )
    answer = response["choices"][0]["message"]["content"]
    logger.info(f"Response from generative model: {answer}")

    if return_sources:
        return {
            "answer": answer,
            "sources": [
                {
                    "filename": r["filename"],
                    "distance": float(r["distance"]),
                    "text": r["text"],
                }
                for r in results
            ],
        }
    return answer