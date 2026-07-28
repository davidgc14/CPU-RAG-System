import logging
import os

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

from .embeddings import query_chunks



logger = logging.getLogger(__name__)


cache_dir = os.path.join(os.environ['CACHE_ROOT'], 'LLM')
repo_id = os.environ['REPO_ID']
model_name = os.environ['GENERATIVE_MODEL']


try:
    logger.debug("Downloading generative model or loading from cache.")
    model_path = hf_hub_download(
        repo_id=repo_id,
        filename=model_name,
        cache_dir=cache_dir
    )

    n_threads = min(os.cpu_count(), 4)
    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_threads=n_threads,
        verbose=False,
    )
    logger.debug(f"Model {model_name} loaded successfully.")
except Exception as e:
    logger.error(f"Unable to load Generative model. Message: {e}")
    raise "Unable to load models"


def generate_context(question):
    context = ""

    results = query_chunks(question)

    for row in results:
        chunk = row["text"]
        context += chunk + "\n"

    # logger.debug(f"Context retrieved: {context[:50]}...")
    return context



def answer_question(question, model=llm, max_tokens=128, temperature=0.2):

    logger.info(f"User query: {question}")
    context = generate_context(question)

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
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{question}"
        }
    ]

    response = model.create_chat_completion(
            messages=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    answer = response["choices"][0]["message"]["content"]

    logger.info(f"Response from generative model: {answer}")

    return answer