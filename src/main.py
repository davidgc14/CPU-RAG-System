from time import time
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import logging
from log_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

import functions.config # execute basic config before importing other modules
from functions.generative_model import answer_question


app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask(query: Query):

    start_time = time()
    answer = answer_question(query.question)
    end_time = time()

    logger.debug(f"Time needed to process the query: {round(end_time - start_time)} sec")

    return {"answer": answer}


# Start server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)