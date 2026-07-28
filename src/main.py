import logging
from time import time
start_time = time()

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from config.log import setup_logging
from config import settings

setup_logging()
logger = logging.getLogger(__name__)

from modules.generative_model import answer_question



app = FastAPI()

class Query(BaseModel):
    question: str

end_time = time()
logger.debug(f"Time needed to start application: {round(end_time - start_time)} sec")

@app.post("/ask")
def ask(query: Query):

    start_time = time()
    answer = answer_question(query.question)
    end_time = time()

    logger.debug(f"Time needed to process the query: {round(end_time - start_time)} sec")

    return {"answer": answer}


# Start server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_config=None)