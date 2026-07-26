from time import time
start_time = time()

import functions.config # execute basic config before importing other modules
from functions.generative_model import answer_question
from log import create_logger


logger = create_logger(__name__)

end_time = time()
time_gap = round(end_time - start_time)
logger.debug(f"Time needed to set up the project: {time_gap} sec")

if __name__ == "__main__":
    while True:
        question = input("\nAsk something to be found in the documents (or type exit): ")
        if question == "exit":
            break

        start_time = time()

        answer = answer_question(question)

        end_time = time()
        time_gap = round(end_time - start_time)
        logger.debug(f"Time needed to process the query: {time_gap} sec")

        print('-------------------------------------------')

    logger.debug("Closing application...")