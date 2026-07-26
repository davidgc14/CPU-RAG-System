import functions.config # execute basic config before importing other modules
from functions.generative_model import answer_question
from log import create_logger


logger = create_logger(__name__)


if __name__ == "__main__":
    while True:
        question = input("Ask something to be found in the documents: ")
        answer = answer_question(question)
        print(f"\nAnswer: {answer}\n")