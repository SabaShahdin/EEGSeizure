# main.py

import os
from config import LOG_FILE
from train_type import run_type_training

if __name__ == "__main__":

    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    run_type_training()
