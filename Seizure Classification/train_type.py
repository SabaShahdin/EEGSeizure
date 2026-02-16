# train_type.py

import os
import numpy as np
from config import TRAIN_DIR, MODEL_TYPE
from dataset_builder import process_file_type
from model import train_model
from logger import log

def run_type_training():

    X_type, y_type = [], []

    for root, _, files in os.walk(TRAIN_DIR):
        for file in files:
            if file.endswith(".edf"):
                edf_path = os.path.join(root, file)
                ft, lt = process_file_type(edf_path)
                X_type.extend(ft)
                y_type.extend(lt)

    log(f"Total type classification segments: {len(X_type)}")

    if X_type:
        np.save("X_train.npy", np.array(X_type))
        np.save("y_train.npy", np.array(y_type))
        train_model(X_type, y_type, MODEL_TYPE, "Type Classification")
    else:
        log("No type classification data found.")
