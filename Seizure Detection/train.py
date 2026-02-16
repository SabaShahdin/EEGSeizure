# train.py

import os
import numpy as np
from config import TRAIN_DIR, MODEL_DETECT
from dataset_builder import process_file_detection
from model import train_model
from logger import log

def run_training():

    X_det, y_det = [], []

    for root, _, files in os.walk(TRAIN_DIR):
        for file in files:
            if file.endswith(".edf"):
                edf_path = os.path.join(root, file)
                xf, yf = process_file_detection(edf_path)
                X_det.extend(xf)
                y_det.extend(yf)

    log(f"Total detection segments: {len(X_det)}")

    if X_det:
        np.save("X_det.npy", np.array(X_det))
        np.save("y_det.npy", np.array(y_det))
        train_model(X_det, y_det, MODEL_DETECT, "Seizure Detection")
    else:
        log("No detection data found.")
