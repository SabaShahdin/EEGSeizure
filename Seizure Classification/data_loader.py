# data_loader.py

import os
import csv
import mne
from logger import log

def load_edf_and_annotations(edf_path):

    log(f"Loading EDF file: {edf_path}")
    annotations = []
    label_counts = {}

    annotation_file = edf_path.replace(".edf", ".csv")

    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    except Exception as e:
        log(f"Failed to load EDF: {e}")
        return None, []

    if os.path.exists(annotation_file):
        with open(annotation_file, "r") as f:
            lines = f.readlines()[5:]
            reader = csv.reader(lines)

            for row in reader:
                try:
                    if not row or row[0].lower() == "channel":
                        continue

                    channel, start, stop, label, confidence = row
                    label = label.lower()

                    annotations.append({
                        "start": float(start),
                        "stop": float(stop),
                        "label": label
                    })

                    label_counts[label] = label_counts.get(label, 0) + 1

                except Exception as e:
                    log(f"Error parsing row: {row} | Exception: {e}")
    else:
        log(f"Annotation file not found: {annotation_file}")

    log(f"Total annotations loaded: {len(annotations)}")
    log(f"Annotation label counts: {label_counts}")

    return raw, annotations
