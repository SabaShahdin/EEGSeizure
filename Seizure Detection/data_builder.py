# dataset_builder.py

from data_loader import load_edf_and_annotations, label_detection
from preprocessing import preprocess
from feature_extraction import extract_features
from config import EXPECTED_CHANNELS, EXPECTED_FEATURE_VECTOR_LENGTH
from logger import log

def process_file_detection(edf_path):

    raw, annotations = load_edf_and_annotations(edf_path)
    if raw is None:
        return [], []

    raw = preprocess(raw)
    max_time = raw.times[-1]

    features, labels = [], []

    for ann in annotations:

        start = ann["start"]
        stop = min(ann["stop"], max_time)

        if start >= stop:
            continue

        try:
            seg = raw.copy().crop(tmin=start, tmax=stop)
            data, _ = seg.get_data(return_times=True)

            if data.shape[0] < EXPECTED_CHANNELS:
                log("Skipping: Not enough channels")
                continue

            feat = extract_features(data[:EXPECTED_CHANNELS])

            if len(feat) != EXPECTED_FEATURE_VECTOR_LENGTH:
                log("Skipping: Feature length mismatch")
                continue

            label = label_detection(ann["label"])

            features.append(feat)
            labels.append(label)

        except Exception as e:
            log(f"Error processing segment: {e}")

    return features, labels
