# dataset_builder.py

from data_loader import load_edf_and_annotations
from preprocessing import preprocess
from feature_extraction import extract_features
from config import EXPECTED_CHANNELS, EXPECTED_FEATURE_VECTOR_LENGTH, LABEL_TYPE
from logger import log

def label_detection(label):
    return 1 if label in LABEL_TYPE else 0

def label_type(label):
    return LABEL_TYPE.get(label, -1)

def process_file_type(edf_path):

    raw, annotations = load_edf_and_annotations(edf_path)
    if raw is None:
        return [], []

    raw = preprocess(raw)
    max_time = raw.times[-1]

    feat_type, label_type_list = [], []

    for ann in annotations:

        start = ann["start"]
        stop = min(ann["stop"], max_time)

        if start >= stop:
            continue

        try:
            seg = raw.copy().crop(tmin=start, tmax=stop)
            data, _ = seg.get_data(return_times=True)

            if data.shape[0] < EXPECTED_CHANNELS:
                continue

            features = extract_features(data[:EXPECTED_CHANNELS])

            if len(features) != EXPECTED_FEATURE_VECTOR_LENGTH:
                continue

            det_lbl = label_detection(ann["label"])

            if det_lbl == 1:
                type_lbl = label_type(ann["label"])
                if type_lbl != -1:
                    feat_type.append(features)
                    label_type_list.append(type_lbl)

        except Exception as e:
            log(f"Error processing segment: {e}")

    return feat_type, label_type_list
