import os
import mne
import csv
import numpy as np
import datetime
from scipy.signal import welch
import joblib
from scipy.stats import entropy, skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

LOG_FILE = "classification1.txt"
MODEL_DETECT = "trained_model_bandpower.pkl"
MODEL_TYPE = "seizure_type_model.pkl"
EXPECTED_CHANNELS = 20
FEATURES_PER_CHANNEL = 22
EXPECTED_FEATURE_VECTOR_LENGTH = EXPECTED_CHANNELS * FEATURES_PER_CHANNEL
TRAIN_DIR = r"F:\FYP\FYP_Project\data\raw\train"
LABEL_DETECT = {'bckg': 0, 'seizure': 1}

def log(msg):
    timestamp = datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    print(f"{timestamp} {msg}")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{timestamp} {msg}\n")


def label_detection(label):
    return LABEL_DETECT['seizure'] if label in LABEL_TYPE else LABEL_DETECT['bckg']


LABEL_TYPE = {
    'gnsz': 1,  # Generalized non-specific seizure
    'tcsz': 2,  # Tonic-clonic seizure
    'absz': 3,  # Absence seizure
    'tnsz': 4,  # Tonic seizure
    'mysz': 5,  # Myoclonic seizure
    'fnsz': 6,  # Focal non-specific seizure
    'cpsz': 7   # Complex partial seizure
}

def label_type(label):
    return LABEL_TYPE.get(label.strip().lower(), -1)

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


def preprocess(raw, l_freq=1.0, h_freq=70.0, notch_freq=50):
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    raw.notch_filter(freqs=notch_freq, verbose=False)
    return raw


def bandpower(data, sf, band):
    freqs, psd = welch(data, sf)
    idx = np.logical_and(freqs >= band[0], freqs <= band[1])
    return np.sum(psd[idx]) * (freqs[1] - freqs[0])

def hjorth_parameters(signal):
    first_deriv = np.diff(signal)
    second_deriv = np.diff(first_deriv)
    var_zero = np.var(signal)
    var_d1 = np.var(first_deriv)
    var_d2 = np.var(second_deriv)
    activity = var_zero
    mobility = np.sqrt(var_d1 / var_zero)
    complexity = np.sqrt(var_d2 / var_d1) / mobility
    return [activity, mobility, complexity]

def extract_features(data, sf=256):
    bands = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 70)
    }
    features = []
    for i, ch in enumerate(data):
        try:
            stats = [
                np.mean(ch),
                np.std(ch),
                np.ptp(ch),
                entropy(np.abs(ch) + 1e-10),
                skew(ch),
                kurtosis(ch)
            ]
            bp = [bandpower(ch, sf, b) for b in bands.values()]
            total_power = np.sum(bp) + 1e-10
            rel_bp = [b / total_power for b in bp]
            ratios = [bp[1]/(bp[2] + 1e-10), bp[3]/(bp[2] + 1e-10), bp[0]/(bp[2] + 1e-10)]
            hjorth = hjorth_parameters(ch)
            full_feat = stats + bp + rel_bp + ratios + hjorth
            full_feat = [0 if (np.isnan(x) or np.isinf(x)) else x for x in full_feat]
            features.extend(full_feat)
        except Exception as e:
            log(f"Error extracting features from channel {i+1}: {e}")
            return []
    return features


def process_file(edf_path):
    raw, annotations = load_edf_and_annotations(edf_path)
    if raw is None:
        return [], []
    raw = preprocess(raw)
    if raw is None:
        return [], []

    max_time = raw.times[-1]
    feat_type, label_type_list = [], []

    for ann in annotations:
        start, stop = ann["start"], min(ann["stop"], max_time)
        if start >= stop:
            continue
        try:
            seg = raw.copy().crop(tmin=start, tmax=stop)
            data, _ = seg.get_data(return_times=True)
            if data.shape[0] < EXPECTED_CHANNELS:
                log(f"Skipping: Not enough channels ({data.shape[0]} < {EXPECTED_CHANNELS})")
                continue
            features = extract_features(data[:EXPECTED_CHANNELS])
            if len(features) != EXPECTED_FEATURE_VECTOR_LENGTH:
                log(f"Skipping: Feature length mismatch {len(features)} != {EXPECTED_FEATURE_VECTOR_LENGTH}")
                continue
            det_lbl = label_detection(ann["label"])
            if det_lbl == 1:
                type_lbl = label_type(ann["label"])
                if type_lbl != -1:
                    feat_type.append(features)
                    label_type_list.append(type_lbl)
        except Exception as e:
            log(f"Error processing segment {start}-{stop}: {e}")
    return feat_type, label_type_list

def train_model(X, y, path, stage):
    assert all(len(x) == len(X[0]) for x in X), "Inconsistent feature lengths"
    X = np.array(X, dtype=np.float64)
    y = np.array(y)
    
    mask = np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]
    log(f"Training {stage} model with {len(X)} samples...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    joblib.dump(clf, path)

    y_pred = clf.predict(X_test)
    log(f"{stage} Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    log(f"{stage} Precision: {precision_score(y_test, y_pred, average='macro'):.4f}")
    log(f"{stage} Recall:    {recall_score(y_test, y_pred, average='macro'):.4f}")
    log(f"{stage} F1 Score:  {f1_score(y_test, y_pred, average='macro'):.4f}")
    log(classification_report(y_test, y_pred))

    # === CONFUSION MATRIX ===
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_TYPE.keys(), yticklabels=LABEL_TYPE.keys())
    plt.title(f"{stage} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{stage.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.close()



def main():
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)

    X_type, y_type = [], []
    for root, _, files in os.walk(TRAIN_DIR):
        for file in files:
            if file.endswith(".edf"):
                edf_path = os.path.join(root, file)
                ft, lt = process_file(edf_path)
                X_type.extend(ft)
                y_type.extend(lt)

    log(f"Total type classification segments: {len(X_type)}")

    # ✅ Save training features
    if X_type and y_type:
        X_train = np.array(X_type)
        y_train = np.array(y_type)
        np.save("X_train.npy", X_train)
        np.save("y_train.npy", y_train)
        log("Saved training features: X_train.npy and y_train.npy")
        
        # Train model
        train_model(X_type, y_type, MODEL_TYPE, "Type Classification")
    else:
        log("No type classification data.")


if __name__ == "__main__":
    main()
