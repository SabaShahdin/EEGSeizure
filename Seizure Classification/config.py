# config.py

LOG_FILE = "classification_log.txt"

MODEL_DETECT = "trained_model_bandpower.pkl"
MODEL_TYPE = "seizure_type_model.pkl"

EXPECTED_CHANNELS = 20
FEATURES_PER_CHANNEL = 22
EXPECTED_FEATURE_VECTOR_LENGTH = EXPECTED_CHANNELS * FEATURES_PER_CHANNEL

TRAIN_DIR = r"F:\FYP\FYP_Project\data\raw\train"

# Detection Labels
LABEL_DETECT = {
    'bckg': 0,
    'seizure': 1
}

# Type Labels (Multi-class)
LABEL_TYPE = {
    'gnsz': 1,
    'tcsz': 2,
    'absz': 3,
    'tnsz': 4,
    'mysz': 5,
    'fnsz': 6,
    'cpsz': 7
}
