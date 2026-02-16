# config.py

LOG_FILE = "training_log.txt"
MODEL_DETECT = "trained_model_seizure_detection.pkl"

EXPECTED_CHANNELS = 20
FEATURES_PER_CHANNEL = 22
EXPECTED_FEATURE_VECTOR_LENGTH = EXPECTED_CHANNELS * FEATURES_PER_CHANNEL

TRAIN_DIR = r"F:\FYP\code\New Folder\trains"

LABEL_DETECT = {
    'bckg': 0,
    'seizure': 1
}
