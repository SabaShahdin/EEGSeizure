# model.py

import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from logger import log
from config import LABEL_TYPE

def train_model(X, y, model_path, stage):

    X = np.array(X, dtype=np.float64)
    y = np.array(y)

    mask = np.all(np.isfinite(X), axis=1)
    X, y = X[mask], y[mask]

    log(f"Training {stage} model with {len(X)} samples...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        stratify=y,
        test_size=0.2,
        random_state=42
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    joblib.dump(clf, model_path)

    y_pred = clf.predict(X_test)

    log(f"{stage} Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    log(f"{stage} Precision: {precision_score(y_test, y_pred, average='macro'):.4f}")
    log(f"{stage} Recall:    {recall_score(y_test, y_pred, average='macro'):.4f}")
    log(f"{stage} F1 Score:  {f1_score(y_test, y_pred, average='macro'):.4f}")
    log(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_TYPE.keys(),
        yticklabels=LABEL_TYPE.keys()
    )

    plt.title(f"{stage} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{stage.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.close()
