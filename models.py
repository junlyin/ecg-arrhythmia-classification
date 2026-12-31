import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config import RANDOM_STATE


def build_models():
    return {
        "随机森林": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "线性支持向量机": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        max_iter=30000,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(model, x_test, y_test, labels, target_names):
    y_pred = model.predict(x_test)

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "weighted_precision": float(
            precision_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_test, y_pred, average="weighted", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "per_class": report,
    }

    return metrics, cm, y_pred
