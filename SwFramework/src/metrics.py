from __future__ import annotations

import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def print_classification_summary(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> None:
    print("\nPer-class summary:")
    print("class precision recall f1 support")
    for idx, class_name in enumerate(class_names):
        true_positive = int(np.sum((y_true == idx) & (y_pred == idx)))
        false_positive = int(np.sum((y_true != idx) & (y_pred == idx)))
        false_negative = int(np.sum((y_true == idx) & (y_pred != idx)))
        support = int(np.sum(y_true == idx))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"{class_name} {precision:.4f} {recall:.4f} {f1:.4f} {support}")
