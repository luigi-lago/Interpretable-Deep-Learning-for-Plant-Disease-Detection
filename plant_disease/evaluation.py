"""Test-set metrics and paired comparison of two classifiers.

The original comparison reported accuracy and weighted F1 only. With classes that
range from 152 to 5,507 images, weighted F1 is dominated by the large classes, so
this module adds macro F1, per-class metrics, the confusion matrix and two paired
tests on the same test images:

* McNemar's exact test on the images where exactly one model is right;
* a paired bootstrap confidence interval for the accuracy difference.
"""
from math import comb
from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)


def summary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Accuracy, macro F1 and weighted F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "n": int(len(y_true)),
    }


def per_class_report(y_true, y_pred, class_names: Optional[Sequence[str]] = None) -> Dict:
    """Precision, recall, F1 and support per class (scikit-learn's report as a dict)."""
    labels = list(range(len(class_names))) if class_names is not None else None
    return classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                 output_dict=True, zero_division=0)


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def mcnemar_exact(y_true, pred_a, pred_b) -> Dict[str, float]:
    """McNemar's exact (binomial) test for two classifiers on the same samples.

    b = images model A gets right and model B gets wrong; c = the reverse.
    Under the null hypothesis of equal error rates, b ~ Binomial(b + c, 0.5).
    Returns b, c and the two-sided p-value.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n = b + c
    if n == 0:
        return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": 1.0}
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(min(1.0, 2 * tail))}


def paired_bootstrap_accuracy_diff(y_true, pred_a, pred_b, n_boot: int = 10_000,
                                   seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
    """Percentile bootstrap CI for accuracy(A) - accuracy(B), resampling test images."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    diff_per_image = (pred_a == y_true).astype(float) - (pred_b == y_true).astype(float)
    rng = np.random.default_rng(seed)
    n = len(diff_per_image)
    boots = np.array([diff_per_image[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(diff_per_image.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": n_boot}
