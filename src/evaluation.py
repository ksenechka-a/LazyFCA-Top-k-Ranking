import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def classification_metrics(y, prob, threshold=0.5):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(prob) >= threshold

    # Compare predicted labels with the true labels
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    fn = int(np.sum((y == 1) & ~pred))
    tn = int(np.sum((y == 0) & ~pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": float(threshold),
    }


def choose_threshold(y, prob):
    # A fixed, moderate grid avoids choosing a distinct threshold for every sample
    grid = np.unique(np.r_[np.arange(0.05, 0.951, 0.025), 0.5])
    pred = np.asarray(prob)[:, None] >= grid[None, :]
    y = np.asarray(y)
    tp = np.sum(pred & (y[:, None] == 1), axis=0)
    fp = np.sum(pred & (y[:, None] == 0), axis=0)
    fn = np.sum(~pred & (y[:, None] == 1), axis=0)
    f1 = np.divide(
        2 * tp, 2 * tp + fp + fn, out=np.zeros(len(grid)), where=(2 * tp + fp + fn) > 0
    )
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    idx = best[np.argmin(np.abs(grid[best] - 0.5))]

    return float(grid[idx]), float(f1[idx])
