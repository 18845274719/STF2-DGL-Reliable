"""Evaluation metrics for window-level anomaly detection.

Implements AUROC, AUPRC, raw F1 / Precision / Recall / FAR (at a fixed
threshold, default the 99% quantile of normal scores) and point-adjusted
F1 (PA-F1) following the segment-adjustment convention of OmniAnomaly /
TranAD, applied at the window level.
"""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, f1_score, precision_score,
                             recall_score)


def compute_metrics(scores, labels, threshold=None, percentile=99.0):
    """Compute a full set of detection metrics.

    Args:
        scores: 1-D float array of anomaly scores (higher = more anomalous).
        labels: 1-D int array of binary ground-truth labels.
        threshold: explicit threshold; if None, uses the percentile of the
            normal (label==0) scores.
        percentile: percentile used when threshold is None.

    Returns:
        dict with keys: auroc, auprc, threshold, f1, precision, recall, far,
        pa_f1, pa_precision, pa_recall.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)

    # Filter out non-finite scores (defensive)
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        labels = labels[finite]

    if len(np.unique(labels)) < 2:
        auroc = float('nan')
        auprc = float('nan')
    else:
        auroc = float(roc_auc_score(labels, scores))
        auprc = float(average_precision_score(labels, scores))

    if threshold is None:
        normal_scores = scores[labels == 0]
        threshold = float(np.percentile(normal_scores, percentile)) if len(normal_scores) else float('nan')

    pred = (scores > threshold).astype(int)

    if len(np.unique(labels)) < 2:
        f1 = prec = rec = float('nan')
    else:
        f1 = float(f1_score(labels, pred, zero_division=0))
        prec = float(precision_score(labels, pred, zero_division=0))
        rec = float(recall_score(labels, pred, zero_division=0))

    tn = int(((labels == 0) & (pred == 0)).sum())
    fp = int(((labels == 0) & (pred == 1)).sum())
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else float('nan')

    pa_prec, pa_rec, pa_f1 = point_adjusted_metrics(labels, pred)

    return {
        'auroc': auroc,
        'auprc': auprc,
        'threshold': threshold,
        'f1': f1,
        'precision': prec,
        'recall': rec,
        'far': far,
        'pa_f1': pa_f1,
        'pa_precision': pa_prec,
        'pa_recall': pa_rec,
    }


def point_adjusted_metrics(y_true, y_pred):
    """Point-adjusted (segment-adjusted) precision/recall/F1.

    Every contiguous anomalous segment that has at least one detected point
    is counted as fully detected.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if len(y_true) != len(y_pred):
        raise ValueError('length mismatch')

    anomaly_state = False
    pa_pred = np.zeros_like(y_pred)
    for i in range(len(y_true)):
        if y_true[i] == 1 and y_pred[i] == 1 and not anomaly_state:
            anomaly_state = True
        elif y_true[i] == 0:
            anomaly_state = False
        pa_pred[i] = 1 if anomaly_state else 0

    tp = int((pa_pred == 1).sum())
    fp = int(((y_true == 0) & (pa_pred == 1)).sum())
    fn = int(((y_true == 1) & (pa_pred == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def best_f1(scores, labels):
    """Best F1 over all thresholds (via precision-recall curve)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(np.unique(labels)) < 2:
        return float('nan'), float('nan'), float('nan')
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    idx = int(np.argmax(f1))
    return float(f1[idx]), float(precision[idx]), float(recall[idx])
