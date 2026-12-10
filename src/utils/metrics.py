"""Метрики качества ранжирования."""
import numpy as np


def recall_at_precision(y_true, scores, min_precision=0.70):
    """Максимальный recall среди порогов, где precision >= min_precision."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    if y.sum() == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1.0 - y)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / tp[-1]
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0
