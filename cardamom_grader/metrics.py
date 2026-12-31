"""Classification and detection metrics, implemented directly."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int = 5) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(np.asarray(y_true, dtype=int),
                    np.asarray(y_pred, dtype=int)):
        cm[t, p] += 1
    return cm


def classification_metrics(y_true, y_pred, n_classes: int = 5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix(y_true, y_pred, n_classes)
    per_class = []
    for c in range(n_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class.append({"precision": float(precision),
                          "recall": float(recall), "f1": float(f1),
                          "support": int(cm[c, :].sum())})
    return {
        "accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else 0.0,
        "macro_f1": float(np.mean([p["f1"] for p in per_class])),
        "grade_mae": float(np.mean(np.abs(y_true - y_pred)))
        if len(y_true) else 0.0,
        "within_one_grade": float(np.mean(np.abs(y_true - y_pred) <= 1))
        if len(y_true) else 0.0,
        "per_class": per_class,
        "confusion": cm.tolist(),
        "n": int(len(y_true)),
    }


def match_detections(detections: list[dict], ground_truth: list,
                     max_distance: float = 22.0):
    """Greedy nearest-centre matching. Returns (pairs, fp, fn) where pairs
    are (detection_index, ground_truth_index, distance)."""
    candidates = []
    for di, det in enumerate(detections):
        for gi, gt in enumerate(ground_truth):
            dist = float(np.hypot(det["centre_y"] - gt.centre_y,
                                  det["centre_x"] - gt.centre_x))
            if dist <= max_distance:
                candidates.append((dist, di, gi))
    candidates.sort()
    used_d, used_g, pairs = set(), set(), []
    for dist, di, gi in candidates:
        if di in used_d or gi in used_g:
            continue
        used_d.add(di)
        used_g.add(gi)
        pairs.append((di, gi, dist))
    return pairs, len(detections) - len(pairs), len(ground_truth) - len(pairs)


def detection_metrics(tp: int, fp: int, fn: int,
                      count_errors: list[int]) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn),
        "precision": float(precision), "recall": float(recall),
        "f1": float(f1),
        "count_mae_per_tray": float(np.mean(np.abs(count_errors)))
        if count_errors else 0.0,
    }
