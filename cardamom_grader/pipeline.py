"""End-to-end experiment: render trays -> segment -> detect -> grade.

Splits are tray-disjoint: no tray (and therefore no capsule) appears in
more than one of train / validation / test. Grading is evaluated only on
detected capsules matched to ground truth, so detection failures are
reported separately instead of being hidden inside grading accuracy.
"""
from __future__ import annotations

import numpy as np

from .baseline import colour_rule_predict
from .components import FEATURE_NAMES, detect_capsules
from .metrics import classification_metrics, detection_metrics, match_detections
from .mlp import MLPClassifier
from .renderer import GRADES, render_tray
from .segmentation import segment


def collect_split(rng: np.random.Generator, n_trays: int,
                  brightness: float = 1.0, warm_shift: float = 0.0,
                  keep_examples: int = 0) -> dict:
    """Render trays, detect capsules, match to ground truth."""
    features, labels, defects = [], [], []
    tp = fp = fn = 0
    count_errors: list[int] = []
    examples = []
    total_gt = 0
    for tray_idx in range(n_trays):
        image, capsules = render_tray(rng, brightness=brightness,
                                      warm_shift=warm_shift)
        mask, _thr = segment(image)
        detections = detect_capsules(image, mask)
        pairs, tray_fp, tray_fn = match_detections(detections, capsules)
        tp += len(pairs)
        fp += tray_fp
        fn += tray_fn
        total_gt += len(capsules)
        count_errors.append(len(detections) - len(capsules))
        for di, gi, _dist in pairs:
            features.append(detections[di]["features"])
            labels.append(capsules[gi].grade)
            defects.append(capsules[gi].defect)
        if tray_idx < keep_examples:
            examples.append({"image": image, "mask": mask,
                             "capsules": capsules,
                             "detections": detections, "pairs": pairs})
    return {
        "x": np.array(features, dtype=float) if features
        else np.zeros((0, len(FEATURE_NAMES))),
        "y": np.array(labels, dtype=int),
        "defects": defects,
        "detection": detection_metrics(tp, fp, fn, count_errors),
        "n_trays": n_trays, "n_ground_truth_capsules": total_gt,
        "examples": examples,
    }


def run_experiment(seed: int = 42, n_train_trays: int = 90,
                   n_val_trays: int = 25, n_test_trays: int = 35,
                   epochs: int = 160) -> dict:
    rng = np.random.default_rng(seed)
    train = collect_split(rng, n_train_trays)
    val = collect_split(rng, n_val_trays)
    test = collect_split(rng, n_test_trays, keep_examples=3)
    # Lighting-shift stress test: dimmer and warmer light, same pipeline,
    # model trained only on normal lighting. Fresh trays from the same RNG
    # stream, so still tray-disjoint from training.
    shifted = collect_split(rng, n_test_trays, brightness=0.78,
                            warm_shift=0.07)

    model = MLPClassifier(n_features=train["x"].shape[1], seed=seed)
    model.fit(train["x"], train["y"], epochs=epochs, seed=seed)

    def grade_block(split: dict) -> dict:
        return {
            "mlp": classification_metrics(split["y"],
                                          model.predict(split["x"])),
            "colour_rule": classification_metrics(
                split["y"], colour_rule_predict(split["x"])),
            "detection": split["detection"],
            "n_trays": split["n_trays"],
            "n_ground_truth_capsules": split["n_ground_truth_capsules"],
            "n_matched_capsules": int(len(split["y"])),
        }

    results = {
        "seed": seed,
        "data": "fully synthetic procedural renders; no real photographs",
        "grades": GRADES,
        "feature_names": FEATURE_NAMES,
        "split": "tray-disjoint train/val/test; grading on matched "
                 "detections only",
        "train": {"n_trays": n_train_trays,
                  "n_matched_capsules": int(len(train["y"])),
                  "detection": train["detection"]},
        "validation": grade_block(val),
        "test": grade_block(test),
        "lighting_shift_test": {
            **grade_block(shifted),
            "brightness": 0.78, "warm_shift": 0.07,
            "note": "dimmer, warmer light; model and thresholds unchanged",
        },
        "training_history": model.history_,
    }
    return {"results": results, "model": model, "train": train,
            "val": val, "test": test, "shifted": shifted}
