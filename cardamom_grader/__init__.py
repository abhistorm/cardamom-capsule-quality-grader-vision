"""Synthetic cardamom capsule quality grader (computer vision, from scratch)."""
from .baseline import colour_rule_grade, colour_rule_predict
from .components import FEATURE_NAMES, connected_components, detect_capsules
from .metrics import classification_metrics, detection_metrics, match_detections
from .mlp import MLPClassifier
from .pipeline import collect_split, run_experiment
from .renderer import GRADES, Capsule, render_tray
from .segmentation import foreground_score, otsu_threshold, segment

__all__ = [
    "GRADES", "Capsule", "render_tray", "otsu_threshold", "foreground_score",
    "segment", "connected_components", "detect_capsules", "FEATURE_NAMES",
    "MLPClassifier", "colour_rule_grade", "colour_rule_predict",
    "classification_metrics", "detection_metrics", "match_detections",
    "collect_split", "run_experiment",
]
__version__ = "1.0.0"
