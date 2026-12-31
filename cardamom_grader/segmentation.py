"""From-scratch segmentation: Otsu thresholding and binary morphology.

No OpenCV, no scikit-image: Otsu's method, erosion/dilation/opening/closing
are implemented directly with NumPy.
"""
from __future__ import annotations

import numpy as np


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu threshold maximising between-class variance."""
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("otsu_threshold needs at least one value")
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    hist = hist.astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight_bg = np.cumsum(hist)
    weight_fg = np.cumsum(hist[::-1])[::-1]
    mean_bg = np.cumsum(hist * centres) / np.maximum(weight_bg, 1e-12)
    total_mean = (hist * centres).sum() / hist.sum()
    mean_fg = (total_mean * hist.sum() - np.cumsum(hist * centres)) / \
        np.maximum(weight_fg - hist, 1e-12)
    # Between-class variance for a split after bin i.
    w0 = weight_bg / hist.sum()
    w1 = 1.0 - w0
    between = w0 * w1 * (mean_bg - mean_fg) ** 2
    between[-1] = -1.0
    return float(centres[int(np.argmax(between))])


def foreground_score(image: np.ndarray) -> np.ndarray:
    """Per-pixel 'capsule-ness' versus a plain grey-brown tray.

    The tray is low-saturation and mid-bright. Capsules are saturated
    (green / pale yellow / cream) or dark (mould, split seeds). The score
    combines saturation, excess green and darkness.
    """
    img = np.asarray(image, dtype=float)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    saturation = img.max(axis=2) - img.min(axis=2)
    excess_green = 2.0 * g - r - b
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    darkness = np.clip(0.52 - luminance, 0.0, None)
    return saturation + 0.6 * np.clip(excess_green, 0, None) + 0.85 * darkness


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys = slice(max(dy, 0), h + min(dy, 0))
    xs = slice(max(dx, 0), w + min(dx, 0))
    yt = slice(max(-dy, 0), h + min(-dy, 0))
    xt = slice(max(-dx, 0), w + min(-dx, 0))
    out[ys, xs] = mask[yt, xt]
    return out


def erode(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out &= _shift(m, dy, dx)
    return out


def dilate(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    out = np.zeros_like(m)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= _shift(m, dy, dx)
    return out


def opening(mask: np.ndarray) -> np.ndarray:
    return dilate(erode(mask))


def closing(mask: np.ndarray) -> np.ndarray:
    return erode(dilate(mask))


def segment(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (foreground mask, Otsu threshold used on the score image).

    The Otsu threshold is floored so that a tray with few capsules does not
    produce a threshold so low that tray noise becomes foreground.
    """
    score = foreground_score(image)
    # Clip before Otsu: deep-green capsules score far above pale/bleached
    # ones, and unclipped Otsu would split green-vs-pale instead of
    # tray-vs-capsule, losing exactly the defective capsules that matter.
    thr = float(np.clip(otsu_threshold(np.clip(score, 0.0, 0.45)),
                        0.16, 0.34))
    mask = score > thr
    mask = closing(mask)     # bridge ridge gaps / split lines
    mask = opening(mask)     # remove isolated noise specks
    mask = closing(mask)
    return mask, float(thr)
