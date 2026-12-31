"""Connected components (two-pass union-find, from scratch) and
per-capsule feature extraction. No OpenCV / scikit-image."""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "area", "bbox_w", "bbox_h", "aspect_bbox", "extent", "perimeter",
    "circularity", "length_est", "width_est", "aspect_moments",
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
    "mean_excess_green", "mean_saturation", "mean_luminance",
    "green_frac", "pale_frac", "bleached_frac", "dark_frac",
    "yellow_frac", "gradient_mean", "luminance_std",
]


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connectivity two-pass labelling with union-find. Labels start at 1."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for y in range(h):
        row = m[y]
        for x in range(w):
            if not row[x]:
                continue
            neigh = []
            if x > 0 and labels[y, x - 1]:
                neigh.append(int(labels[y, x - 1]))
            if y > 0:
                if labels[y - 1, x]:
                    neigh.append(int(labels[y - 1, x]))
                if x > 0 and labels[y - 1, x - 1]:
                    neigh.append(int(labels[y - 1, x - 1]))
                if x + 1 < w and labels[y - 1, x + 1]:
                    neigh.append(int(labels[y - 1, x + 1]))
            if not neigh:
                parent.append(len(parent))
                labels[y, x] = len(parent) - 1
            else:
                labels[y, x] = min(neigh)
                for n in neigh:
                    union(int(labels[y, x]), n)
    # Second pass: resolve roots and compact to 1..K.
    roots = np.array([find(i) for i in range(len(parent))], dtype=np.int32)
    resolved = roots[labels]
    uniq = [u for u in np.unique(resolved) if u != 0]
    remap = {int(u): i + 1 for i, u in enumerate(uniq)}
    out = np.zeros_like(labels)
    for old, new in remap.items():
        out[resolved == old] = new
    return out, len(uniq)


def _perimeter(comp: np.ndarray) -> int:
    padded = np.pad(comp, 1)
    boundary = comp & (~padded[:-2, 1:-1] | ~padded[2:, 1:-1]
                       | ~padded[1:-1, :-2] | ~padded[1:-1, 2:])
    return int(boundary.sum())


def extract_features(image: np.ndarray, labels: np.ndarray, label: int,
                     ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    img = np.asarray(image, dtype=float)
    pixels = img[ys, xs]                       # (N, 3)
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    area = float(len(ys))
    bbox_h = float(ys.max() - ys.min() + 1)
    bbox_w = float(xs.max() - xs.min() + 1)
    comp = labels[ys.min():ys.max() + 1, xs.min():xs.max() + 1] == label
    perim = float(max(_perimeter(comp), 1))
    # Second moments -> length/width estimates (4*sqrt(eigenvalue)).
    coords = np.stack([ys - ys.mean(), xs - xs.mean()], axis=1).astype(float)
    cov = coords.T @ coords / max(area, 1.0)
    eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
    length = 4.0 * np.sqrt(max(eig[0], 0.0))
    width = 4.0 * np.sqrt(max(eig[1], 0.0)) if len(eig) > 1 else 1.0
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    saturation = pixels.max(axis=1) - pixels.min(axis=1)
    excess_green = 2.0 * g - r - b
    # Texture: mean gradient magnitude inside the component bounding box.
    grey = img.mean(axis=2)
    gy, gx = np.gradient(grey)
    grad = np.sqrt(gx ** 2 + gy ** 2)[ys, xs]
    feats = np.array([
        area, bbox_w, bbox_h,
        max(bbox_w, bbox_h) / max(min(bbox_w, bbox_h), 1.0),
        area / max(bbox_w * bbox_h, 1.0), perim,
        4.0 * np.pi * area / (perim ** 2), length, width,
        length / max(width, 1.0),
        r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
        excess_green.mean(), saturation.mean(), luminance.mean(),
        float(np.mean((g > r + 0.05) & (g > b + 0.05))),
        float(np.mean((r > 0.55) & (g > 0.55) & (b < 0.5))),
        float(np.mean((r > 0.68) & (g > 0.64) & (b > 0.4))),
        float(np.mean(luminance < 0.28)),
        float(np.mean((r > 0.45) & (g > 0.45) & (b < 0.32))),
        float(grad.mean()), float(luminance.std()),
    ], dtype=float)
    assert len(feats) == len(FEATURE_NAMES)
    return feats


def detect_capsules(image: np.ndarray, mask: np.ndarray,
                    min_area: int = 90, max_area: int = 2600) -> list[dict]:
    """Label the mask and return one dict per plausible capsule."""
    labels, k = connected_components(mask)
    detections = []
    for label in range(1, k + 1):
        ys, xs = np.nonzero(labels == label)
        if not (min_area <= len(ys) <= max_area):
            continue
        detections.append({
            "label": label,
            "centre_y": float(ys.mean()), "centre_x": float(xs.mean()),
            "area": int(len(ys)),
            "features": extract_features(image, labels, label, ys, xs),
            "bbox": (int(ys.min()), int(xs.min()),
                     int(ys.max()), int(xs.max())),
        })
    return detections
