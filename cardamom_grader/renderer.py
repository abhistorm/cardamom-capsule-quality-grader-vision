"""Procedural synthetic cardamom tray renderer.

Everything here is synthetic and generated from a seed. No real photographs,
no real grading labels, and no claim about real-world cardamom appearance
beyond a deliberately simplified visual analogy: green ribbed capsules on a
plain tray, with bleaching, shrivelling, splitting, mould spots and pale
immature colouring as defect cues.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRADES = ["premium_green", "good", "fair", "defective", "reject"]
GRADE_PROBS = np.array([0.28, 0.27, 0.20, 0.15, 0.10])

# Base RGB (0..1) per grade before per-capsule jitter. Adjacent grades
# deliberately overlap once jitter, shading and lighting are applied.
_BASE_COLOUR = {
    0: np.array([0.13, 0.52, 0.20]),
    1: np.array([0.24, 0.58, 0.24]),
    2: np.array([0.48, 0.62, 0.28]),
    3: np.array([0.55, 0.55, 0.30]),
    4: np.array([0.42, 0.44, 0.26]),
}
_DEFECTS = {
    0: ["none"],
    1: ["none", "light_bleach"],
    2: ["immature_pale", "light_bleach"],
    3: ["bleached", "shrivelled", "split_partial"],
    4: ["mould", "split_open", "bleached_shrivelled"],
}


@dataclass
class Capsule:
    centre_y: float
    centre_x: float
    semi_major: float
    semi_minor: float
    angle: float
    grade: int
    defect: str
    colour: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def as_dict(self) -> dict:
        return {
            "centre_y": float(self.centre_y), "centre_x": float(self.centre_x),
            "semi_major": float(self.semi_major),
            "semi_minor": float(self.semi_minor), "angle": float(self.angle),
            "grade": int(self.grade), "grade_name": GRADES[self.grade],
            "defect": self.defect,
        }


def sample_capsule(rng: np.random.Generator, cy: float, cx: float) -> Capsule:
    grade = int(rng.choice(5, p=GRADE_PROBS))
    defect = str(rng.choice(_DEFECTS[grade]))
    # Premium capsules tend to be larger/plumper; shrivelled ones narrower.
    a = float(rng.normal(21.0 - 1.1 * grade, 2.2))
    b = float(rng.normal(10.0 - 0.55 * grade, 1.1))
    if "shrivelled" in defect:
        b *= float(rng.uniform(0.62, 0.8))
        a *= float(rng.uniform(0.88, 0.97))
    a = float(np.clip(a, 13.0, 25.0))
    b = float(np.clip(b, 4.5, 12.5))
    colour = _BASE_COLOUR[grade] + rng.normal(0, 0.045, size=3)
    if defect == "immature_pale":
        colour = np.array([0.66, 0.70, 0.36]) + rng.normal(0, 0.04, size=3)
    return Capsule(cy, cx, a, b, float(rng.uniform(0, np.pi)), grade,
                   defect, np.clip(colour, 0.02, 0.95))


def _draw_capsule(img: np.ndarray, cap: Capsule,
                  rng: np.random.Generator) -> None:
    h, w, _ = img.shape
    r = int(np.ceil(cap.semi_major)) + 3
    y0, y1 = max(0, int(cap.centre_y) - r), min(h, int(cap.centre_y) + r + 1)
    x0, x1 = max(0, int(cap.centre_x) - r), min(w, int(cap.centre_x) + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
    dy, dx = yy - cap.centre_y, xx - cap.centre_x
    ca, sa = np.cos(cap.angle), np.sin(cap.angle)
    u = dx * ca + dy * sa          # along capsule
    v = -dx * sa + dy * ca         # across capsule
    un = u / cap.semi_major
    taper = 1.0 - 0.28 * np.abs(un) ** 3
    half_width = cap.semi_minor * taper * np.sqrt(np.clip(1 - un ** 2, 0, None))
    mask = (np.abs(un) <= 1.0) & (np.abs(v) <= half_width)
    if not mask.any():
        return
    vn = np.zeros_like(v)
    vn[mask] = v[mask] / np.maximum(half_width[mask], 1e-6)
    # Cylindrical shading + longitudinal ridges (cardamom ribs).
    ridge_amp = 0.16 if "shrivelled" in cap.defect else 0.07
    shade = 0.72 + 0.38 * np.sqrt(np.clip(1 - vn ** 2, 0, None))
    shade = shade * (1.0 + ridge_amp * np.sin(v * 2.4 + rng.uniform(0, 6)))
    shade = shade * (1.0 - 0.12 * np.abs(un))          # darker tips
    patch = img[y0:y1, x0:x1]
    colour = np.clip(cap.colour[None, None, :] * shade[:, :, None], 0, 1)

    # --- defect overlays (all inside the capsule mask) ---
    if "bleach" in cap.defect:
        frac = {"light_bleach": 0.18, "bleached": 0.55,
                "bleached_shrivelled": 0.7}.get(cap.defect, 0.3)
        # Low-frequency blotches from random sinusoids.
        field_ = (np.sin(u * rng.uniform(0.15, 0.35) + rng.uniform(0, 6))
                  + np.sin(v * rng.uniform(0.3, 0.6) + rng.uniform(0, 6))
                  + rng.normal(0, 0.35, u.shape))
        blotch = mask & (field_ > np.quantile(field_[mask], 1 - frac))
        cream = np.array([0.84, 0.80, 0.58])
        colour[blotch] = 0.25 * colour[blotch] + 0.75 * cream
    if cap.defect in ("split_partial", "split_open"):
        width = 1.4 if cap.defect == "split_partial" else 3.0
        length = 0.45 if cap.defect == "split_partial" else 0.78
        split = mask & (np.abs(v) < width) & (np.abs(un) < length)
        colour[split] = np.array([0.16, 0.10, 0.05])   # dark seeds inside
        if cap.defect == "split_open":
            for su in np.linspace(-0.6, 0.6, 6) * cap.semi_major:
                seed = mask & ((u - su) ** 2 + v ** 2 < 7.0)
                colour[seed] = np.array([0.10, 0.07, 0.04])
    if cap.defect == "mould":
        for _ in range(int(rng.integers(7, 14))):
            su = rng.uniform(-0.8, 0.8) * cap.semi_major
            sv = rng.uniform(-0.6, 0.6) * cap.semi_minor
            rad = rng.uniform(2.0, 5.0)
            spot = mask & ((u - su) ** 2 + (v - sv) ** 2 < rad ** 2)
            colour[spot] = np.array([0.14, 0.16, 0.12]) + rng.normal(0, 0.02, 3)
    if "shrivelled" in cap.defect:
        wrinkle = mask & (np.sin(u * 1.7 + rng.uniform(0, 6)) > 0.75)
        colour[wrinkle] *= 0.72
    patch[mask] = colour[mask]


def render_tray(rng: np.random.Generator, size: int = 224,
                n_capsules: int | None = None, brightness: float = 1.0,
                warm_shift: float = 0.0) -> tuple[np.ndarray, list[Capsule]]:
    """Render one synthetic tray. Returns (image HxWx3 in 0..1, capsules).

    ``brightness`` / ``warm_shift`` model a lighting change: brightness
    scales all channels, warm_shift boosts red and cuts blue.
    """
    tray = np.array([0.63, 0.59, 0.53])
    img = np.ones((size, size, 3)) * tray
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    vignette = 1.0 - 0.10 * (((xx - size / 2) / size) ** 2
                             + ((yy - size / 2) / size) ** 2)
    img *= vignette[:, :, None]
    img += rng.normal(0, 0.012, img.shape)

    if n_capsules is None:
        n_capsules = int(rng.integers(10, 15))
    # Jittered 4x3 grid keeps capsules mostly separated, like a grading tray
    # where capsules have been spread out for inspection.
    cells = [(r, c) for r in range(3) for c in range(4)]
    rng.shuffle(cells)
    capsules: list[Capsule] = []
    for r, c in cells[:n_capsules]:
        cy = (r + 0.5) * size / 3 + rng.uniform(-9, 9)
        cx = (c + 0.5) * size / 4 + rng.uniform(-7, 7)
        capsules.append(sample_capsule(rng, float(cy), float(cx)))
    # Soft shadows first, offset down-right.
    for cap in capsules:
        shadow = Capsule(cap.centre_y + 4, cap.centre_x + 4, cap.semi_major,
                         cap.semi_minor, cap.angle, cap.grade, "none",
                         np.array([0.45, 0.42, 0.38]))
        _draw_capsule(img, shadow, rng)
    for cap in capsules:
        _draw_capsule(img, cap, rng)
    img += rng.normal(0, 0.016, img.shape)
    img = img * brightness
    if warm_shift:
        img[:, :, 0] *= (1.0 + warm_shift)
        img[:, :, 2] *= (1.0 - 1.6 * warm_shift)
    return np.clip(img, 0.0, 1.0), capsules
