"""Command-line entry point: grade one synthetic tray and print a report."""
from __future__ import annotations

import argparse

import numpy as np

from .baseline import colour_rule_predict
from .components import detect_capsules
from .renderer import GRADES, render_tray
from .segmentation import segment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render one synthetic cardamom tray, detect capsules "
                    "and grade them with the colour-rule baseline.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--brightness", type=float, default=1.0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    image, capsules = render_tray(rng, brightness=args.brightness)
    mask, thr = segment(image)
    detections = detect_capsules(image, mask)
    print(f"synthetic tray seed={args.seed} brightness={args.brightness}")
    print(f"ground-truth capsules: {len(capsules)}  "
          f"detected: {len(detections)}  otsu threshold: {thr:.3f}")
    if detections:
        x = np.array([d["features"] for d in detections])
        for det, grade in zip(detections, colour_rule_predict(x)):
            print(f"  capsule at ({det['centre_y']:.0f},{det['centre_x']:.0f})"
                  f" area={det['area']} -> {GRADES[int(grade)]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
