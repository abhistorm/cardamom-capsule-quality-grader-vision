#!/usr/bin/env python3
"""Run the full synthetic experiment (seed 42), write results.json and
three figures from the actual run data into docs/images/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cardamom_grader import GRADES, run_experiment  # noqa: E402

GRADE_COLOURS = ["#1b7a2e", "#57a639", "#c9b458", "#d97b29", "#b02a2a"]


def plot_trays(examples, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, ex in zip(axes[:2], examples[:2]):
        ax.imshow(np.clip(ex["image"], 0, 1))
        for cap in ex["capsules"]:
            ax.add_patch(Circle((cap.centre_x, cap.centre_y),
                                cap.semi_major + 2, fill=False,
                                edgecolor=GRADE_COLOURS[cap.grade],
                                linewidth=1.8))
        ax.set_title("Synthetic tray, circles = true grade")
        ax.axis("off")
    axes[2].imshow(examples[0]["mask"], cmap="gray")
    axes[2].set_title("Segmentation mask (Otsu + morphology)")
    axes[2].axis("off")
    handles = [plt.Line2D([], [], color=c, label=g)
               for c, g in zip(GRADE_COLOURS, GRADES)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
    fig.suptitle("Procedurally rendered cardamom trays (fully synthetic)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_confusion_training(results: dict, path: Path) -> None:
    cm = np.array(results["test"]["mlp"]["confusion"], dtype=float)
    hist = results["training_history"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    im = axes[0].imshow(cm, cmap="Greens")
    axes[0].set_xticks(range(5), [g.replace("_", "\n") for g in GRADES],
                       fontsize=7)
    axes[0].set_yticks(range(5), GRADES, fontsize=8)
    axes[0].set_xlabel("Predicted grade")
    axes[0].set_ylabel("True grade")
    axes[0].set_title("MLP confusion matrix (test, matched capsules)")
    for i in range(5):
        for j in range(5):
            axes[0].text(j, i, int(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black",
                         fontsize=9)
    fig.colorbar(im, ax=axes[0], shrink=0.85)
    epochs = [h["epoch"] for h in hist]
    axes[1].plot(epochs, [h["loss"] for h in hist], label="train loss",
                 color="#1b7a2e")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-entropy loss")
    ax2 = axes[1].twinx()
    ax2.plot(epochs, [h["train_accuracy"] for h in hist],
             label="train accuracy", color="#d97b29")
    ax2.set_ylabel("Train accuracy")
    ax2.set_ylim(0, 1.05)
    axes[1].set_title("MLP training (from scratch, Adam)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_comparison(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    labels = ["MLP\n(normal light)", "Colour rule\n(normal light)",
              "MLP\n(lighting shift)", "Colour rule\n(lighting shift)"]
    blocks = [results["test"]["mlp"], results["test"]["colour_rule"],
              results["lighting_shift_test"]["mlp"],
              results["lighting_shift_test"]["colour_rule"]]
    x = np.arange(4)
    axes[0].bar(x - 0.2, [b["accuracy"] for b in blocks], 0.4,
                label="Accuracy", color="#1b7a2e")
    axes[0].bar(x + 0.2, [b["macro_f1"] for b in blocks], 0.4,
                label="Macro-F1", color="#c9b458")
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Grading: MLP vs colour rule, lighting stress test")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for xi, b in zip(x, blocks):
        axes[0].text(xi - 0.2, b["accuracy"] + 0.02, f"{b['accuracy']:.2f}",
                     ha="center", fontsize=8)
    per_class = results["test"]["mlp"]["per_class"]
    axes[1].bar(range(5), [p["f1"] for p in per_class],
                color=GRADE_COLOURS)
    axes[1].set_xticks(range(5), [g.replace("_", "\n") for g in GRADES],
                       fontsize=7)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("F1")
    axes[1].set_title("MLP per-grade F1 (test)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    out = run_experiment(seed=42)
    results = out["results"]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    plot_trays(out["test"]["examples"],
               ROOT / "docs" / "images" / "tray_examples.png")
    plot_confusion_training(
        results, ROOT / "docs" / "images" / "confusion_and_training.png")
    plot_comparison(results,
                    ROOT / "docs" / "images" / "model_comparison.png")
    for name in ("validation", "test", "lighting_shift_test"):
        block = results[name]
        print(f"{name}: MLP acc={block['mlp']['accuracy']:.4f} "
              f"macro-F1={block['mlp']['macro_f1']:.4f} "
              f"grade-MAE={block['mlp']['grade_mae']:.4f} | "
              f"rule acc={block['colour_rule']['accuracy']:.4f} | "
              f"detection F1={block['detection']['f1']:.4f} "
              f"count MAE={block['detection']['count_mae_per_tray']:.3f}")
    print("wrote results/results.json and docs/images/*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
