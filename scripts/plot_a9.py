"""Plot the registered embedding ablation, showing all seeds and sample SD."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from check_p0_readiness import MODELS
from common import ROOT


def plot(output):
    directory = ROOT / "results/a9_multiseed"
    with (directory / "test_summary.csv").open(encoding="utf-8-sig") as source:
        summary = {row["model_id"]: row for row in csv.DictReader(source)}
    with (directory / "seed_metrics.csv").open(encoding="utf-8-sig") as source:
        seeds = [row for row in csv.DictReader(source) if row["split"] == "test"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, ax = plt.subplots(figsize=(7.4, 2.6), layout="constrained")
    colors = ("#387f98", "#9a6751", "#6b9064")
    centers = np.array([0., 1.15])
    offsets = (-.27, 0, .27)
    for condition, label in enumerate(("Random", "fastText frozen", "fastText trainable")):
        models = [MODELS[condition], MODELS[condition + 3]]
        means = [float(summary[m]["macro_f1_mean"]) * 100 for m in models]
        stds = [float(summary[m]["macro_f1_std"]) * 100 for m in models]
        positions = centers + offsets[condition]
        ax.bar(positions, means, .24, yerr=stds, capsize=4, label=label,
               color=colors[condition], alpha=.85, error_kw={"elinewidth": 1})
        for x, model, mean in zip(positions, models, means):
            values = [float(r["macro_f1"]) * 100 for r in seeds if r["model_id"] == model]
            ax.scatter(x + np.array([-.045, 0, .045]), values, s=16,
                       facecolors="white", edgecolors="#252525", linewidths=.7, zorder=3)
            ax.text(x, 92.2, f"{mean:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(centers, ("TextCNN", "BiLSTM"))
    ax.set_ylim(92, 98)
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dedede", linewidth=.6)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    plot(ROOT / "results/a9_multiseed/embedding_ablation.png")
