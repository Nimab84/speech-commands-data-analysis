"""Draw the Phase 3 figures from exported benchmark tables."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inputs import MODEL_CONFIG, ROOT, load_config

FIG = ROOT / "figures"
TABLES = ROOT / "reports/tables"
ORDER = ["majority", "mfcc_logistic", "mfcc_rbf_svm", "logmel_cnn"]
NAMES = dict(zip(ORDER, ["Majority", "MFCC logistic", "MFCC RBF SVM", "Log-mel CNN"]))
COLORS = dict(zip(ORDER, ["#939ea7", "#6d7fbd", "#d18b3b", "#167d8d"]))


def read(name):
    with (TABLES / f"{name}.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.labelcolor": "#263849", "text.color": "#263849",
    })
    cfg = load_config(MODEL_CONFIG)
    labels = cfg["labels"]
    gains = cfg["evaluation_gain_db"]
    rows = read("test_benchmark")
    scores = {(r["model"], int(r["gain_db"])): r for r in rows}

    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    seq = [scores[name, 0] for name in ORDER]
    points = np.array([float(r["macro_f1"]) for r in seq])
    low = np.array([float(r["macro_f1_ci_low"]) for r in seq])
    high = np.array([float(r["macro_f1_ci_high"]) for r in seq])
    y = np.arange(len(ORDER))
    for i, name in enumerate(ORDER):
        ax.hlines(i, low[i], high[i], color=COLORS[name], lw=2.5)
        ax.scatter(points[i], i, color=COLORS[name], s=40, zorder=3)
        ax.text(min(high[i]+.024,.94), i, f"{points[i]:.3f}", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=[NAMES[n] for n in ORDER], xlim=(0, 1),
           xlabel="Test Macro-F1 (95% speaker-bootstrap interval)", title="Held-out speakers: original recordings")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.22)
    save(fig, "benchmark")

    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    history = read("validation_cnn_history")
    for index, lr in enumerate(cfg["cnn"]["learning_rates"]):
        run = [r for r in history if float(r["learning_rate"]) == lr]
        ax.plot([int(r["epoch"]) for r in run], [float(r["validation_macro_f1"]) for r in run],
                label=f"Learning rate {lr:g}", color=["#167d8d", "#d18b3b"][index], lw=2)
    svm = next(r for r in read("validation_selected") if r["model"] == "mfcc_rbf_svm")
    ax.axhline(float(svm["macro_f1"]), ls="--", color="#6d7fbd", label="Selected MFCC SVM")
    ax.set(xlabel="Epoch", ylabel="Validation Macro-F1", ylim=(0, 1))
    ax.legend(loc="lower right", frameon=False, ncol=1)
    ax.grid(axis="y", alpha=.22)
    save(fig, "validation")

    fig, ax = plt.subplots(figsize=(6.3, 5.4), layout="constrained")
    matrix_rows = [r for r in read("test_confusion") if r["model"] == "logmel_cnn" and r["gain_db"] == "0"]
    counts = np.asarray([int(r["count"]) for r in matrix_rows]).reshape(len(labels), len(labels))
    fractions = counts / counts.sum(axis=1, keepdims=True)
    im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, str(counts[i,j]), ha="center", va="center", fontsize=9,
                color="white" if fractions[i,j] >= .6 else "#16364d")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted command", ylabel="True command")
    fig.colorbar(im, ax=ax, shrink=.84, label="Share of true command")
    save(fig, "confusion")

    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    rows = {(r["model"], r["label"]): float(r["recall"]) for r in read("test_per_class") if r["gain_db"] == "0"}
    ticks = np.arange(len(labels))
    for i, model in enumerate(ORDER[1:]):
        ax.bar(ticks + (i-1)*.25, [rows[model, label] for label in labels], width=.24,
               label=NAMES[model], color=COLORS[model])
    ax.set(xticks=ticks, xticklabels=labels, ylim=(0, 1.05), ylabel="Test recall", xlabel="True command")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False, ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    save(fig, "comparison")

    fig, ax = plt.subplots(figsize=(8, 3.25), layout="constrained")
    for name in ORDER:
        ax.plot(range(len(gains)), [float(scores[name, gain]["macro_f1"]) for gain in gains],
                marker="o", label=NAMES[name], color=COLORS[name], lw=2)
    ax.set(xticks=range(len(gains)), xticklabels=["Original (0 dB)", *[f"{g} dB" for g in gains[1:]]],
           ylim=(0, 1.0), ylabel="Matched test Macro-F1")
    ax.grid(axis="y", alpha=.22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=4, fontsize=9)
    save(fig, "gain")


if __name__ == "__main__":
    main()
