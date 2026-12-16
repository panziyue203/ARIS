"""Generate paper figures from downloaded results: curves, confusion, gate."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "paper", "fig")
CLASSES = ["Normal", "Talking", "Yawning"]


def curves():
    path = os.path.join(RES, "gtfnet_s0_history.jsonl")
    if not os.path.exists(path):
        return
    ep, tl, vf1 = [], [], []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            ep.append(d["epoch"])
            tl.append(d["train_loss"])
            vf1.append(100 * d["val_macro_f1"])
    fig, ax1 = plt.subplots(figsize=(4.8, 3.2), dpi=300)
    ax1.plot(ep, tl, "-o", color="#4C72B0", ms=3, lw=1.5, label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="#4C72B0")
    ax1.tick_params(axis="y", labelcolor="#4C72B0")
    ax2 = ax1.twinx()
    ax2.plot(ep, vf1, "-s", color="#C44E52", ms=3, lw=1.5, label="val macro-F1 (%)")
    ax2.set_ylabel("val macro-F1 (%)", color="#C44E52")
    ax2.tick_params(axis="y", labelcolor="#C44E52")
    ax1.grid(alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "curves.pdf"), bbox_inches="tight")
    plt.close(fig)


def _cm(ax, cm, title):
    cm = np.array(cm, dtype=float)
    cm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), CLASSES, rotation=30, fontsize=7)
    ax.set_yticks(range(3), CLASSES, fontsize=7)
    ax.set_title(title, fontsize=8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, "%.1f" % (100 * cm[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_ylabel("true", fontsize=8)
    return im


def confusion():
    p1 = os.path.join(RES, "frame_cnn_s0.json")
    p2 = os.path.join(RES, "gtfnet_s0.json")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return
    d1 = json.load(open(p1))["test"]["confusion"]
    d2 = json.load(open(p2))["test"]["confusion"]
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.3), dpi=300)
    _cm(axes[0], d1, "Frame-CNN (B1)")
    im = _cm(axes[1], d2, "GTF-Net (ours)")
    fig.colorbar(im, ax=axes, fraction=0.046, pad=0.04)
    fig.savefig(os.path.join(FIG, "confusion.pdf"), bbox_inches="tight")
    plt.close(fig)


def gate():
    path = os.path.join(RES, "gate_analysis.json")
    if not os.path.exists(path):
        return
    d = json.load(open(path))
    T = d["T"]
    x = np.arange(1, T + 1)
    z = 1 - np.array(d["z_mean"])  # share of geometric stream
    zs = np.array(d["z_std"])
    ear = np.array(d["ear_mean"])
    mar = np.array(d["mar_mean"])
    # example window with rising MAR (max MAR amplitude among examples)
    ex = max(d["examples"], key=lambda e: max(e["mar"]))
    exz = 1 - np.array(ex["z"])
    exmar = np.array(ex["mar"])
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 3.6), dpi=300, sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})
    ax = axes[0]
    ax.plot(x, mar, color="#DD8452", lw=1.6, label="MAR (mean)")
    ax.plot(x, exmar, color="#DD8452", lw=1.2, ls="--", alpha=0.7,
            label="MAR (single window)")
    ax.plot(x, ear, color="#4C72B0", lw=1.6, label="EAR (mean)")
    ax.set_ylabel("value")
    ax.legend(fontsize=6.5, loc="upper right", frameon=False, ncol=1)
    ax.grid(alpha=0.3, ls="--")
    ax = axes[1]
    ax.plot(x, z, color="#55A868", lw=1.8, label="gate: geometry share (mean)")
    ax.fill_between(x, z - zs, np.minimum(z + zs, 1.0), alpha=0.2,
                    color="#55A868")
    ax.plot(x, exz, color="#2E5E40", lw=1.2, ls="--", alpha=0.9,
            label="gate (single window)")
    ax.set_ylim(0.3, 0.8)
    ax.set_xlabel("frame index in window")
    ax.set_ylabel("gate $1-\\bar z$")
    ax.legend(fontsize=6.5, loc="upper right", frameon=False)
    ax.grid(alpha=0.3, ls="--")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "gate_analysis.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    curves()
    confusion()
    gate()
    print("figures written to", FIG)
