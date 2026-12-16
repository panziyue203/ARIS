"""Generate the GTF-Net architecture figure (fig/architecture.pdf)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C_APP = "#4C72B0"
C_GEO = "#DD8452"
C_FUSE = "#55A868"
C_HEAD = "#C44E52"
C_FRAME = "#8C8C8C"


def box(ax, x, y, w, h, text, color, fs=8.5, text_color="white", lw=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=color, ec="none", lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=text_color, zorder=3, fontweight="bold")


def arrow(ax, x1, y1, x2, y2, color="#444444", lw=1.3, style="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=color, lw=lw,
                                 linestyle=style, zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(11.5, 3.4), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    # input window
    box(ax, 0.5, 10.5, 9, 9, "Causal window\n$T{=}30$ face crops\n(1 s @ 30 fps)", C_FRAME, fs=8)
    # input geo
    box(ax, 0.5, 0.8, 9, 7, "Geometric series\nEAR / MAR / $\\Delta$\n(30 x 3)", C_FRAME, fs=8)

    # appearance stream
    box(ax, 13.5, 16.8, 15, 6.4, "Shared-weight\nResNet-18\n(appearance)", C_APP)
    box(ax, 13.5, 8.3, 15, 5.2, "Causal dilated\nTCN (dil. 1,2,4)", C_GEO)

    arrow(ax, 9.5, 17.5, 13.5, 20)
    arrow(ax, 9.5, 4.3, 13.5, 10.9)

    # projections
    box(ax, 31.5, 16.9, 8.5, 6, "$W_a$\n$d{=}128$", "#FFFFFF", fs=8, text_color="#333333")
    ax.add_patch(FancyBboxPatch((31.5, 16.9), 8.5, 6, boxstyle="round,pad=0.012",
                                fc="#FFFFFF", ec=C_APP, lw=1.2, zorder=2))
    box(ax, 31.5, 8.4, 8.5, 5, "$W_m$\n$d{=}128$", "#FFFFFF", fs=8, text_color="#333333")
    ax.add_patch(FancyBboxPatch((31.5, 8.4), 8.5, 5, boxstyle="round,pad=0.012",
                                fc="#FFFFFF", ec=C_GEO, lw=1.2, zorder=2))
    arrow(ax, 28.5, 20, 31.5, 19.9)
    arrow(ax, 28.5, 10.9, 31.5, 10.9)

    # gate
    box(ax, 43.5, 12.4, 12.5, 7.5,
        "Gated fusion\n$z_i{=}\\sigma(W_z[a_i;m_i])$\n$h_i{=}z_i{\\odot}a_i{+}(1{-}z_i){\\odot}m_i$",
        C_FUSE, fs=8)
    arrow(ax, 40, 19.9, 43.5, 17.5)
    arrow(ax, 40, 10.9, 43.5, 14.5)

    # temporal attention
    box(ax, 59.5, 12.4, 13.5, 7.5,
        "Causal temporal\nattention\n(2-layer transformer,\ncausal mask)",
        C_HEAD, fs=8)

    # head
    box(ax, 76.5, 12.4, 9.5, 7.5,
        "Attention\npooling\n$\\to$ MLP", "#616A6B", fs=8)
    box(ax, 89.5, 13.2, 10, 6, "Normal /\nTalking /\nYawning", C_APP, fs=7.5)

    arrow(ax, 56, 16.2, 59.5, 16.2)
    arrow(ax, 73, 16.2, 76.5, 16.2)
    arrow(ax, 86, 16.2, 89.5, 16.2)

    # causality annotation
    ax.annotate("", xy=(95, 24.5), xytext=(0.5, 24.5),
                arrowprops=dict(arrowstyle="->", color="#B0B0B0", lw=1.0))
    ax.text(47, 26, "time $\\rightarrow$  (all modules causal: decision at $t$ uses frames $\\leq t$)",
            ha="center", fontsize=8.5, color="#707070", style="italic")

    # stream labels
    ax.text(21, 24.6, "appearance stream", color=C_APP, fontsize=9,
            ha="center", fontweight="bold")
    ax.text(21, 5.6, "geometric stream", color=C_GEO, fontsize=9,
            ha="center", fontweight="bold")

    fig.tight_layout()
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "..", "paper", "fig")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "architecture.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
