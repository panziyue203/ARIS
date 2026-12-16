"""Generate a clean CVPR-style GTF-Net architecture illustration."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)


APP = "#3F6A91"
APP_FILL = "#EEF5FB"
GEO = "#C47A35"
GEO_FILL = "#FFF4E8"
FUSE = "#4A8961"
FUSE_FILL = "#EEF7F0"
TEMP = "#B64F5A"
TEMP_FILL = "#FCEEF0"
POOL = "#596773"
POOL_FILL = "#F2F4F6"
TEXT = "#202A33"
MUTED = "#5C6872"
ARROW = "#596571"
GRID = "#D9E0E6"


def card(
    ax,
    x,
    y,
    w,
    h,
    title,
    subtitle="",
    *,
    fc="white",
    ec="#AAB4BE",
    title_color=TEXT,
    subtitle_color=MUTED,
    title_fs=7.0,
    subtitle_fs=6.0,
    lw=1.05,
    title_y=0.66,
    subtitle_y=0.31,
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.025,rounding_size=0.8",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=2,
        )
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + title_y * h,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            color=title_color,
            fontweight="bold",
            linespacing=1.05,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + subtitle_y * h,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_fs,
            color=subtitle_color,
            linespacing=1.15,
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + title_y * h,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            color=title_color,
            fontweight="bold",
            zorder=4,
        )


def arrow(ax, start, end, *, rad=0.0, color=ARROW, lw=1.15):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9.5,
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            lw=lw,
            shrinkA=1,
            shrinkB=1,
            zorder=1,
        )
    )


def draw_face_icon(ax, x, y):
    """Small stack of face frames."""
    for dx, dy, alpha in ((0.9, 0.85, 0.45), (0.45, 0.42, 0.7), (0.0, 0.0, 1.0)):
        ax.add_patch(
            FancyBboxPatch(
                (x + dx, y + dy),
                5.2,
                3.05,
                boxstyle="round,pad=0.02,rounding_size=0.35",
                fc="white",
                ec=APP,
                lw=0.85,
                alpha=alpha,
                zorder=3,
            )
        )
    cx, cy = x + 2.65, y + 1.58
    ax.add_patch(Circle((cx, cy), 0.72, fc=APP_FILL, ec=APP, lw=0.7, zorder=4))
    ax.add_patch(Circle((cx - 0.25, cy + 0.12), 0.055, fc=APP, ec="none", zorder=5))
    ax.add_patch(Circle((cx + 0.25, cy + 0.12), 0.055, fc=APP, ec="none", zorder=5))
    ax.plot(
        [cx - 0.23, cx, cx + 0.23],
        [cy - 0.24, cy - 0.34, cy - 0.24],
        color=APP,
        lw=0.7,
        zorder=5,
    )


def draw_geometry_icon(ax, x, y, w, h):
    """Small EAR/MAR time-series icon."""
    ax.plot([x, x, x + w], [y + h, y, y], color="#9AA5AF", lw=0.7, zorder=3)
    xs = np.linspace(x + 0.35, x + w - 0.25, 18)
    mar = y + h * (0.58 + 0.12 * np.sin(np.linspace(0, 2.4 * np.pi, len(xs))))
    ear = y + h * (0.30 + 0.035 * np.sin(np.linspace(0, 2.0 * np.pi, len(xs))))
    ax.plot(xs, mar, color=GEO, lw=1.1, zorder=4)
    ax.plot(xs, ear, color=APP, lw=0.95, zorder=4)


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.4, 2.75), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    # Stage headings and a restrained guide line.
    stage_style = dict(
        ha="center",
        va="center",
        fontsize=6.0,
        color=MUTED,
        fontweight="bold",
    )
    ax.text(24.8, 37.45, "PER-FRAME ENCODING", **stage_style)
    ax.text(53.9, 37.45, "ADAPTIVE FUSION", **stage_style)
    ax.text(74.7, 37.45, "CAUSAL TEMPORAL HEAD", **stage_style)
    ax.text(95.0, 37.45, "OUTPUT", **stage_style)
    ax.plot([0.8, 99.2], [35.55, 35.55], color=GRID, lw=0.8, zorder=0)

    # Inputs with miniature visual cues.
    card(
        ax,
        0.55,
        20.2,
        13.2,
        11.8,
        "",
        fc=APP_FILL,
        ec=APP,
    )
    draw_face_icon(ax, 2.5, 27.0)
    ax.text(
        7.15,
        24.45,
        "Face crops",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=TEXT,
        zorder=4,
    )
    ax.text(
        7.15,
        22.25,
        "30 frames\n1 s window",
        ha="center",
        va="center",
        fontsize=5.45,
        color=MUTED,
        zorder=4,
    )

    card(
        ax,
        0.55,
        6.8,
        13.2,
        10.8,
        "",
        fc=GEO_FILL,
        ec=GEO,
    )
    draw_geometry_icon(ax, 2.3, 12.25, 9.5, 4.05)
    ax.text(
        7.15,
        9.75,
        "Geometry series",
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color=TEXT,
        zorder=4,
    )
    ax.text(
        7.15,
        7.75,
        "EAR / MAR  |  30 x 3",
        ha="center",
        va="center",
        fontsize=6.0,
        color=MUTED,
        zorder=4,
    )

    # Per-frame encoders.
    card(
        ax,
        17.2,
        20.2,
        15.2,
        11.8,
        "Shared ResNet-18",
        "frame-wise appearance\nencoder",
        fc=APP_FILL,
        ec=APP,
        title_color=APP,
        subtitle_color=MUTED,
        title_fs=7.0,
        subtitle_fs=6.0,
    )
    card(
        ax,
        17.2,
        6.8,
        15.2,
        10.8,
        "Causal dilated TCN",
        "dilations 1, 2, 4\nleft-padded",
        fc=GEO_FILL,
        ec=GEO,
        title_color=GEO,
        subtitle_color=MUTED,
        title_fs=7.0,
        subtitle_fs=5.9,
    )

    # Shared-width projections.
    card(
        ax,
        35.8,
        23.0,
        8.0,
        6.0,
        "Projection",
        "appearance\n" + r"$a_i$ (128-d)",
        fc="white",
        ec=APP,
        title_color=APP,
        subtitle_color=APP,
        title_fs=6.3,
        subtitle_fs=5.45,
        lw=1.15,
    )
    card(
        ax,
        35.8,
        9.2,
        8.0,
        5.4,
        "Projection",
        "geometry\n" + r"$m_i$ (128-d)",
        fc="white",
        ec=GEO,
        title_color=GEO,
        subtitle_color=GEO,
        title_fs=6.3,
        subtitle_fs=5.45,
        lw=1.15,
    )

    # Adaptive gated fusion.
    card(
        ax,
        46.5,
        17.2,
        15.2,
        11.8,
        "Adaptive fusion",
        "",
        fc=FUSE_FILL,
        ec=FUSE,
        title_color=FUSE,
        title_fs=6.9,
        title_y=0.74,
    )
    ax.add_patch(
        FancyBboxPatch(
            (47.35, 18.55),
            13.5,
            5.25,
            boxstyle="round,pad=0.02,rounding_size=0.55",
            fc="white",
            ec="#B7D4C1",
            lw=0.75,
            zorder=3,
        )
    )
    ax.text(
        54.1,
        22.65,
        r"gate $z_i$ sets weights",
        ha="center",
        va="center",
        fontsize=5.45,
        color=MUTED,
        zorder=5,
    )
    ax.add_patch(
        FancyBboxPatch(
            (47.925, 19.05),
            5.95,
            2.4,
            boxstyle="round,pad=0.015,rounding_size=0.42",
            fc=APP_FILL,
            ec=APP,
            lw=0.7,
            zorder=5,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (54.325, 19.05),
            5.95,
            2.4,
            boxstyle="round,pad=0.015,rounding_size=0.42",
            fc=GEO_FILL,
            ec=GEO,
            lw=0.7,
            zorder=5,
        )
    )
    ax.text(
        50.9,
        20.25,
        r"$a_i$",
        ha="center",
        va="center",
        fontsize=6.0,
        color=APP,
        zorder=6,
    )
    ax.text(
        57.3,
        20.25,
        r"$m_i$",
        ha="center",
        va="center",
        fontsize=6.0,
        color=GEO,
        zorder=6,
    )
    # Causal temporal head.
    card(
        ax,
        64.2,
        17.1,
        12.7,
        12.0,
        "Causal\ntransformer",
        "2 layers | 4 heads\npast-only attention",
        fc=TEMP_FILL,
        ec=TEMP,
        title_color=TEMP,
        subtitle_color=MUTED,
        title_fs=6.5,
        subtitle_fs=5.85,
        title_y=0.68,
        subtitle_y=0.26,
    )
    card(
        ax,
        79.2,
        17.4,
        9.4,
        11.4,
        "Pool + MLP",
        "learned query\nclassifier",
        fc=POOL_FILL,
        ec=POOL,
        title_color=POOL,
        subtitle_color=MUTED,
        title_fs=6.65,
        subtitle_fs=5.9,
        title_y=0.67,
        subtitle_y=0.30,
    )

    # State output.
    card(
        ax,
        91.0,
        17.0,
        8.3,
        12.0,
        "State",
        fc="white",
        ec=POOL,
        title_color=TEXT,
        title_fs=6.6,
        title_y=0.84,
        lw=1.15,
    )
    state_specs = [
        ("Normal", 22.55, APP_FILL, APP),
        ("Talking", 20.05, GEO_FILL, GEO),
        ("Yawning", 17.55, TEMP_FILL, TEMP),
    ]
    for name, y, fill, edge in state_specs:
        ax.add_patch(
            FancyBboxPatch(
                (91.7, y),
                6.9,
                1.9,
                boxstyle="round,pad=0.02,rounding_size=0.38",
                fc=fill,
                ec=edge,
                lw=0.7,
                zorder=4,
            )
        )
        ax.text(
            95.15,
            y + 0.95,
            name,
            ha="center",
            va="center",
            fontsize=5.7,
            color=edge,
            fontweight="bold",
            zorder=5,
        )

    # Flow arrows.
    arrow(ax, (13.9, 26.1), (17.0, 26.1))
    arrow(ax, (13.9, 12.2), (17.0, 12.2))
    arrow(ax, (32.6, 26.1), (35.6, 26.1))
    arrow(ax, (32.6, 12.2), (35.6, 12.2))
    arrow(ax, (44.0, 26.0), (46.35, 23.8), rad=-0.08)
    arrow(ax, (44.0, 12.2), (46.35, 17.6), rad=0.08)
    arrow(ax, (61.85, 23.1), (64.05, 23.1))
    arrow(ax, (77.05, 23.1), (79.05, 23.1))
    arrow(ax, (88.75, 23.1), (90.85, 23.1))

    # Causal visibility strip.
    ax.add_patch(
        FancyBboxPatch(
            (0.55, 0.75),
            98.7,
            4.1,
            boxstyle="round,pad=0.025,rounding_size=0.7",
            fc="#F8FAFC",
            ec=GRID,
            lw=0.75,
            zorder=0,
        )
    )
    card(
        ax,
        2.0,
        1.65,
        17.0,
        2.3,
        "CAUSAL VISIBILITY",
        fc=APP_FILL,
        ec=APP,
        title_color=APP,
        title_fs=5.75,
        lw=0.8,
        title_y=0.5,
    )
    ax.annotate(
        "",
        xy=(93.5, 2.9),
        xytext=(22.5, 2.9),
        arrowprops=dict(arrowstyle="->", color="#8995A0", lw=0.9),
        zorder=2,
    )
    ax.plot(
        [93.7, 97.2],
        [2.9, 2.9],
        color="#B7C0C8",
        lw=0.9,
        ls=(0, (2.0, 2.0)),
        zorder=1,
    )
    ax.plot([93.7, 93.7], [1.9, 3.8], color=TEMP, lw=1.0, zorder=3)
    ax.text(
        58.0,
        1.75,
        "prediction uses only the current frame and visible past",
        ha="center",
        va="center",
        fontsize=6.0,
        color=MUTED,
        zorder=3,
    )
    ax.text(93.7, 3.65, "now", ha="center", va="bottom", fontsize=5.5, color=TEMP)
    ax.text(97.2, 2.9, "", zorder=3)

    fig.subplots_adjust(left=0.002, right=0.998, top=0.995, bottom=0.005)
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "..", "paper", "fig")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "architecture.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.015, facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
