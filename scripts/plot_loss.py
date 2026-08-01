#!/usr/bin/env python3
"""Line chart of the autograd MLP training loss (log-y). Colors from the dataviz
reference palette (light surface)."""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"  # single series -> title names it, no legend needed


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/autograd_loss.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "results/autograd_loss.png"

    epochs, loss = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            loss.append(float(row["loss"]))

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.plot(epochs, loss, color=SERIES, linewidth=2, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("epoch", color=INK_2, fontsize=10)
    ax.set_ylabel("train MSE (log)", color=INK_2, fontsize=10)

    ax.annotate(f"{loss[0]:.1f}", (epochs[0], loss[0]), textcoords="offset points",
                xytext=(6, 4), color=INK, fontsize=9.5)
    ax.annotate(f"{loss[-1]:.3f}", (epochs[-1], loss[-1]), textcoords="offset points",
                xytext=(-4, 8), ha="right", color=INK, fontsize=9.5, fontweight="bold")

    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)

    fig.suptitle("Autograd MLP training — backprop converges", x=0.02, ha="left",
                 color=INK, fontsize=13, fontweight="bold")
    ax.set_title("2-layer MLP (8→32→1), full-batch SGD, matmuls via gemm::mm",
                 loc="left", color=INK_2, fontsize=10, pad=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
