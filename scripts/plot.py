#!/usr/bin/env python3
"""Render the GEMM benchmark CSV as a horizontal bar chart (GFLOP/s per kernel).

Usage: plot.py results/results_1024.csv results/gemm_1024.png "N=1024, M2, 8 threads"

Three roles, three colors:
  - our hand-written C++ kernels        -> blue   (the optimization story)
  - NumPy (Python calling its BLAS)     -> orange (what a normal user reaches for)
  - Accelerate BLAS called from C++     -> gray   (same backend as NumPy, no Python tax)

Log x-axis: the bars span ~1.8 -> ~1300 GFLOP/s (nearly 3 orders of magnitude).
Colors from the dataviz reference palette (light surface).
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- dataviz reference palette (light surface) ---
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SERIES = "#2a78d6"   # slot 1 blue   -> our kernels
NUMPY = "#eb6834"    # slot 6 orange -> NumPy (Python)
REF = "#b3b1a8"      # muted gray    -> raw Accelerate BLAS from C++

OUR_KERNELS = {"naive", "tiled", "simd", "tiled+simd", "threaded"}
DISPLAY = {"blas": "accelerate (C++)", "numpy": "numpy (Python)"}


def role(name):
    if name == "numpy":
        return NUMPY
    if name in OUR_KERNELS:
        return SERIES
    return REF  # blas / anything else = reference library


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/results_1024.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "results/gemm.png"
    subtitle = sys.argv[3] if len(sys.argv) > 3 else ""
    platform = sys.argv[4] if len(sys.argv) > 4 else "Apple M2"

    names, gflops = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            names.append(row["kernel"])
            gflops.append(float(row["gflops"]))

    base = next((g for n, g in zip(names, gflops) if n == "naive"), gflops[0])
    labels_y = [DISPLAY.get(n, n) for n in names]
    colors = [role(n) for n in names]

    fig, ax = plt.subplots(figsize=(8.8, 0.6 * len(names) + 1.7), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y = range(len(names))
    ax.barh(y, gflops, color=colors, height=0.6, zorder=3)

    ax.set_xscale("log")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels_y, color=INK, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("GFLOP/s  (log scale, higher is better)", color=INK_2, fontsize=10)

    # Direct labels: value + role/speedup.
    def annotate(n, g):
        v = f"{g:,.0f}" if g >= 100 else f"{g:.1f}"
        if n == "numpy":
            return f"{v}   NumPy -> its BLAS backend (Python)"
        if n == "blas":
            return f"{v}   same backend, called from C++"
        return f"{v}   ({g / base:.0f}x)"

    for i, (n, g) in enumerate(zip(names, gflops)):
        ax.text(g * 1.05, i, annotate(n, g), va="center", ha="left", color=INK,
                fontsize=9.3,
                fontweight="bold" if n in ("threaded", "tiled+simd") else "normal")

    ax.set_xlim(right=max(gflops) * 4.2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)

    # Legend only lists roles actually present in this CSV -- e.g. a machine
    # with no BLAS found (BLAS=no in the bench header) won't have a "blas"
    # row, and the legend shouldn't claim a bar that isn't there.
    from matplotlib.patches import Patch
    legend = [Patch(color=SERIES, label="our C++ kernels")]
    if "numpy" in names:
        legend.append(Patch(color=NUMPY, label="NumPy (Python)"))
    if "blas" in names:
        legend.append(Patch(color=REF, label="reference BLAS (C++)"))
    ax.legend(handles=legend, loc="upper right", frameon=False, fontsize=9,
              labelcolor=INK_2)

    fig.suptitle(f"GEMM on {platform} vs standard libraries - C = AxB (float32)",
                 x=0.02, ha="left", color=INK, fontsize=13, fontweight="bold")
    if subtitle:
        ax.set_title(subtitle, loc="left", color=INK_2, fontsize=10, pad=8)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
