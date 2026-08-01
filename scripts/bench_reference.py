#!/usr/bin/env python3
"""Measure NumPy's matmul on the same problem and merge it into a results CSV as a
`numpy` row (inserted just before the `blas` row). NumPy links a BLAS backend
(Accelerate on macOS), so this is the "what a normal user reaches for" reference.

Usage: bench_reference.py results/results_1024.csv 1024 [reps]
"""
import csv
import sys
import time

import numpy as np


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/results_1024.csv"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 7

    rng = np.random.default_rng(42)
    A = rng.standard_normal((N, N), dtype=np.float32)
    B = rng.standard_normal((N, N), dtype=np.float32)

    C = A @ B  # warmup
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        C = A @ B
        times.append(time.perf_counter() - t)
    ms = sorted(times)[len(times) // 2] * 1e3
    gflops = (2.0 * N ** 3) / (ms * 1e-3) / 1e9

    # Accuracy vs a float64 reference (same arrays), matching the C++ harness idea.
    ref = A.astype(np.float64) @ B.astype(np.float64)
    max_err = float(np.max(np.abs(C.astype(np.float64) - ref)))

    backend = "unknown"
    try:
        backend = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except Exception:
        pass
    print(f"numpy {np.__version__} (BLAS={backend})  N={N}: "
          f"{ms:.2f} ms -> {gflops:.1f} GFLOP/s  max_err {max_err:.2e}")

    # Read existing rows, drop any stale numpy row, insert fresh one before `blas`.
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r and r[0] != "numpy"]
    numpy_row = ["numpy", f"{gflops:.4f}", f"{ms:.4f}", f"{max_err:.3e}"]
    out, inserted = [], False
    for r in body:
        if r[0] == "blas" and not inserted:
            out.append(numpy_row)
            inserted = True
        out.append(r)
    if not inserted:
        out.append(numpy_row)

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out)
    print(f"merged numpy row into {csv_path}")


if __name__ == "__main__":
    main()
