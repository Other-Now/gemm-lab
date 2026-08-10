# Optimized Matrix Multiply (GEMM) in C++

**1.8 → 221.5 GFLOP/s, a 123× speedup, on an Apple M2** — the same ladder
reproduced at 68× on a Windows/x86 laptop CPU too. See "What I optimized and
by how much" below for the full numbers on both machines.

A single-precision, row-major `C = A × B` built up in stages, each isolating **one**
optimization so the speedup is attributable. Every neural network forward/backward
pass is mostly GEMM, so this is the "hello world" of ML-compute performance — and a
direct application of HFT hot-path profiling instincts (cache behavior, SIMD,
memory-bound vs compute-bound) to ML kernels.

## What I optimized and by how much

Starting from a textbook triple loop, I applied cache blocking, register-blocked
SIMD (ARM NEON / x86 AVX2), and multithreading. On an **Apple M2 (4 performance +
4 efficiency cores)** at `N=1024`, that took the kernel from **1.8 → 222 GFLOP/s —
a 123× speedup**, reaching ~17% of Apple's hand-tuned Accelerate BLAS (which uses
the dedicated AMX matrix coprocessor, an unfair but honest ceiling).

![GEMM benchmark, N=1024](results/gemm_1024.png)

| Stage | Kernel | GFLOP/s (N=1024) | Speedup vs naive | What changed |
|------|--------|-----:|-----:|--------------|
| 0 | `naive` | 1.8 | 1× | textbook `ijk` triple loop; strided B access thrashes cache |
| 1 | `tiled` | 19.7 | 11× | `ikj` order + 64³ cache blocking (scalar; clang auto-vectorizes it) |
| 2 | `simd` | 13.8 | 8× | explicit NEON FMA, **no** blocking → memory-bound, *slower than tiled* |
| 3a | `tiled+simd` | 69.6 | 39× | register-blocked 8×8 micro-kernel, 1 core |
| 3b | `threaded` | **221.5** | **123×** | same kernel across 8 cores |
| ref | `numpy (Python)` | 1065 | 592× | `np.matmul` — calls Accelerate under the hood |
| ref | `accelerate (C++)` | 1310.8 | 728× | same Accelerate BLAS, called from C++ (AMX) |

*(N=2048 gives the same shape: 15.8 → 66 → 231 GFLOP/s, NumPy 1093, Accelerate 1187.
See `results/gemm_2048.png`.)*

## Cross-platform: the same ladder on Windows / x86

The portability claim below isn't just "it should compile" — the identical
source was rebuilt with **MSVC** and rerun on a second, unrelated machine:
**Intel Core i5-9300H (4 cores / 8 threads @ 2.4 GHz), Windows, AVX2/FMA, no
BLAS found** (there's no Accelerate off macOS, and this box has no OpenBLAS
installed — the `blas` bar is simply absent, exactly as the "Portability"
section below says it should be).

![GEMM benchmark, N=1024, Windows](results/gemm_1024_windows.png)

| Stage | Kernel | GFLOP/s (N=1024) | Speedup vs naive |
|---|---|---:|---:|
| 0 | `naive` | 1.3 | 1× |
| 1 | `tiled` | 4.9 | 4× |
| 2 | `simd` | 12.1 | 9× |
| 3a | `tiled+simd` | 30.5 | 23× |
| 3b | `threaded` | **91.1** | **68×** |
| ref | `numpy (Python)` | 197.9 | 152× |

*(N=2048: 4.25 → 6.38 → 24.9 → **60.0** GFLOP/s threaded, NumPy 230.2 — `naive`
is skipped at N=2048 by the harness itself, not a platform difference; see
`results/results_2048_windows.csv` / `results/gemm_2048_windows.png`.)*

**Same shape, one real divergence, and it's more interesting than a clean
"it all reproduces" story.** Register-blocking is still the largest single
jump and threading still scales further on both machines — that part of the
instinct transfers. What does *not* transfer: on the M2, unblocked SIMD
(`simd`) underperforms cache-blocked scalar (`tiled`) — the project's
central memory-bound-vs-compute-bound lesson. On this box, `simd` beats
`tiled` at **both** tested sizes — 12.1 vs 4.9 GFLOP/s at N=1024, and
6.38 vs 4.25 at N=2048 (yes, that's the same 4.25 → 6.38 sequence quoted
above; `tiled` is the lower number). Likely reason, not a proven one — this
project has no cache-miss profiler wired in: the i5-9300H's core class has a
standard 32 KB L1 data cache per core, versus a considerably larger per-core
L1d on the M2's performance cores; `tiled`'s `BS=64` blocking assumes three
64×64 float tiles (48 KB) fit in L1, which holds on the M2 but not on a
32 KB L1d, so `tiled` likely never gets the cache-fit win it was built
around on this chip. AVX2's 8-wide float lanes (vs NEON's 4-wide) also give
unblocked `simd` a real, independent head start on this hardware. Net
takeaway: the *reasoning* (fix data movement before reaching for faster
arithmetic) is universal; a block size tuned for one machine's cache isn't
automatically optimal on another's, and re-tuning `BS` per target is a
natural next step this finding motivates. Separately, the absolute numbers
don't transfer 1:1 either: this CPU's threaded stage (91 GFLOP/s) is weaker
than the M2's (222), unsurprising for a 4-core laptop part with no
AMX/matrix-coprocessor equivalent, four fewer cores, and a lower base clock
than the M2's performance cluster — but the NumPy reference (198 GFLOP/s,
backed by the `scipy-openblas` wheel) is only ~2.2× our threaded kernel
here, versus ~4.8× on the M2, because the M2's Accelerate BLAS is the more
extreme outlier (AMX), not because this hand kernel closed the gap.
Reproduce it: `cmake --build build --config Release`
then `.\build\Release\gemm_bench.exe 1024 7 8 results\results_1024_windows.csv`.

## The two lessons in the numbers

**1. Memory-bound vs compute-bound (stage 2 is deliberately a "failure").**
Naive SIMD (`simd`, 13.8) is *slower* than scalar blocking (`tiled`, 19.7). Adding
vector math to a memory-bound loop does nothing — the loads/stores of `C` dominate.
The win only appears once the data movement is fixed by blocking. This is the whole
point of the project: know which resource you're bound on before optimizing.

**2. Register blocking is what beats the compiler.**
clang at `-O3 -mcpu=native` already auto-vectorizes the scalar `tiled` loop, so a
straightforward NEON rewrite doesn't help. The jump to 69.6 GFLOP/s comes from
holding an **8×8 tile of `C` in SIMD registers across the entire k-loop**
([`micro8x8`](src/gemm.cpp)), so `C` is read/written once per k-panel instead of on
every step of k. That single change is a 3.5× gain over the auto-vectorized scalar
version — the core idea behind every real GEMM (BLIS, OpenBLAS).

## How this compares to standard libraries

The chart puts our kernels next to what people actually use. Three call paths, one
underlying truth:

| Path | GFLOP/s | Notes |
|------|--------:|-------|
| our hand-written `threaded` C++ | 222 | portable C++/NEON, no special hardware |
| **NumPy** `A @ B` (Python) | 1065 | NumPy is a *thin Python wrapper* over a BLAS |
| **Accelerate BLAS** from C++ | 1311 | that *same* BLAS, called directly (uses AMX) |

**Takeaways a reviewer cares about:**

1. **We don't beat production BLAS, and we shouldn't.** Accelerate wins ~6× because it
   runs on the M2's **AMX matrix coprocessor** — dedicated silicon that *no* portable
   C++/NEON code can target — plus hand-tuned assembly micro-kernels. Reaching ~17% of
   that by hand, while being 123× over naive, is the signal: it shows you understand the
   optimization ladder these libraries climb.

2. **"NumPy vs C++" is really "same kernel, different overhead."** NumPy's speed *is*
   Accelerate — on this Mac `np.show_config()` reports `BLAS = accelerate`. Calling that
   backend straight from C++ (the `blas` bar) is **~23% faster than NumPy (1311 vs 1065)**
   purely by skipping Python's per-call overhead. *The library is only as fast as the
   overhead wrapped around it* — a core inference-serving lesson.

3. **"Can I use NumPy from C++?"** You don't — that's backwards. You link the *BLAS
   library* NumPy sits on (Accelerate / OpenBLAS / MKL) and call it directly, which is
   exactly what [`gemm::blas`](src/gemm.cpp) does — and it's faster than NumPy, not slower.
   (Embedding CPython/NumPy in C++ via pybind11 is possible but *adds* overhead; it's for
   interop, never speed.)

## "Why build this if BLAS already wins?"

Fair question — and the one an interviewer will ask. Beating Accelerate was never the
goal, and it isn't the point. If the task were "multiply two dense fp32 matrices on a
Mac," the correct answer is one line: call `cblas_sgemm`. This project isn't claiming
otherwise. Its value is the **transferable skill**, and the fact that **most real ML
kernels have no BLAS call to fall back on.**

**What it actually proves.** After the 123× climb you understand *why* a matmul is fast
or slow — memory hierarchy, cache blocking, SIMD, register allocation, threading, and
memory-bound vs compute-bound (the stage-2 "SIMD made it *slower*" lesson). That
understanding *is* the GPU/ML-infra job. Every rung of the ladder here is a real
technique used in production kernels.

**Where hand-written kernels are the only option (BLAS can't help):**

1. **Fused & custom ops.** BLAS does exactly one thing — dense matmul. Real inference
   needs `matmul+bias+activation` fused, **attention / FlashAttention**, RMSNorm, RoPE.
   There is no `cblas_flashattention`; someone hand-writes it.
2. **Quantized / non-standard dtypes.** LLMs run in **int4 / int8**, not fp32, and BLAS
   mostly doesn't do 4-bit matmul. **llama.cpp exists precisely because its authors
   hand-wrote quantized NEON/Metal kernels BLAS doesn't provide.**
3. **New / edge hardware.** A fresh accelerator ships with no mature BLAS. The people who
   *write* cuBLAS/Accelerate did exactly this — by hand, from scratch.
4. **Judgment.** Knowing you're at ~17% of peak tells you whether it's worth optimizing
   further or better to stop and call the library. That profiling instinct is the skill.

**The one-line framing:** *I can't beat Accelerate at dense fp32 — nobody can, it runs on
the AMX coprocessor. But I can reason about and write the kernels that libraries are made
of, and the ones they don't provide (fused, quantized, attention). This 123× ladder proves
the fundamentals.* This GEMM is the foundation; a CUDA softmax/attention kernel and a
llama.cpp quantized/Metal kernel are the "BLAS doesn't do this, so I wrote it" payoff.

## Portability

Builds and runs on **Apple Silicon / ARM (NEON)** and **x86 (AVX2/AVX/SSE)**, Linux
/ macOS / Windows. The SIMD micro-kernel is selected at compile time by ISA; there's
a scalar fallback for anything else. The BLAS reference bar uses Apple Accelerate on
macOS, OpenBLAS elsewhere if found, and is simply omitted if no BLAS is present — the
staged kernels always build. Detected ISA and BLAS availability are printed at
startup. **Verified, not just claimed:** built with clang/AppleClang (ARM NEON) on
the M2 and with MSVC (x86 AVX2/FMA) on Windows, same source, no `#ifdef` changes
needed beyond what's already in `gemm.hpp`/`CMakeLists.txt` — see "Cross-platform"
above for the second machine's numbers.

## Stretch: a mini autograd framework on top of the GEMM

To show this is compute infrastructure and not just one kernel, there's a small
**reverse-mode autograd engine** ([`autograd/autograd.hpp`](autograd/autograd.hpp))
whose every matmul — forward pass *and* both backward passes (`gA = gC·Bᵀ`,
`gB = Aᵀ·gC`) — runs through `gemm::mm`, the same blocked+SIMD kernel the benchmark
measures. A `Tensor` records ops into a graph; `.backward()` topologically sorts it
and runs the per-op gradient closures.

The demo ([`autograd/demo.cpp`](autograd/demo.cpp)) trains a 2-layer MLP (8→32→1)
to match a fixed random "teacher" network, so the target is provably learnable:

![Autograd training loss](results/autograd_loss.png)

```
Gradient check (central differences, eps=1e-03):
  W1 [  5]  analytic  +0.77594  numeric  +0.77629  abs 3.5e-04  rel 4.5e-04  ok
  W2 [  3]  analytic  -3.23892  numeric  -3.24059  abs 1.7e-03  rel 5.1e-04  ok
  [OK] all gradients verified
loss 50.42 -> 0.30  (167x lower)
```

Gradients are verified against central finite differences before training, and the
loss falls 167× — end-to-end evidence the backprop is correct. Run it with
`./build/autograd_demo`.

## Build & run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# args: N  reps  threads  [csv-out]
./build/gemm_bench 1024 7 8 results/results_1024.csv
```

Every kernel is verified each run against a **double-precision** reference GEMM
(`max_err ≈ 7e-5`, pure float rounding). Regenerate the charts:

```bash
python3 -m venv .venv && ./.venv/bin/pip install matplotlib numpy
# add the NumPy (standard-library) reference bar to the CSV, then plot
./.venv/bin/python scripts/bench_reference.py results/results_1024.csv 1024 7
./.venv/bin/python scripts/plot.py results/results_1024.csv results/gemm_1024.png \
  "N=1024 - Apple M2 (4P+4E) - all float32"
```

## Layout

| Path | What |
|------|------|
| [`include/gemm.hpp`](include/gemm.hpp) | kernel declarations |
| [`src/gemm.cpp`](src/gemm.cpp) | all five kernels + rectangular `mm` + ISA dispatch + BLAS shim |
| [`bench/main.cpp`](bench/main.cpp) | timing harness, correctness check, CSV out |
| [`autograd/autograd.hpp`](autograd/autograd.hpp) | reverse-mode autograd `Tensor` (uses `gemm::mm`) |
| [`autograd/demo.cpp`](autograd/demo.cpp) | MLP training demo + gradient check |
| [`scripts/plot.py`](scripts/plot.py), [`scripts/plot_loss.py`](scripts/plot_loss.py) | benchmark bar chart, loss curve |
| [`scripts/bench_reference.py`](scripts/bench_reference.py) | measures NumPy, adds it to the results CSV |

## Hardware used

- **Apple M2**, 8 cores (4 performance @ up to 3.5 GHz + 4 efficiency), 64 KB L1d /
  4 MB L2 (perf cluster), Apple clang 14, `-O3 -mcpu=native`.
- **Intel Core i5-9300H** (Coffee Lake, 4 cores / 8 threads @ 2.4 GHz base),
  Windows, MSVC 19.44, `/O2 /arch:AVX2` — the "Cross-platform" section above.

Numbers are the median of 7 runs on both machines.

## Possible next steps

- Tune `KC` / add an `NC` column block and pack the A/B panels (the last gap to BLAS
  on the SIMD path; AMX is out of reach without the matrix coprocessor).
- ~~Rent an x86 box to add the AVX-512 datapoint and note cross-ISA portability~~ —
  done for AVX2/FMA (see "Cross-platform" above, Intel i5-9300H); the i5-9300H
  (Coffee Lake) doesn't support AVX-512, so that specific instruction set is still
  an open datapoint.
- Give the autograd engine minibatching + an optimizer (Adam) and train on a real
  small dataset.
