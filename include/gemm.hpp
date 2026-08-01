#pragma once
#include <cstddef>

// Single-precision, row-major, square (N x N) GEMM: C = A * B.
// Every kernel fully overwrites C (callers need not pre-zero it).
//
// Portable across ISAs: the SIMD stage dispatches at compile time to
// ARM NEON, x86 AVX2/AVX/SSE, or a scalar fallback. The BLAS baseline is
// optional (Apple Accelerate on macOS, OpenBLAS elsewhere if found).
//
// The staged variants isolate one optimization each so the benchmark can
// attribute the speedup: naive -> tiled -> simd -> threaded.
namespace gemm {

// Stage 0: textbook ijk triple loop. Memory-bound, strided B access.
void naive(const float* A, const float* B, float* C, int N);

// Stage 1: cache blocking (ikj order + i/k/j tiling) so the working set of
// each block fits in L1/L2. Scalar math only -> isolates the cache effect.
void tiled(const float* A, const float* B, float* C, int N);

// Stage 2: SIMD-vectorized ikj (NEON / AVX / SSE via FMA where available),
// no tiling -> isolates the SIMD contribution on top of naive ordering.
void simd(const float* A, const float* B, float* C, int N);

// Stage 3: everything combined -- cache blocking + SIMD micro-kernel,
// parallelized across `nthreads` cores by splitting the rows of C.
void threaded(const float* A, const float* B, float* C, int N, int nthreads);

// General rectangular GEMM used by the autograd engine (the square kernels above
// are the optimized special case). Computes C[M x N] = op(A) * op(B), row-major,
// fully overwriting C. A is M x K, or K x M when transA; B is K x N, or N x K when
// transB. Cache-blocked + SIMD (reuses the same micro-kernel path).
void mm(int M, int N, int K,
        const float* A, bool transA,
        const float* B, bool transB,
        float* C);

// Optional BLAS reference (Accelerate / OpenBLAS). blas() is a no-op when no
// backend was compiled in; check blas_available() first.
bool blas_available();
void blas(const float* A, const float* B, float* C, int N);

// Name of the SIMD ISA selected at compile time ("NEON", "AVX2", ...).
const char* simd_isa();

} // namespace gemm
