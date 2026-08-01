#include "gemm.hpp"

#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------------------
// ISA selection (compile time)
// ---------------------------------------------------------------------------
#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define GEMM_NEON 1
  #define GEMM_HAVE_MICRO 1
  #include <arm_neon.h>
  static const char* kIsa = "NEON";
#elif defined(__AVX2__)
  #define GEMM_AVX2 1
  #define GEMM_HAVE_MICRO 1
  #include <immintrin.h>
  static const char* kIsa = "AVX2+FMA";
#elif defined(__AVX__)
  #define GEMM_AVX 1
  #include <immintrin.h>
  static const char* kIsa = "AVX";
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #define GEMM_SSE 1
  #include <immintrin.h>
  static const char* kIsa = "SSE2";
#else
  static const char* kIsa = "scalar";
#endif

// ---------------------------------------------------------------------------
// Optional BLAS backend
// ---------------------------------------------------------------------------
#if defined(GEMM_USE_ACCELERATE)
  #include <Accelerate/Accelerate.h>
  #define GEMM_HAVE_BLAS 1
#elif defined(GEMM_USE_CBLAS)
  #include <cblas.h>
  #define GEMM_HAVE_BLAS 1
#endif

namespace gemm {

const char* simd_isa() { return kIsa; }

// Block size per dimension. A 64x64 float tile is 16 KB; an A/B/C tile trio
// fits the typical 32-64 KB L1d.
static constexpr int BS = 64;

// c[0..n) += a * b[0..n)  -- the one SIMD micro-kernel, shared by all stages.
static inline void axpy(float* c, const float* b, float a, int n) {
#if GEMM_NEON
    const float32x4_t va = vdupq_n_f32(a);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t vc = vld1q_f32(c + j);
        vc = vfmaq_f32(vc, va, vld1q_f32(b + j)); // fused multiply-add
        vst1q_f32(c + j, vc);
    }
    for (; j < n; ++j) c[j] += a * b[j];
#elif GEMM_AVX2
    const __m256 va = _mm256_set1_ps(a);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 vc = _mm256_loadu_ps(c + j);
        vc = _mm256_fmadd_ps(va, _mm256_loadu_ps(b + j), vc);
        _mm256_storeu_ps(c + j, vc);
    }
    for (; j < n; ++j) c[j] += a * b[j];
#elif GEMM_AVX
    const __m256 va = _mm256_set1_ps(a);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 vc = _mm256_loadu_ps(c + j);
        vc = _mm256_add_ps(vc, _mm256_mul_ps(va, _mm256_loadu_ps(b + j)));
        _mm256_storeu_ps(c + j, vc);
    }
    for (; j < n; ++j) c[j] += a * b[j];
#elif GEMM_SSE
    const __m128 va = _mm_set1_ps(a);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        __m128 vc = _mm_loadu_ps(c + j);
        vc = _mm_add_ps(vc, _mm_mul_ps(va, _mm_loadu_ps(b + j)));
        _mm_storeu_ps(c + j, vc);
    }
    for (; j < n; ++j) c[j] += a * b[j];
#else
    for (int j = 0; j < n; ++j) c[j] += a * b[j];
#endif
}

// ---------------------------------------------------------------------------
// Stage 0 -- naive ijk
// ---------------------------------------------------------------------------
void naive(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < N; ++k) {
                s += A[i * N + k] * B[k * N + j]; // B: column stride, cache-hostile
            }
            C[i * N + j] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 -- cache-blocked, scalar (ikj)
// ---------------------------------------------------------------------------
void tiled(const float* A, const float* B, float* C, int N) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(N) * N);
    for (int ii = 0; ii < N; ii += BS) {
        const int iMax = std::min(ii + BS, N);
        for (int kk = 0; kk < N; kk += BS) {
            const int kMax = std::min(kk + BS, N);
            for (int jj = 0; jj < N; jj += BS) {
                const int jMax = std::min(jj + BS, N);
                for (int i = ii; i < iMax; ++i) {
                    float* crow = &C[i * N];
                    for (int k = kk; k < kMax; ++k) {
                        const float a = A[i * N + k];
                        const float* brow = &B[k * N];
                        for (int j = jj; j < jMax; ++j) crow[j] += a * brow[j];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2 -- SIMD-vectorized ikj, no tiling
// ---------------------------------------------------------------------------
void simd(const float* A, const float* B, float* C, int N) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        float* crow = &C[i * N];
        for (int k = 0; k < N; ++k) {
            axpy(crow, &B[k * N], A[i * N + k], N);
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 3 -- register-blocked SIMD micro-kernel, cache-blocked, threaded
// ---------------------------------------------------------------------------
// The key optimization over stage 2: an MR x NR tile of C lives in SIMD
// registers across the whole KC-length k-loop, so C is read/written once per
// k-panel instead of on every k. That's what beats the auto-vectorized scalar
// `tiled` kernel. MR=8 rows, NR=8 cols.
static constexpr int MR = 8;
static constexpr int NR = 8;
static constexpr int KC = 256; // k-panel length; B panel (KC*N) targets L2

#if defined(GEMM_HAVE_MICRO)
// C[i0..i0+8, j0..j0+8] += sum over k in [kk, kk+kc) of A[.,k] (x) B[k,.]
static inline void micro8x8(const float* A, const float* B, float* C, int N,
                            int i0, int j0, int kk, int kc) {
#if GEMM_NEON
    float32x4_t ca[MR], cb[MR]; // 8 rows x (2 x 4 lanes) = full 8x8 tile
    for (int r = 0; r < MR; ++r) {
        const float* cr = &C[(i0 + r) * N + j0];
        ca[r] = vld1q_f32(cr);
        cb[r] = vld1q_f32(cr + 4);
    }
    for (int k = kk; k < kk + kc; ++k) {
        const float32x4_t b0 = vld1q_f32(&B[k * N + j0]);
        const float32x4_t b1 = vld1q_f32(&B[k * N + j0 + 4]);
        for (int r = 0; r < MR; ++r) {
            const float a = A[(i0 + r) * N + k];
            ca[r] = vfmaq_n_f32(ca[r], b0, a); // ca += b0 * a (scalar mult)
            cb[r] = vfmaq_n_f32(cb[r], b1, a);
        }
    }
    for (int r = 0; r < MR; ++r) {
        float* cr = &C[(i0 + r) * N + j0];
        vst1q_f32(cr, ca[r]);
        vst1q_f32(cr + 4, cb[r]);
    }
#elif GEMM_AVX2
    __m256 c[MR]; // 8 rows x 8 lanes
    for (int r = 0; r < MR; ++r) c[r] = _mm256_loadu_ps(&C[(i0 + r) * N + j0]);
    for (int k = kk; k < kk + kc; ++k) {
        const __m256 b = _mm256_loadu_ps(&B[k * N + j0]);
        for (int r = 0; r < MR; ++r)
            c[r] = _mm256_fmadd_ps(_mm256_set1_ps(A[(i0 + r) * N + k]), b, c[r]);
    }
    for (int r = 0; r < MR; ++r) _mm256_storeu_ps(&C[(i0 + r) * N + j0], c[r]);
#endif
}
#endif // GEMM_HAVE_MICRO

// Computes rows [r0, r1) of C. C is assumed already zeroed by the caller.
static void block_rows(const float* A, const float* B, float* C, int N,
                       int r0, int r1) {
#if defined(GEMM_HAVE_MICRO)
    for (int kk = 0; kk < N; kk += KC) {
        const int kc = std::min(KC, N - kk);
        for (int i0 = r0; i0 < r1; i0 += MR) {
            const int mr = std::min(MR, r1 - i0);
            for (int j0 = 0; j0 < N; j0 += NR) {
                const int nr = std::min(NR, N - j0);
                if (mr == MR && nr == NR) {
                    micro8x8(A, B, C, N, i0, j0, kk, kc);
                } else { // ragged edge tile -> scalar/axpy fallback
                    for (int r = 0; r < mr; ++r) {
                        float* cr = &C[(i0 + r) * N];
                        const float* ar = &A[(i0 + r) * N];
                        for (int k = kk; k < kk + kc; ++k)
                            axpy(cr + j0, &B[k * N + j0], ar[k], nr);
                    }
                }
            }
        }
    }
#else
    // Portable blocked-axpy path (no register micro-kernel available).
    for (int ii = r0; ii < r1; ii += BS) {
        const int iMax = std::min(ii + BS, r1);
        for (int kk = 0; kk < N; kk += BS) {
            const int kMax = std::min(kk + BS, N);
            for (int jj = 0; jj < N; jj += BS) {
                const int jMax = std::min(jj + BS, N);
                for (int i = ii; i < iMax; ++i) {
                    float* crow = &C[i * N];
                    for (int k = kk; k < kMax; ++k)
                        axpy(crow + jj, &B[k * N + jj], A[i * N + k], jMax - jj);
                }
            }
        }
    }
#endif
}

void threaded(const float* A, const float* B, float* C, int N, int nthreads) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(N) * N);
    if (nthreads < 1) nthreads = 1;
    nthreads = std::min(nthreads, N);

    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    const int rowsPer = (N + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; ++t) {
        const int r0 = t * rowsPer;
        const int r1 = std::min(r0 + rowsPer, N);
        if (r0 >= r1) break;
        pool.emplace_back(block_rows, A, B, C, N, r0, r1);
    }
    for (auto& th : pool) th.join();
}

// ---------------------------------------------------------------------------
// General rectangular / transpose-aware GEMM (used by the autograd engine)
// ---------------------------------------------------------------------------
void mm(int M, int N, int K,
        const float* A, bool transA,
        const float* B, bool transB,
        float* C) {
    // Pack any transposed operand into a plain row-major buffer so the hot loop
    // is a contiguous SIMD axpy. Packing is O(MK+KN) -- negligible vs O(MNK).
    std::vector<float> packA, packB;
    const float* Ap = A; // M x K, row-major
    const float* Bp = B; // K x N, row-major
    if (transA) {        // A given as K x M -> transpose to M x K
        packA.resize(static_cast<size_t>(M) * K);
        for (int m = 0; m < M; ++m)
            for (int k = 0; k < K; ++k) packA[m * K + k] = A[k * M + m];
        Ap = packA.data();
    }
    if (transB) {        // B given as N x K -> transpose to K x N
        packB.resize(static_cast<size_t>(K) * N);
        for (int k = 0; k < K; ++k)
            for (int n = 0; n < N; ++n) packB[k * N + n] = B[n * K + k];
        Bp = packB.data();
    }

    std::memset(C, 0, sizeof(float) * static_cast<size_t>(M) * N);
    for (int i = 0; i < M; ++i) {
        float* crow = &C[i * N];
        const float* arow = &Ap[i * K];
        for (int k = 0; k < K; ++k) axpy(crow, &Bp[k * N], arow[k], N); // SIMD FMA
    }
}

// ---------------------------------------------------------------------------
// Optional BLAS reference
// ---------------------------------------------------------------------------
bool blas_available() {
#ifdef GEMM_HAVE_BLAS
    return true;
#else
    return false;
#endif
}

void blas(const float* A, const float* B, float* C, int N) {
#ifdef GEMM_HAVE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                N, N, N, 1.0f, A, N, B, N, 0.0f, C, N);
#else
    (void)A; (void)B; (void)C; (void)N; // no backend; caller checks blas_available()
#endif
}

} // namespace gemm
