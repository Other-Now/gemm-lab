#include "gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
  #include <malloc.h>
#endif

using Clock = std::chrono::high_resolution_clock;

// 64-byte aligned float buffer (cache-line aligned; SIMD-friendly), portable.
static float* aligned_floats(size_t n) {
    const size_t bytes = n * sizeof(float);
#if defined(_MSC_VER)
    void* p = _aligned_malloc(bytes, 64);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
#endif
    if (!p) { std::fprintf(stderr, "alloc failed\n"); std::exit(1); }
    return static_cast<float*>(p);
}
static void aligned_free(void* p) {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

// Ground-truth GEMM in double precision -> a true rounding reference,
// independent of any accumulation order the kernels use. Run once, untimed.
static void ref_gemm(const float* A, const float* B, float* R, int N) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < N; ++k)
                s += static_cast<double>(A[i * N + k]) * B[k * N + j];
            R[i * N + j] = static_cast<float>(s);
        }
}

static double max_abs_diff(const float* x, const float* y, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i)
        m = std::max(m, static_cast<double>(std::fabs(x[i] - y[i])));
    return m;
}

struct Result { std::string name; double gflops, ms, err; };

int main(int argc, char** argv) {
    int N = (argc > 1) ? std::atoi(argv[1]) : 1024;
    int reps = (argc > 2) ? std::atoi(argv[2]) : 5;
    int nthreads = (argc > 3) ? std::atoi(argv[3])
                              : static_cast<int>(std::thread::hardware_concurrency());
    if (nthreads < 1) nthreads = 4;

    const size_t n2 = static_cast<size_t>(N) * N;
    const double flops = 2.0 * static_cast<double>(N) * N * N; // 2*N^3

    float* A = aligned_floats(n2);
    float* B = aligned_floats(n2);
    float* C = aligned_floats(n2);
    float* ref = aligned_floats(n2);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < n2; ++i) { A[i] = dist(rng); B[i] = dist(rng); }

    ref_gemm(A, B, ref, N); // correctness ground truth (double accumulation)

    std::printf("GEMM benchmark  N=%d  reps=%d  threads=%d  SIMD=%s  BLAS=%s\n",
                N, reps, nthreads, gemm::simd_isa(),
                gemm::blas_available() ? "yes" : "no");
    std::printf("FLOPs=%.3e per multiply\n\n", flops);
    std::printf("%-14s %10s %12s %12s\n", "kernel", "ms(median)", "GFLOP/s", "max_err");
    std::printf("--------------------------------------------------------\n");

    auto bench = [&](const std::string& name,
                     const std::function<void()>& fn) -> Result {
        fn(); // warmup
        std::vector<double> times; times.reserve(reps);
        for (int r = 0; r < reps; ++r) {
            auto t0 = Clock::now();
            fn();
            auto t1 = Clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(times.begin(), times.end());
        const double ms = times[times.size() / 2];
        const double gflops = flops / (ms * 1e-3) / 1e9;
        const double err = max_abs_diff(C, ref, n2);
        std::printf("%-14s %10.2f %12.2f %12.2e\n", name.c_str(), ms, gflops, err);
        return {name, gflops, ms, err};
    };

    std::vector<Result> results;
    if (N <= 1024) // O(N^3) naive gets painfully slow past this
        results.push_back(bench("naive",  [&]{ gemm::naive(A, B, C, N); }));
    results.push_back(bench("tiled",      [&]{ gemm::tiled(A, B, C, N); }));
    results.push_back(bench("simd",       [&]{ gemm::simd(A, B, C, N); }));
    // Combined tiled+SIMD on one core: isolates the kernel from the thread scaling.
    results.push_back(bench("tiled+simd",  [&]{ gemm::threaded(A, B, C, N, 1); }));
    results.push_back(bench("threaded",   [&]{ gemm::threaded(A, B, C, N, nthreads); }));
    if (gemm::blas_available())
        results.push_back(bench("blas",   [&]{ gemm::blas(A, B, C, N); }));

    const char* path = (argc > 4) ? argv[4] : "results/results.csv";
    if (FILE* f = std::fopen(path, "w")) {
        std::fprintf(f, "kernel,gflops,ms,max_err\n");
        for (const auto& r : results)
            std::fprintf(f, "%s,%.4f,%.4f,%.3e\n",
                         r.name.c_str(), r.gflops, r.ms, r.err);
        std::fclose(f);
        std::printf("\nwrote %s\n", path);
    }

    aligned_free(A); aligned_free(B); aligned_free(C); aligned_free(ref);
    return 0;
}
