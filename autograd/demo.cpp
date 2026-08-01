// Trains a 2-layer MLP with the autograd engine, proving forward+backprop work
// end-to-end. Data comes from a fixed random "teacher" MLP, so the target is
// guaranteed learnable and a falling loss is unambiguous evidence the gradients
// are correct. Every matmul runs through gemm::mm (the project's kernel).
#include "autograd.hpp"

#include <cstdio>
#include <random>
#include <vector>

using ag::Tensor;

// y = relu(X W1 + b1) W2 + b2, evaluated with plain loops (the ground-truth
// teacher; not part of the autograd graph).
static void teacher(const std::vector<float>& X, int B, int D, int H, int O,
                    const std::vector<float>& W1, const std::vector<float>& b1,
                    const std::vector<float>& W2, const std::vector<float>& b2,
                    std::vector<float>& Y) {
    std::vector<float> hid(static_cast<size_t>(B) * H);
    for (int i = 0; i < B; ++i)
        for (int h = 0; h < H; ++h) {
            float s = b1[h];
            for (int d = 0; d < D; ++d) s += X[i * D + d] * W1[d * H + h];
            hid[i * H + h] = s > 0 ? s : 0;
        }
    for (int i = 0; i < B; ++i)
        for (int o = 0; o < O; ++o) {
            float s = b2[o];
            for (int h = 0; h < H; ++h) s += hid[i * H + h] * W2[h * O + o];
            Y[i * O + o] = s;
        }
}

int main() {
    const int B = 256, D = 8, H = 32, O = 1;
    std::mt19937 rng(7);

    // Fixed teacher parameters.
    auto fill = [&](std::vector<float>& v, float sc) {
        std::normal_distribution<float> d(0.0f, sc);
        for (auto& x : v) x = d(rng);
    };
    std::vector<float> tW1(D * H), tb1(H), tW2(H * O), tb2(O);
    fill(tW1, 0.7f); fill(tb1, 0.2f); fill(tW2, 0.7f); fill(tb2, 0.1f);

    // Inputs + teacher targets.
    Tensor X = Tensor::zeros(B, D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto* p = X.data(); p != X.data() + B * D; ++p) *p = nd(rng);
    Tensor Y = Tensor::zeros(B, O);
    std::vector<float> xv(X.data(), X.data() + B * D), yv(B * O);
    teacher(xv, B, D, H, O, tW1, tb1, tW2, tb2, yv);
    for (int i = 0; i < B * O; ++i) Y.data()[i] = yv[i];

    // Student parameters (different init).
    Tensor W1 = Tensor::randn(D, H, rng, std::sqrt(2.0f / D));
    Tensor b1 = Tensor::zeros(1, H);
    Tensor W2 = Tensor::randn(H, O, rng, std::sqrt(2.0f / H));
    Tensor b2 = Tensor::zeros(1, O);

    // --- gradient check: analytic grads vs central finite differences -------
    // Rebuilds the forward graph each call so perturbing a param is honest.
    auto forward_loss = [&]() -> float {
        Tensor h = X.matmul(W1).add_bias(b1).relu();
        Tensor pred = h.matmul(W2).add_bias(b2);
        return pred.mse(Y).item();
    };
    {
        Tensor h = X.matmul(W1).add_bias(b1).relu();
        Tensor pred = h.matmul(W2).add_bias(b2);
        Tensor loss = pred.mse(Y);
        loss.backward(); // fills W1/W2/... grads analytically

        const float eps = 1e-3f;
        bool all_ok = true;
        // Pass if absolute OR relative error is within tol -- the usual gradcheck
        // criterion. Float32 central differences lose precision when a gradient is
        // tiny (catastrophic cancellation in lp-lm), so the absolute arm carries
        // those cases; the relative arm carries the large-gradient ones.
        auto check = [&](Tensor& P, const char* name, int idx) {
            const float g_analytic = P.grad()[idx];
            const float saved = P.data()[idx];
            P.data()[idx] = saved + eps; const float lp = forward_loss();
            P.data()[idx] = saved - eps; const float lm = forward_loss();
            P.data()[idx] = saved;
            const float g_num = (lp - lm) / (2 * eps);
            const double abs_err = std::fabs(g_analytic - g_num);
            const double rel = abs_err / (std::fabs(g_num) + 1e-6);
            const bool ok = abs_err < 1e-2 || rel < 1e-2;
            all_ok = all_ok && ok;
            std::printf("  %-3s[%3d]  analytic %+9.5f  numeric %+9.5f"
                        "  abs %.1e  rel %.1e  %s\n",
                        name, idx, g_analytic, g_num, abs_err, rel, ok ? "ok" : "BAD");
        };
        std::printf("Gradient check (central differences, eps=%.0e):\n", eps);
        check(W1, "W1", 5); check(W1, "W1", 111);
        check(W2, "W2", 3); check(b1, "b1", 7);
        std::printf("  %s\n\n", all_ok ? "[OK] all gradients verified" : "[FAIL]");
    }

    const int epochs = 600;
    const float lr = 0.02f;
    FILE* csv = std::fopen("results/autograd_loss.csv", "w");
    if (csv) std::fprintf(csv, "epoch,loss\n");

    std::printf("Training 2-layer MLP (%d->%d->%d) on a random-teacher target\n", D, H, O);
    std::printf("batch=%d  epochs=%d  lr=%.3f  (all matmuls via gemm::mm)\n\n", B, epochs, lr);
    std::printf("%6s %14s\n", "epoch", "train MSE");
    std::printf("-----------------------\n");

    float first = 0, last = 0;
    for (int e = 0; e <= epochs; ++e) {
        Tensor h = X.matmul(W1).add_bias(b1).relu();
        Tensor pred = h.matmul(W2).add_bias(b2);
        Tensor loss = pred.mse(Y);
        last = loss.item();
        if (e == 0) first = last;

        loss.backward();
        W1.sgd_step(lr); b1.sgd_step(lr);
        W2.sgd_step(lr); b2.sgd_step(lr);

        if (csv) std::fprintf(csv, "%d,%.6f\n", e, last);
        if (e % 40 == 0 || e == epochs)
            std::printf("%6d %14.6f\n", e, last);
    }
    if (csv) std::fclose(csv);

    std::printf("\nloss %.4f -> %.6f  (%.0fx lower)  [wrote results/autograd_loss.csv]\n",
                first, last, first / last);
    return 0;
}
