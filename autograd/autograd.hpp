#pragma once
// Tiny reverse-mode autograd engine -- a "mini deep-learning framework" built on
// the project's GEMM. Every matmul (forward and both backward passes) goes
// through gemm::mm, so the same blocked+SIMD kernel that the benchmark measures
// is what trains the network.
//
// Design: each Tensor wraps a shared graph Node holding data, grad, its parents,
// and a `backward` closure that accumulates into the parents' grads. .backward()
// topologically sorts the graph and runs the closures in reverse.

#include "gemm.hpp"

#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <vector>

namespace ag {

struct Node {
    int rows = 0, cols = 0;
    std::vector<float> data;
    std::vector<float> grad;               // same shape as data
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward;        // null for leaves
    size_t size() const { return data.size(); }
};
using NodePtr = std::shared_ptr<Node>;

class Tensor {
    NodePtr n_;

public:
    Tensor() = default;
    explicit Tensor(NodePtr n) : n_(std::move(n)) {}

    static Tensor zeros(int r, int c) {
        auto n = std::make_shared<Node>();
        n->rows = r; n->cols = c;
        n->data.assign(static_cast<size_t>(r) * c, 0.0f);
        n->grad.assign(n->data.size(), 0.0f);
        return Tensor(n);
    }
    // Kaiming-ish init for a weight matrix.
    static Tensor randn(int r, int c, std::mt19937& rng, float scale) {
        Tensor t = zeros(r, c);
        std::normal_distribution<float> d(0.0f, scale);
        for (auto& v : t.n_->data) v = d(rng);
        return t;
    }

    NodePtr node() const { return n_; }
    int rows() const { return n_->rows; }
    int cols() const { return n_->cols; }
    float* data() { return n_->data.data(); }
    const float* data() const { return n_->data.data(); }
    float* grad() { return n_->grad.data(); }

    // --- ops -----------------------------------------------------------------

    // C[m,n] = this[m,k] @ B[k,n]
    Tensor matmul(const Tensor& B) const {
        const int m = rows(), k = cols(), n = B.cols();
        Tensor out = zeros(m, n);
        gemm::mm(m, n, k, data(), false, B.data(), false, out.data());
        NodePtr a = n_, b = B.n_, o = out.n_;
        out.n_->parents = {a, b};
        out.n_->backward = [a, b, o, m, k, n] {
            // gA[m,k] += gO[m,n] @ B^T[n,k]
            std::vector<float> tmp(static_cast<size_t>(m) * k);
            gemm::mm(m, k, n, o->grad.data(), false, b->data.data(), true, tmp.data());
            for (size_t i = 0; i < tmp.size(); ++i) a->grad[i] += tmp[i];
            // gB[k,n] += A^T[k,m] @ gO[m,n]
            std::vector<float> tmp2(static_cast<size_t>(k) * n);
            gemm::mm(k, n, m, a->data.data(), true, o->grad.data(), false, tmp2.data());
            for (size_t i = 0; i < tmp2.size(); ++i) b->grad[i] += tmp2[i];
        };
        return out;
    }

    // Row-broadcast bias add: this[m,n] + bias[1,n]
    Tensor add_bias(const Tensor& bias) const {
        const int m = rows(), n = cols();
        Tensor out = zeros(m, n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                out.data()[i * n + j] = data()[i * n + j] + bias.data()[j];
        NodePtr x = n_, b = bias.n_, o = out.n_;
        out.n_->parents = {x, b};
        out.n_->backward = [x, b, o, m, n] {
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < n; ++j) {
                    x->grad[i * n + j] += o->grad[i * n + j];
                    b->grad[j] += o->grad[i * n + j]; // sum over rows
                }
        };
        return out;
    }

    Tensor relu() const {
        Tensor out = zeros(rows(), cols());
        for (size_t i = 0; i < n_->size(); ++i)
            out.data()[i] = data()[i] > 0.0f ? data()[i] : 0.0f;
        NodePtr x = n_, o = out.n_;
        out.n_->parents = {x};
        out.n_->backward = [x, o] {
            for (size_t i = 0; i < x->size(); ++i)
                if (x->data[i] > 0.0f) x->grad[i] += o->grad[i];
        };
        return out;
    }

    // Mean squared error against a constant target -> scalar (1x1).
    Tensor mse(const Tensor& target) const {
        const size_t sz = n_->size();
        Tensor out = zeros(1, 1);
        double s = 0.0;
        for (size_t i = 0; i < sz; ++i) {
            const float d = data()[i] - target.data()[i];
            s += static_cast<double>(d) * d;
        }
        out.data()[0] = static_cast<float>(s / sz);
        NodePtr x = n_, t = target.n_, o = out.n_;
        out.n_->parents = {x};
        out.n_->backward = [x, t, o, sz] {
            const float g = o->grad[0] * 2.0f / static_cast<float>(sz);
            for (size_t i = 0; i < sz; ++i) x->grad[i] += g * (x->data[i] - t->data[i]);
        };
        return out;
    }

    float item() const { return data()[0]; }

    // Topo-sort the graph, zero all grads, seed this=1, run backward closures.
    void backward() {
        std::vector<NodePtr> topo;
        std::vector<Node*> seen;
        std::function<void(const NodePtr&)> build = [&](const NodePtr& v) {
            for (Node* s : seen) if (s == v.get()) return;
            seen.push_back(v.get());
            for (auto& p : v->parents) build(p);
            topo.push_back(v);
        };
        build(n_);
        for (auto& v : topo) std::fill(v->grad.begin(), v->grad.end(), 0.0f);
        n_->grad[0] = 1.0f;
        for (auto it = topo.rbegin(); it != topo.rend(); ++it)
            if ((*it)->backward) (*it)->backward();
    }

    // Plain SGD step on a leaf parameter (call after backward()).
    void sgd_step(float lr) {
        for (size_t i = 0; i < n_->size(); ++i) n_->data[i] -= lr * n_->grad[i];
    }
};

} // namespace ag
