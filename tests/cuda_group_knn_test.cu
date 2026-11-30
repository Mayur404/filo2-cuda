// Exactness test of the GPU group-restricted k-NN engine against the CPU PointGrid, plus a timing figure.
// Returns 77 (skipped) when no CUDA device is available.

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "cuda/CudaGroupKnn.hpp"
#include "knn/PointGrid.hpp"

namespace {

    // CPU reference: for each group, a PointGrid over its members (+ `always`) numbered in increasing global id, so that
    // the PointGrid tie rule (distance, self, local index) coincides with (distance, self, global id).
    std::vector<int> reference(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& group, int k,
                               int always) {
        const int n = static_cast<int>(x.size());
        int groups = 0;
        for (int g : group) groups = std::max(groups, g + 1);
        std::vector<std::vector<int>> members(groups);
        for (int v = 0; v < n; ++v) {
            if (group[v] >= 0) members[group[v]].push_back(v);
        }
        std::vector<int> out(static_cast<std::size_t>(n) * k, -1);
        for (int g = 0; g < groups; ++g) {
            auto m = members[g];
            if (always >= 0 && group[always] < 0) m.push_back(always);
            std::sort(m.begin(), m.end());
            std::vector<double> gx, gy;
            for (int v : m) {
                gx.push_back(x[v]);
                gy.push_back(y[v]);
            }
            cobra::knn::PointGrid grid;
            grid.build(gx, gy);
            std::vector<int> list;
            for (int l = 0; l < static_cast<int>(m.size()); ++l) {
                if (m[l] == always && group[always] < 0) continue;
                grid.query(l, k, list);
                for (std::size_t t = 0; t < list.size(); ++t) out[static_cast<std::size_t>(m[l]) * k + t] = m[list[t]];
            }
        }
        return out;
    }

    int check(const char* name, const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& group, int k,
              int always) {
        filo2_cuda::GroupKnnEngine engine;
        std::string message;
        if (!engine.init(x, y, &message)) {
            std::printf("SKIP: %s\n", message.c_str());
            return 77;
        }
        const int* gpu = engine.query(group, k, always, &message);
        if (gpu == nullptr) {
            std::printf("FAIL %s: %s\n", name, message.c_str());
            return 1;
        }
        const auto cpu = reference(x, y, group, k, always);
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            if (cpu[i] != gpu[i]) {
                std::printf("FAIL %s k=%d: vertex %zu slot %zu cpu=%d gpu=%d\n", name, k, i / k, i % k, cpu[i], gpu[i]);
                return 1;
            }
        }
        std::printf("PASS %s k=%d\n", name, k);
        return 0;
    }

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1000.0);

    for (int kind = 0; kind < 3; ++kind) {
        const int n = 6000;
        std::vector<double> x(n), y(n);
        for (int i = 0; i < n; ++i) {
            if (kind == 0) {  // uniform
                x[i] = u(rng);
                y[i] = u(rng);
            } else if (kind == 1) {  // integer lattice: many exact ties
                x[i] = i % 77;
                y[i] = i / 77;
            } else {  // heavy duplicates
                x[i] = static_cast<int>(u(rng) / 50) * 50.0;
                y[i] = static_cast<int>(u(rng) / 50) * 50.0;
            }
        }
        // Groups: vertical stripes with some vertices moved to a random group (non-compact groups); vertex 0 = depot.
        std::vector<int> group(n);
        for (int i = 0; i < n; ++i) group[i] = std::min(9, static_cast<int>(x[i] / 100.0));
        for (int i = 0; i < n; i += 37) group[i] = static_cast<int>(rng() % 10);
        group[0] = -1;
        const char* names[] = {"uniform", "lattice", "duplicates"};
        for (int k : {1, 2, 26, 101, 128}) {
            const int r = check(names[kind], x, y, group, k, 0);
            if (r != 0) return r;
        }
        // Without the always-member and with a tiny group (smaller than k).
        for (int i = 1; i < 5; ++i) group[i] = 10;
        const int r = check(names[kind], x, y, group, 101, -1);
        if (r != 0) return r;
    }

    // Timing: 1M uniform points in 50 compact groups (as on the 1M-customer instance).
    {
        const int n = 1000000;
        std::vector<double> x(n), y(n);
        std::vector<int> group(n);
        for (int i = 0; i < n; ++i) {
            x[i] = u(rng) * 100;
            y[i] = u(rng) * 100;
            group[i] = static_cast<int>(x[i] / 10000.0) * 5 + static_cast<int>(y[i] / 20000.0);
        }
        group[0] = -1;
        filo2_cuda::GroupKnnEngine engine;
        std::string message;
        if (!engine.init(x, y, &message)) return 77;
        for (int k : {26, 101}) {
            engine.query(group, k, 0, &message);  // warm-up
            const auto t0 = std::chrono::steady_clock::now();
            engine.query(group, k, 0, &message);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("Timing: n=1000000, 50 groups, k=%d: %.1f ms per query of all vertices\n", k, ms);
        }
    }
    std::printf("cuda_group_knn_test: PASS\n");
    return 0;
}
