#include "knn/GridKnn.hpp"
#include "knn/PointGrid.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using cobra::knn::PointGrid;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void make_points(int kind, int n, std::vector<double>& x, std::vector<double>& y) {
    std::mt19937 rng(12345 + kind * 100 + n);
    std::uniform_real_distribution<double> uniform(-1000, 1000);
    std::normal_distribution<double> normal(0, 3);
    x.resize(n);
    y.resize(n);
    const int width = static_cast<int>(std::ceil(std::sqrt(n)));
    for (int i = 0; i < n; ++i) {
        switch (kind) {
        case 0: x[i] = uniform(rng); y[i] = uniform(rng); break;
        case 1:
            x[i] = (i % 4) * 300 + normal(rng);
            y[i] = (i % 3) * 300 + normal(rng);
            break;
        case 2: x[i] = i % 3; y[i] = i % 5; break;
        case 3: x[i] = 7; y[i] = i - n / 2; break;
        default: x[i] = i % width; y[i] = i / width; break;
        }
    }
}

std::size_t compare(PointGrid& grid, const std::string& name,
                    const std::vector<double>& x, const std::vector<double>& y) {
    grid.build(x, y);
    const int n = static_cast<int>(x.size());
    require(grid.size() == n, "incorrect size");
    // One full reference sort also supplies every shorter expected prefix.
    const auto expected = cobra::knn::BruteForceKnn(x, y, n + 5);
    std::vector<int> out;
    out.reserve(n);
    std::size_t count = 0;
    for (int k : {0, 1, 5, 26, 300, 1500, n + 5}) {
        for (int q = 0; q < n; ++q) {
            grid.query(q, k, out);
            if (out.size() != static_cast<std::size_t>(std::min(n, k)) ||
                !std::equal(out.begin(), out.end(), expected[q].begin())) {
                throw std::runtime_error(name + " mismatch n=" + std::to_string(n)
                    + " k=" + std::to_string(k) + " q=" + std::to_string(q));
            }
            ++count;
        }
    }
    return count;
}

// Unlike the existing long-double reference, this oracle deliberately uses
// the API's double arithmetic, including rounded ties and overflow to infinity.
void compare_double(PointGrid& grid, const std::vector<double>& x,
                     const std::vector<double>& y) {
    grid.build(x, y);
    const int n = grid.size();
    std::vector<int> expected(n), out;
    for (int q = 0; q < n; ++q) {
        std::iota(expected.begin(), expected.end(), 0);
        auto distance = [&](int i) {
            const double dx = x[q] - x[i], dy = y[q] - y[i];
            return dx * dx + dy * dy;
        };
        std::sort(expected.begin(), expected.end(), [&](int a, int b) {
            const double da = distance(a), db = distance(b);
            if (da < db) return true;
            if (db < da) return false;
            if ((a == q) != (b == q)) return a == q;
            return a < b;
        });
        for (int k = 1; k <= n + 1; ++k) {
            grid.query(q, k, out);
            require(out.size() == static_cast<std::size_t>(std::min(k, n)) &&
                    std::equal(out.begin(), out.end(), expected.begin()),
                    "double arithmetic/boundary mismatch");
        }
    }
}

void edge_cases(PointGrid& grid) {
    grid.build({}, {});
    require(grid.size() == 0, "empty build");
    bool caught = false;
    try { grid.build({1}, {}); } catch (const std::invalid_argument&) { caught = true; }
    require(caught, "mismatched coordinates accepted");
    caught = false;
    try { grid.build({std::numeric_limits<double>::infinity()}, {0}); }
    catch (const std::invalid_argument&) { caught = true; }
    require(caught, "nonfinite coordinates accepted");
    compare_double(grid, {0, 1, 1, -1, -1, 0, 0}, {0, 0x1p-27, 0, 0, 0, 1, -1});
    compare_double(grid, std::vector<double>(65, 3), std::vector<double>(65, -2));
    compare_double(grid, {-1e308, 1e308, 0, 1e-300, -1e-300}, {0, 0, 0, 0, 0});
    // Adjacent representable coordinates can collapse multiple rounded edges.
    std::vector<double> x(64), y(64);
    for (int i = 0; i < 64; ++i) {
        x[i] = 1e100;
        for (int j = 0; j < i % 4; ++j)
            x[i] = std::nextafter(x[i], std::numeric_limits<double>::infinity());
        y[i] = i % 2 == 0 ? 0 : 1e-100;
    }
    compare_double(grid, x, y);
    compare_double(grid, y, x);
    grid.build({0}, {0});
    std::vector<int> out;
    caught = false;
    try { grid.query(0, -1, out); } catch (const std::invalid_argument&) { caught = true; }
    require(caught, "negative k accepted");
}

// Sorted-prefix mode: the first `prefix` entries match brute force exactly and the whole list is the same set.
std::size_t compare_prefix(PointGrid& grid) {
    std::size_t count = 0;
    for (int kind = 0; kind < 5; ++kind) {
        std::vector<double> x, y;
        make_points(kind, 3000, x, y);
        grid.build(x, y);
        const auto truth = cobra::knn::BruteForceKnn(x, y, 800);
        std::vector<int> out;
        for (int q = 0; q < 3000; q += 37) {
            for (int prefix : {1, 2, 64, 256}) {
                grid.query(q, 800, out, prefix);
                require(out.size() == truth[q].size(), "prefix mode size mismatch");
                require(std::equal(out.begin(), out.begin() + prefix, truth[q].begin()), "prefix mode order mismatch");
                auto a = out, b = truth[q];
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                require(a == b, "prefix mode set mismatch");
                ++count;
            }
        }
    }
    return count;
}

void timing() {
    std::vector<double> x, y;
    make_points(0, 20000, x, y);
    PointGrid grid;
    grid.build(x, y);
    std::vector<int> out;
    out.reserve(1500);
    std::size_t checksum = 0;
    constexpr int queries = 2000;
    for (int k : {1500, 26}) {
        for (int i = 0; i < 100; ++i) grid.query(i, k, out);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < queries; ++i) {
            grid.query((i * 7919) % grid.size(), k, out);
            checksum += static_cast<std::size_t>(out.back());
        }
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count() / queries;
        std::cout << "Timing n=20000 k=" << k << ": " << std::fixed
                  << std::setprecision(2) << us << " us/query (" << queries << " queries)\n";
    }
    {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < queries; ++i) {
            grid.query((i * 7919) % grid.size(), 1500, out, 256);
            checksum += static_cast<std::size_t>(out.front());
        }
        const double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count() / queries;
        std::cout << "Timing n=20000 k=1500 sorted prefix 256: " << std::fixed
                  << std::setprecision(2) << us << " us/query\n";
    }
    std::cout << "Timing checksum: " << checksum << '\n';
}
} // namespace

int main() {
    try {
        PointGrid grid; // Also exercises rebuilding and scratch reuse.
        edge_cases(grid);
        std::size_t count = 0;
        const char* names[] = {"uniform", "clustered", "duplicates", "line", "lattice"};
        for (int kind = 0; kind < 5; ++kind) {
            for (int n : {1, 2, 10, 1000, 5000}) {
                std::vector<double> x, y;
                make_points(kind, n, x, y);
                count += compare(grid, names[kind], x, y);
            }
            std::cout << "PASS " << names[kind] << ": all sizes and k values\n";
        }
        std::cout << "PASS " << count << " queries against BruteForceKnn; edge cases passed\n";
        std::cout << "PASS " << compare_prefix(grid) << " sorted-prefix queries (exact prefix, exact set)\n";
        timing();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
