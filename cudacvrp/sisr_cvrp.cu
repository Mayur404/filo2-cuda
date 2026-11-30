// =====================================================================================================================
// cudacvrp.cu - a parallel, GPU-assisted heuristic for very large Capacitated Vehicle Routing Problems (CVRP)
// =====================================================================================================================
//
// One self-contained file: CUDA kernels + C++17 host code (std::thread). Build (see bottom of the file for details):
//     nvcc -O3 -std=c++17 -arch=sm_89 cudacvrp.cu -o cudacvrp
//     cudacvrp INSTANCE.vrp [--time-limit 60] [--threads N] [--seed 0] [--gpu 1] [--outpath DIR]
//
// Pipeline
// --------
//   1. Read a CVRPLIB instance (depot = first node, rounded Euclidean costs as in TSPLIB EUC_2D).
//   2. Regional Clarke & Wright: the customers are split into compact regions (recursive bisection of the plane) and
//      the savings algorithm runs in every region in parallel, using the k nearest neighbors inside the region.
//   3. Improvement in rounds until the time limit. Every round:
//        a. partitions the *routes* into compact groups (recursive bisection of route centroids in a randomly rotated
//           frame, so that the group borders move from round to round);
//        b. computes for every customer its k nearest neighbors inside its group - on the GPU, for all customers in one
//           kernel launch (CPU grid fallback);
//        c. optimizes every group independently on the CPU threads with SISR (Slack Induction by String Removals,
//           Christiaens & Vanden Berghe, Transportation Science 2020): ruin a few short strings of customers in nearby
//           routes, re-insert them greedily with "blinks", accept by simulated annealing. Each group gets a time slice
//           proportional to its size, so that all groups finish together; the temperature follows one global schedule;
//        d. writes back the best solution of every group (never worse than its input, so the total cost never
//           increases from round to round).
//   4. Write the best solution (`<instance>_seed-<s>.vrp.sol`, `.out`) in the format of FILO / FILO2.
//
// Data structures of a group solver
// ---------------------------------
//   Routes are circular doubly linked lists, each with its own *sentinel* node that stands for the depot. Customers have
//   local ids 1..m, sentinels m+1.. . Coordinates of sentinels are those of the depot, so every insertion/removal is the
//   same constant-time list operation. Every modification is recorded in a journal; a rejected SA move is undone by
//   replaying its journal entries backwards, and the best solution is recovered at the end of a slice by undoing all
//   accepted moves since the last new best - no copies of the solution are ever made.
//
// =====================================================================================================================

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using i64 = long long;

// =====================================================================================================================
// Utilities
// =====================================================================================================================

using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// splitmix64: small, fast and good enough for a metaheuristic.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) { }
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
    int below(int n) { return static_cast<int>((next() >> 33) % static_cast<uint64_t>(n)); }        // [0, n)
};

static uint64_t mix_seed(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    Rng r(a * 0x9E3779B97F4A7C15ULL ^ b * 0xC2B2AE3D27D4EB4FULL ^ c * 0x165667B19E3779F9ULL ^ d * 0x27D4EB2F165667C5ULL);
    r.next();
    return r.next();
}

// =====================================================================================================================
// Instance
// =====================================================================================================================

struct Instance {
    int n = 0;                 // number of vertices, depot = 0, customers 1..n-1
    int capacity = 0;
    std::vector<double> x, y;  // coordinates
    std::vector<int> demand;

    i64 cost(int i, int j) const {
        const double dx = x[i] - x[j], dy = y[i] - y[j];
        return static_cast<i64>(std::sqrt(dx * dx + dy * dy) + 0.5);
    }
};

// CVRPLIB reader: "KEY : value" header lines in any order until NODE_COORD_SECTION (DIMENSION and CAPACITY required),
// then DIMENSION lines "id x y", DEMAND_SECTION and DIMENSION lines "id demand". The depot must be the first node.
static bool read_instance(const std::string& path, Instance& inst, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot open " + path;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    const char* p = text.c_str();
    const char* end = p + text.size();
    auto skip_space = [&]() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; };
    auto token = [&]() {
        skip_space();
        const char* b = p;
        while (p < end && !(*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        return std::string(b, p);
    };
    auto skip_line = [&]() { while (p < end && *p != '\n') ++p; };
    auto number = [&](double& v) {
        skip_space();
        char* e = nullptr;
        v = std::strtod(p, &e);
        if (e == p) return false;
        p = e;
        return true;
    };

    int dimension = -1;
    for (;;) {
        std::string key = token();
        if (key.empty()) {
            error = "missing NODE_COORD_SECTION";
            return false;
        }
        if (key == "NODE_COORD_SECTION") break;
        if (!key.empty() && key.back() == ':') key.pop_back();
        else {
            std::string colon = token();
            if (colon != ":") {
                error = "malformed header line '" + key + "'";
                return false;
            }
        }
        if (key == "DIMENSION" || key == "CAPACITY") {
            double v;
            if (!number(v)) {
                error = "bad value for " + key;
                return false;
            }
            (key == "DIMENSION" ? dimension : inst.capacity) = static_cast<int>(v);
        }
        skip_line();
    }
    if (dimension <= 0 || inst.capacity <= 0) {
        error = "DIMENSION and CAPACITY are required";
        return false;
    }
    inst.n = dimension;
    inst.x.resize(dimension);
    inst.y.resize(dimension);
    inst.demand.resize(dimension);
    for (int i = 0; i < dimension; ++i) {
        double id, vx, vy;
        if (!number(id) || !number(vx) || !number(vy)) {
            error = "bad NODE_COORD_SECTION";
            return false;
        }
        inst.x[i] = vx;
        inst.y[i] = vy;
    }
    if (token() != "DEMAND_SECTION") {
        error = "missing DEMAND_SECTION";
        return false;
    }
    for (int i = 0; i < dimension; ++i) {
        double id, d;
        if (!number(id) || !number(d)) {
            error = "bad DEMAND_SECTION";
            return false;
        }
        inst.demand[i] = static_cast<int>(d);
        if (i > 0 && inst.demand[i] > inst.capacity) {
            error = "a customer demand exceeds the vehicle capacity";
            return false;
        }
    }
    inst.demand[0] = 0;
    return true;
}

using Route = std::vector<int>;
using Routes = std::vector<Route>;

static i64 route_cost(const Instance& inst, const Route& r) {
    i64 c = 0;
    int prev = 0;
    for (int v : r) {
        c += inst.cost(prev, v);
        prev = v;
    }
    return c + inst.cost(prev, 0);
}

static i64 total_cost(const Instance& inst, const Routes& routes) {
    i64 c = 0;
    for (const auto& r : routes) c += route_cost(inst, r);
    return c;
}

// =====================================================================================================================
// GPU: exact k-nearest neighbors restricted to groups
// =====================================================================================================================
//
// query(group, K): for every vertex v with group[v] >= 0, the K nearest vertices u with group[u] == group[v] (v itself
// first, then by squared distance, ties by vertex id). One uniform grid is built *per group* (about 0.25 points per cell
// on average), so dense cities and sparse countryside are both handled well. Everything runs on the device: bounding
// boxes (atomics on order-preserving integer images of the coordinates), cell keys, CUB radix sort, cell offsets by
// binary search, and one thread per vertex walking the rings of its group's grid with its best-K list in registers.

namespace gpu {

    constexpr int kMaxK = 32;
    constexpr int kThreads = 128;

    struct Grid {
        double min_x, min_y, cell;
        int nx, ny, base, k;
    };

    __host__ __device__ inline unsigned long long ordered(double d) {
        unsigned long long u;
        memcpy(&u, &d, sizeof u);
        return (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
    }
    __host__ __device__ inline double unordered(unsigned long long u) {
        u = (u & 0x8000000000000000ULL) ? (u & ~0x8000000000000000ULL) : ~u;
        double d;
        memcpy(&d, &u, sizeof d);
        return d;
    }
    __host__ __device__ inline int clamp_cell(double raw, int n) {
        return !(raw > 0.0) ? 0 : (raw >= static_cast<double>(n) ? n - 1 : static_cast<int>(raw));
    }
    __device__ inline bool better(double d, int id, double d2, int id2, int q) {
        if (d != d2) return d < d2;
        if (id == q) return id2 != q;
        if (id2 == q) return false;
        return id < id2;
    }

    __global__ void bbox_kernel(const double* x, const double* y, const int* group, int n, unsigned long long* box, int* pop) {
        const int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= n || group[v] < 0) return;
        const int g = group[v];
        atomicMin(&box[4 * g + 0], ordered(x[v]));
        atomicMin(&box[4 * g + 1], ordered(y[v]));
        atomicMax(&box[4 * g + 2], ordered(x[v]));
        atomicMax(&box[4 * g + 3], ordered(y[v]));
        atomicAdd(&pop[g], 1);
    }

    __device__ inline int cell_index(double x, double y, const Grid& g) {
        const double inv = 1.0 / g.cell;
        return clamp_cell(floor((y - g.min_y) * inv), g.ny) * g.nx + clamp_cell(floor((x - g.min_x) * inv), g.nx);
    }

    __global__ void key_kernel(const double* x, const double* y, const int* group, int n, const Grid* grids, int* keys, int* ids) {
        const int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= n) return;
        ids[v] = v;
        keys[v] = group[v] < 0 ? INT_MAX : grids[group[v]].base + cell_index(x[v], y[v], grids[group[v]]);
    }

    __global__ void offsets_kernel(const int* sorted_keys, int stored, int cells, int* offsets) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c > cells) return;
        int lo = 0, hi = stored;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (sorted_keys[mid] < c) lo = mid + 1;
            else hi = mid;
        }
        offsets[c] = lo;
    }

    __global__ void gather_kernel(const double* x, const double* y, const int* group, const int* sorted_ids, int stored,
                                  double* sx, double* sy, int* sgroup) {
        const int p = blockIdx.x * blockDim.x + threadIdx.x;
        if (p >= stored) return;
        const int v = sorted_ids[p];
        sx[p] = x[v];
        sy[p] = y[v];
        sgroup[p] = group[v];
    }

    // Lower bound on the squared distance from (qx, qy) to any cell outside the rings [0, r] around (ix, iy).
    __device__ inline double outside_bound(double qx, double qy, int ix, int iy, int r, const Grid& g) {
        const int lx = max(0, ix - r), hx = min(g.nx - 1, ix + r), ly = max(0, iy - r), hy = min(g.ny - 1, iy + r);
        double b = CUDART_INF;
        if (lx > 0) b = fmin(b, fmax(0.0, qx - (g.min_x + lx * g.cell)));
        if (hx < g.nx - 1) b = fmin(b, fmax(0.0, g.min_x + (hx + 1) * g.cell - qx));
        if (ly > 0) b = fmin(b, fmax(0.0, qy - (g.min_y + ly * g.cell)));
        if (hy < g.ny - 1) b = fmin(b, fmax(0.0, g.min_y + (hy + 1) * g.cell - qy));
        return b * b * (1.0 - 1e-12);
    }

    __global__ void knn_kernel(const double* sx, const double* sy, const int* sid, const int* sgroup, const int* offsets,
                               const Grid* grids, int K, int stored, int* out) {
        const int pos = blockIdx.x * blockDim.x + threadIdx.x;
        if (pos >= stored) return;
        const Grid g = grids[sgroup[pos]];
        const int q = sid[pos];
        const double qx = sx[pos], qy = sy[pos];
        const int ix = clamp_cell(floor((qx - g.min_x) / g.cell), g.nx), iy = clamp_cell(floor((qy - g.min_y) / g.cell), g.ny);
        // Best-K list kept sorted in registers: compile-time indices only (fully unrolled loops).
        double bd[kMaxK];
        int bi[kMaxK];
        int count = 0;
        double worst_d = CUDART_INF;
        int worst_i = INT_MAX;
        auto offer = [&](double d, int id) {
            if (count == g.k && !better(d, id, worst_d, worst_i, q)) return;
            if (count < g.k) ++count;
            bool placed = false;
#pragma unroll
            for (int t = kMaxK - 1; t >= 0; --t) {
                if (t < count && !placed) {
                    if (t > 0 && better(d, id, bd[t - 1], bi[t - 1], q)) {
                        bd[t] = bd[t - 1];
                        bi[t] = bi[t - 1];
                    } else {
                        bd[t] = d;
                        bi[t] = id;
                        placed = true;
                    }
                }
            }
            if (count == g.k) {
#pragma unroll
                for (int t = 0; t < kMaxK; ++t)
                    if (t == g.k - 1) {
                        worst_d = bd[t];
                        worst_i = bi[t];
                    }
            }
        };
        auto scan = [&](int cx, int cy) {
            const int c = g.base + cy * g.nx + cx;
            for (int p = offsets[c]; p < offsets[c + 1]; ++p) {
                const double dx = qx - sx[p], dy = qy - sy[p];
                offer(dx * dx + dy * dy, sid[p]);
            }
        };
        const int last = max(max(ix, g.nx - 1 - ix), max(iy, g.ny - 1 - iy));
        for (int r = 0; r <= last; ++r) {
            if (r == 0) {
                scan(ix, iy);
            } else {
                const int xl = max(0, ix - r), xr = min(g.nx - 1, ix + r);
                if (iy - r >= 0)
                    for (int cx = xl; cx <= xr; ++cx) scan(cx, iy - r);
                if (iy + r < g.ny)
                    for (int cx = xl; cx <= xr; ++cx) scan(cx, iy + r);
                const int yl = max(0, iy - r + 1), yr = min(g.ny - 1, iy + r - 1);
                if (ix - r >= 0)
                    for (int cy = yl; cy <= yr; ++cy) scan(ix - r, cy);
                if (ix + r < g.nx)
                    for (int cy = yl; cy <= yr; ++cy) scan(ix + r, cy);
            }
            // Strict: unvisited points at exactly the K-th distance could still win the id tie-break.
            if (count == g.k && worst_d < outside_bound(qx, qy, ix, iy, r, g)) break;
        }
        int* row = out + static_cast<long long>(q) * K;
#pragma unroll
        for (int t = 0; t < kMaxK; ++t)
            if (t < K) row[t] = t < count ? bi[t] : -1;
    }

    class Engine {
    public:
        ~Engine() { release(); }

        bool init(const Instance& inst, std::string& message) {
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
                message = "no CUDA device";
                return false;
            }
            n = inst.n;
            bool ok = alloc(&d_x, n) && alloc(&d_y, n) && alloc(&d_sx, n) && alloc(&d_sy, n) && alloc(&d_group, n) &&
                      alloc(&d_sgroup, n) && alloc(&d_keys, n) && alloc(&d_skeys, n) && alloc(&d_ids, n) && alloc(&d_sids, n);
            ok = ok && cudaMemcpy(d_x, inst.x.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpy(d_y, inst.y.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
            if (!ok) {
                message = "GPU allocation failed";
                release();
                return false;
            }
            ready = true;
            return true;
        }

        // Returns n * K vertex ids (pinned host memory, valid until the next query), or nullptr on failure.
        const int* query(const std::vector<int>& group, int K) {
            if (!ready || K < 1 || K > kMaxK) return nullptr;
            int G = 1;
            for (int g : group) G = std::max(G, g + 1);
            std::vector<unsigned long long> box(4 * G);
            for (int g = 0; g < G; ++g) {
                box[4 * g] = box[4 * g + 1] = ~0ULL;
                box[4 * g + 2] = box[4 * g + 3] = 0ULL;
            }
            if (!grow(&d_box, &c_box, 4 * G) || !grow(&d_pop, &c_pop, G) || !grow(&d_grids, &c_grids, G)) return nullptr;
            cudaMemcpy(d_group, group.data(), n * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(d_box, box.data(), 4 * G * sizeof(unsigned long long), cudaMemcpyHostToDevice);
            cudaMemset(d_pop, 0, G * sizeof(int));
            bbox_kernel<<<blocks(n), kThreads>>>(d_x, d_y, d_group, n, d_box, d_pop);
            std::vector<int> pop(G);
            cudaMemcpy(box.data(), d_box, 4 * G * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
            cudaMemcpy(pop.data(), d_pop, G * sizeof(int), cudaMemcpyDeviceToHost);

            std::vector<Grid> grids(G);
            i64 cells = 0;
            int stored = 0;
            for (int g = 0; g < G; ++g) {
                Grid& gr = grids[g];
                stored += pop[g];
                if (pop[g] == 0) {
                    gr = Grid{0, 0, 1, 1, 1, static_cast<int>(cells), 0};
                    cells += 1;
                    continue;
                }
                gr.min_x = unordered(box[4 * g]);
                gr.min_y = unordered(box[4 * g + 1]);
                const double w = std::max(unordered(box[4 * g + 2]) - gr.min_x, 1e-9);
                const double h = std::max(unordered(box[4 * g + 3]) - gr.min_y, 1e-9);
                gr.cell = std::max(std::sqrt(w * h * 0.25 / pop[g]), std::max(w, h) / std::min(65536.0, static_cast<double>(pop[g])));
                gr.nx = std::max(1, static_cast<int>(std::ceil(w / gr.cell)));
                gr.ny = std::max(1, static_cast<int>(std::ceil(h / gr.cell)));
                gr.base = static_cast<int>(cells);
                gr.k = std::min(K, pop[g]);
                cells += static_cast<i64>(gr.nx) * gr.ny;
            }
            if (cells > (1LL << 30)) return nullptr;
            cudaMemcpy(d_grids, grids.data(), G * sizeof(Grid), cudaMemcpyHostToDevice);
            key_kernel<<<blocks(n), kThreads>>>(d_x, d_y, d_group, n, d_grids, d_keys, d_ids);
            std::size_t temp = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, temp, d_keys, d_skeys, d_ids, d_sids, n);
            if (!grow(reinterpret_cast<char**>(&d_temp), &c_temp, temp) || !grow(&d_offsets, &c_offsets, cells + 1) ||
                !grow(&d_out, &c_out, static_cast<std::size_t>(n) * K)) {
                return nullptr;
            }
            cub::DeviceRadixSort::SortPairs(d_temp, temp, d_keys, d_skeys, d_ids, d_sids, n);
            offsets_kernel<<<blocks(cells + 1), kThreads>>>(d_skeys, stored, static_cast<int>(cells), d_offsets);
            gather_kernel<<<blocks(stored), kThreads>>>(d_x, d_y, d_group, d_sids, stored, d_sx, d_sy, d_sgroup);
            cudaMemsetAsync(d_out, 0xFF, static_cast<std::size_t>(n) * K * sizeof(int));
            if (stored > 0) knn_kernel<<<blocks(stored), kThreads>>>(d_sx, d_sy, d_sids, d_sgroup, d_offsets, d_grids, K, stored, d_out);
            if (cudaGetLastError() != cudaSuccess) return nullptr;
            const std::size_t count = static_cast<std::size_t>(n) * K;
            if (count > c_host) {
                cudaFreeHost(h_out);
                h_out = nullptr;
                c_host = 0;
                if (cudaMallocHost(reinterpret_cast<void**>(&h_out), count * sizeof(int)) != cudaSuccess) return nullptr;
                c_host = count;
            }
            if (cudaMemcpy(h_out, d_out, count * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return nullptr;
            return h_out;
        }

    private:
        static int blocks(i64 n) { return static_cast<int>((n + kThreads - 1) / kThreads); }
        template <typename T>
        static bool alloc(T** p, std::size_t count) {
            return cudaMalloc(reinterpret_cast<void**>(p), std::max<std::size_t>(1, count) * sizeof(T)) == cudaSuccess;
        }
        template <typename T>
        static bool grow(T** p, std::size_t* capacity, std::size_t count) {
            if (count <= *capacity && *p) return true;
            cudaFree(*p);
            *p = nullptr;
            *capacity = 0;
            if (!alloc(p, count)) return false;
            *capacity = std::max<std::size_t>(1, count);
            return true;
        }
        void release() {
            for (void* p : {(void*)d_x, (void*)d_y, (void*)d_sx, (void*)d_sy, (void*)d_group, (void*)d_sgroup, (void*)d_keys,
                            (void*)d_skeys, (void*)d_ids, (void*)d_sids, (void*)d_offsets, (void*)d_out, (void*)d_grids,
                            (void*)d_box, (void*)d_pop, (void*)d_temp})
                cudaFree(p);
            cudaFreeHost(h_out);
            d_x = d_y = d_sx = d_sy = nullptr;
            d_group = d_sgroup = d_keys = d_skeys = d_ids = d_sids = d_offsets = d_out = d_pop = nullptr;
            d_grids = nullptr;
            d_box = nullptr;
            d_temp = nullptr;
            h_out = nullptr;
            ready = false;
        }

        bool ready = false;
        int n = 0;
        double *d_x = nullptr, *d_y = nullptr, *d_sx = nullptr, *d_sy = nullptr;
        int *d_group = nullptr, *d_sgroup = nullptr, *d_keys = nullptr, *d_skeys = nullptr, *d_ids = nullptr, *d_sids = nullptr;
        int *d_offsets = nullptr, *d_out = nullptr, *d_pop = nullptr;
        Grid* d_grids = nullptr;
        unsigned long long* d_box = nullptr;
        char* d_temp = nullptr;
        int* h_out = nullptr;
        std::size_t c_offsets = 0, c_out = 0, c_grids = 0, c_box = 0, c_pop = 0, c_temp = 0, c_host = 0;
    };

}  // namespace gpu

// =====================================================================================================================
// CPU fallback: exact k-nearest neighbors on a uniform grid (one grid per group, built by the group's worker thread)
// =====================================================================================================================

class CpuGrid {
public:
    void build(const std::vector<double>& xs, const std::vector<double>& ys) {
        x = &xs;
        y = &ys;
        const int n = static_cast<int>(xs.size());
        double ax = xs[0], bx = xs[0], ay = ys[0], by = ys[0];
        for (int i = 1; i < n; ++i) {
            ax = std::min(ax, xs[i]);
            bx = std::max(bx, xs[i]);
            ay = std::min(ay, ys[i]);
            by = std::max(by, ys[i]);
        }
        min_x = ax;
        min_y = ay;
        const double w = std::max(bx - ax, 1e-9), h = std::max(by - ay, 1e-9);
        cell = std::max(std::sqrt(w * h * 2.0 / n), std::max(w, h) / std::max(1, n));
        nx = std::max(1, static_cast<int>(std::ceil(w / cell)));
        ny = std::max(1, static_cast<int>(std::ceil(h / cell)));
        start.assign(static_cast<std::size_t>(nx) * ny + 1, 0);
        std::vector<int> c(n);
        for (int i = 0; i < n; ++i) {
            c[i] = cy(ys[i]) * nx + cx(xs[i]);
            ++start[c[i] + 1];
        }
        for (std::size_t k = 1; k < start.size(); ++k) start[k] += start[k - 1];
        std::vector<int> cursor(start.begin(), start.end() - 1);
        pts.resize(n);
        for (int i = 0; i < n; ++i) pts[cursor[c[i]]++] = i;
    }

    // The K nearest points of point q (q first, then by distance, ties by index).
    void query(int q, int K, int* out) const {
        const int n = static_cast<int>(pts.size());
        K = std::min(K, n);
        std::vector<std::pair<double, int>>& best = scratch;
        best.clear();
        const double qx = (*x)[q], qy = (*y)[q];
        const int ix = cx(qx), iy = cy(qy);
        auto worse = [&](const std::pair<double, int>& a, const std::pair<double, int>& b) {
            return a.first < b.first || (a.first == b.first && rank(a.second, q) < rank(b.second, q));
        };
        auto scan = [&](int gx, int gy) {
            const int c = gy * nx + gx;
            for (int p = start[c]; p < start[c + 1]; ++p) {
                const int i = pts[p];
                const double dx = qx - (*x)[i], dy = qy - (*y)[i];
                const std::pair<double, int> cand{dx * dx + dy * dy, i};
                if (static_cast<int>(best.size()) < K) {
                    best.push_back(cand);
                    std::push_heap(best.begin(), best.end(), worse);
                } else if (worse(cand, best.front())) {
                    std::pop_heap(best.begin(), best.end(), worse);
                    best.back() = cand;
                    std::push_heap(best.begin(), best.end(), worse);
                }
            }
        };
        const int last = std::max({ix, nx - 1 - ix, iy, ny - 1 - iy});
        for (int r = 0; r <= last; ++r) {
            if (r == 0) scan(ix, iy);
            else {
                for (int gx = std::max(0, ix - r); gx <= std::min(nx - 1, ix + r); ++gx) {
                    if (iy - r >= 0) scan(gx, iy - r);
                    if (iy + r < ny) scan(gx, iy + r);
                }
                for (int gy = std::max(0, iy - r + 1); gy <= std::min(ny - 1, iy + r - 1); ++gy) {
                    if (ix - r >= 0) scan(ix - r, gy);
                    if (ix + r < nx) scan(ix + r, gy);
                }
            }
            if (static_cast<int>(best.size()) == K) {
                // Distance to the closest unvisited cell.
                double b = std::numeric_limits<double>::infinity();
                if (ix - r > 0) b = std::min(b, qx - (min_x + (ix - r) * cell));
                if (ix + r < nx - 1) b = std::min(b, min_x + (ix + r + 1) * cell - qx);
                if (iy - r > 0) b = std::min(b, qy - (min_y + (iy - r) * cell));
                if (iy + r < ny - 1) b = std::min(b, min_y + (iy + r + 1) * cell - qy);
                b = std::max(0.0, b);
                if (best.front().first < b * b * (1.0 - 1e-12)) break;
            }
        }
        std::sort_heap(best.begin(), best.end(), worse);
        for (int t = 0; t < K; ++t) out[t] = best[t].second;
    }

private:
    static int rank(int i, int q) { return i == q ? -1 : i; }  // the query point wins ties
    int cx(double v) const { return std::min(nx - 1, std::max(0, static_cast<int>((v - min_x) / cell))); }
    int cy(double v) const { return std::min(ny - 1, std::max(0, static_cast<int>((v - min_y) / cell))); }

    const std::vector<double>* x = nullptr;
    const std::vector<double>* y = nullptr;
    double min_x = 0, min_y = 0, cell = 1;
    int nx = 1, ny = 1;
    std::vector<int> start, pts;
    mutable std::vector<std::pair<double, int>> scratch;
};

// =====================================================================================================================
// Partitioning: recursive bisection of route centroids in a rotated frame
// =====================================================================================================================

static std::vector<std::vector<int>> partition_routes(const Instance& inst, const Routes& routes, int target, Rng& rng) {
    const int R = static_cast<int>(routes.size());
    const double theta = rng.uniform() * 3.14159265358979323846;
    const double ct = std::cos(theta), st = std::sin(theta);
    std::vector<double> cx(R), cy(R);
    std::vector<int> w(R);
    for (int r = 0; r < R; ++r) {
        double sx = 0, sy = 0;
        for (int v : routes[r]) {
            sx += inst.x[v];
            sy += inst.y[v];
        }
        sx /= routes[r].size();
        sy /= routes[r].size();
        cx[r] = ct * sx - st * sy;
        cy[r] = st * sx + ct * sy;
        w[r] = static_cast<int>(routes[r].size());
    }
    std::vector<int> idx(R);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<std::vector<int>> groups;
    std::vector<std::pair<int, int>> stack{{0, R}};
    while (!stack.empty()) {
        const auto [b, e] = stack.back();
        stack.pop_back();
        i64 weight = 0;
        for (int i = b; i < e; ++i) weight += w[idx[i]];
        if (weight <= target * 3 / 2 || e - b <= 1) {
            groups.emplace_back(idx.begin() + b, idx.begin() + e);
            continue;
        }
        double ax = 1e300, bx = -1e300, ay = 1e300, by = -1e300;
        for (int i = b; i < e; ++i) {
            ax = std::min(ax, cx[idx[i]]);
            bx = std::max(bx, cx[idx[i]]);
            ay = std::min(ay, cy[idx[i]]);
            by = std::max(by, cy[idx[i]]);
        }
        const auto& key = (bx - ax) >= (by - ay) ? cx : cy;
        auto less = [&](int p, int q) { return key[p] < key[q] || (key[p] == key[q] && p < q); };
        const i64 parts = std::max<i64>(2, (weight + target / 2) / target);
        const i64 goal = weight * (parts / 2) / parts;
        int m;
        if (weight == e - b) {  // unit weights: linear-time selection
            m = std::clamp(b + static_cast<int>(goal), b + 1, e - 1);
            std::nth_element(idx.begin() + b, idx.begin() + m, idx.begin() + e, less);
        } else {
            std::sort(idx.begin() + b, idx.begin() + e, less);
            i64 acc = 0;
            m = b;
            while (m < e - 1 && acc + w[idx[m]] <= goal) acc += w[idx[m++]];
            if (m == b) m = b + 1;
        }
        stack.emplace_back(m, e);
        stack.emplace_back(b, m);
    }
    return groups;
}

// Runs job(t) for t in [0, tasks) on `threads` threads, in the given order (largest tasks first for load balance).
template <typename Job>
static void parallel_for(int tasks, int threads, const std::vector<int>& order, Job&& job) {
    std::atomic<int> next{0};
    auto worker = [&]() {
        for (int k = next++; k < tasks; k = next++) job(order[k]);
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < std::min(threads, tasks); ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

// =====================================================================================================================
// Group solver: SISR on circular linked lists with sentinels, undo journal
// =====================================================================================================================

struct SisrParams {
    double c_bar = 10.0;        // average number of removed customers
    int l_max = 10;             // maximum string length
    double split_rate = 0.5;    // probability of the "split string" removal
    double split_depth = 0.01;  // probability to stop growing the preserved part of a split string
    double blink = 0.01;        // probability to skip an insertion position
    int ls_neighbors = 16;      // neighbors scanned by the local search after each recreate (<= 1 disables it)
};

class GroupSolver {
public:
    // Loads the customers of `routes` (global ids). `nb` must hold, for every global customer of the group, its K
    // nearest neighbors inside the group (global ids, self first, -1 padded) at nb[v * K ...]; nullptr = compute here.
    void load(const Instance& inst_, const Routes& routes, const int* nb, int K_) {
        inst = &inst_;
        K = K_;
        m = 0;
        for (const auto& r : routes) m += static_cast<int>(r.size());
        max_routes = m + 1;
        const int nodes = m + 1 + max_routes;
        g.assign(m + 1, 0);
        x.assign(nodes, inst->x[0]);
        y.assign(nodes, inst->y[0]);
        dem.assign(nodes, 0);
        next.assign(nodes, -1);
        prev.assign(nodes, -1);
        rt.assign(nodes, -1);
        load_.assign(nodes, 0);
        size_.assign(nodes, 0);
        stamp.assign(nodes, 0);
        in_queue.assign(nodes, 0);
        queue_tag = 0;
        local_of.clear();
        int l = 1;
        for (const auto& r : routes)
            for (int v : r) {
                g[l] = v;
                x[l] = inst->x[v];
                y[l] = inst->y[v];
                dem[l] = inst->demand[v];
                local_of.emplace_back(v, l);
                ++l;
            }
        std::sort(local_of.begin(), local_of.end());

        // Neighbor lists in local ids.
        nbr.assign(static_cast<std::size_t>(m + 1) * K, -1);
        if (nb != nullptr) {
            for (int c = 1; c <= m; ++c) {
                const int* row = nb + static_cast<std::size_t>(g[c]) * K;
                for (int t = 0; t < K; ++t) nbr[static_cast<std::size_t>(c) * K + t] = row[t] < 0 ? -1 : local(row[t]);
            }
        } else {
            std::vector<double> cx(x.begin() + 1, x.begin() + m + 1), cy(y.begin() + 1, y.begin() + m + 1);
            CpuGrid grid;
            grid.build(cx, cy);
            std::vector<int> out(K);
            for (int c = 1; c <= m; ++c) {
                const int k = std::min(K, m);
                grid.query(c - 1, k, out.data());
                for (int t = 0; t < k; ++t) nbr[static_cast<std::size_t>(c) * K + t] = out[t] + 1;
            }
        }

        // Routes.
        free_routes.clear();
        for (int s = m + max_routes; s > m; --s) free_routes.push_back(s);  // pop_back gives m+1 first
        cost = 0;
        nroutes = 0;
        journal.clear();
        l = 1;
        for (const auto& r : routes) {
            const int s = open_route(false);
            int p = s;
            for (std::size_t t = 0; t < r.size(); ++t, ++l) {
                insert_after(l, p, false);
                p = l;
            }
        }
        best_cost = cost;
    }

    // Runs SISR for `seconds` with the temperature going from t_start to t_end; leaves the best solution loaded.
    long long run(double seconds, double t_start, double t_end, const SisrParams& P, Rng& rng) {
        const auto start = Clock::now();
        removed.reserve(256);
        const double log_ratio = std::log(t_end / t_start);
        double temperature = t_start;
        long long it = 0;
        best_cost = cost;
        journal.clear();
        const std::size_t journal_limit = static_cast<std::size_t>(64) * m + 4096;
        for (;; ++it) {
            if ((it & 31) == 0) {
                const double f = seconds_since(start) / seconds;
                if (f >= 1.0) break;
                temperature = t_start * std::exp(log_ratio * f);
            }
            const std::size_t mark = journal.size();
            const i64 before = cost;
            ruin(P, rng, it + 1);
            recreate(P, rng);
            if (P.ls_neighbors > 1) local_search(P.ls_neighbors);
            if (cost < before - temperature * std::log(rng.uniform() + 1e-300)) {
                if (cost < best_cost) {
                    best_cost = cost;
                    journal.clear();  // the current solution is the new best
                } else if (journal.size() > journal_limit) {
                    undo(0);  // wandered too long without a new best: restart from the best
                }
            } else {
                undo(mark);
            }
        }
        undo(0);  // back to the best solution
        return it;
    }

    Routes routes() const {
        Routes out;
        for (int s = m + 1; s <= m + max_routes; ++s) {
            if (!active(s) || next[s] == s) continue;
            Route r;
            for (int v = next[s]; v != s; v = next[v]) r.push_back(g[v]);
            out.push_back(std::move(r));
        }
        return out;
    }

    i64 current_cost() const { return cost; }
    int route_count() const { return nroutes; }
    int customers() const { return m; }

    // Average cost of an arc in the current solution (used to scale the SA temperatures).
    double mean_arc() const { return static_cast<double>(cost) / std::max(1, m + nroutes); }

    // ----- regional Clarke & Wright on the loaded customers (all in one-customer routes) ------------------------------
    void clarke_wright() {
        struct Saving {
            i64 value;
            int i, j;
        };
        std::vector<Saving> savings;
        savings.reserve(static_cast<std::size_t>(m) * (K - 1));
        for (int i = 1; i <= m; ++i)
            for (int t = 1; t < K; ++t) {
                const int j = nbr[static_cast<std::size_t>(i) * K + t];
                if (j <= 0) continue;
                savings.push_back({d(i, 0) + d(j, 0) - d(i, j), std::min(i, j), std::max(i, j)});
            }
        std::sort(savings.begin(), savings.end(), [](const Saving& a, const Saving& b) {
            return a.value != b.value ? a.value > b.value : (a.i != b.i ? a.i < b.i : a.j < b.j);
        });
        for (const auto& sv : savings) {
            if (sv.value <= 0) break;
            const int ri = rt[sv.i], rj = rt[sv.j];
            if (ri == rj || static_cast<i64>(load_[ri]) + load_[rj] > inst->capacity) continue;
            // Join at route ends only: (... i)(j ...) or (... j)(i ...).
            if (prev[ri] == sv.i && next[rj] == sv.j) append_route(ri, rj);
            else if (prev[rj] == sv.j && next[ri] == sv.i) append_route(rj, ri);
        }
        journal.clear();
        best_cost = cost;
    }

private:
    // ----- costs ------------------------------------------------------------------------------------------------------
    i64 d(int a, int b) const {
        const double dx = x[a] - x[b], dy = y[a] - y[b];
        return static_cast<i64>(std::sqrt(dx * dx + dy * dy) + 0.5);
    }
    bool is_customer(int v) const { return v >= 1 && v <= m; }
    bool active(int s) const { return rt[s] == s; }
    int route_of(int v) const { return is_customer(v) ? rt[v] : v; }
    int local(int global) const {
        auto it = std::lower_bound(local_of.begin(), local_of.end(), std::make_pair(global, 0));
        return (it != local_of.end() && it->first == global) ? it->second : -1;
    }

    // ----- journaled primitives -----------------------------------------------------------------------------------------
    enum : int { REMOVE = 0, INSERT = 1, OPEN = 2, CLOSE = 3 };
    struct Op {
        int type, a, b;
    };

    void remove(int c, bool log) {
        const int s = rt[c], p = prev[c], q = next[c];
        next[p] = q;
        prev[q] = p;
        cost += d(p, q) - d(p, c) - d(c, q);
        load_[s] -= dem[c];
        --size_[s];
        rt[c] = -1;
        if (log) journal.push_back({REMOVE, c, p});
    }
    void insert_after(int c, int p, bool log) {
        const int s = route_of(p), q = next[p];
        next[p] = c;
        prev[c] = p;
        next[c] = q;
        prev[q] = c;
        cost += d(p, c) + d(c, q) - d(p, q);
        load_[s] += dem[c];
        ++size_[s];
        rt[c] = s;
        if (log) journal.push_back({INSERT, c, 0});
    }
    int open_route(bool log) {
        const int s = free_routes.back();
        free_routes.pop_back();
        next[s] = prev[s] = s;
        rt[s] = s;
        load_[s] = size_[s] = 0;
        ++nroutes;
        if (log) journal.push_back({OPEN, s, 0});
        return s;
    }
    void close_route(int s, bool log) {
        rt[s] = -1;
        free_routes.push_back(s);
        --nroutes;
        if (log) journal.push_back({CLOSE, s, 0});
    }
    // Undoes journal entries [mark, end) in reverse order.
    void undo(std::size_t mark) {
        while (journal.size() > mark) {
            const Op op = journal.back();
            journal.pop_back();
            switch (op.type) {
                case REMOVE: insert_after(op.a, op.b, false); break;
                case INSERT: remove(op.a, false); break;
                case OPEN:
                    rt[op.a] = -1;
                    free_routes.push_back(op.a);
                    --nroutes;
                    break;
                case CLOSE:
                    free_routes.pop_back();  // LIFO: it is on top
                    rt[op.a] = op.a;
                    ++nroutes;
                    break;
            }
        }
    }
    // Moves all customers of route b to the end of route a (Clarke & Wright merge; not journaled).
    void append_route(int a, int b) {
        int p = prev[a];
        for (int v = next[b]; v != b;) {
            const int nxt = next[v];
            remove(v, false);
            insert_after(v, p, false);
            p = v;
            v = nxt;
        }
        close_route(b, false);
    }

    // ----- SISR ruin ----------------------------------------------------------------------------------------------------
    void take(int c) {
        const int s = rt[c];
        remove(c, true);
        removed.push_back(c);
        if (size_[s] == 0) close_route(s, true);
    }

    void ruin(const SisrParams& P, Rng& rng, long long tag) {
        removed.clear();
        const double avg = static_cast<double>(m) / std::max(1, nroutes);
        const double ls_max = std::min(static_cast<double>(P.l_max), avg);
        const double ks_max = 4.0 * P.c_bar / (1.0 + ls_max) - 1.0;
        const int ks = static_cast<int>(rng.uniform() * ks_max) + 1;
        const int seed = 1 + rng.below(m);
        int strings = 0;
        const int* adj = &nbr[static_cast<std::size_t>(seed) * K];
        for (int t = 0; t < K && strings < ks; ++t) {
            const int c = adj[t];
            if (c <= 0 || rt[c] < 0) continue;
            const int s = rt[c];
            if (stamp[s] == tag) continue;
            stamp[s] = tag;
            const int lt_max = static_cast<int>(std::min<double>(size_[s], ls_max));
            const int l = 1 + rng.below(std::max(1, lt_max));
            if (rng.uniform() < P.split_rate && size_[s] > l) remove_split_string(c, l, P, rng);
            else remove_string(c, l, rng);
            ++strings;
        }
    }

    // First customer of a run of `len` consecutive customers containing c, at a random offset.
    int string_start(int c, int len, Rng& rng) {
        int start = c;
        for (int back = rng.below(len); back > 0 && is_customer(prev[start]); --back) start = prev[start];
        return start;
    }

    void remove_string(int c, int l, Rng& rng) {
        int v = string_start(c, l, rng);
        buffer.clear();
        for (int t = 0; t < l && is_customer(v); ++t, v = next[v]) buffer.push_back(v);
        for (int u : buffer) take(u);
    }

    // Removes l customers out of a window of l + k consecutive ones, preserving k consecutive customers inside it.
    void remove_split_string(int c, int l, const SisrParams& P, Rng& rng) {
        const int s = rt[c];
        int k = 1;
        while (l + k < size_[s] && rng.uniform() > P.split_depth) ++k;
        int v = string_start(c, l + k, rng);
        buffer.clear();
        for (int t = 0; t < l + k && is_customer(v); ++t, v = next[v]) buffer.push_back(v);
        const int keep_from = rng.below(std::max(1, static_cast<int>(buffer.size()) - k + 1));
        for (int t = 0; t < static_cast<int>(buffer.size()); ++t)
            if (t < keep_from || t >= keep_from + k) take(buffer[t]);
    }

    // ----- Granular local search ----------------------------------------------------------------------------------------
    //
    // Applied after every recreate, only around the re-inserted customers (a work queue, as FILO's selective vertex
    // caching): for a vertex v and each of its `ls_neighbors` nearest neighbors u, the first improving move among
    //   relocate v after u / before u, swap v and u (different routes), 2-opt* (exchange the tails after v and after u,
    //   different routes) and 2-opt (reverse the path between v and u, same route)
    // is applied, and the vertices around the change are queued again. Every move is built from the journaled
    // primitives, so the whole iteration can still be undone by the SA test.

    int load_until(int v) const {  // load of v's route from its start up to and including v
        int acc = 0;
        for (int w = next[rt[v]];; w = next[w]) {
            acc += dem[w];
            if (w == v) return acc;
        }
    }

    void push(int v) {
        if (is_customer(v) && rt[v] >= 0 && in_queue[v] != queue_tag) {
            in_queue[v] = queue_tag;
            queue.push_back(v);
        }
    }

    void move_after(int c, int p) {  // journaled relocation of customer c after node p
        const int s = rt[c];
        remove(c, true);
        insert_after(c, p, true);
        if (size_[s] == 0) close_route(s, true);
    }

    bool improve(int v, int ls_neighbors) {
        const int Q = inst->capacity;
        const int rv = rt[v], pv = prev[v], nv = next[v];
        const int* adj = &nbr[static_cast<std::size_t>(v) * K];
        for (int t = 1; t < ls_neighbors; ++t) {
            const int u = adj[t];
            if (u <= 0 || rt[u] < 0 || u == v) continue;
            const int ru = rt[u], pu = prev[u], nu = next[u];
            const bool same = ru == rv;
            const i64 remove_gain = d(pv, nv) - d(pv, v) - d(v, nv);
            // Relocate v after u.
            if (u != pv && (same || load_[ru] + dem[v] <= Q)) {
                if (remove_gain + d(u, v) + d(v, nu) - d(u, nu) < 0) {
                    move_after(v, u);
                    for (int w : {pv, nv, u, nu}) push(w);
                    return true;
                }
            }
            // Relocate v before u.
            if (u != nv && pu != v && (same || load_[ru] + dem[v] <= Q)) {
                if (remove_gain + d(pu, v) + d(v, u) - d(pu, u) < 0) {
                    move_after(v, pu);
                    for (int w : {pv, nv, pu, u}) push(w);
                    return true;
                }
            }
            if (!same) {
                // Swap v and u.
                const i64 swap = d(pv, u) + d(u, nv) - d(pv, v) - d(v, nv) + d(pu, v) + d(v, nu) - d(pu, u) - d(u, nu);
                if (swap < 0 && load_[rv] - dem[v] + dem[u] <= Q && load_[ru] - dem[u] + dem[v] <= Q) {
                    remove(v, true);
                    remove(u, true);
                    insert_after(u, pv, true);
                    insert_after(v, pu, true);
                    for (int w : {pv, nv, pu, nu, u}) push(w);
                    return true;
                }
                // 2-opt*: v -> next(u) and u -> next(v).
                const i64 star = d(v, nu) + d(u, nv) - d(v, nv) - d(u, nu);
                if (star < 0) {
                    const int bv = load_until(v), bu = load_until(u);
                    if (bv + (load_[ru] - bu) <= Q && bu + (load_[rv] - bv) <= Q) {
                        buffer.clear();
                        for (int w = nv; is_customer(w); w = next[w]) buffer.push_back(w);
                        const std::size_t split = buffer.size();
                        for (int w = nu; is_customer(w); w = next[w]) buffer.push_back(w);
                        for (int w : buffer) remove(w, true);
                        int p = v;
                        for (std::size_t i = split; i < buffer.size(); ++i) insert_after(buffer[i], p, true), p = buffer[i];
                        p = u;
                        for (std::size_t i = 0; i < split; ++i) insert_after(buffer[i], p, true), p = buffer[i];
                        for (int w : {v, nv, u, nu}) push(w);
                        return true;
                    }
                }
            } else {
                // 2-opt inside the route: replace (v, next v) and (u, next u) by (v, u) and (next v, next u), reversing the
                // path in between. The cost change does not depend on which vertex comes first; the order (a before b)
                // is only determined, by walking the route, when the move improves.
                if (nv != u && nu != v && d(v, u) + d(nv, nu) - d(v, nv) - d(u, nu) < 0) {
                    int a = u, b = v;
                    for (int w = nv; is_customer(w); w = next[w])
                        if (w == u) {
                            a = v;
                            b = u;
                            break;
                        }
                    const int na = next[a], nb = next[b];
                    buffer.clear();
                    for (int w = na; w != nb; w = next[w]) buffer.push_back(w);
                    for (int w : buffer) remove(w, true);
                    int p = a;
                    for (auto it = buffer.rbegin(); it != buffer.rend(); ++it) insert_after(*it, p, true), p = *it;
                    for (int w : {a, na, b, nb}) push(w);
                    return true;
                }
            }
        }
        return false;
    }

    void local_search(int ls_neighbors) {
        ++queue_tag;
        queue.clear();
        for (int c : removed) push(c);
        int budget = 20 * static_cast<int>(removed.size()) + 50;
        for (std::size_t head = 0; head < queue.size() && budget > 0; ++head) {
            const int v = queue[head];
            in_queue[v] = 0;
            if (rt[v] < 0) continue;
            while (budget > 0 && improve(v, ls_neighbors)) --budget;
        }
    }

    // ----- SISR recreate -------------------------------------------------------------------------------------------------
    void recreate(const SisrParams& P, Rng& rng) {
        // Insertion order: random (4), decreasing demand (4), far from the depot (2), close to the depot (1).
        const int rule = rng.below(11);
        if (rule < 4) {
            for (int i = static_cast<int>(removed.size()) - 1; i > 0; --i) std::swap(removed[i], removed[rng.below(i + 1)]);
        } else if (rule < 8) {
            std::sort(removed.begin(), removed.end(), [&](int a, int b) { return dem[a] > dem[b]; });
        } else if (rule < 10) {
            std::sort(removed.begin(), removed.end(), [&](int a, int b) { return d(a, 0) > d(b, 0); });
        } else {
            std::sort(removed.begin(), removed.end(), [&](int a, int b) { return d(a, 0) < d(b, 0); });
        }
        const int Q = inst->capacity;
        for (int c : removed) {
            i64 best = std::numeric_limits<i64>::max();
            int where = -1;
            const int* adj = &nbr[static_cast<std::size_t>(c) * K];
            for (int t = 1; t < K; ++t) {
                const int u = adj[t];
                if (u <= 0 || rt[u] < 0) continue;
                const int s = rt[u];
                if (load_[s] + dem[c] > Q) continue;
                // Positions (prev(u), u) and (u, next(u)).
                if (rng.uniform() >= P.blink) {
                    const int p = prev[u];
                    const i64 delta = d(p, c) + d(c, u) - d(p, u);
                    if (delta < best) {
                        best = delta;
                        where = p;
                    }
                }
                if (rng.uniform() >= P.blink) {
                    const int q = next[u];
                    const i64 delta = d(u, c) + d(c, q) - d(u, q);
                    if (delta < best) {
                        best = delta;
                        where = u;
                    }
                }
            }
            if (where < 0 || 2 * d(c, 0) < best) {
                const int s = open_route(true);
                insert_after(c, s, true);
            } else {
                insert_after(c, where, true);
            }
        }
    }

    const Instance* inst = nullptr;
    int m = 0, K = 0, max_routes = 0, nroutes = 0;
    std::vector<int> g;                             // local customer -> global vertex (index 0 unused)
    std::vector<std::pair<int, int>> local_of;      // (global, local), sorted
    std::vector<double> x, y;                       // coordinates (sentinels: depot)
    std::vector<int> dem, next, prev, rt, load_, size_;
    std::vector<long long> stamp;                   // per-route ruin tag
    std::vector<int> nbr;                           // (m + 1) x K local neighbor ids
    std::vector<int> free_routes;                   // stack of free sentinels
    std::vector<Op> journal;                        // changes since the last new best
    std::vector<int> removed, buffer;
    std::vector<int> queue, in_queue;               // local-search work queue
    int queue_tag = 0;
    i64 cost = 0, best_cost = 0;
};

// =====================================================================================================================
// Driver
// =====================================================================================================================

struct Options {
    std::string instance, outpath = "./";
    double time_limit = 60.0;
    int threads = 0, seed = 0, gpu = 1, K = 32;
    double t0_factor = 0.5;  // initial SA temperature, relative to the mean arc cost (final = t0 / 100)
    int ls_neighbors = 16;   // local-search neighbors (0 = SISR only)
};

static bool parse_options(int argc, char** argv, Options& o) {
    if (argc < 2) return false;
    o.instance = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--time-limit") o.time_limit = std::stod(v);
        else if (k == "--threads") o.threads = std::stoi(v);
        else if (k == "--seed") o.seed = std::stoi(v);
        else if (k == "--gpu") o.gpu = std::stoi(v);
        else if (k == "--neighbors") o.K = std::clamp(std::stoi(v), 2, gpu::kMaxK);
        else if (k == "--temperature") o.t0_factor = std::stod(v);
        else if (k == "--ls-neighbors") o.ls_neighbors = std::stoi(v);
        else if (k == "--outpath") {
            o.outpath = v;
            if (o.outpath.back() != '/' && o.outpath.back() != '\\') o.outpath += '/';
        } else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return false;
        }
    }
    if (o.threads <= 0) o.threads = std::max(1u, std::thread::hardware_concurrency());
    return true;
}

static void write_results(const Options& o, const Instance& inst, const Routes& routes, double seconds) {
    std::filesystem::create_directories(o.outpath);
    const std::string base = o.outpath + std::filesystem::path(o.instance).filename().string() + "_seed-" + std::to_string(o.seed);
    const i64 cost = total_cost(inst, routes);
    std::ofstream sol(base + ".vrp.sol");
    for (std::size_t r = 0; r < routes.size(); ++r) {
        sol << "Route #" << r + 1 << ":";
        for (int v : routes[r]) sol << ' ' << v;
        sol << '\n';
    }
    sol << "Cost " << cost << '\n';
    std::ofstream out(base + ".out");
    out << cost << '\t' << seconds << '\n';
}

int main(int argc, char** argv) {
    const auto t0 = Clock::now();
    Options opt;
    if (!parse_options(argc, argv, opt)) {
        std::printf("usage: cudacvrp INSTANCE.vrp [--time-limit S] [--threads N] [--seed N] [--gpu 0|1] [--neighbors K] [--outpath DIR]\n");
        return 1;
    }
    Instance inst;
    std::string error;
    if (!read_instance(opt.instance, inst, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    const int customers = inst.n - 1;
    std::printf("Instance %s: %d customers, capacity %d, %d threads, time limit %.1f s\n", opt.instance.c_str(), customers,
                inst.capacity, opt.threads, opt.time_limit);
    if (customers <= 0) {
        write_results(opt, inst, {}, seconds_since(t0));
        return 0;
    }

    gpu::Engine engine;
    bool use_gpu = false;
    if (opt.gpu) {
        std::string msg;
        use_gpu = engine.init(inst, msg);
        std::printf("GPU k-NN: %s\n", use_gpu ? "enabled" : ("unavailable (" + msg + ")").c_str());
    }
    const int K = opt.K;
    SisrParams P;
    P.ls_neighbors = std::min(opt.ls_neighbors, opt.K);

    // Neighbor rows for the current grouping: GPU query, or nullptr (each group solver computes its own on the CPU).
    auto neighbor_rows = [&](const std::vector<std::vector<int>>& groups, const Routes& routes) -> const int* {
        if (!use_gpu) return nullptr;
        std::vector<int> group(inst.n, -1);
        for (int gi = 0; gi < static_cast<int>(groups.size()); ++gi)
            for (int r : groups[gi])
                for (int v : routes[r]) group[v] = gi;
        return engine.query(group, K);
    };
    auto order_by_size = [](const std::vector<int>& sizes) {
        std::vector<int> order(sizes.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sizes[a] > sizes[b]; });
        return order;
    };

    // ---- 1. Regional Clarke & Wright --------------------------------------------------------------------------------
    Routes routes;
    {
        Routes singletons(customers);
        for (int c = 1; c <= customers; ++c) singletons[c - 1] = {c};
        Rng rng(mix_seed(opt.seed, 1, 0, 0));
        const auto regions = partition_routes(inst, singletons, std::clamp(customers / 64, 1000, 10000), rng);
        constexpr int kCwNeighbors = 100;  // savings of each customer with its 100 nearest neighbors (as FILO2)
        std::vector<Routes> result(regions.size());
        std::vector<int> sizes(regions.size());
        for (std::size_t r = 0; r < regions.size(); ++r) sizes[r] = static_cast<int>(regions[r].size());
        parallel_for(static_cast<int>(regions.size()), opt.threads, order_by_size(sizes), [&](int r) {
            Routes input;
            for (int i : regions[r]) input.push_back(singletons[i]);
            GroupSolver solver;
            solver.load(inst, input, nullptr, kCwNeighbors);  // CPU grid: Clarke & Wright wants more than kMaxK neighbors
            solver.clarke_wright();
            result[r] = solver.routes();
        });
        for (auto& rr : result)
            for (auto& route : rr) routes.push_back(std::move(route));
    }
    const i64 initial = total_cost(inst, routes);
    const double mean_arc = static_cast<double>(initial) / (customers + routes.size());
    std::printf("Regional Clarke & Wright: cost %lld, %zu routes (%.2f s)\n", initial, routes.size(), seconds_since(t0));

    // ---- 2. Rounds of decomposed SISR --------------------------------------------------------------------------------
    // Temperatures relative to the mean arc cost, as SISR's T0 = 100, Tf = 1 on instances with arcs of ~100-200.
    const double T0 = opt.t0_factor * mean_arc, Tf = 0.01 * T0;
    const double margin = 0.3 + 0.01 * opt.time_limit;  // writing the solution, last round's overrun
    const double opt_start = seconds_since(t0);
    const double opt_time = std::max(0.05, opt.time_limit - opt_start - margin);
    const double round_len = std::clamp(opt_time / 12.0, 0.1, 8.0);
    const int target = std::max(std::clamp(customers / 64, 1000, 8000), static_cast<int>(20.0 * customers / routes.size()));
    long long iterations = 0;
    int round = 0;
    std::printf("%6s %8s %16s %8s %9s %12s\n", "Round", "Groups", "Objective", "Routes", "Time(s)", "Iter/s");
    for (;; ++round) {
        const double elapsed = seconds_since(t0) - opt_start;
        const double remaining = opt_time - elapsed;
        if (remaining < 0.15 * round_len || remaining <= 0.0) break;
        const double length = std::min(round_len, remaining);
        const double f0 = elapsed / opt_time, f1 = std::min(1.0, (elapsed + length) / opt_time);
        const double t_start = T0 * std::pow(Tf / T0, f0), t_end = T0 * std::pow(Tf / T0, f1);

        Rng prng(mix_seed(opt.seed, 2, round, 0));
        const auto groups = partition_routes(inst, routes, target, prng);
        const int G = static_cast<int>(groups.size());
        const int replicas = std::max(1, opt.threads / G);  // small instances: several independent chains per group
        const int tasks = G * replicas;
        const int* rows = neighbor_rows(groups, routes);

        std::vector<int> gsize(G, 0);
        for (int gi = 0; gi < G; ++gi)
            for (int r : groups[gi]) gsize[gi] += static_cast<int>(routes[r].size());
        std::vector<int> tsize(tasks);
        for (int t = 0; t < tasks; ++t) tsize[t] = gsize[t / replicas];

        struct Result {
            Routes routes;
            i64 cost = 0;
            long long iterations = 0;
        };
        std::vector<Result> results(tasks);
        const int busy = std::min(opt.threads, tasks);
        parallel_for(tasks, opt.threads, order_by_size(tsize), [&](int t) {
            const int gi = t / replicas;
            Routes input;
            for (int r : groups[gi]) input.push_back(routes[r]);
            GroupSolver solver;
            solver.load(inst, input, rows, K);
            // Time slice proportional to the group size; no task can use more than one thread for the whole round.
            const double share = static_cast<double>(gsize[gi]) / (static_cast<double>(customers) * replicas);
            const double slice = std::max(1e-3, std::min(length, length * busy * share));
            Rng rng(mix_seed(opt.seed, 3 + round, gi, t % replicas));
            results[t].iterations = solver.run(slice, t_start, t_end, P, rng);
            results[t].cost = solver.current_cost();
            results[t].routes = solver.routes();
        });

        Routes next_routes;
        next_routes.reserve(routes.size());
        for (int gi = 0; gi < G; ++gi) {
            int best = gi * replicas;
            for (int r = 1; r < replicas; ++r)
                if (results[gi * replicas + r].cost < results[best].cost) best = gi * replicas + r;
            for (auto& route : results[best].routes) next_routes.push_back(std::move(route));
        }
        for (const auto& res : results) iterations += res.iterations;
        routes = std::move(next_routes);
        const double now = seconds_since(t0);
        std::printf("%6d %8d %16lld %8zu %9.1f %12.0f\n", round + 1, tasks, total_cost(inst, routes), routes.size(), now,
                    iterations / std::max(1e-3, now - opt_start));
        std::fflush(stdout);
    }

    const double seconds = seconds_since(t0);
    write_results(opt, inst, routes, seconds);
    std::printf("Best solution: cost %lld, %zu routes, %lld SISR iterations, %.2f s\n", total_cost(inst, routes), routes.size(),
                iterations, seconds);
    return 0;
}

// =====================================================================================================================
// Build notes
//   Linux:   nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -march=native cudacvrp.cu -o cudacvrp
//   Windows: from a "x64 Native Tools" prompt (MSVC host compiler; CUB needs the conforming preprocessor):
//            nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/O2 /Zc:preprocessor" cudacvrp.cu -o cudacvrp.exe
//   Replace sm_89 by your GPU's architecture (sm_86: RTX 30xx, sm_89: RTX 40xx, sm_90: H100, ...).
// =====================================================================================================================
