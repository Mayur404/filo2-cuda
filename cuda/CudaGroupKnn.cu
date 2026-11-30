// GPU-resident group-restricted exact k-NN (see CudaGroupKnn.hpp).
//
// Real instances are strongly clustered (cities), so a single uniform grid over the whole plane would put hundreds of
// points in the cells of dense areas. Instead every query builds one uniform grid *per group*, sized from the group's own
// bounding box and population (about two points per cell); the groups of the decomposition are compact, so their grids
// adapt to the local density. The whole pipeline runs on the device:
//
//   1. upload the group of every vertex (the only per-query host->device transfer besides a few bytes per group);
//   2. per-group bounding boxes and populations (atomics on order-preserving integer images of the coordinates);
//   3. per-group grid parameters (host, a few bytes per group) and cell keys (device);
//   4. CUB radix sort of (cell key, vertex) pairs, then cell offsets by binary search;
//   5. one thread per grouped vertex walks Chebyshev rings of its group's grid. For k <= 32 the best-k array lives in
//      registers (fully unrolled insertion with compile-time indices); larger k uses a local-memory array;
//   6. rows are written in vertex order and copied once into a pinned host buffer.
//
// The vertex `always` (the depot) is not stored in any grid; it is offered to every query explicitly. Rings are expanded
// until the k-th best distance is strictly smaller than a conservative lower bound on the distance to any unvisited cell,
// so the result is exact, including ties (ordered by squared distance, the query itself first, then vertex id).

#include "CudaGroupKnn.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace filo2_cuda {

    namespace {

        constexpr int kThreads = 128;
        constexpr int kRegisterK = 32;

        struct GroupGrid {
            double min_x, min_y, cell;
            int nx, ny;
            int base;  // first cell key of the group
            int k;     // effective k: min(k, members)
        };

        std::string error_text(const char* what, cudaError_t error) {
            std::ostringstream s;
            s << what << " failed: " << cudaGetErrorString(error);
            return s.str();
        }

        // Order-preserving map from double to unsigned 64-bit integers (for atomic min/max).
        __host__ __device__ __forceinline__ unsigned long long ordered(double d) {
            unsigned long long u;
            memcpy(&u, &d, sizeof u);
            return (u & 0x8000000000000000ULL) ? ~u : (u | 0x8000000000000000ULL);
        }
        __host__ __device__ __forceinline__ double unordered(unsigned long long u) {
            u = (u & 0x8000000000000000ULL) ? (u & ~0x8000000000000000ULL) : ~u;
            double d;
            memcpy(&d, &u, sizeof d);
            return d;
        }

        // Candidate (d, id) is better than (d2, id2) for query q.
        __host__ __device__ __forceinline__ bool better(double d, int id, double d2, int id2, int q) {
            if (d < d2) return true;
            if (d > d2) return false;
            if (id == q) return id2 != q;
            if (id2 == q) return false;
            return id < id2;
        }

        __host__ __device__ __forceinline__ int clamp_cell(double raw, int n) {
            return !(raw > 0.0) ? 0 : (raw >= static_cast<double>(n) ? n - 1 : static_cast<int>(raw));
        }

        __device__ __forceinline__ int cell_of(double x, double y, const GroupGrid& gg) {
            const double inv = 1.0 / gg.cell;
            const int ix = clamp_cell(floor((x - gg.min_x) * inv), gg.nx);
            const int iy = clamp_cell(floor((y - gg.min_y) * inv), gg.ny);
            return iy * gg.nx + ix;
        }

        // Lower bound on the squared distance from (qx, qy) to any point of a cell outside the rings [0, radius] around
        // (qix, qiy) of grid `gg`. Slightly shrunk to stay conservative under rounding of the cell assignment.
        __device__ __forceinline__ double outside_lower_bound(double qx, double qy, int qix, int qiy, int radius, const GroupGrid& gg) {
            const int low_x = qix - radius > 0 ? qix - radius : 0;
            const int high_x = qix + radius < gg.nx - 1 ? qix + radius : gg.nx - 1;
            const int low_y = qiy - radius > 0 ? qiy - radius : 0;
            const int high_y = qiy + radius < gg.ny - 1 ? qiy + radius : gg.ny - 1;
            double lower = CUDART_INF;
            if (low_x > 0) {
                const double delta = qx - (gg.min_x + static_cast<double>(low_x) * gg.cell);
                lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
            }
            if (high_x < gg.nx - 1) {
                const double delta = gg.min_x + static_cast<double>(high_x + 1) * gg.cell - qx;
                lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
            }
            if (low_y > 0) {
                const double delta = qy - (gg.min_y + static_cast<double>(low_y) * gg.cell);
                lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
            }
            if (high_y < gg.ny - 1) {
                const double delta = gg.min_y + static_cast<double>(high_y + 1) * gg.cell - qy;
                lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
            }
            return lower * (1.0 - 1e-12);
        }

        __global__ void bbox_kernel(const double* __restrict__ x, const double* __restrict__ y, const int* __restrict__ group, int n,
                                    unsigned long long* __restrict__ box, int* __restrict__ population) {
            const int v = blockIdx.x * blockDim.x + threadIdx.x;
            if (v >= n) return;
            const int g = group[v];
            if (g < 0) return;
            atomicMin(&box[4 * g + 0], ordered(x[v]));
            atomicMin(&box[4 * g + 1], ordered(y[v]));
            atomicMax(&box[4 * g + 2], ordered(x[v]));
            atomicMax(&box[4 * g + 3], ordered(y[v]));
            atomicAdd(&population[g], 1);
        }

        __global__ void key_kernel(const double* __restrict__ x, const double* __restrict__ y, const int* __restrict__ group, int n,
                                   const GroupGrid* __restrict__ grids, int* __restrict__ keys, int* __restrict__ ids) {
            const int v = blockIdx.x * blockDim.x + threadIdx.x;
            if (v >= n) return;
            const int g = group[v];
            ids[v] = v;
            keys[v] = g < 0 ? INT_MAX : grids[g].base + cell_of(x[v], y[v], grids[g]);
        }

        // offsets[c] = first sorted position whose key is >= c.
        __global__ void offsets_kernel(const int* __restrict__ sorted_keys, int stored, int cells, int* __restrict__ offsets) {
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

        __global__ void gather_kernel(const double* __restrict__ x, const double* __restrict__ y, const int* __restrict__ group,
                                      const int* __restrict__ sorted_ids, int stored, double* __restrict__ sx, double* __restrict__ sy,
                                      int* __restrict__ sgroup) {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= stored) return;
            const int v = sorted_ids[p];
            sx[p] = x[v];
            sy[p] = y[v];
            sgroup[p] = group[v];
        }

        // Best-k storage in registers: compile-time indices only (fully unrolled loops).
        template <int KMAX>
        struct RegisterTopK {
            double d[KMAX];
            int id[KMAX];
            int count = 0;
            int keff;
            int q;
            double worst_d = CUDART_INF;
            int worst_id = INT_MAX;

            __device__ __forceinline__ void offer(double dd, int ii) {
                if (count == keff && !better(dd, ii, worst_d, worst_id, q)) return;
                if (count < keff) ++count;
                // Shift worse entries one slot towards the end and drop the new candidate into its position. Slot
                // count - 1 is free (either new or the evicted worst).
                bool placed = false;
#pragma unroll
                for (int t = KMAX - 1; t >= 0; --t) {
                    if (t < count && !placed) {
                        if (t > 0 && better(dd, ii, d[t - 1], id[t - 1], q)) {
                            d[t] = d[t - 1];
                            id[t] = id[t - 1];
                        } else {
                            d[t] = dd;
                            id[t] = ii;
                            placed = true;
                        }
                    }
                }
                if (count == keff) {
#pragma unroll
                    for (int t = 0; t < KMAX; ++t) {
                        if (t == keff - 1) {
                            worst_d = d[t];
                            worst_id = id[t];
                        }
                    }
                }
            }
            __device__ __forceinline__ double kth() const {
                return worst_d;
            }
            __device__ __forceinline__ void write(int* row, int k) const {
#pragma unroll
                for (int t = 0; t < KMAX; ++t) {
                    if (t < k) row[t] = t < count ? id[t] : -1;
                }
            }
        };

        // Best-k storage in local memory (dynamic indices) for larger k.
        template <int KMAX>
        struct LocalTopK {
            double d[KMAX];
            int id[KMAX];
            int count = 0;
            int keff;
            int q;

            __device__ __forceinline__ void offer(double dd, int ii) {
                int j;
                if (count < keff) {
                    j = count++;
                } else if (better(dd, ii, d[keff - 1], id[keff - 1], q)) {
                    j = keff - 1;
                } else {
                    return;
                }
                while (j > 0 && better(dd, ii, d[j - 1], id[j - 1], q)) {
                    d[j] = d[j - 1];
                    id[j] = id[j - 1];
                    --j;
                }
                d[j] = dd;
                id[j] = ii;
            }
            __device__ __forceinline__ double kth() const {
                return d[keff - 1];
            }
            __device__ __forceinline__ void write(int* row, int k) const {
                for (int t = 0; t < k; ++t) row[t] = t < count ? id[t] : -1;
            }
        };

        template <typename TopK>
        __global__ void query_kernel(const double* __restrict__ sx, const double* __restrict__ sy, const int* __restrict__ sid,
                                     const int* __restrict__ sgroup, const int* __restrict__ offsets,
                                     const GroupGrid* __restrict__ grids, int k, int always, double ax, double ay, int stored,
                                     int* __restrict__ out) {
            const int pos = blockIdx.x * blockDim.x + threadIdx.x;
            if (pos >= stored) return;
            const GroupGrid gg = grids[sgroup[pos]];
            const int q = sid[pos];
            const double qx = sx[pos], qy = sy[pos];
            const double inv = 1.0 / gg.cell;
            const int qix = clamp_cell(floor((qx - gg.min_x) * inv), gg.nx);
            const int qiy = clamp_cell(floor((qy - gg.min_y) * inv), gg.ny);

            TopK top;
            top.keff = gg.k;
            top.q = q;

            if (always >= 0) {
                const double dx = qx - ax, dy = qy - ay;
                top.offer(dx * dx + dy * dy, always);
            }

            auto scan = [&](int ix, int iy) {
                const int c = gg.base + iy * gg.nx + ix;
                const int end = offsets[c + 1];
                for (int p = offsets[c]; p < end; ++p) {
                    const double dx = qx - sx[p], dy = qy - sy[p];
                    top.offer(dx * dx + dy * dy, sid[p]);
                }
            };

            const int last = max(max(qix, gg.nx - 1 - qix), max(qiy, gg.ny - 1 - qiy));
            for (int r = 0; r <= last; ++r) {
                if (r == 0) {
                    scan(qix, qiy);
                } else {
                    const int xl = max(0, qix - r), xr = min(gg.nx - 1, qix + r);
                    if (qiy - r >= 0)
                        for (int ix = xl; ix <= xr; ++ix) scan(ix, qiy - r);
                    if (qiy + r < gg.ny)
                        for (int ix = xl; ix <= xr; ++ix) scan(ix, qiy + r);
                    const int yl = max(0, qiy - r + 1), yr = min(gg.ny - 1, qiy + r - 1);
                    if (qix - r >= 0)
                        for (int iy = yl; iy <= yr; ++iy) scan(qix - r, iy);
                    if (qix + r < gg.nx)
                        for (int iy = yl; iy <= yr; ++iy) scan(qix + r, iy);
                }
                if (top.count == top.keff) {
                    // Strict: unvisited points at exactly the k-th distance could still win the id tie-break.
                    if (top.kth() < outside_lower_bound(qx, qy, qix, qiy, r, gg)) break;
                }
            }
            top.write(out + static_cast<long long>(q) * k, k);
        }

        int blocks_for(long long n) {
            return static_cast<int>((n + kThreads - 1) / kThreads);
        }

    }  // namespace

    struct GroupKnnEngine::Impl {
        int n = 0;
        std::vector<double> hx, hy;

        // Fixed-size device buffers (n entries).
        double *d_x = nullptr, *d_y = nullptr, *d_sx = nullptr, *d_sy = nullptr;
        int *d_group = nullptr, *d_sgroup = nullptr, *d_keys = nullptr, *d_skeys = nullptr, *d_ids = nullptr, *d_sids = nullptr;
        // Grown on demand.
        int* d_offsets = nullptr;
        std::size_t c_offsets = 0;
        int* d_out = nullptr;
        std::size_t c_out = 0;
        GroupGrid* d_grids = nullptr;
        unsigned long long* d_box = nullptr;
        int* d_population = nullptr;
        std::size_t c_groups = 0;
        void* d_temp = nullptr;
        std::size_t c_temp = 0;
        int* h_out = nullptr;
        std::size_t c_hout = 0;

        ~Impl() {
            for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_y), static_cast<void*>(d_sx), static_cast<void*>(d_sy),
                            static_cast<void*>(d_group), static_cast<void*>(d_sgroup), static_cast<void*>(d_keys),
                            static_cast<void*>(d_skeys), static_cast<void*>(d_ids), static_cast<void*>(d_sids),
                            static_cast<void*>(d_offsets), static_cast<void*>(d_out), static_cast<void*>(d_grids),
                            static_cast<void*>(d_box), static_cast<void*>(d_population), d_temp}) {
                cudaFree(p);
            }
            cudaFreeHost(h_out);
        }
    };

    GroupKnnEngine::GroupKnnEngine() = default;
    GroupKnnEngine::~GroupKnnEngine() = default;

    bool GroupKnnEngine::ready() const {
        return impl != nullptr;
    }

    bool GroupKnnEngine::init(const std::vector<double>& xs, const std::vector<double>& ys, std::string* message) {
        impl.reset();
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            if (message) *message = "no CUDA device";
            return false;
        }
        if (xs.empty() || ys.size() != xs.size() || xs.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2)) {
            if (message) *message = "invalid coordinates";
            return false;
        }
        auto m = std::make_unique<Impl>();
        m->n = static_cast<int>(xs.size());
        m->hx = xs;
        m->hy = ys;
        const std::size_t n = xs.size();
        cudaError_t e = cudaSuccess;
        auto alloc = [&](auto** ptr, std::size_t count) {
            if (e != cudaSuccess) return;
            e = cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr));
        };
        alloc(&m->d_x, n);
        alloc(&m->d_y, n);
        alloc(&m->d_sx, n);
        alloc(&m->d_sy, n);
        alloc(&m->d_group, n);
        alloc(&m->d_sgroup, n);
        alloc(&m->d_keys, n);
        alloc(&m->d_skeys, n);
        alloc(&m->d_ids, n);
        alloc(&m->d_sids, n);
        if (e == cudaSuccess) e = cudaMemcpy(m->d_x, xs.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMemcpy(m->d_y, ys.data(), n * sizeof(double), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            if (message) *message = error_text("GroupKnnEngine::init", e);
            return false;
        }
        impl = std::move(m);
        return true;
    }

    const int* GroupKnnEngine::query_device(const std::vector<int>& group, int k, int always, std::string* message) {
        if (!impl || static_cast<int>(group.size()) != impl->n || k <= 0 || k > max_k) {
            if (message) *message = "invalid query";
            return nullptr;
        }
        Impl& m = *impl;
        const int n = m.n;
        // FILO2_GPU_TRACE=1 prints the time of every phase of the query.
        static const bool trace = std::getenv("FILO2_GPU_TRACE") != nullptr;
        auto t0 = std::chrono::steady_clock::now();
        auto lap = [&](const char* what) {
            if (!trace) return;
            cudaDeviceSynchronize();
            const auto t1 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "[gpu] %s: %.2f ms\n", what, std::chrono::duration<double, std::milli>(t1 - t0).count());
            t0 = t1;
        };
        cudaError_t e = cudaSuccess;
        auto fail = [&](const char* what) -> const int* {
            if (message) *message = error_text(what, e);
            return nullptr;
        };
        auto grow = [&](auto** ptr, std::size_t* capacity, std::size_t count) {
            if (e != cudaSuccess || count <= *capacity) return;
            cudaFree(*ptr);
            *ptr = nullptr;
            *capacity = 0;
            e = cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(**ptr));
            if (e == cudaSuccess) *capacity = count;
        };

        int num_groups = 0;
        for (int v = 0; v < n; ++v) num_groups = std::max(num_groups, group[v] + 1);
        const bool extra = always >= 0 && always < n && group[always] < 0;
        const std::size_t G = static_cast<std::size_t>(std::max(1, num_groups));

        // 1-2. Upload groups; bounding boxes and populations on the device.
        std::size_t c_box = m.c_groups;
        grow(&m.d_grids, &m.c_groups, G);
        if (m.d_box == nullptr || c_box < G) {
            cudaFree(m.d_box);
            cudaFree(m.d_population);
            m.d_box = nullptr;
            m.d_population = nullptr;
            if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&m.d_box), 4 * G * sizeof(unsigned long long));
            if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&m.d_population), G * sizeof(int));
        }
        if (e != cudaSuccess) return fail("cudaMalloc(groups)");
        std::vector<unsigned long long> box_init(4 * G);
        for (std::size_t g = 0; g < G; ++g) {
            box_init[4 * g + 0] = box_init[4 * g + 1] = ~0ULL;
            box_init[4 * g + 2] = box_init[4 * g + 3] = 0ULL;
        }
        if ((e = cudaMemcpy(m.d_group, group.data(), n * sizeof(int), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (e = cudaMemcpy(m.d_box, box_init.data(), 4 * G * sizeof(unsigned long long), cudaMemcpyHostToDevice)) != cudaSuccess ||
            (e = cudaMemset(m.d_population, 0, G * sizeof(int))) != cudaSuccess) {
            return fail("upload(groups)");
        }
        bbox_kernel<<<blocks_for(n), kThreads>>>(m.d_x, m.d_y, m.d_group, n, m.d_box, m.d_population);
        std::vector<unsigned long long> box(4 * G);
        std::vector<int> population(G);
        if ((e = cudaMemcpy(box.data(), m.d_box, 4 * G * sizeof(unsigned long long), cudaMemcpyDeviceToHost)) != cudaSuccess ||
            (e = cudaMemcpy(population.data(), m.d_population, G * sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) {
            return fail("bbox");
        }
        lap("upload + bounding boxes");

        // 3. Grid parameters (about two points per cell) and cell keys.
        std::vector<GroupGrid> grids(G);
        long long cells = 0;
        int stored = 0;
        for (std::size_t g = 0; g < G; ++g) {
            auto& gg = grids[g];
            const int pop = population[g];
            stored += pop;
            if (pop == 0) {
                gg = GroupGrid{0.0, 0.0, 1.0, 1, 1, static_cast<int>(cells), 0};
                cells += 1;
                continue;
            }
            gg.min_x = unordered(box[4 * g + 0]);
            gg.min_y = unordered(box[4 * g + 1]);
            const double w = std::max(unordered(box[4 * g + 2]) - gg.min_x, 1e-9);
            const double h = std::max(unordered(box[4 * g + 3]) - gg.min_y, 1e-9);
            // Fine cells (about 0.25 points per cell on average): groups of real instances mix dense cities with sparse
            // countryside, and an empty cell only costs two loads. On Lazio (1M customers) the k = 101 query went from
            // 1351 ms (2 points per cell) to 588 ms (0.125); k = 26 was insensitive.
            constexpr double occupancy = 0.25;
            double cell = std::sqrt(w * h * occupancy / pop);
            cell = std::max(cell, std::max(w, h) / std::max(1.0, std::min(65536.0, static_cast<double>(pop))));
            gg.cell = cell;
            gg.nx = std::max(1, static_cast<int>(std::ceil(w / cell)));
            gg.ny = std::max(1, static_cast<int>(std::ceil(h / cell)));
            gg.base = static_cast<int>(cells);
            gg.k = std::min(k, pop + (extra ? 1 : 0));
            cells += static_cast<long long>(gg.nx) * gg.ny;
        }
        if (cells >= std::numeric_limits<int>::max() / 2) {
            if (message) *message = "too many grid cells";
            return nullptr;
        }
        if ((e = cudaMemcpy(m.d_grids, grids.data(), G * sizeof(GroupGrid), cudaMemcpyHostToDevice)) != cudaSuccess) {
            return fail("upload(grids)");
        }
        key_kernel<<<blocks_for(n), kThreads>>>(m.d_x, m.d_y, m.d_group, n, m.d_grids, m.d_keys, m.d_ids);

        // 4. Sort (key, vertex) pairs; ungrouped vertices (key INT_MAX) go to the end. The sort is stable, so points of a
        // cell stay in increasing vertex order.
        std::size_t temp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, m.d_keys, m.d_skeys, m.d_ids, m.d_sids, n);
        if (temp_bytes > m.c_temp) {
            cudaFree(m.d_temp);
            m.d_temp = nullptr;
            m.c_temp = 0;
            if ((e = cudaMalloc(&m.d_temp, temp_bytes)) != cudaSuccess) return fail("cudaMalloc(sort)");
            m.c_temp = temp_bytes;
        }
        temp_bytes = m.c_temp;
        if ((e = cub::DeviceRadixSort::SortPairs(m.d_temp, temp_bytes, m.d_keys, m.d_skeys, m.d_ids, m.d_sids, n)) != cudaSuccess) {
            return fail("cub::DeviceRadixSort");
        }
        grow(&m.d_offsets, &m.c_offsets, static_cast<std::size_t>(cells + 1));
        grow(&m.d_out, &m.c_out, static_cast<std::size_t>(n) * k);
        if (e != cudaSuccess) return fail("cudaMalloc(offsets/out)");
        offsets_kernel<<<blocks_for(cells + 1), kThreads>>>(m.d_skeys, stored, static_cast<int>(cells), m.d_offsets);
        gather_kernel<<<blocks_for(stored), kThreads>>>(m.d_x, m.d_y, m.d_group, m.d_sids, stored, m.d_sx, m.d_sy, m.d_sgroup);
        if ((e = cudaMemsetAsync(m.d_out, 0xFF, static_cast<std::size_t>(n) * k * sizeof(int))) != cudaSuccess) {
            return fail("memset(out)");
        }
        lap("keys + sort + offsets");

        // 5. Query.
        const double ax = extra ? m.hx[always] : 0.0, ay = extra ? m.hy[always] : 0.0;
        const int a = extra ? always : -1;
        if (stored > 0) {
            if (k <= kRegisterK) {
                query_kernel<RegisterTopK<kRegisterK>><<<blocks_for(stored), kThreads>>>(
                    m.d_sx, m.d_sy, m.d_sids, m.d_sgroup, m.d_offsets, m.d_grids, k, a, ax, ay, stored, m.d_out);
            } else {
                query_kernel<LocalTopK<max_k>><<<blocks_for(stored), kThreads>>>(m.d_sx, m.d_sy, m.d_sids, m.d_sgroup, m.d_offsets,
                                                                                m.d_grids, k, a, ax, ay, stored, m.d_out);
            }
            if ((e = cudaGetLastError()) != cudaSuccess) return fail("query_kernel");
        }
        lap("query kernel");
        return m.d_out;
    }

    const int* GroupKnnEngine::query(const std::vector<int>& group, int k, int always, std::string* message) {
        const int* rows = query_device(group, k, always, message);
        if (rows == nullptr) return nullptr;
        Impl& m = *impl;
        cudaError_t e = cudaSuccess;
        static const bool trace = std::getenv("FILO2_GPU_TRACE") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();

        // 6. Download into pinned memory.
        const std::size_t out_count = static_cast<std::size_t>(m.n) * k;
        if (out_count > m.c_hout) {
            cudaFreeHost(m.h_out);
            m.h_out = nullptr;
            m.c_hout = 0;
            if ((e = cudaMallocHost(reinterpret_cast<void**>(&m.h_out), out_count * sizeof(int))) != cudaSuccess) {
                if (message) *message = error_text("cudaMallocHost(out)", e);
                return nullptr;
            }
            m.c_hout = out_count;
        }
        if ((e = cudaMemcpy(m.h_out, m.d_out, out_count * sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) {
            if (message) *message = error_text("download(out)", e);
            return nullptr;
        }
        if (trace) {
            const auto t1 = std::chrono::steady_clock::now();
            std::fprintf(stderr, "[gpu] download: %.2f ms\n", std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        return m.h_out;
    }

}  // namespace filo2_cuda
