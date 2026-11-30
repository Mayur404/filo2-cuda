// GPU route improvement: massively parallel SISR with local search, one warp per group of routes (see GpuSisr.hpp).
//
// Per group (packed by the host): coordinates, demands, k nearest neighbors inside the group (computed on the GPU) and
// the initial routes as a `next` array. Per warp (shared memory): the working solution as doubly linked lists through one
// sentinel node per route, route loads, positions and prefix loads, an undo journal and work lists. The scalar parts of
// an iteration are executed by all 32 lanes with identical values (warp-uniform execution); the lanes split the
// evaluation of insertion positions (one neighbor each) and of local-search moves, and the route refreshes.

#include "GpuSisr.hpp"
#include "CudaGroupKnn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace filo2_cuda {
namespace gpu_sisr {

using i64 = long long;

// =====================================================================================================================
// Host utilities: random numbers, costs, partition into groups, thread pool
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


constexpr int kNeighbors = 32;  // neighbors per customer: one per warp lane

// Groups: recursive bisection of the route centroids in a randomly rotated frame (new borders at every call).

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
// Device: the search of one warp (SISR ruin & recreate, local search, undo journal)
// =====================================================================================================================

namespace sisr {

    constexpr int K = kNeighbors;  // neighbors per customer: lane j of the warp handles the j-th nearest neighbor
    constexpr int kMaxRemoved = 64;
    constexpr int kJournal = 512;   // changes of one iteration (ruin, recreate, local search)
    constexpr int kDirty = 128;     // routes changed in one iteration (more: all routes are refreshed)
    constexpr int kMaxNodes = 16383;  // nodes of a group (14-bit ids in the journal)
    constexpr int kQueue = 256;     // local-search work queue

    struct Params {
        float c_bar = 10.0f;        // average number of removed customers
        float l_max = 10.0f;        // maximum string length
        float split_rate = 0.5f;    // probability of the "split string" removal
        float split_depth = 0.01f;  // probability to stop growing the preserved part of a split string
        float blink = 0.01f;        // probability to skip an insertion position
        int ls = 1;                 // local search after every recreate
        float route_removal = 0.1f; // probability that the ruin removes a whole (lightly loaded) route
        float beta0 = 1.0f;         // initial penalty per unit of excess load (set from the instance)
    };

    struct Group {
        int off;  // first node of the group in the packed node arrays
        int m;    // customers (nodes 1..m)
        int S;    // route sentinels (nodes m+1..m+S); unused ones have init_next = -1
    };
    struct Task {
        int group;
        int state;  // first node of this task in the per-task state arrays
    };
    struct TaskState {
        unsigned long long rng;
        long long best, iterations;
        float beta;           // penalty per unit of excess load (adapted)
        int window, infeasible;
    };

    // Device pointers. Per group node (packed): x, y, demand, initial `next`, neighbor rows (K local ids, self first).
    // Per task node: the current and the best solution as `next` arrays (-1 = unused sentinel).
    struct Data {
        const float *x, *y;
        const int *dem, *init, *nbr;
        const Group* groups;
        const Task* tasks;
        TaskState* ts;
        int *cur, *bnxt;
        int tasks_n, capacity;
    };

    __device__ inline unsigned long long mix64(unsigned long long z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    __device__ inline long long global_ns() {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        return static_cast<long long>(t);
    }
    // Warp-wide minimum of (value, code); every lane gets the result. Ties: smallest code (deterministic).
    __device__ inline void warp_argmin(int& value, int& code) {
        for (int o = 16; o > 0; o >>= 1) {
            const int ov = __shfl_xor_sync(0xFFFFFFFFu, value, o), oc = __shfl_xor_sync(0xFFFFFFFFu, code, o);
            if (ov < value || (ov == value && oc < code)) {
                value = ov;
                code = oc;
            }
        }
    }

    // Journal entry types.
    enum : int { kRemove = 0, kInsert = 1, kOpen = 2, kClose = 3, kTails = 4, kReverse = 5 };

    // The search state of one warp. All 32 lanes execute the scalar methods with identical values ("warp-uniform"
    // execution: every lane performs the same writes), so no lane ever waits for another; the parallel parts are the
    // evaluation of insertion positions (recreate) and of local-search moves, and the refresh of route data.
    struct Search {
        const float2* xy;                                         // shared memory
        const int* nbr;                                           // global memory (read only)
        const int* dem;                                           // shared memory
        short *nxt, *prv, *rte, *pos, *mark, *qmark, *size, *fstack;  // shared memory
        int *load, *pref;                                         // shared memory
        short* dirty;                                             // shared memory: routes changed
        int* jr;                                                  // shared memory: journal
        int m, S, Q, jn, ftop, routes, tag, ndirty, lane;
        int excess;  // total load above the capacity (the search may visit infeasible solutions)
        int beta;    // current penalty per unit of excess load
        bool overflow, logging;
        long long cost;
        unsigned long long rng;

        __device__ unsigned long long next() { return mix64(rng += 0x9E3779B97F4A7C15ULL); }
        __device__ float uniform() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
        __device__ int below(int n) {  // [0, n), by a multiplication instead of a (slow) 64-bit modulo
            return static_cast<int>(((next() >> 32) * static_cast<unsigned long long>(n)) >> 32);
        }

        // Rounded Euclidean distance with the hardware square root (the exact cost is recomputed on the CPU).
        __device__ int d(int a, int b) const {
            const float2 p = xy[a], q = xy[b];
            const float dx = p.x - q.x, dy = p.y - q.y;
            float r;
            asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(dx * dx + dy * dy));
            return static_cast<int>(r + 0.5f);
        }
        __device__ bool customer(int v) const { return v >= 1 && v <= m; }
        __device__ int pen(int l) const { return max(0, l - Q); }
        __device__ void add_load(int s, int delta) {
            const int before = load[s];
            load[s] = before + delta;
            excess += pen(before + delta) - pen(before);
        }
        // Penalized cost change: cost delta + beta * excess delta (clamped to stay within int).
        __device__ int penalized(int cost_delta, int excess_delta) const {
            const long long x = cost_delta + static_cast<long long>(beta) * excess_delta;
            return x > 1000000000LL ? 1000000000 : static_cast<int>(x);
        }
        __device__ int route_of(int v) const { return customer(v) ? rte[v] : v; }

        // ----- route bookkeeping for the local search: position and prefix load of every customer ----------------------
        __device__ void touch(int s) {  // route s changed in this iteration
            if (mark[s] == tag) return;
            mark[s] = static_cast<short>(tag);
            if (ndirty < kDirty) dirty[ndirty++] = static_cast<short>(s);
            else overflow = true;
        }
        __device__ void refresh_route(int s) {  // called by ONE lane
            if (rte[s] != s) return;
            int p = 0, l = 0;
            for (int v = nxt[s]; v != s; v = nxt[v]) {
                pos[v] = ++p;
                l += dem[v];
                pref[v] = l;
            }
        }
        __device__ void refresh_dirty(int from) {  // all routes touched since dirty[from], split over the lanes
            __syncwarp();
            if (overflow) {
                for (int s = m + 1 + lane; s <= m + S; s += 32) refresh_route(s);
            } else {
                for (int i = from + lane; i < ndirty; i += 32) refresh_route(dirty[i]);
            }
            __syncwarp();
        }

        // ----- journaled primitives -------------------------------------------------------------------------------------
        __device__ void log_op(int type, int a, int b) {
            if (!logging) return;
            if (jn < kJournal) jr[jn] = (type << 28) | (a << 14) | b;  // type: 3 bits, a and b: 14 bits
            ++jn;
        }
        __device__ void remove(int c, bool log) {
            const int s = rte[c], p = prv[c], q = nxt[c];
            nxt[p] = q;
            prv[q] = p;
            cost += d(p, q) - d(p, c) - d(c, q);
            add_load(s, -dem[c]);
            size[s] -= 1;
            rte[c] = -1;
            if (log) {
                log_op(kRemove, c, p);
                touch(s);
            }
        }
        __device__ void insert_after(int c, int p, bool log) {
            const int s = route_of(p), q = nxt[p];
            nxt[p] = c;
            prv[c] = p;
            nxt[c] = q;
            prv[q] = c;
            cost += d(p, c) + d(c, q) - d(p, q);
            add_load(s, dem[c]);
            size[s] += 1;
            rte[c] = s;
            if (log) {
                log_op(kInsert, c, 0);
                touch(s);
            }
        }
        __device__ int open_route() {
            const int s = fstack[--ftop];
            nxt[s] = prv[s] = s;
            rte[s] = s;
            load[s] = size[s] = 0;
            ++routes;
            log_op(kOpen, s, 0);
            return s;
        }
        __device__ void close_route(int s) {
            rte[s] = -1;
            fstack[ftop++] = s;
            --routes;
            log_op(kClose, s, 0);
        }
        // 2-opt*: exchanges the tails after v and after u (different routes). Its own inverse.
        __device__ void swap_tails(int v, int u, bool log) {
            const int sv = rte[v], su = rte[u], nv = nxt[v], nu = nxt[u], lv = prv[sv], lu = prv[su];
            int la = 0, na = 0, lb = 0, nb = 0;
            for (int w = nv; w != sv; w = nxt[w]) {
                rte[w] = su;
                la += dem[w];
                ++na;
            }
            for (int w = nu; w != su; w = nxt[w]) {
                rte[w] = sv;
                lb += dem[w];
                ++nb;
            }
            cost += d(v, nu) + d(u, nv) - d(v, nv) - d(u, nu);
            if (nb > 0) {
                nxt[v] = nu;
                prv[nu] = v;
                nxt[lu] = sv;
                prv[sv] = lu;
            } else {
                nxt[v] = sv;
                prv[sv] = v;
            }
            if (na > 0) {
                nxt[u] = nv;
                prv[nv] = u;
                nxt[lv] = su;
                prv[su] = lv;
            } else {
                nxt[u] = su;
                prv[su] = u;
            }
            add_load(sv, lb - la);
            add_load(su, la - lb);
            size[sv] += nb - na;
            size[su] += na - nb;
            if (log) {
                log_op(kTails, v, u);
                touch(sv);
                touch(su);
            }
        }
        // 2-opt: reverses the path first..last (consecutive, first before last). Undone by reverse(last, first).
        __device__ void reverse(int first, int last, bool log) {
            const int p = prv[first], q = nxt[last];
            cost += d(p, last) + d(first, q) - d(p, first) - d(last, q);
            for (int v = first;;) {
                const int nx = nxt[v];
                nxt[v] = prv[v];
                prv[v] = nx;
                if (v == last) break;
                v = nx;
            }
            nxt[p] = last;
            prv[last] = p;
            nxt[first] = q;
            prv[q] = first;
            if (log) {
                log_op(kReverse, first, last);
                touch(route_of(first));
            }
        }
        __device__ void undo() {
            for (int i = min(jn, kJournal) - 1; i >= 0; --i) {
                const int op = jr[i];
                const int type = op >> 28, a = (op >> 14) & 0x3FFF, b = op & 0x3FFF;
                if (type == kRemove) insert_after(a, b, false);
                else if (type == kInsert) remove(a, false);
                else if (type == kOpen) {
                    rte[a] = -1;
                    fstack[ftop++] = a;
                    --routes;
                } else if (type == kClose) {
                    --ftop;  // LIFO: a is on top of the free stack
                    rte[a] = a;
                    ++routes;
                } else if (type == kTails) swap_tails(a, b, false);
                else reverse(b, a, false);
            }
            jn = 0;
        }

        // ----- SISR ruin ------------------------------------------------------------------------------------------------
        __device__ void take(int c, int* removed, int& nrem) {
            if (nrem >= kMaxRemoved) return;
            const int s = rte[c];
            remove(c, true);
            removed[nrem++] = c;
            if (size[s] == 0) close_route(s);
        }
        // First customer of a run of `len` consecutive customers containing c, at a random offset.
        __device__ int string_start(int c, int len) {
            int start = c;
            for (int back = below(len); back > 0 && customer(prv[start]); --back) start = prv[start];
            return start;
        }
        __device__ void remove_string(int c, int l, int* removed, int& nrem) {
            int v = string_start(c, l);
            for (int t = 0; t < l && customer(v); ++t) {
                const int nv = nxt[v];
                take(v, removed, nrem);
                v = nv;
            }
        }
        // Removes l customers out of a window of l + k consecutive ones, preserving k consecutive customers inside it.
        __device__ void remove_split_string(int c, int l, const Params& P, int* removed, int& nrem) {
            const int s = rte[c];
            int k = 1;
            while (l + k < size[s] && uniform() > P.split_depth) ++k;
            const int v0 = string_start(c, l + k);
            int w = 0;
            for (int v = v0; w < l + k && customer(v); v = nxt[v]) ++w;
            const int keep_from = below(max(1, w - k + 1));
            int v = v0;
            for (int t = 0; t < w; ++t) {
                const int nv = nxt[v];
                if (t < keep_from || t >= keep_from + k) take(v, removed, nrem);
                v = nv;
            }
        }
        // Route removal: all customers of the lightest of 8 random routes (re-inserted without opening routes).
        __device__ int ruin_route(int* removed) {
            int best = -1;
            for (int k = 0; k < 8; ++k) {
                const int s = rte[1 + below(m)];
                if (s >= 0 && (best < 0 || load[s] < load[best])) best = s;
            }
            if (best < 0 || size[best] > kMaxRemoved || routes <= 1) return 0;
            int nrem = 0;
            for (int v = nxt[best]; customer(v);) {
                const int nv = nxt[v];
                take(v, removed, nrem);
                v = nv;
            }
            return nrem;
        }
        __device__ int ruin(const Params& P, int* removed, int* visited) {
            int nrem = 0;
            const float avg = static_cast<float>(m) / max(1, routes);
            const float ls_max = fminf(P.l_max, avg);
            const float ks_max = 4.0f * P.c_bar / (1.0f + ls_max) - 1.0f;
            const int ks = min(32, static_cast<int>(uniform() * ks_max) + 1);
            const int* adj = nbr + static_cast<size_t>(1 + below(m)) * K;  // around a random seed customer
            int strings = 0;
            for (int t = 0; t < K && strings < ks; ++t) {
                const int c = adj[t];
                if (c <= 0 || rte[c] < 0) continue;
                const int s = rte[c];
                bool seen = false;
                for (int i = 0; i < strings; ++i) seen |= visited[i] == s;
                if (seen) continue;
                visited[strings++] = s;
                const int lt_max = min(size[s], static_cast<int>(ls_max));
                const int l = 1 + below(max(1, lt_max));
                if (uniform() < P.split_rate && size[s] > l) remove_split_string(c, l, P, removed, nrem);
                else remove_string(c, l, removed, nrem);
            }
            return nrem;
        }

        // ----- SISR recreate (parallel over the neighbors) ----------------------------------------------------------------
        // Greedy insertion with blinks: every removed customer c goes to the cheapest position among the edges next to
        // its K-1 nearest neighbors (lane j: neighbor j, edges (prev, u) and (u, next)), each position skipped with
        // probability `blink`; the cost of a position includes the penalty of the excess load it creates. A new route
        // is opened if that is cheaper (unless `allow_new` is false). Returns false if c cannot be inserted.
        __device__ bool recreate(const Params& P, int* removed, int nrem, int* scratch, bool allow_new) {
            // Insertion order: random (4), decreasing demand (4), far from (2) or close to (1) the depot; decreasing
            // demand after a route removal. Sorted in parallel by ranks: lane i computes the position of removed[i]
            // (largest key first, ties by index).
            const int rule = allow_new ? below(11) : 4;
            const unsigned long long h = next();
            int* keys = scratch;
            int* sorted = scratch + kMaxRemoved;
            for (int i = lane; i < nrem; i += 32) {
                const int c = removed[i];
                keys[i] = rule < 4 ? static_cast<int>(mix64(h + c) >> 33) : (rule < 8 ? dem[c] : (rule < 10 ? d(c, 0) : -d(c, 0)));
            }
            __syncwarp();
            for (int i = lane; i < nrem; i += 32) {
                const int ki = keys[i];
                int r = 0;
                for (int j = 0; j < nrem; ++j) r += keys[j] > ki || (keys[j] == ki && j < i);
                sorted[r] = removed[i];
            }
            __syncwarp();
            for (int i = lane; i < nrem; i += 32) removed[i] = sorted[i];
            __syncwarp();
            for (int i = 0; i < nrem; ++i) {
                const int c = removed[i];
                const unsigned long long h = next();
                int best = INT_MAX, where = INT_MAX;
                if (lane > 0) {
                    const int u = nbr[static_cast<size_t>(c) * K + lane];
                    if (u > 0 && rte[u] >= 0) {
                        const int lu = load[rte[u]];
                        const int extra = pen(lu + dem[c]) - pen(lu);
                        const unsigned long long r = mix64(h + lane);
                        const float b1 = static_cast<float>(r & 0xFFFFFF) * (1.0f / 16777216.0f);
                        const float b2 = static_cast<float>((r >> 24) & 0xFFFFFF) * (1.0f / 16777216.0f);
                        if (b1 >= P.blink) {
                            const int p = prv[u];
                            best = penalized(d(p, c) + d(c, u) - d(p, u), extra);
                            where = p;
                        }
                        if (b2 >= P.blink) {
                            const int q = nxt[u];
                            const int delta = penalized(d(u, c) + d(c, q) - d(u, q), extra);
                            if (delta < best || (delta == best && u < where)) {
                                best = delta;
                                where = u;
                            }
                        }
                    }
                }
                warp_argmin(best, where);
                const bool open = ftop > 0 && (where == INT_MAX || (allow_new && 2 * d(c, 0) < best));
                if (open) insert_after(c, open_route(), true);
                else if (where != INT_MAX) insert_after(c, where, true);
                else return false;
            }
            return true;
        }

        // ----- granular local search (parallel over the neighbors) -------------------------------------------------------
        // For customer v, lane j evaluates five moves with v's j-th nearest neighbor u: relocate v after u, relocate v
        // before u, swap v and u, 2-opt* (exchange the tails after v and u) and 2-opt (reverse the path between v and u,
        // same route). The best improving move of the warp is applied. Moves are coded as lane * 8 + type.
        __device__ void evaluate(int v, int& best, int& code) const {
            best = 0;
            code = INT_MAX;
            if (lane == 0) return;
            const int u = nbr[static_cast<size_t>(v) * K + lane];
            if (u <= 0 || u == v || rte[u] < 0) return;
            const int rv = rte[v], ru = rte[u], pv = prv[v], nv = nxt[v], pu = prv[u], nu = nxt[u];
            const bool same = rv == ru;
            auto offer = [&](int delta, int type) {
                if (delta < best) {
                    best = delta;
                    code = lane * 8 + type;
                }
            };
            // Excess-load changes (penalized by beta): relocate, swap and 2-opt* move load between the two routes.
            const int Lv = load[rv], Lu = load[ru], dv = dem[v], du = dem[u];
            const int out = d(pv, nv) - d(pv, v) - d(v, nv);
            const int x_rel = same ? 0 : pen(Lu + dv) - pen(Lu) + pen(Lv - dv) - pen(Lv);
            if (u != pv) offer(penalized(out + d(u, v) + d(v, nu) - d(u, nu), x_rel), 0);
            if (u != nv) offer(penalized(out + d(pu, v) + d(v, u) - d(pu, u), x_rel), 1);
            if (!same) {
                const int x_swap = pen(Lv - dv + du) - pen(Lv) + pen(Lu - du + dv) - pen(Lu);
                offer(penalized(d(pv, u) + d(u, nv) - d(pv, v) - d(v, nv) + d(pu, v) + d(v, nu) - d(pu, u) - d(u, nu), x_swap), 2);
                const int a = pref[v] + Lu - pref[u], b = pref[u] + Lv - pref[v];
                offer(penalized(d(v, nu) + d(u, nv) - d(v, nv) - d(u, nu), pen(a) + pen(b) - pen(Lv) - pen(Lu)), 3);
            } else if (nv != u && nu != v) {
                offer(d(v, u) + d(nv, nu) - d(v, nv) - d(u, nu), 4);
            }
        }
        __device__ void push(int v, int* queue, int& qt) {
            if (customer(v) && rte[v] >= 0 && qmark[v] != tag && qt < kQueue) {
                qmark[v] = static_cast<short>(tag);
                queue[qt++] = v;
            }
        }
        // Applies the move `code` of customer v; returns the customers to look at again in `around`.
        __device__ void apply(int v, int code, int* around) {
            const int u = nbr[static_cast<size_t>(v) * K + (code >> 3)], type = code & 7;
            const int rv = rte[v], ru = rte[u], pv = prv[v], nv = nxt[v], pu = prv[u], nu = nxt[u];
            around[0] = v, around[1] = u, around[2] = pv, around[3] = nv, around[4] = pu, around[5] = nu;
            if (type <= 1) {
                remove(v, true);
                insert_after(v, type == 0 ? u : prv[u], true);
                if (size[rv] == 0) close_route(rv);
            } else if (type == 2) {
                remove(v, true);
                remove(u, true);
                insert_after(u, pv, true);
                insert_after(v, pu, true);
            } else if (type == 3) {
                swap_tails(v, u, true);
            } else {
                const bool v_first = pos[v] < pos[u];
                const int a = v_first ? v : u, b = v_first ? u : v;
                reverse(nxt[a], b, true);
            }
            // Route data of the (at most two) changed routes; their sentinels are unchanged by every move.
            __syncwarp();
            if (lane == 0) refresh_route(rv);
            if (lane == 1 && ru != rv) refresh_route(ru);
            __syncwarp();
        }
        // Local search around the customers in queue[0, qt). Every move is journaled (the SA test may undo it).
        __device__ void local_search(int* queue, int qt, int budget) {
            for (int qh = 0; qh < qt && budget > 0; ++qh) {
                const int v = queue[qh];
                qmark[v] = 0;
                while (budget > 0 && rte[v] >= 0 && jn < kJournal - 8 && !overflow) {
                    int best, code;
                    evaluate(v, best, code);
                    warp_argmin(best, code);
                    if (best >= 0) break;
                    int around[6];
                    apply(v, code, around);
                    --budget;
                    for (int w : around) push(w, queue, qt);
                }
            }
        }
    };

    // =====================================================================================================================
    // Device: kernel (one warp per group or replica)
    // =====================================================================================================================

    // Shared-memory layout of one warp (one block = one warp) for a group of N = 1 + m + S nodes.
    __host__ __device__ inline unsigned shared_bytes(int N, int S) {
        unsigned b = sizeof(float2) * N                                     // coordinates
                     + sizeof(int) * (2 * N + S)                            // demands, prefix loads, route loads
                     + sizeof(int) * (3 * kMaxRemoved + kQueue + kJournal)  // removed, scratch, queue, journal
                     + sizeof(short) * (6 * N + 2 * S + kDirty);            // next, prev, route, position, 2 marks;
                                                                            // size, free stack; changed routes
        return (b + 15) / 16 * 16;
    }

    // One warp per task. The task's group is loaded into shared memory from the current solution (`init`: from the
    // packed initial routes, followed by one local-search descent over all customers); then SISR iterations with local
    // search run for `duration_ns`, the temperature going geometrically from t_start to t_end; the current solution is
    // stored back. The best solution is kept in global memory.
    __global__ void __launch_bounds__(32) sisr_kernel(Data D, Params P, float t_start, float t_end, long long duration_ns,
                                                       int init) {
        extern __shared__ __align__(16) unsigned char smem[];
        const int lane = threadIdx.x;
        const int t = blockIdx.x;
        if (t >= D.tasks_n) return;
        const long long start = global_ns();
        const Task task = D.tasks[t];
        const Group g = D.groups[task.group];
        const int m = g.m, S = g.S, N = 1 + m + S;

        float2* xy = reinterpret_cast<float2*>(smem);
        int* dem = reinterpret_cast<int*>(xy + N);
        int* pref = dem + N;
        int* loads = pref + N;
        int* removed = loads + S;
        int* scratch = removed + kMaxRemoved;  // 2 * kMaxRemoved: visited routes (ruin), sort keys (recreate)
        int* queue = scratch + 2 * kMaxRemoved;
        int* journal = queue + kQueue;
        short* nxt = reinterpret_cast<short*>(journal + kJournal);
        short* prv = nxt + N;
        short* rte = prv + N;
        short* pos = rte + N;
        short* mark = pos + N;
        short* qmark = mark + N;
        short* sizes = qmark + N;
        short* fstack = sizes + S;
        short* dirty = fstack + S;

        Search W;
        W.xy = xy;
        W.dem = dem;
        W.nbr = D.nbr + static_cast<size_t>(g.off) * K;
        W.nxt = nxt;
        W.prv = prv;
        W.rte = rte;
        W.pos = pos;
        W.pref = pref;
        W.mark = mark;
        W.qmark = qmark;
        W.load = loads - (m + 1);  // indexed by sentinel node
        W.size = sizes - (m + 1);
        W.fstack = fstack;
        W.dirty = dirty;
        W.jr = journal;
        W.m = m;
        W.S = S;
        W.Q = D.capacity;
        W.jn = 0;
        W.ndirty = 0;
        W.overflow = false;
        W.logging = true;
        W.lane = lane;
        W.tag = 1;
        int* cur = D.cur + task.state;
        int* bnxt = D.bnxt + task.state;
        TaskState ts = D.ts[t];
        W.rng = ts.rng;

        // ---- load the group into shared memory -------------------------------------------------------------------------
        const int* source = init ? D.init + g.off : cur;
        for (int v = lane; v < N; v += 32) {
            xy[v] = make_float2(D.x[g.off + v], D.y[g.off + v]);
            dem[v] = D.dem[g.off + v];
            nxt[v] = static_cast<short>(source[v]);
            rte[v] = -1;
            mark[v] = qmark[v] = 0;
        }
        __syncwarp();
        long long cost = 0;
        int routes = 0, excess = 0;
        for (int s = m + 1 + lane; s <= m + S; s += 32) {  // each lane walks its own routes
            if (nxt[s] < 0) continue;
            ++routes;
            rte[s] = s;
            int p = s, l = 0, n = 0;
            for (int v = nxt[s]; v != s; p = v, v = nxt[v]) {
                rte[v] = s;
                prv[v] = p;
                l += W.dem[v];
                ++n;
                pos[v] = n;
                pref[v] = l;
                cost += W.d(p, v);
            }
            cost += W.d(p, s);
            prv[s] = p;
            W.load[s] = l;
            W.size[s] = n;
            excess += max(0, l - D.capacity);
        }
        for (int o = 16; o > 0; o >>= 1) {
            cost += __shfl_xor_sync(0xFFFFFFFFu, cost, o);
            routes += __shfl_xor_sync(0xFFFFFFFFu, routes, o);
            excess += __shfl_xor_sync(0xFFFFFFFFu, excess, o);
        }
        __syncwarp();
        int top = 0;
        for (int s = m + S; s > m; --s)
            if (rte[s] < 0) fstack[top++] = s;
        W.cost = cost;
        W.routes = routes;
        W.ftop = top;
        W.excess = excess;
        if (init) {
            ts.beta = P.beta0;
            ts.window = ts.infeasible = 0;
        }
        W.beta = max(1, static_cast<int>(ts.beta));

        auto store = [&](int* out) {  // solution -> global memory (-1 = unused sentinel)
            __syncwarp();
            for (int v = lane; v < N; v += 32) out[v] = (v > m && rte[v] != v) ? -1 : nxt[v];
        };
        long long best = ts.best;
        if (init) {
            best = W.cost;  // the initial solution is feasible
            store(bnxt);
            if (P.ls) {  // local-search descent over all customers, in chunks of half the queue; never undone
                W.logging = false;
                for (int first = 1; first <= m; first += kQueue / 2) {
                    ++W.tag;
                    W.ndirty = 0;
                    W.overflow = false;
                    int qt = 0;
                    for (int v = first; v < min(m + 1, first + kQueue / 2); ++v) W.push(v, queue, qt);
                    __syncwarp();
                    W.local_search(queue, qt, 1 << 30);
                    if (W.overflow) W.refresh_dirty(0);
                }
                W.logging = true;
            }
            if (W.excess == 0 && W.cost < best) {
                best = W.cost;
                store(bnxt);
            }
            ts.iterations = 0;
        }
        long long iterations = 0;
        const float log_ratio = logf(t_end / t_start);

        for (;;) {
            const long long elapsed = global_ns() - start;
            if (elapsed >= duration_ns) break;
            const float temperature = t_start * expf(log_ratio * static_cast<float>(elapsed) / static_cast<float>(duration_ns));
            if (W.tag >= 32000) {  // 16-bit marks: clear them before the tag wraps around
                __syncwarp();
                for (int v = lane; v < N; v += 32) mark[v] = qmark[v] = 0;
                W.tag = 1;
                __syncwarp();
            }
            const long long before = W.cost + static_cast<long long>(W.beta) * W.excess;
            ++W.tag;
            W.jn = 0;
            W.ndirty = 0;
            W.overflow = false;
            const bool whole_route = W.uniform() < P.route_removal;
            int nrem = whole_route ? W.ruin_route(removed) : 0;
            const bool allow_new = nrem == 0;
            if (nrem == 0) nrem = W.ruin(P, removed, scratch);
            __syncwarp();
            bool ok = W.recreate(P, removed, nrem, scratch, allow_new);
            if (ok && P.ls) {
                W.refresh_dirty(0);
                int qt = 0;
                for (int i = 0; i < nrem; ++i) W.push(removed[i], queue, qt);
                __syncwarp();
                W.local_search(queue, qt, 4 * nrem + 16);
            }
            ok = ok && W.jn <= kJournal;
            // Simulated annealing (the threshold form used by SISR): accept if cost < before - T ln(u).
            const float u = W.uniform();
            const long long after = W.cost + static_cast<long long>(W.beta) * W.excess;
            if (ok && static_cast<float>(after - before) < -temperature * logf(u + 1e-30f)) {
                if (W.overflow) W.refresh_dirty(0);
                if (W.excess == 0 && W.cost < best) {
                    best = W.cost;
                    store(bnxt);
                }
            } else {
                W.undo();
                W.refresh_dirty(0);
            }
            __syncwarp();
            ++iterations;
            // Penalty adaptation (as in HGS): aim at 15-50% of the iterations ending with an infeasible solution.
            ts.infeasible += W.excess > 0;
            if (++ts.window == 100) {
                if (ts.infeasible > 50) ts.beta = fminf(1e7f, ts.beta * 1.25f + 1.0f);
                else if (ts.infeasible < 15) ts.beta = fmaxf(1.0f, ts.beta * 0.85f);
                W.beta = max(1, static_cast<int>(ts.beta));
                ts.window = ts.infeasible = 0;
            }
        }
        store(cur);
        if (lane == 0) {
            ts.rng = W.rng;
            ts.best = best;
            ts.iterations += iterations;
            D.ts[t] = ts;
        }
    }

    // nbr[pack[v] * K + t] = local id of the t-th neighbor of customer v (global neighbor ids from the k-NN engine).
    __global__ void pack_neighbors_kernel(const int* knn, const int* pack, const int* local, int n, int* nbr) {
        const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= static_cast<long long>(n) * K) return;
        const int v = static_cast<int>(i / K), t = static_cast<int>(i % K);
        if (v == 0) return;
        const int u = knn[i];
        nbr[static_cast<size_t>(pack[v]) * K + t] = u < 0 ? -1 : local[u];
    }

    // ----- host side ---------------------------------------------------------------------------------------------------

    // =====================================================================================================================
    // Host: packing the groups, launching the kernel, reading back
    // =====================================================================================================================

    template <typename T>
    struct Buffer {  // grow-only device buffer
        T* p = nullptr;
        std::size_t cap = 0;
        T* get(std::size_t n) {
            if (n > cap) {
                cudaFree(p);
                p = nullptr;
                if (cudaMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(1, n) * sizeof(T)) != cudaSuccess) {
                    p = nullptr;
                    cap = 0;
                    return nullptr;
                }
                cap = n;
            }
            return p;
        }
        ~Buffer() { cudaFree(p); }
    };

    class Engine {
    public:
        // Number of warps (= blocks) that the GPU keeps resident at the same time for groups of up to N nodes and S
        // sentinels (limited by the shared memory per multiprocessor); 0 if one such group does not fit.
        static int resident_warps(int N, int S) {
            int sms = 0, blocks = 0, dev = 0, max_shared = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            const unsigned bytes = shared_bytes(N, S);
            if (bytes > static_cast<unsigned>(max_shared) || N > kMaxNodes) return 0;
            cudaFuncSetAttribute(sisr_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, sisr_kernel, 32, bytes);
            return std::max(0, sms * blocks);
        }
        static int sentinels(int m, int routes) { return std::min(m, routes + 2 + routes / 2); }

        struct RoundResult {
            Routes routes;
            long long iterations = 0;
            int improved_groups = 0;
        };

        // One round: optimize every group (routes[groups[g]]) with `replicas` warps each for `seconds`, in launches of
        // at most `launch_seconds`, the temperature going from t_start to t_end; returns the new routes (the input routes
        // if anything fails on the GPU).
        RoundResult run(const Instance& inst, GroupKnnEngine& knn, const Routes& routes, const std::vector<std::vector<int>>& groups,
                        int replicas, double seconds, double launch_seconds, float t_start, float t_end, const Params& P,
                        uint64_t seed, int threads) {
            const int G = static_cast<int>(groups.size());
            const int n = inst.n;
            auto fail = [&](const char* what) {
                std::fprintf(stderr, "GPU SISR: %s; routes left unchanged\n", what);
                return RoundResult{routes, 0, 0};
            };
            // --- pack the groups (CPU threads) -------------------------------------------------------------------------
            std::vector<Group> hg(G);
            int off = 0;
            for (int gi = 0; gi < G; ++gi) {
                int m = 0;
                for (int r : groups[gi]) m += static_cast<int>(routes[r].size());
                const int R = static_cast<int>(groups[gi].size());
                hg[gi] = {off, m, sentinels(m, R)};
                off += 1 + m + hg[gi].S;
            }
            const int total = off;
            hx.resize(total);
            hy.resize(total);
            hdem.resize(total);
            hinit.resize(total);
            hgid.resize(total);
            hpack.assign(n, 0);
            hlocal.assign(n, -1);
            hgroup.assign(n, -1);
            std::vector<int> order(G);
            std::iota(order.begin(), order.end(), 0);
            parallel_for(G, threads, order, [&](int gi) {
                const Group& gr = hg[gi];
                auto put = [&](int node, int v) {  // coordinates relative to the depot (float precision on the GPU)
                    const int p = gr.off + node;
                    hx[p] = static_cast<float>(inst.x[v] - inst.x[0]);
                    hy[p] = static_cast<float>(inst.y[v] - inst.y[0]);
                    hdem[p] = v == 0 ? 0 : inst.demand[v];
                    hgid[p] = v;
                    hinit[p] = -1;
                };
                put(0, 0);
                int l = 1;
                for (int r : groups[gi])
                    for (int v : routes[r]) {
                        put(l, v);
                        hpack[v] = gr.off + l;
                        hlocal[v] = l;
                        hgroup[v] = gi;
                        ++l;
                    }
                for (int s = 0; s < gr.S; ++s) put(gr.m + 1 + s, 0);
                l = 1;
                int s = gr.m + 1;
                for (int r : groups[gi]) {
                    int p = s;
                    for (std::size_t i = 0; i < routes[r].size(); ++i, ++l) {
                        hinit[gr.off + p] = l;
                        p = l;
                    }
                    hinit[gr.off + p] = s;
                    ++s;
                }
            });
            // --- tasks ------------------------------------------------------------------------------------------------
            const int T = G * replicas;
            std::vector<Task> ht(T);
            std::vector<TaskState> hts(T);
            std::size_t state = 0;
            for (int gi = 0; gi < G; ++gi)
                for (int r = 0; r < replicas; ++r) {
                    const int t = gi * replicas + r;
                    ht[t] = {gi, static_cast<int>(state)};
                    hts[t] = TaskState{};
                    hts[t].rng = mix_seed(seed, gi, r, 0x51515);
                    hts[t].best = std::numeric_limits<long long>::max();
                    state += 1 + hg[gi].m + hg[gi].S;
                }
            if (state >= (1ull << 31)) return fail("too many nodes");
            // --- upload; neighbors on the GPU --------------------------------------------------------------------------
            Data D{};
            D.x = up(bx, hx);
            D.y = up(by, hy);
            D.dem = up(bdem, hdem);
            D.init = up(binit, hinit);
            D.groups = up(bgroups, hg);
            D.tasks = up(btasks, ht);
            D.ts = up(bts, hts);
            if (!D.x || !D.y || !D.dem || !D.init || !D.groups || !D.tasks || !D.ts) return fail("out of GPU memory");
            std::string knn_error;
            const int* d_knn = knn.query_device(hgroup, K, -1, &knn_error);
            if (d_knn == nullptr) return fail("k-NN query failed");
            int* d_nbr = bnbr.get(static_cast<std::size_t>(total) * K);
            const int* d_pack = up(bpack, hpack);
            const int* d_local = up(blocal, hlocal);
            if (!d_nbr || !d_pack || !d_local) return fail("out of GPU memory");
            const long long items = static_cast<long long>(n) * K;
            pack_neighbors_kernel<<<static_cast<int>((items + 255) / 256), 256>>>(d_knn, d_pack, d_local, n, d_nbr);
            D.nbr = d_nbr;
            D.cur = bcur.get(state);
            D.bnxt = bbnxt.get(state);
            if (!D.cur || !D.bnxt) return fail("out of GPU memory");
            D.tasks_n = T;
            D.capacity = inst.capacity;
            // --- launches -----------------------------------------------------------------------------------------------
            // Tasks beyond the resident warps run in later waves of the same launch; every task gets the same time.
            int Nmax = 1, Smax = 1;
            for (const auto& gr : hg) {
                Nmax = std::max(Nmax, 1 + gr.m + gr.S);
                Smax = std::max(Smax, gr.S);
            }
            const int resident = resident_warps(Nmax, Smax);
            if (resident <= 0) return fail("a group does not fit in shared memory");
            const int waves = (T + resident - 1) / resident;
            const unsigned smem = shared_bytes(Nmax, Smax);
            const int launches = std::max(1, static_cast<int>(std::ceil(seconds / launch_seconds - 1e-9)));
            const double each = seconds / launches / waves;
            for (int k = 0; k < launches; ++k) {
                const float a = t_start * std::pow(t_end / t_start, static_cast<float>(k) / launches);
                const float b = t_start * std::pow(t_end / t_start, static_cast<float>(k + 1) / launches);
                sisr_kernel<<<T, 32, smem>>>(D, P, a, b, static_cast<long long>(each * 1e9), k == 0 ? 1 : 0);
            }
            if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) return fail("kernel failed");
            // --- read back the best copy of every group ------------------------------------------------------------------
            cudaMemcpy(hts.data(), D.ts, T * sizeof(TaskState), cudaMemcpyDeviceToHost);
            hbnxt.resize(state);
            cudaMemcpy(hbnxt.data(), D.bnxt, state * sizeof(int), cudaMemcpyDeviceToHost);
            RoundResult res;
            for (const auto& s : hts) res.iterations += s.iterations;
            std::vector<Routes> out(G);
            std::vector<char> improved(G, 0);
            parallel_for(G, threads, order, [&](int gi) {
                int bt = gi * replicas;
                for (int r = 1; r < replicas; ++r)
                    if (hts[gi * replicas + r].best < hts[bt].best) bt = gi * replicas + r;
                const Group& gr = hg[gi];
                const int st = ht[bt].state;
                Routes cand;
                for (int s = gr.m + 1; s <= gr.m + gr.S; ++s) {
                    if (hbnxt[st + s] < 0 || hbnxt[st + s] == s) continue;
                    Route r;
                    for (int v = hbnxt[st + s]; v != s; v = hbnxt[st + v]) r.push_back(hgid[gr.off + v]);
                    cand.push_back(std::move(r));
                }
                Routes orig;
                for (int r : groups[gi]) orig.push_back(routes[r]);
                // Exact (double precision) check: keep the GPU result only if it is really better.
                if (total_cost(inst, cand) < total_cost(inst, orig)) {
                    out[gi] = std::move(cand);
                    improved[gi] = 1;
                } else {
                    out[gi] = std::move(orig);
                }
            });
            for (int gi = 0; gi < G; ++gi) {
                res.improved_groups += improved[gi];
                for (auto& r : out[gi]) res.routes.push_back(std::move(r));
            }
            return res;
        }

    private:
        template <typename T>
        T* up(Buffer<T>& b, const std::vector<T>& v) {
            T* p = b.get(v.size());
            if (p != nullptr) cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
            return p;
        }
        std::vector<float> hx, hy;
        std::vector<int> hdem, hinit, hgid, hpack, hlocal, hgroup, hbnxt;
        Buffer<float> bx, by;
        Buffer<int> bdem, binit, bnbr, bpack, blocal, bcur, bbnxt;
        Buffer<Group> bgroups;
        Buffer<Task> btasks;
        Buffer<TaskState> bts;
    };

}  // namespace sisr

}  // namespace gpu_sisr

// =====================================================================================================================
// Public interface (GpuSisr.hpp)
// =====================================================================================================================

struct GpuSisr::Impl {
    gpu_sisr::Instance inst;
    GpuSisrSettings settings;
    GroupKnnEngine knn;
    gpu_sisr::sisr::Engine engine;
    gpu_sisr::sisr::Params params;
    long long iterations = 0;
};

GpuSisr::GpuSisr() : impl(std::make_unique<Impl>()) { }
GpuSisr::~GpuSisr() = default;

bool GpuSisr::init(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& demand, int capacity,
                   const GpuSisrSettings& settings, std::string& message) {
    auto& I = *impl;
    I.inst.n = static_cast<int>(x.size());
    I.inst.x = x;
    I.inst.y = y;
    I.inst.demand = demand;
    I.inst.demand[0] = 0;
    I.inst.capacity = capacity;
    I.settings = settings;
    return I.knn.init(x, y, &message);
}

long long GpuSisr::iterations() const { return impl->iterations; }

std::vector<std::vector<int>> GpuSisr::improve(const std::vector<std::vector<int>>& input, double seconds, double fraction_start,
                                               double fraction_end, std::uint64_t seed) {
    using namespace gpu_sisr;
    auto& I = *impl;
    Routes routes;
    for (const auto& r : input)
        if (!r.empty()) routes.push_back(r);
    if (routes.empty() || seconds <= 0.0) return routes;
    int customers = 0;
    long long total_demand = 0;
    for (const auto& r : routes) {
        customers += static_cast<int>(r.size());
        for (int v : r) total_demand += I.inst.demand[v];
    }
    const double mean_arc = static_cast<double>(total_cost(I.inst, routes)) / (customers + routes.size());
    I.params.beta0 = static_cast<float>(mean_arc * customers / std::max(1LL, total_demand));
    const double T0 = I.settings.temperature * mean_arc, Tf = 0.01 * T0;
    auto temperature = [&](double f) { return static_cast<float>(T0 * std::pow(Tf / T0, std::clamp(f, 0.0, 1.0))); };

    const auto start = Clock::now();
    for (int sub = 0;; ++sub) {
        const double elapsed = seconds_since(start), remaining = seconds - elapsed;
        if (remaining < 0.05) break;
        const double length = remaining < 1.5 * I.settings.sub_round ? remaining : I.settings.sub_round;
        const double f0 = fraction_start + (fraction_end - fraction_start) * elapsed / seconds;
        const double f1 = fraction_start + (fraction_end - fraction_start) * (elapsed + length) / seconds;
        // Groups of about group_size customers (at least 4 routes); replicas fill the GPU when there are few groups.
        const int avg_route = std::max(1, customers / static_cast<int>(routes.size()));
        int target = std::max(I.settings.group_size, 4 * avg_route);
        Rng prng(mix_seed(seed, 2, sub, 0));
        std::vector<std::vector<int>> groups;
        int warps = 0;
        for (;;) {
            groups = partition_routes(I.inst, routes, target, prng);
            int Nmax = 1, Smax = 1;
            for (const auto& gr : groups) {
                int m = 0;
                for (int r : gr) m += static_cast<int>(routes[r].size());
                const int S = sisr::Engine::sentinels(m, static_cast<int>(gr.size()));
                Nmax = std::max(Nmax, 1 + m + S);
                Smax = std::max(Smax, S);
            }
            warps = sisr::Engine::resident_warps(Nmax, Smax);
            if (warps > 0 || target <= 1) break;
            target /= 2;
        }
        if (warps <= 0) break;  // routes too long for the shared memory: leave them unchanged
        const int replicas = std::max(1, warps / static_cast<int>(groups.size()));
        auto res = I.engine.run(I.inst, I.knn, routes, groups, replicas, length, 0.5, temperature(f0), temperature(f1), I.params,
                                mix_seed(seed, 3, sub, 0), I.settings.host_threads);
        routes = std::move(res.routes);
        I.iterations += res.iterations;
    }
    return routes;
}

}  // namespace filo2_cuda
