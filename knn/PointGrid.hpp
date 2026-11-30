#ifndef COBRA_KNN_POINT_GRID_HPP
#define COBRA_KNN_POINT_GRID_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cobra::knn {

// Exact k-NN on a uniform grid. One instance per querying thread: const queries reuse an internal scratch buffer.
class PointGrid {
    struct Candidate { double distance; int index; };
    // Squared distances are non-negative doubles, whose IEEE-754 bit patterns order like the values: comparing them as
    // unsigned integers is exact and branch-light. The query point itself is excluded and prepended to the answer.
    struct Key {
        std::uint64_t distance;
        int index;
        bool operator<(const Key& o) const {
            return distance < o.distance || (distance == o.distance && index < o.index);
        }
    };
    static std::uint64_t bits(double d) {
        std::uint64_t u;
        std::memcpy(&u, &d, sizeof u);
        return u;
    }
    struct Better {
        int q;
        bool operator()(const Candidate& a, const Candidate& b) const {
            if (a.distance < b.distance) return true;
            if (b.distance < a.distance) return false;
            if ((a.index == q) != (b.index == q)) return a.index == q;
            return a.index < b.index;
        }
    };

    int nx_ = 1, ny_ = 1;
    std::vector<double> x_, y_; // Coordinates in CSR order, without conversion.
    std::vector<double> x_edges_, y_edges_; // Interior cell boundaries.
    std::vector<int> cell_start_, indices_, position_;
    mutable std::vector<Candidate> heap_;
    mutable std::vector<Key> keys_;
    static constexpr int kSmallK = 64;

    static int cell(double value, const std::vector<double>& edges) {
        return static_cast<int>(std::upper_bound(edges.begin(), edges.end(), value)
                                - edges.begin());
    }

    static std::vector<double> edges(double lo, long double span,
                                     long double width, int count) {
        std::vector<double> result;
        result.reserve(count - 1);
        for (int i = 1; i < count; ++i) {
            result.push_back(static_cast<double>(static_cast<long double>(lo)
                + std::min(span, i * width)));
        }
        return result;
    }

    // Visits the cells around (qx, qy) in Chebyshev rings of increasing radius, calling `scan(cx, cy)` for every cell.
    // After each complete ring, `done(bound)` is called with a lower bound on the squared distance from the query to any
    // point in a cell not yet visited; the walk stops when it returns true (or when the whole grid has been visited).
    template <typename Scan, typename Done>
    void rings(double qx, double qy, Scan&& scan, Done&& done) const {
        const int cx = cell(qx, x_edges_), cy = cell(qy, y_edges_);
        const int last = std::max({cx, nx_ - 1 - cx, cy, ny_ - 1 - cy});
        for (int r = 0; r <= last; ++r) {
            const int xl = std::max(0, cx - r), xr = std::min(nx_ - 1, cx + r);
            const int yl = std::max(0, cy - r), yr = std::min(ny_ - 1, cy + r);
            if (r == 0) scan(cx, cy);
            else {
                for (int ix = xl; ix <= xr; ++ix) {
                    if (cy - r >= 0) scan(ix, cy - r);
                    if (cy + r < ny_) scan(ix, cy + r);
                }
                for (int iy = std::max(0, cy - r + 1); iy <= std::min(ny_ - 1, cy + r - 1); ++iy) {
                    if (cx - r >= 0) scan(cx - r, iy);
                    if (cx + r < nx_) scan(cx + r, iy);
                }
            }
            if (r == last) break;
            // The next ring's closest box is on one of these four sides, aligned with the query on the other axis. All
            // later rings are at least as far away. Assignment uses these same rounded edges, so monotonic double
            // subtraction and squaring give a conservative bound even at boundaries.
            double bound = std::numeric_limits<double>::infinity();
            auto side = [&](double d) { bound = std::min(bound, d * d); };
            if (xl > 0) side(qx - x_edges_[xl - 1]);
            if (xr + 1 < nx_) side(x_edges_[xr] - qx);
            if (yl > 0) side(qy - y_edges_[yl - 1]);
            if (yr + 1 < ny_) side(y_edges_[yr] - qy);
            if (done(bound)) break;
        }
    }

public:
    PointGrid() = default;

    void build(const std::vector<double>& x, const std::vector<double>& y) {
        if (x.size() != y.size())
            throw std::invalid_argument("PointGrid coordinate sizes differ");
        if (x.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("PointGrid supports at most INT_MAX points");
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!std::isfinite(x[i]) || !std::isfinite(y[i]))
                throw std::invalid_argument("PointGrid requires finite coordinates");
        }
        const int n = static_cast<int>(x.size());
        nx_ = ny_ = 1;
        x_edges_.clear();
        y_edges_.clear();
        if (n > 1) {
            const auto bx = std::minmax_element(x.begin(), x.end());
            const auto by = std::minmax_element(y.begin(), y.end());
            const long double sx = static_cast<long double>(*bx.second) - *bx.first;
            const long double sy = static_cast<long double>(*by.second) - *by.first;
            const int target = std::max(1, n / 2);
            // Square cells with about two points per cell. The second term
            // caps cells on very thin/degenerate boxes at O(n), including lines.
            const long double width = std::max(std::sqrt(sx) * std::sqrt(sy)
                / std::sqrt(static_cast<long double>(target)),
                std::max(sx, sy) / target);
            if (width > 0) {
                nx_ = std::max(1, static_cast<int>(std::min<long double>(target, std::ceil(sx / width))));
                ny_ = std::max(1, static_cast<int>(std::min<long double>(target, std::ceil(sy / width))));
                x_edges_ = edges(*bx.first, sx, width, nx_);
                y_edges_ = edges(*by.first, sy, width, ny_);
            }
        }
        const std::size_t cells = static_cast<std::size_t>(nx_) * ny_;
        cell_start_.assign(cells + 1, 0);
        std::vector<std::size_t> ids(n);
        for (int i = 0; i < n; ++i) {
            ids[i] = static_cast<std::size_t>(cell(y[i], y_edges_)) * nx_
                     + cell(x[i], x_edges_);
            ++cell_start_[ids[i] + 1];
        }
        for (std::size_t c = 1; c <= cells; ++c)
            cell_start_[c] += cell_start_[c - 1];
        auto cursor = cell_start_;
        indices_.resize(n);
        position_.resize(n);
        x_.resize(n);
        y_.resize(n);
        for (int i = 0; i < n; ++i) {
            const int p = cursor[ids[i]]++;
            indices_[p] = i;
            position_[i] = p;
            x_[p] = x[i];
            y_[p] = y[i];
        }
        heap_.clear();
        heap_.reserve(n); // No internal allocations during queries, even k >= n.
        keys_.clear();
        keys_.reserve(n);
    }

    int size() const { return static_cast<int>(indices_.size()); }

    // `sorted_prefix` (default: all) limits how many leading entries are fully ordered; the remaining entries are still
    // exactly the k nearest points, but in unspecified order. Sorting only a prefix makes long queries much cheaper.
    void query(int q, int k, std::vector<int>& out, int sorted_prefix = std::numeric_limits<int>::max()) const {
        if (k < 0) throw std::invalid_argument("PointGrid k must be non-negative");
        if (q < 0 || q >= size()) throw std::out_of_range("PointGrid query index");
        out.clear();
        k = std::min(k, size());
        if (k == 0) return;
        heap_.clear();
        const Better better{q};
        const double qx = x_[position_[q]], qy = y_[position_[q]];
        auto candidate = [&](int p) {
            const double dx = qx - x_[p], dy = qy - y_[p];
            return Candidate{dx * dx + dy * dy, indices_[p]};
        };
        if (k == size()) {
            for (int p = 0; p < size(); ++p) heap_.push_back(candidate(p));
            std::sort(heap_.begin(), heap_.end(), better);
        } else if (k <= kSmallK) {
            // Small k (e.g. the granular lists): keep the best k-1 candidates in a sorted array by insertion.
            const int need = k - 1;
            Key best[kSmallK];
            int count = 0;
            auto scan = [&](int cx, int cy) {
                const std::size_t c = static_cast<std::size_t>(cy) * nx_ + cx;
                for (int p = cell_start_[c]; p < cell_start_[c + 1]; ++p) {
                    const int idx = indices_[p];
                    if (idx == q) continue;
                    const double dx = qx - x_[p], dy = qy - y_[p];
                    const Key key{bits(dx * dx + dy * dy), idx};
                    int j;
                    if (count < need) {
                        j = count++;
                    } else if (key < best[need - 1]) {
                        j = need - 1;
                    } else {
                        continue;
                    }
                    while (j > 0 && key < best[j - 1]) {
                        best[j] = best[j - 1];
                        --j;
                    }
                    best[j] = key;
                }
            };
            if (need > 0) {
                rings(qx, qy, scan, [&](double bound) { return count == need && bits(bound) > best[need - 1].distance; });
            }
            out.reserve(k);
            out.push_back(q);
            for (int t = 0; t < count; ++t) out.push_back(best[t].index);
            return;
        } else {
            // Gather every point of the rings scanned so far (no per-candidate heap maintenance). As soon as at least k-1
            // other candidates are available, one selection gives an upper bound `kth` on the true k-th distance; rings
            // are then added until no unscanned point can be closer than `kth`, and a final selection + sort of the best
            // k-1 produces the exact, ordered answer (the query point is always first).
            const int need = k - 1;
            keys_.clear();
            std::uint64_t kth = std::numeric_limits<std::uint64_t>::max();
            bool have_kth = need == 0;
            if (have_kth) kth = 0;
            auto scan = [&](int cx, int cy) {
                const std::size_t c = static_cast<std::size_t>(cy) * nx_ + cx;
                for (int p = cell_start_[c]; p < cell_start_[c + 1]; ++p) {
                    const int idx = indices_[p];
                    if (idx == q) continue;
                    const double dx = qx - x_[p], dy = qy - y_[p];
                    keys_.push_back(Key{bits(dx * dx + dy * dy), idx});
                }
            };
            if (need > 0) {
                rings(qx, qy, scan, [&](double bound) {
                    if (!have_kth && static_cast<int>(keys_.size()) >= need) {
                        std::nth_element(keys_.begin(), keys_.begin() + (need - 1), keys_.end());
                        kth = keys_[need - 1].distance;
                        have_kth = true;
                    }
                    return have_kth && bits(bound) > kth;  // Equality must still be searched for index ties.
                });
            }
            out.reserve(k);
            out.push_back(q);
            if (need > 0) {
                std::nth_element(keys_.begin(), keys_.begin() + (need - 1), keys_.end());
                const int sorted = std::min(need, std::max(0, sorted_prefix - 1));
                if (sorted < need) {
                    if (sorted > 0) std::nth_element(keys_.begin(), keys_.begin() + (sorted - 1), keys_.begin() + need);
                }
                std::sort(keys_.begin(), keys_.begin() + sorted);
                for (int t = 0; t < need; ++t) out.push_back(keys_[t].index);
            }
            return;
        }
        out.reserve(k);
        for (const Candidate& a : heap_) out.push_back(a.index);
    }
};

} // namespace cobra::knn
#endif
