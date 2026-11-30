#ifndef FILO2_CUDA_GROUP_KNN_HPP
#define FILO2_CUDA_GROUP_KNN_HPP

// GPU-resident exact k-nearest-neighbor engine restricted to groups.
//
// The spatial decomposition needs, at every round, the k nearest neighbors of every vertex *among the vertices of its own
// group* (plus the depot, which belongs to every sub-problem). The engine keeps the coordinates on the device for the
// whole run. A query uploads only the current group of every vertex; the per-group grids are then built, sorted and
// searched entirely on the device, and the rows are written in vertex order into a pinned host buffer.
//
// This header contains no CUDA includes, so it can be included by ordinary C++ translation units; the implementation
// lives in CudaGroupKnn.cu and is only built when FILO2_USE_CUDA is ON.

#include <memory>
#include <string>
#include <vector>

namespace filo2_cuda {

    class GroupKnnEngine {
    public:
        GroupKnnEngine();
        ~GroupKnnEngine();
        GroupKnnEngine(const GroupKnnEngine&) = delete;
        GroupKnnEngine& operator=(const GroupKnnEngine&) = delete;

        // Uploads the points. Returns false (and a message) if no usable CUDA device exists or an allocation fails; the
        // caller then uses its CPU path.
        bool init(const std::vector<double>& xs, const std::vector<double>& ys, std::string* message);

        bool ready() const;

        // Largest supported k.
        static constexpr int max_k = 128;

        // For every vertex v with group[v] >= 0, row v (entries [v * k, v * k + k)) of the returned array holds the
        // min(k, |members|) nearest members of v's group, where the members are the vertices u with group[u] == group[v]
        // plus, if `always` >= 0, the vertex `always` (treated as a member of every group; give it group -1 so that it is
        // not queried itself). Rows are ordered by (squared distance, v itself first, vertex id) and padded with -1; rows of
        // vertices with group < 0 are all -1. The array (n * k ints, pinned host memory) stays valid until the next query.
        // Returns nullptr on failure.
        const int* query(const std::vector<int>& group, int k, int always, std::string* message);

        // As query(), but the rows stay in device memory (valid until the next query): for consumers on the GPU.
        const int* query_device(const std::vector<int>& group, int k, int always, std::string* message);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}  // namespace filo2_cuda

#endif
