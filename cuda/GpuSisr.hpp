// GPU route improvement: massively parallel SISR (Slack Induction by String Removals) with local search, one warp per
// small group of routes. Plain C++ interface (no CUDA types), implemented in GpuSisr.cu.
//
// improve() partitions the given routes into groups of about `group_size` customers (several hundred groups for large
// inputs), optimizes every group on its own GPU warp - in shared memory, with simulated annealing over ruin & recreate
// moves followed by a warp-parallel granular local search, capacity violations penalized adaptively - re-partitions
// every `sub_round` seconds, and returns routes that are never worse (exact double-precision check on the CPU).

#ifndef FILO2_CUDA_GPU_SISR_HPP
#define FILO2_CUDA_GPU_SISR_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace filo2_cuda {

    struct GpuSisrSettings {
        int group_size = 256;        // customers per group (at least 4 routes)
        double temperature = 0.05;   // initial SA temperature relative to the mean arc cost (final: 1% of it)
        double sub_round = 1.5;      // seconds between re-partitions inside improve()
        int host_threads = 4;        // CPU threads for packing and checking the groups
    };

    class GpuSisr {
    public:
        GpuSisr();
        ~GpuSisr();
        GpuSisr(const GpuSisr&) = delete;
        GpuSisr& operator=(const GpuSisr&) = delete;

        // Vertex 0 is the depot. Returns false (with a message) if no usable CUDA device.
        bool init(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& demand, int capacity,
                  const GpuSisrSettings& settings, std::string& message);

        // Optimizes `routes` (global vertex ids, without the depot) for `seconds`. `fraction_start` and `fraction_end`
        // locate this call in the overall improvement phase ([0, 1], for the temperature schedule).
        std::vector<std::vector<int>> improve(const std::vector<std::vector<int>>& routes, double seconds, double fraction_start,
                                              double fraction_end, std::uint64_t seed);

        long long iterations() const;  // SISR iterations so far

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}  // namespace filo2_cuda

#endif
