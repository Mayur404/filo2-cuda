#ifndef FILO2_KNN_GROUP_KNN_BACKEND_HPP
#define FILO2_KNN_GROUP_KNN_BACKEND_HPP

// Source of the in-group k-nearest-neighbor lists used by the decomposition (see cuda/CudaGroupKnn.hpp for the exact
// semantics of a query). Two GPU implementations exist:
//   * CUDA builds (FILO2_USE_CUDA): the engine is linked into the executable and called directly;
//   * other builds: the engine is loaded at run time from the filo2_cuda shared library (filo2_cuda.dll next to the
//     executable on Windows, libfilo2_cuda.so on Linux, or the path in the FILO2_CUDA_LIBRARY environment variable).
//     This lets the solver be compiled with a different compiler than the CUDA code (on Windows: GCC for the solver,
//     nvcc + MSVC for the library).
// When no GPU backend can be created the decomposition uses exact CPU grids (knn/PointGrid.hpp).

#include <memory>
#include <string>
#include <vector>

namespace cobra {

    class GroupKnnBackend {
    public:
        virtual ~GroupKnnBackend() = default;

        // Largest supported k.
        virtual int max_k() const = 0;

        // Rows of n * k vertex ids (see filo2_cuda::GroupKnnEngine::query); valid until the next query; nullptr on failure.
        virtual const int* query(const std::vector<int>& group, int k, int always, std::string* message) = 0;

        // Short human-readable description (e.g. "CUDA (linked)" or "CUDA (filo2_cuda.dll)").
        virtual std::string description() const = 0;
    };

    // Creates the GPU backend for the given points, or returns nullptr (and a reason in `message`).
    std::unique_ptr<GroupKnnBackend> make_gpu_knn_backend(const std::vector<double>& xs, const std::vector<double>& ys,
                                                          std::string* message);

}  // namespace cobra

#endif
