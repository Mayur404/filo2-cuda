// C interface of the GPU group k-NN engine (see CudaGroupKnnApi.h).

#include "CudaGroupKnnApi.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "CudaGroupKnn.hpp"

namespace {

    void write_error(const std::string& message, char* error, int error_size) {
        if (error == nullptr || error_size <= 0) return;
        const std::size_t n = std::min<std::size_t>(message.size(), static_cast<std::size_t>(error_size - 1));
        std::memcpy(error, message.data(), n);
        error[n] = '\0';
    }

    struct Handle {
        filo2_cuda::GroupKnnEngine engine;
        std::vector<int> group;  // staging copy (the C++ API takes a vector)
    };

}  // namespace

extern "C" {

int filo2_cuda_api_version(void) {
    return FILO2_CUDA_API_VERSION;
}

void* filo2_cuda_group_knn_create(const double* xs, const double* ys, int n, char* error, int error_size) {
    if (xs == nullptr || ys == nullptr || n <= 0) {
        write_error("invalid arguments", error, error_size);
        return nullptr;
    }
    try {
        auto* handle = new Handle();
        std::string message;
        if (!handle->engine.init(std::vector<double>(xs, xs + n), std::vector<double>(ys, ys + n), &message)) {
            write_error(message, error, error_size);
            delete handle;
            return nullptr;
        }
        handle->group.resize(static_cast<std::size_t>(n));
        return handle;
    } catch (const std::exception& e) {
        write_error(e.what(), error, error_size);
        return nullptr;
    }
}

const int* filo2_cuda_group_knn_query(void* engine, const int* group, int n, int k, int always, char* error, int error_size) {
    auto* handle = static_cast<Handle*>(engine);
    if (handle == nullptr || group == nullptr || n != static_cast<int>(handle->group.size())) {
        write_error("invalid arguments", error, error_size);
        return nullptr;
    }
    try {
        std::memcpy(handle->group.data(), group, static_cast<std::size_t>(n) * sizeof(int));
        std::string message;
        const int* rows = handle->engine.query(handle->group, k, always, &message);
        if (rows == nullptr) write_error(message, error, error_size);
        return rows;
    } catch (const std::exception& e) {
        write_error(e.what(), error, error_size);
        return nullptr;
    }
}

int filo2_cuda_group_knn_max_k(void) {
    return filo2_cuda::GroupKnnEngine::max_k;
}

void filo2_cuda_group_knn_destroy(void* engine) {
    delete static_cast<Handle*>(engine);
}

}  // extern "C"
