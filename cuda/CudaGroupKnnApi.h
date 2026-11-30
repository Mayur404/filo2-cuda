#ifndef FILO2_CUDA_GROUP_KNN_API_H
#define FILO2_CUDA_GROUP_KNN_API_H

/* Plain C interface of the GPU group k-NN engine (cuda/CudaGroupKnn.hpp), exported by the filo2_cuda shared library.
 *
 * A C interface (only raw pointers and ints) can be used across compilers: on Windows the solver can be compiled with
 * GCC (faster local search) while the CUDA code is compiled by nvcc with MSVC into filo2_cuda.dll, which the solver
 * loads at run time (knn/GroupKnnBackend.cpp). On Linux the same interface is exported by libfilo2_cuda.so. */

#ifdef _WIN32
    #define FILO2_CUDA_API __declspec(dllexport)
#else
    #define FILO2_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Version of this interface; a loader refuses libraries with a different version. */
#define FILO2_CUDA_API_VERSION 1
FILO2_CUDA_API int filo2_cuda_api_version(void);

/* Creates an engine for n points. Returns NULL on failure and writes a message into error[0..error_size). */
FILO2_CUDA_API void* filo2_cuda_group_knn_create(const double* xs, const double* ys, int n, char* error, int error_size);

/* See GroupKnnEngine::query. `group` has n entries. Returns NULL on failure (message in error). The returned array of
 * n * k ints stays valid until the next query on the same engine or its destruction. */
FILO2_CUDA_API const int* filo2_cuda_group_knn_query(void* engine, const int* group, int n, int k, int always, char* error,
                                                     int error_size);

/* Largest supported k. */
FILO2_CUDA_API int filo2_cuda_group_knn_max_k(void);

FILO2_CUDA_API void filo2_cuda_group_knn_destroy(void* engine);

#ifdef __cplusplus
}
#endif

#endif
