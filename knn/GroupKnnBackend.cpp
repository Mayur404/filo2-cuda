#include "GroupKnnBackend.hpp"

#include <cstdlib>

#ifdef FILO2_USE_CUDA

    #include "cuda/CudaGroupKnn.hpp"

namespace cobra {

    namespace {
        // The engine linked into the executable.
        class LinkedBackend final : public GroupKnnBackend {
        public:
            bool init(const std::vector<double>& xs, const std::vector<double>& ys, std::string* message) {
                return engine.init(xs, ys, message);
            }
            int max_k() const override {
                return filo2_cuda::GroupKnnEngine::max_k;
            }
            const int* query(const std::vector<int>& group, int k, int always, std::string* message) override {
                return engine.query(group, k, always, message);
            }
            std::string description() const override {
                return "CUDA (linked)";
            }

        private:
            filo2_cuda::GroupKnnEngine engine;
        };
    }  // namespace

    std::unique_ptr<GroupKnnBackend> make_gpu_knn_backend(const std::vector<double>& xs, const std::vector<double>& ys,
                                                          std::string* message) {
        auto backend = std::make_unique<LinkedBackend>();
        if (!backend->init(xs, ys, message)) return nullptr;
        return backend;
    }

}  // namespace cobra

#else  // Run-time loading of the filo2_cuda shared library.

    #ifdef _WIN32
        #ifndef NOMINMAX
            #define NOMINMAX
        #endif
        #include <windows.h>
    #else
        #include <dlfcn.h>
    #endif

namespace cobra {

    namespace {

        using VersionFn = int (*)();
        using CreateFn = void* (*)(const double*, const double*, int, char*, int);
        using QueryFn = const int* (*)(void*, const int*, int, int, int, char*, int);
        using MaxKFn = int (*)();
        using DestroyFn = void (*)(void*);

        constexpr int kExpectedApiVersion = 1;  // FILO2_CUDA_API_VERSION in cuda/CudaGroupKnnApi.h

        class Library {
        public:
            explicit Library(const std::string& path) {
    #ifdef _WIN32
                handle = reinterpret_cast<void*>(LoadLibraryA(path.c_str()));
    #else
                handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    #endif
            }
            ~Library() {
                if (handle == nullptr) return;
    #ifdef _WIN32
                FreeLibrary(reinterpret_cast<HMODULE>(handle));
    #else
                dlclose(handle);
    #endif
            }
            Library(const Library&) = delete;
            Library& operator=(const Library&) = delete;

            bool loaded() const {
                return handle != nullptr;
            }
            template <typename Fn>
            Fn symbol(const char* name) const {
    #ifdef _WIN32
                return reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(handle), name)));
    #else
                return reinterpret_cast<Fn>(dlsym(handle, name));
    #endif
            }

        private:
            void* handle = nullptr;
        };

        std::string library_next_to_executable() {
    #ifdef _WIN32
            char buffer[4096];
            const DWORD length = GetModuleFileNameA(nullptr, buffer, sizeof(buffer));
            std::string path(buffer, length);
            const auto slash = path.find_last_of("\\/");
            return (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "filo2_cuda.dll";
    #else
            return "libfilo2_cuda.so";
    #endif
        }

        class LoadedBackend final : public GroupKnnBackend {
        public:
            explicit LoadedBackend(std::string path) : library_path(std::move(path)), library(library_path) { }
            ~LoadedBackend() override {
                if (engine != nullptr && destroy != nullptr) destroy(engine);
            }

            bool init(const std::vector<double>& xs, const std::vector<double>& ys, std::string* message) {
                if (!library.loaded()) {
                    if (message) *message = "cannot load " + library_path;
                    return false;
                }
                const auto version = library.symbol<VersionFn>("filo2_cuda_api_version");
                create = library.symbol<CreateFn>("filo2_cuda_group_knn_create");
                query_fn = library.symbol<QueryFn>("filo2_cuda_group_knn_query");
                const auto max_k_fn = library.symbol<MaxKFn>("filo2_cuda_group_knn_max_k");
                destroy = library.symbol<DestroyFn>("filo2_cuda_group_knn_destroy");
                if (!version || !create || !query_fn || !max_k_fn || !destroy || version() != kExpectedApiVersion) {
                    if (message) *message = library_path + " has an incompatible interface";
                    return false;
                }
                largest_k = max_k_fn();
                char error[512] = {0};
                engine = create(xs.data(), ys.data(), static_cast<int>(xs.size()), error, sizeof(error));
                if (engine == nullptr) {
                    if (message) *message = error;
                    return false;
                }
                return true;
            }
            int max_k() const override {
                return largest_k;
            }
            const int* query(const std::vector<int>& group, int k, int always, std::string* message) override {
                char error[512] = {0};
                const int* rows = query_fn(engine, group.data(), static_cast<int>(group.size()), k, always, error, sizeof(error));
                if (rows == nullptr && message) *message = error;
                return rows;
            }
            std::string description() const override {
                return "CUDA (" + library_path + ")";
            }

        private:
            std::string library_path;
            Library library;
            CreateFn create = nullptr;
            QueryFn query_fn = nullptr;
            DestroyFn destroy = nullptr;
            void* engine = nullptr;
            int largest_k = 0;
        };

    }  // namespace

    std::unique_ptr<GroupKnnBackend> make_gpu_knn_backend(const std::vector<double>& xs, const std::vector<double>& ys,
                                                          std::string* message) {
        const char* env = std::getenv("FILO2_CUDA_LIBRARY");
        auto backend = std::make_unique<LoadedBackend>(env != nullptr && *env != '\0' ? std::string(env) : library_next_to_executable());
        if (!backend->init(xs, ys, message)) return nullptr;
        return backend;
    }

}  // namespace cobra

#endif
