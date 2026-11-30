// =====================================================================================================================
// cudacvrp.cu - parallel, GPU-assisted heuristic for very large Capacitated Vehicle Routing Problems (CVRP)
// =====================================================================================================================
//
// GENERATED FILE: produced by tools/amalgamate.py from the sources of this repository (one file, same code).
//
// What it does
// ------------
//   An extension of FILO2 (Accorsi & Vigo, "Routing one million customers in a handful of minutes", Computers &
//   Operations Research 164, 2024), which is distributed under the GNU GPL v3; so is this file.
//
//   1. Regional Clarke & Wright: customers are split into compact regions; the savings algorithm runs in every region
//      in parallel (CPU threads) with in-region nearest neighbors computed on the GPU.
//   2. Decomposed RouteMin: FILO2's route-minimization heuristic runs on compact groups of routes in parallel.
//   3. Decomposed CoreOpt, in rounds until the time limit: the routes are partitioned into compact groups (rotated
//      recursive bisection of route centroids, new borders every round); every group is optimized concurrently with
//      FILO2's core optimization (ruin & recreate + local search with 23 granular operators + simulated annealing),
//      with time slices proportional to the group size; the best routes of every group are written back.
//   4. GPU neighbor engine (section "cuda/CudaGroupKnn.cu"): for all customers at once, the k nearest neighbors inside
//      their current group - per-group grids built on the device, CUB radix sort, register-resident top-k. In
//      time-limited runs the query overlaps with the CPU work.
//
// Build (CUDA toolkit; on Windows from an "x64 Native Tools" prompt):
//   nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/O2 /openmp /Zc:preprocessor" cudacvrp.cu -o cudacvrp.exe   (Windows)
//   nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "-O3 -march=native -fopenmp" cudacvrp.cu -o cudacvrp          (Linux)
//   (replace sm_89 by your GPU's architecture; or use the CMake target `cudacvrp`)
//
// Run:
//   cudacvrp INSTANCE.vrp --time-limit 60 [--threads N] [--seed N] [--gpu 0|1] [--outpath DIR]      (--help: all options)
//
// Contents (in order)
// -------------------
//    1. main.cpp
//    2. Parameters.hpp
//    3. base/PrettyPrinter.hpp
//    4. base/Timer.hpp
//    5. base/Welford.hpp
//    6. instance/Instance.hpp
//    7. base/NonCopyable.hpp
//    8. instance/InstanceData.hpp
//    9. instance/Parser.hpp
//   10. localsearch/LocalSearch.hpp
//   11. movegen/MoveGenerators.hpp
//   12. base/BinaryHeap.hpp
//   13. base/functor.hpp
//   14. base/Flat2DVector.hpp
//   15. base/SparseIntSet.hpp
//   16. base/VectorView.hpp
//   17. solution/Solution.hpp
//   18. base/FixedSizeValueStack.hpp
//   19. base/LRUCache.hpp
//   20. base/macro.hpp
//   21. localsearch/AbstractOperator.hpp
//   22. localsearch/EjectionChain.hpp
//   23. base/BitMatrix.hpp
//   24. base/SmallFlatSet.hpp
//   25. base/SmallFlatMap.hpp
//   26. localsearch/OneOneExchange.hpp
//   27. localsearch/OneZeroExchange.hpp
//   28. localsearch/RevThreeOneExchange.hpp
//   29. localsearch/RevThreeThreeExchange.hpp
//   30. localsearch/RevThreeTwoExchange.hpp
//   31. localsearch/RevThreeZeroExchange.hpp
//   32. localsearch/RevTwoOneExchange.hpp
//   33. localsearch/RevTwoTwoExchange.hpp
//   34. localsearch/RevTwoZeroExchange.hpp
//   35. localsearch/SplitExchange.hpp
//   36. localsearch/TailsExchange.hpp
//   37. localsearch/ThreeOneExchange.hpp
//   38. localsearch/ThreeThreeExchange.hpp
//   39. localsearch/ThreeTwoExchange.hpp
//   40. localsearch/ThreeZeroExchange.hpp
//   41. localsearch/TwoOneExchange.hpp
//   42. localsearch/TwoOptExchange.hpp
//   43. localsearch/TwoTwoExchange.hpp
//   44. localsearch/TwoZeroExchange.hpp
//   45. knn/GroupKnnBackend.hpp
//   46. opt/Decomposition.hpp
//   47. knn/PointGrid.hpp
//   48. opt/CoreOpt.hpp
//   49. opt/RuinAndRecreate.hpp
//   50. opt/bpp.hpp
//   51. opt/routemin.hpp
//   52. opt/SimulatedAnnealing.hpp
//   53. solution/savings.hpp
//   54. cuda/GpuSisr.hpp
//   55. instance/Instance.cpp
//   56. base/KDTree.hpp
//   57. cuda/CudaGridKnn.hpp
//   58. cuda/CudaMemoryPlan.hpp
//   59. instance/Parser.cpp
//   60. solution/Solution.cpp
//   61. base/KDTree.cpp
//   62. knn/GridKnn.cpp
//   63. knn/GridKnn.hpp
//   64. knn/GroupKnnBackend.cpp
//   65. cuda/CudaGroupKnn.hpp
//   66. cuda/CudaGridKnn.cu
//   67. cuda/CudaGroupKnn.cu
//   68. cuda/GpuSisr.cu
// =====================================================================================================================

#define FILO2_USE_CUDA 1
#ifndef VERBOSE
    #define VERBOSE
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
    #define _CRT_SECURE_NO_WARNINGS
#endif


// =====================================================================================================================
// main.cpp
// =====================================================================================================================
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>


// =====================================================================================================================
// Parameters.hpp
// =====================================================================================================================
#ifndef _FILO2_PARAMETERS_HPP_
#define _FILO2_PARAMETERS_HPP_

#include <filesystem>
#include <iostream>
#include <string>

// Default parameters.
#define DEFAULT_OUTPATH ("./")
#define DEFAULT_SOLUTION_CACHE_HISTORY (50)
#define DEFAULT_CW_LAMBDA (1.0)
#define DEFAULT_NEIGHBORS_NUM (1500)
#define DEFAULT_CW_NEIGHBORS (100)
#define DEFAULT_ROUTEMIN_ITERATIONS (1000)
#ifdef TIMELIMIT
    #define DEFAULT_OPTIMIZATION_SECONDS (100)
#else
    #define DEFAULT_COREOPT_ITERATIONS (100000)
#endif
#define DEFAULT_SPARSIFICATION_RULE1_NEIGHBORS (25)
#define DEFAULT_SPARSIFICATION_FACTOR (0.25)
#define DEFAULT_SPARSIFICATION_MULTIPLIER (0.50)
#define DEFAULT_SHAKING_LB_FACTOR (0.375)
#define DEFAULT_SHAKING_UB_FACTOR (0.85)
#define DEFAULT_TOLERANCE (0.01)
#define DEFAULT_SEED (0)
#define DEFAULT_SA_INIT_FACTOR (0.1)
#define DEFAULT_SA_FINAL_FACTOR (0.01)
#define DEFAULT_DECOMP (1)
#define DEFAULT_THREADS (0)
#define DEFAULT_DECOMP_SIZE (0)
#define DEFAULT_DECOMP_ROUNDS (0)
#define DEFAULT_DECOMP_ROUTEMIN (8)
#define DEFAULT_TIME_LIMIT (0.0)
#define DEFAULT_GPU (1)
#define DEFAULT_GPU_SHARE (0.35)
#define DEFAULT_ROUTEMIN_SHARE (0.30)
#define DEFAULT_GPU_TEMPERATURE (0.05)
#define DEFAULT_REPLICAS (0)

// Tokens.
#define TOKEN_OUTPATH ("--outpath")
#define TOKEN_TOLERANCE ("--tolerance")
#define TOKEN_NEIGHBORS_NUM ("--neighbors-num")
#define TOKEN_SPARSIFICATION_RULE1_NEIGHBORS ("--granular-neighbors")
#define TOKEN_SOLUTION_CACHE_HISTORY ("--cache")
#define TOKEN_ROUTEMIN_ITERATIONS ("--routemin-iterations")
#ifdef TIMELIMIT
    #define TOKEN_OPTIMIZATION_SECONDS ("--optimization-seconds")
#else
    #define TOKEN_COREOPT_ITERATIONS ("--coreopt-iterations")
#endif
#define TOKEN_SPARSIFICATION_FACTOR ("--granular-gamma-base")
#define TOKEN_SPARSIFICATION_MULTIPLIER ("--granular-delta")
#define TOKEN_SHAKING_LB_FACTOR ("--shaking-lower-bound")
#define TOKEN_SHAKING_UB_FACTOR ("--shaking-upper-bound")
#define TOKEN_SEED ("--seed")
#define TOKEN_HELP ("--help")
#define TOKEN_SA_INIT_FACTOR ("--sa-initial-factor")
#define TOKEN_SA_FINAL_FACTOR ("--sa-final-factor")
// Parallel decomposed CoreOpt (see opt/Decomposition.hpp). --decomp 0 runs the original sequential CoreOpt.
#define TOKEN_DECOMP ("--decomp")
#define TOKEN_THREADS ("--threads")
#define TOKEN_DECOMP_SIZE ("--decomp-size")
#define TOKEN_DECOMP_ROUNDS ("--decomp-rounds")
#define TOKEN_DECOMP_ROUTEMIN ("--decomp-routemin")
// Wall-clock limit in seconds for the whole run (decomposed mode); overrides --coreopt-iterations.
#define TOKEN_TIME_LIMIT ("--time-limit")
// Use the GPU (CUDA builds) for the k-NN queries of the decomposed pipeline (1) or the CPU grids only (0).
#define TOKEN_GPU ("--gpu")
// Share of the customers optimized by the GPU SISR in every CoreOpt round (CUDA builds; 0 = CPU only).
#define TOKEN_GPU_SHARE ("--gpu-share")
// Share of the time limit available to the (decomposed) RouteMin phase.
#define TOKEN_ROUTEMIN_SHARE ("--routemin-share")
// Initial temperature of the GPU SISR relative to the mean arc cost.
#define TOKEN_GPU_TEMPERATURE ("--gpu-temperature")
// Independent CoreOpt replicas per sub-problem (0 = automatic: threads / sub-problems).
#define TOKEN_REPLICAS ("--replicas")


class Parameters {

public:
    explicit Parameters(int argc, char* argv[]) {

        if (argc == 1) {
            std::cout << "Missing input instance. Try --help.\n\n";
            exit(EXIT_FAILURE);
        }

        if (std::string(argv[1]) == TOKEN_HELP) {
            print_help();
            exit(EXIT_SUCCESS);
        }

        instance_path = std::string(argv[1]);

        for (auto n = 2; n < argc; n += 2) {

            auto token = std::string(argv[n]);

            if (n + 1 >= argc) {
                std::cout << "Missing value for '" << token << "'.\n\n";
                exit(EXIT_FAILURE);
            }
            auto value = std::string(argv[n + 1]);

            set(token, value);
        }
    }

    inline int get_solution_cache_size() const {
        return solution_cache_history;
    }
    inline double get_cw_lambda() const {
        return cw_lambda;
    }
    inline int get_cw_neighbors() const {
        return cw_neighbors;
    }
    inline int get_routemin_iterations() const {
        return routemin_iterations;
    }
#ifdef TIMELIMIT
    inline int get_optimization_seconds() const {
        return optimization_seconds;
    }
#else
    inline int get_coreopt_iterations() const {
        return coreopt_iterations;
    }
#endif
    inline int get_sparsification_rule_neighbors() const {
        return sparsification_rule_neighbors;
    }
    inline double get_gamma_base() const {
        return gamma_base;
    }
    inline double get_delta() const {
        return delta;
    }
    inline double get_shaking_lb_factor() const {
        return shaking_lb_factor;
    }
    inline double get_shaking_ub_factor() const {
        return shaking_ub_factor;
    }
    inline double get_tolerance() const {
        return tolerance;
    }
    inline std::string get_instance_path() const {
        return instance_path;
    }
    inline std::string get_outpath() const {
        return outpath;
    }
    inline int get_seed() const {
        return seed;
    }
    inline auto get_sa_initial_factor() const {
        return sa_initial_factor;
    }
    inline auto get_sa_final_factor() const {
        return sa_final_factor;
    }

    inline int get_neighbors_num() const {
        return neighbors_num;
    }
    inline bool get_decomp() const {
        return decomp != 0;
    }
    inline int get_threads() const {
        return threads;
    }
    inline int get_decomp_size() const {
        return decomp_size;
    }
    inline int get_decomp_rounds() const {
        return decomp_rounds;
    }
    inline double get_time_limit() const {
        return time_limit;
    }
    inline bool get_gpu() const {
        return gpu != 0;
    }
    inline int get_replicas() const {
        return replicas;
    }
    inline double get_gpu_share() const {
        return gpu_share;
    }
    inline double get_gpu_temperature() const {
        return gpu_temperature;
    }
    inline double get_routemin_share() const {
        return routemin_share;
    }
    // Maximum number of decomposed ROUTEMIN passes (0 = original sequential ROUTEMIN).
    inline int get_decomp_routemin() const {
        return decomp_routemin;
    }

    static void print_help() {
        std::cout << "Usage: filo2 INSTANCE.vrp [options]\n\n"
                     "Main options\n"
                     "  --time-limit S          wall-clock limit for the whole run in seconds (decomposed mode); replaces\n"
                     "                          --coreopt-iterations\n"
                     "  --threads T             worker threads (default: all hardware threads)\n"
                     "  --gpu 0|1               GPU k-NN engine and GPU SISR in CUDA builds (default 1)\n"
                     "  --gpu-share F           share of the customers given to the GPU SISR in every CoreOpt round\n"
                     "                          (default 0.35; 0 = CPU only)\n"
                     "  --gpu-temperature F     initial GPU SISR temperature / mean arc cost (default 0.05)\n"
                     "  --routemin-share F      share of the time limit for RouteMin (default 0.30)\n"
                     "  --seed N                random seed (default 0)\n"
                     "  --outpath DIR           output directory (default ./)\n"
#ifndef TIMELIMIT
                     "  --coreopt-iterations N  global-equivalent CoreOpt iterations when no time limit is given (default 100000)\n"
#endif
                     "\nDecomposition (parallel pipeline)\n"
                     "  --decomp 0|1            1: regional Clarke & Wright + decomposed RouteMin + decomposed CoreOpt (default);\n"
                     "                          0: original sequential FILO2 pipeline\n"
                     "  --decomp-size N         customers per sub-problem (0 = automatic)\n"
                     "  --decomp-rounds N       CoreOpt rounds in iteration mode (0 = automatic)\n"
                     "  --decomp-routemin N     max decomposed RouteMin passes (0 = original sequential RouteMin)\n"
                     "  --replicas N            independent CoreOpt replicas per sub-problem (0 = automatic: threads /\n"
                     "                          sub-problems); in iteration mode results do not depend on --threads for a\n"
                     "                          fixed --replicas\n"
                     "\nFILO2 parameters\n"
                     "  --neighbors-num N, --granular-neighbors N, --cache N, --routemin-iterations N,\n"
                     "  --granular-gamma-base X, --granular-delta X, --shaking-lower-bound X, --shaking-upper-bound X,\n"
                     "  --tolerance X, --sa-initial-factor X, --sa-final-factor X (see Parameters.hpp for defaults)\n";
    }

    void set(const std::string& key, const std::string& value) {

        if (key == TOKEN_OUTPATH) {
            outpath = value;
            if (outpath.back() != std::filesystem::path::preferred_separator) {
                outpath += std::filesystem::path::preferred_separator;
            }
        } else if (key == TOKEN_TOLERANCE) {
            tolerance = std::stof(value);
        } else if (key == TOKEN_SPARSIFICATION_RULE1_NEIGHBORS) {
            sparsification_rule_neighbors = std::stoi(value);
        } else if (key == TOKEN_SOLUTION_CACHE_HISTORY) {
            solution_cache_history = std::stoi(value);
        } else if (key == TOKEN_ROUTEMIN_ITERATIONS) {
            routemin_iterations = std::stoi(value);
#ifdef TIMELIMIT
        } else if (key == TOKEN_OPTIMIZATION_SECONDS) {
            optimization_seconds = std::stoi(value);
#else
        } else if (key == TOKEN_COREOPT_ITERATIONS) {
            coreopt_iterations = std::stoi(value);
#endif
        } else if (key == TOKEN_SPARSIFICATION_FACTOR) {
            gamma_base = std::stof(value);
        } else if (key == TOKEN_SPARSIFICATION_MULTIPLIER) {
            delta = std::stof(value);
        } else if (key == TOKEN_SHAKING_LB_FACTOR) {
            shaking_lb_factor = std::stof(value);
        } else if (key == TOKEN_SHAKING_UB_FACTOR) {
            shaking_ub_factor = std::stof(value);
        } else if (key == TOKEN_SEED) {
            seed = std::stoi(value);
        } else if (key == TOKEN_SA_INIT_FACTOR) {
            sa_initial_factor = std::stof(value);
        } else if (key == TOKEN_SA_FINAL_FACTOR) {
            sa_final_factor = std::stof(value);
        } else if (key == TOKEN_NEIGHBORS_NUM) {
            neighbors_num = std::stoi(value);
        } else if (key == TOKEN_DECOMP) {
            decomp = std::stoi(value);
        } else if (key == TOKEN_THREADS) {
            threads = std::stoi(value);
        } else if (key == TOKEN_DECOMP_SIZE) {
            decomp_size = std::stoi(value);
        } else if (key == TOKEN_DECOMP_ROUNDS) {
            decomp_rounds = std::stoi(value);
        } else if (key == TOKEN_DECOMP_ROUTEMIN) {
            decomp_routemin = std::stoi(value);
        } else if (key == TOKEN_TIME_LIMIT) {
            time_limit = std::stod(value);
        } else if (key == TOKEN_GPU) {
            gpu = std::stoi(value);
        } else if (key == TOKEN_GPU_SHARE) {
            gpu_share = std::stod(value);
        } else if (key == TOKEN_ROUTEMIN_SHARE) {
            routemin_share = std::stod(value);
        } else if (key == TOKEN_GPU_TEMPERATURE) {
            gpu_temperature = std::stod(value);
        } else if (key == TOKEN_REPLICAS) {
            replicas = std::stoi(value);
        } else {
            std::cout << "Error: unknown argument '" << key << "'. Try --help for more information.\n";
            exit(EXIT_SUCCESS);
        }
    }

private:
    std::string instance_path;
    std::string outpath = DEFAULT_OUTPATH;
    double tolerance = DEFAULT_TOLERANCE;
    int solution_cache_history = DEFAULT_SOLUTION_CACHE_HISTORY;
    double cw_lambda = DEFAULT_CW_LAMBDA;
    int cw_neighbors = DEFAULT_CW_NEIGHBORS;
    int routemin_iterations = DEFAULT_ROUTEMIN_ITERATIONS;
#ifdef TIMELIMIT
    int optimization_seconds = DEFAULT_OPTIMIZATION_SECONDS;
#else
    int coreopt_iterations = DEFAULT_COREOPT_ITERATIONS;
#endif
    int sparsification_rule_neighbors = DEFAULT_SPARSIFICATION_RULE1_NEIGHBORS;
    double gamma_base = DEFAULT_SPARSIFICATION_FACTOR;
    double delta = DEFAULT_SPARSIFICATION_MULTIPLIER;
    double shaking_lb_factor = DEFAULT_SHAKING_LB_FACTOR;
    double shaking_ub_factor = DEFAULT_SHAKING_UB_FACTOR;
    int seed = DEFAULT_SEED;
    double sa_initial_factor = DEFAULT_SA_INIT_FACTOR;
    double sa_final_factor = DEFAULT_SA_FINAL_FACTOR;
    int neighbors_num = DEFAULT_NEIGHBORS_NUM;
    int decomp = DEFAULT_DECOMP;
    int threads = DEFAULT_THREADS;
    int decomp_size = DEFAULT_DECOMP_SIZE;
    int decomp_rounds = DEFAULT_DECOMP_ROUNDS;
    int decomp_routemin = DEFAULT_DECOMP_ROUTEMIN;
    double time_limit = DEFAULT_TIME_LIMIT;
    int gpu = DEFAULT_GPU;
    int replicas = DEFAULT_REPLICAS;
    double gpu_share = DEFAULT_GPU_SHARE;
    double gpu_temperature = DEFAULT_GPU_TEMPERATURE;
    double routemin_share = DEFAULT_ROUTEMIN_SHARE;
};


#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// base/PrettyPrinter.hpp
// =====================================================================================================================
#ifndef _FILO2_PRETTYPRINTER_HPP_
#define _FILO2_PRETTYPRINTER_HPP_

#include <string>
#include <vector>

namespace cobra {

    class PrettyPrinter {

    public:
        class Field {
        public:
            enum Type { INTEGER, REAL, STRING };
            Field(std::string name_, Type type_ = Type::REAL, int max_width_ = 8, std::string sep_ = "\t", int precision_ = 2)
                : name(std::move(name_)), type(type_), max_width(max_width_), sep(std::move(sep_)), precision(precision_){};
            const std::string& get_name() const {
                return name;
            }
            const Type& get_type() const {
                return type;
            }
            int get_max_width() const {
                return max_width;
            }
            const std::string& get_separator() const {
                return sep;
            }
            int get_precision() const {
                return precision;
            }

        private:
            std::string name;
            Type type;
            int max_width;
            std::string sep;
            int precision;
        };

        explicit PrettyPrinter(std::vector<Field> args_) : args(std::move(args_)) { }

        template <typename T, typename... Values>
        void print(T t, Values... values) {  // recursive variadic function

            if (!header_count) {
                header_count = max_header_count;

                std::cout << "\n";

                std::cout << "\033[1m";

                for (auto header : args) {
                    std::cout << " ";
                    std::cout << std::fixed;
                    std::cout << std::setw(header.get_max_width());
                    std::cout << header.get_name();
                    std::cout << std::setprecision(10);
                    std::cout << std::defaultfloat;
                    std::cout << " ";
                    std::cout << header.get_separator();
                }

                std::cout << "\033[0m";

                std::cout << "\n";

                for (auto header : args) {
                    for (auto n = 0; n < header.get_max_width() + 2; n++) {
                        std::cout << " ";
                    }
                    std::cout << header.get_separator();
                }
                std::cout << "\n";
            }
            header_count--;

            if (style != NONE) {
                std::cout << "\033[" + std::to_string(style) + "m";
            }

            print_impl(0, t, values...);

            if (style != NONE) {
                std::cout << "\033[0m";
            }

            std::cout << "\n";
        }

        void notify(const std::string& message) {
            std::cout << "\n";

            if (style != NONE) {
                std::cout << "\033[" + std::to_string(style) + "m";
            }

            std::cout << message << "\n";

            if (style != NONE) {
                std::cout << "\033[0m";
            }

            std::cout << "\n";
        }

        enum Style {
            NONE = 0,
            FOREGROUND_BLACK = 30,
            FOREGROUND_RED,
            FOREGROUND_GREEN,
            FOREGROUND_YELLOW,
            FOREGROUND_BLUE,
            FOREGROUND_MAGENTA,
            FOREGROUND_CYAN,
            FOREGROUND_WHITE,
            BACKGROUND_BLACK = 40,
            BACKGROUND_RED,
            BACKGROUND_GREEN,
            BACKGROUND_YELLOW,
            BACKGROUND_BLUE,
            BACKGROUND_MAGENTA,
            BACKGROUND_CYAN,
            BACKGROUND_WHITE
        };

        void set_style(Style style_) {
            this->style = style_;
        }

        void unset_style() {
            this->style = NONE;
        }

    private:
        template <typename T>
        void just_print(T value, Field& header) {
            std::cout << " ";
            std::cout << std::fixed;
            std::cout << std::setprecision(header.get_precision());
            std::cout << std::setw(header.get_max_width());
            switch (header.get_type()) {
            case Field::INTEGER:
                std::cout << static_cast<long>(value);
                break;
            case Field::REAL:
                std::cout << static_cast<double>(value);
                break;
            case Field::STRING:
                std::cout << value;
                break;
            }
            std::cout << " ";
            std::cout << std::setprecision(10);
            std::cout << std::defaultfloat;
        }

        template <typename T>
        void print_impl(int n, T value) {

            if (static_cast<unsigned>(n) == args.size()) {
                std::cout << "Values do not correspond to headers\n";
                return;
            }

            just_print(value, args[n]);
        }

        template <typename T, typename... Values>
        void print_impl(int n, T value, Values... values)  // recursive variadic function
        {

            if (static_cast<unsigned>(n) == args.size()) {
                std::cout << "Values do not correspond to headers\n";
                return;
            }

            just_print(value, args[n]);
            std::cout << args[n].get_separator();

            print_impl(n + 1, values...);
        }

        std::vector<Field> args;
        int max_header_count = 15;
        int header_count = 0;
        Style style = NONE;
    };

}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// base/Timer.hpp
// =====================================================================================================================
#ifndef _FILO2_TIMER_HPP_
#define _FILO2_TIMER_HPP_

#include <chrono>

namespace cobra {
    class Timer {
    public:
        Timer() {
            reset();
        }

        template <typename Units = typename std::chrono::high_resolution_clock::duration>
        unsigned long elapsed_time() const {
            auto counted_time = std::chrono::duration_cast<Units>(std::chrono::high_resolution_clock::now() - start_point).count();
            return static_cast<unsigned long>(counted_time);
        }

        void reset() {
            start_point = std::chrono::high_resolution_clock::now();
        }

    private:
        std::chrono::high_resolution_clock::time_point start_point;
    };
}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// base/Welford.hpp
// =====================================================================================================================
#ifndef _FILO2_WELFORD_HPP_
#define _FILO2_WELFORD_HPP_

namespace cobra {

    // https://gist.github.com/alexalemi/2151722
    class Welford {

    public:
        Welford() = default;

        Welford(const Welford& other) {
            k = other.k;
            mean = other.mean;
        }

        Welford& operator=(const Welford& other) = default;

        void update(double x) {
            ++k;
            const auto new_mean = mean + (x - mean) * 1.0 / static_cast<double>(k);
            mean = new_mean;
        }

        double get_mean() const {
            return mean;
        }

        void reset() {
            k = 0;
            mean = 0.0;
        }

    private:
        unsigned long k = 0;
        double mean = 0.0;
    };

}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// instance/Instance.hpp
// =====================================================================================================================
#ifndef _FILO2_INSTANCE_HPP_
#define _FILO2_INSTANCE_HPP_

#include <cassert>
#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <vector>


// =====================================================================================================================
// base/NonCopyable.hpp
// =====================================================================================================================
#ifndef _FILO2_NONCOPYABLE_HPP_
#define _FILO2_NONCOPYABLE_HPP_

namespace cobra {

    // Non-copyable mixin inspired by https://en.wikibooks.org/wiki/More_C%2B%2B_Idioms/Non-copyable_Mixin.
    template <class T>
    class NonCopyable {
    public:
        NonCopyable(const NonCopyable&) = delete;
        NonCopyable(NonCopyable&&) noexcept = default;
        NonCopyable& operator=(const NonCopyable&) = delete;
        NonCopyable& operator=(NonCopyable&&) noexcept = delete;
        T& operator=(const T&) = delete;
        T& operator=(T&&) noexcept = delete;

    protected:
        NonCopyable() = default;
        ~NonCopyable() = default;  /// Protected non-virtual destructor
    };

}  // namespace cobra

#endif
// ---- (continuing instance/Instance.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// instance/InstanceData.hpp
// =====================================================================================================================
#ifndef _FILO2_INSTANCEDATA_HPP_
#define _FILO2_INSTANCEDATA_HPP_

#include <vector>


namespace cobra {

    // All data defining a CVRP instance.
    // For coordinates and demand, the depot is assumed to be in the 0-th position.
    struct InstanceData {
        InstanceData() = default;
        InstanceData(const InstanceData&) = default;
        InstanceData& operator=(const InstanceData&) = default;
        InstanceData(InstanceData&&) noexcept = default;
        InstanceData& operator=(InstanceData&&) noexcept = default;

        // Maximum vehicle capacity.
        int vehicle_capacity = 0;
        // Vertices x coordinates.
        std::vector<double> xcoords;
        // Vertices y coordinates.
        std::vector<double> ycoords;
        // Vertices demands.
        std::vector<int> demands;
    };

}  // namespace cobra

#endif
// ---- (continuing instance/Instance.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// instance/Parser.hpp
// =====================================================================================================================
#ifndef _FILO2_PARSER_HPP_
#define _FILO2_PARSER_HPP_

#include <optional>
#include <string>


namespace cobra {

    // Very simple TSPLIB-like parser specialized to parse X-like instances.
    class Parser : private NonCopyable<Parser> {
    public:
        using Data = InstanceData;

        Parser(const std::string& filepath);

        // Parses the instance and returns the parsed data if successful, nullopt otherwise.
        std::optional<InstanceData> Parse();

    private:
        // Instance file path.
        const std::string filepath;
    };

}  // namespace cobra

#endif
// ---- (continuing instance/Instance.hpp) ------------------------------------------------------------------------

namespace cobra {
    namespace {
        inline double fastround(double value) {
            return static_cast<int>(value + 0.5);
        }
    }  // namespace

    // Manages a CVRP instance by providing a set of methods to query its properties.
    class Instance : private NonCopyable<Instance> {
    public:
        // Returns an optional containing a properly built instance if the parsing of the input file completes correctly, nullopt otherwise.
        // The parameter `num_neighbors` specifies the number of neighbors that are precomputed for each vertice. These neighbors are then
        // accessibly by using the `get_neighbors_of` method.
        static std::optional<Instance> make(const std::string& filepath, int num_neighbors, int threads_num = 1,
                                            const std::vector<std::vector<int>>& neighbors_ = std::vector<std::vector<int>>());

        // Creates an instance from the given instance data.
        static Instance make(const InstanceData& data, int num_neighbors, int threads_num = 1,
                             const std::vector<std::vector<int>>& neighbors_ = std::vector<std::vector<int>>());
        static Instance make(InstanceData&& data, int num_neighbors, int threads_num = 1,
                             const std::vector<std::vector<int>>& neighbors_ = std::vector<std::vector<int>>());

        // Creates an instance whose neighbor lists are supplied by the caller and moved in (no copy, no k-NN search).
        // Each list must be non-empty, sorted by increasing cost and start with the vertex itself. Used to build the
        // sub-instances of the spatial decomposition.
        static Instance make_with_neighbors(InstanceData&& data, std::vector<std::vector<int>>&& neighbors_);

        // Returns the instance size.
        inline int get_vertices_num() const {
            return demands.size();
        }

        // Returns the depot's index.
        inline int get_depot() const {
            return 0;
        }

        // Returns the vehicle capacity.
        inline int get_vehicle_capacity() const {
            return vehicle_capacity;
        };

        // Returns the number of customers.
        inline int get_customers_num() const {
            return get_vertices_num() - 1;
        };

        // Returns the index of the first customer.
        inline int get_customers_begin() const {
            return 1;
        }

        // Returns the index after the last customer.
        inline int get_customers_end() const {
            return get_vertices_num();
        }

        // Returns the index of the first vertex.
        inline int get_vertices_begin() const {
            return get_depot();
        }

        // Returns the index after the last vertex.
        inline int get_vertices_end() const {
            return get_customers_end();
        }

        // Returns the cost of arc (i, j).
        inline double get_cost(int i, int j) const {
            assert(i >= get_vertices_begin() && i < get_vertices_end());
            assert(j >= get_vertices_begin() && j < get_vertices_end());

            if (i == get_depot()) return depot_costs[j];
            if (j == get_depot()) return depot_costs[i];

            const double sqrt = std::sqrt((xcoords[i] - xcoords[j]) * (xcoords[i] - xcoords[j]) +
                                          (ycoords[i] - ycoords[j]) * (ycoords[i] - ycoords[j]));
            assert(static_cast<int>(std::round(sqrt)) == static_cast<int>(fastround(sqrt)));

            return fastround(sqrt);
        }

        inline double get_cost_to_depot(int i) const {
            assert(i >= get_vertices_begin() && i < get_vertices_end());
            return depot_costs[i];
        }

        // Returns the demand of vertex `i`. The demand is 0 for the depot.
        inline int get_demand(int i) const {
            return demands[i];
        };

        // Returns the x coordinate of vertex `i`.
        inline double get_x_coordinate(int i) const {
            return xcoords[i];
        };

        // Returns the y coordinate of vertex `i`.
        inline double get_y_coordinate(int i) const {
            return ycoords[i];
        };

        // Returns an array of vertices sorted according to increasing cost from `i`. This array always includes `i` in the first
        // position. The total number of elements in the array is defined by the `num_neighbors` parameter in the `Instance` constructor.
        inline const std::vector<int>& get_neighbors_of(int i) const {
            if (lazy_neighbors && !neighbors_ready[i]) {
                materialize_neighbors(i);
            }
            return neighbors[i];
        };

        // Returns a prefix of `get_neighbors_of(i)` that is long enough for the granular move generators (at least
        // min(k + 1, n) entries, where k is the granularity the instance was prepared for). For ordinary instances this is the
        // full list; for lazily built sub-instances it avoids materializing the long lists.
        inline const std::vector<int>& get_granular_neighbors_of(int i) const {
            return lazy_neighbors ? granular_neighbors[i] : neighbors[i];
        }

        // Fills `out` with the full neighbor list of vertex `i` (same contract as get_neighbors_of).
        using NeighborProvider = std::function<void(int, std::vector<int>&)>;

        // Creates an instance whose long neighbor lists are produced on first access by `provider` (single-threaded use only),
        // while the short `granular` lists used by the move generators are given eagerly. Used by the spatial decomposition, where
        // ruin & recreate only ever touches a fraction of the vertices of a sub-problem.
        static Instance make_lazy(InstanceData&& data, std::vector<std::vector<int>>&& granular, NeighborProvider provider);

    private:
        Instance(InstanceData data, int neighbors_num, int threads_num = 1,
                 const std::vector<std::vector<int>>& neighbors_ = std::vector<std::vector<int>>());

        struct ProvidedNeighborsTag { };
        Instance(InstanceData&& data, std::vector<std::vector<int>>&& neighbors_, ProvidedNeighborsTag);

        // Maximum vehicle capacity.
        int vehicle_capacity;

        // Vertices x coordinates.
        std::vector<double> xcoords;

        // Vertices y coordinates.
        std::vector<double> ycoords;

        // Vertices demands.
        std::vector<int> demands;

        // Rounded depot-to-vertex costs.
        std::vector<double> depot_costs;

        // Neighbors for each vertex (filled on demand when `lazy_neighbors` is set).
        mutable std::vector<std::vector<int>> neighbors;

        // Lazy mode (sub-instances of the decomposition only).
        bool lazy_neighbors = false;
        mutable std::vector<unsigned char> neighbors_ready;
        std::vector<std::vector<int>> granular_neighbors;
        NeighborProvider neighbor_provider;

        void materialize_neighbors(int i) const {
            neighbor_provider(i, neighbors[i]);
            neighbors_ready[i] = 1;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// localsearch/LocalSearch.hpp
// =====================================================================================================================
#ifndef _FILO2_LOCALSEARCH_HPP_
#define _FILO2_LOCALSEARCH_HPP_

#include <algorithm>
#include <cfloat>
#include <random>


// =====================================================================================================================
// movegen/MoveGenerators.hpp
// =====================================================================================================================
#ifndef _FILO2_MOVEGENERATORS_HPP_
#define _FILO2_MOVEGENERATORS_HPP_

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>


// =====================================================================================================================
// base/BinaryHeap.hpp
// =====================================================================================================================
#ifndef _FILO2_BINARYHEAP_HPP_
#define _FILO2_BINARYHEAP_HPP_

#include <cassert>
#include <iostream>
#include <vector>


// =====================================================================================================================
// base/functor.hpp
// =====================================================================================================================
#ifndef _FILO2_FUNCTOR_HPP_
#define _FILO2_FUNCTOR_HPP_

#include <type_traits>

namespace cobra {

    template <typename T>
    struct identity_functor {
        auto operator()(T x) {
            return x;
        }
    };

    template <typename T>
    struct twin_functor {
        static_assert(std::is_integral_v<T>);
        auto operator()(T x) {
            return x ^ 1;
        }
    };

    template <typename T>
    struct base_functor {
        static_assert(std::is_integral_v<T>);
        auto operator()(T x) {
            return x & (~1);
        }
    };

    template <typename T, typename fieldType, fieldType T::*field>
    struct base_access_field_functor {
        auto& operator()(T& t) {
            return t.*field;
        }
    };

    template <typename T, auto field>
    struct access_field_functor : base_access_field_functor<T, typename std::decay<decltype(std::declval<T>().*field)>::type, field> { };

}  // namespace cobra

#endif
// ---- (continuing base/BinaryHeap.hpp) --------------------------------------------------------------------------

#define LEFT(X) (2 * (X) + 1)
#define RIGHT(X) (2 * (X) + 2)
#define PARENT(X) (((X)-1) / 2)

namespace cobra {

    // Generic binary heap.
    template <typename T, class Cmp, class GetIdx, class SetIdx, class Updt, int unheaped = -1>
    class BinaryHeap {
    public:
        BinaryHeap() { }
        BinaryHeap(const BinaryHeap& bh) : heap(bh.heap) { }
        BinaryHeap(BinaryHeap&& bh) : heap(std::move(bh.heap)) { }

        // Resets the data structure.
        void reset() {
            for (auto& t : heap) {
                SetIdx()(t, unheaped);
            }
            heap.clear();
        }

        // Returns whether the heap is empty.
        bool empty() const {
            return heap.empty();
        }

        // Inserts an element.
        void insert(T elem) {
            const int hindex = heap.size();
            SetIdx()(elem, hindex);
            heap.emplace_back(elem);
            upsift(hindex);

            assert(is_heap());
        }

        // Returns the heap head.
        T get() {
            assert(!heap.empty());

            SetIdx()(heap[0], unheaped);
            auto elem = std::move(heap[0]);

            if (heap.size() == 1) {
                heap.pop_back();
                return elem;
            }

            SetIdx()(heap.back(), 0);
            heap[0] = std::move(heap.back());
            heap.pop_back();
            heapify(0);

            assert(is_heap());
            return elem;
        }

        // Removes a specific heaped entry given its heap index.
        void remove(int hindex) {

            if (hindex < static_cast<int>(heap.size()) - 1) {
                auto last = std::move(heap.back());
                heap.pop_back();
                replace(hindex, std::move(last));
            } else {
                SetIdx()(heap[hindex], unheaped);
                heap.pop_back();
            }

            assert(is_heap());
        }

        // Replaces the element at `hindex` with the given `elem`.
        void replace(int hindex, T elem) {
            assert(hindex >= 0 && hindex < static_cast<int>(heap.size()));

            const auto case3 = Cmp()(heap[hindex], elem);

            SetIdx()(heap[hindex], unheaped);
            SetIdx()(elem, hindex);
            heap[hindex] = elem;

            if (case3 > 0) {
                upsift(hindex);
            } else if (case3 < 0) {
                heapify(hindex);
            }

            assert(is_heap());
        }

        // Returns the number of heap elements.
        auto size() const {
            return heap.size();
        }

        // Returns the element at the given `hindex` without modifying the heap.
        T& spy(int hindex) {
            return heap[hindex];
        }

        template <typename... Args>
        void update(int hindex, Args&&... args) {
            assert(hindex >= 0 && hindex < static_cast<int>(heap.size()));

            const auto case3 = Updt()(heap[hindex], std::forward<Args>(args)...);

            if (case3 > 0) {
                upsift(hindex);
            } else if (case3 < 0) {
                heapify(hindex);
            }

            assert(is_heap());
        }

        // Implement to print out some info about the heap.
        virtual void dump() { }

    private:
        int inline min_lr(T& parent, int lindex, int rindex) {
            const int hsize = heap.size();
            auto smallest = lindex;
            if (rindex < hsize && Cmp()(heap[rindex], heap[lindex]) < 0) {
                smallest = rindex;
            }  // !! rindex < lindex always !!
            if (smallest < hsize && Cmp()(heap[smallest], parent) < 0) {
                return smallest;
            }
            return unheaped;
        }

        void heapify(int hindex) {

            auto smallest = min_lr(heap[hindex], LEFT(hindex), RIGHT(hindex));
            if (smallest == unheaped) {
                return;
            }

            auto elem = std::move(heap[hindex]);
            while (smallest != unheaped) {

                SetIdx()(heap[smallest], hindex);
                heap[hindex] = std::move(heap[smallest]);
                hindex = smallest;
                smallest = min_lr(elem, LEFT(hindex), RIGHT(hindex));
            }

            SetIdx()(elem, hindex);
            heap[hindex] = std::move(elem);
        }

        void upsift(int hindex) {

            if (hindex == 0) {
                return;
            }

            auto pindex = hindex;
            auto elem = std::move(heap[hindex]);
            while (hindex && Cmp()(elem, heap[pindex = PARENT(pindex)]) < 0) {

                SetIdx()(heap[pindex], hindex);
                heap[hindex] = std::move(heap[pindex]);
                hindex = pindex;
            }

            SetIdx()(elem, hindex);
            heap[hindex] = std::move(elem);
        }

        bool is_heap() {

            const int hsize = heap.size();
            for (int n = 0; n < hsize; ++n) {
                const auto& t = heap[n];
                if (auto idx = GetIdx()(t); idx != n) {
                    std::cout << "Heap index of element n is not n\n";
                    std::cout << idx << " " << n << "\n";
                    dump();
                    return false;
                }
            }

            for (int n = 0; n < hsize; ++n) {
                const auto lindex = LEFT(n);
                const auto rindex = RIGHT(n);
                if (lindex < hsize) {
                    if (Cmp()(heap[lindex], heap[n]) < 0) {
                        std::cout << "left: " << n << " > " << lindex << "\n";
                        dump();
                        return false;
                    }
                }
                if (rindex < hsize) {
                    if (Cmp()(heap[rindex], heap[n]) < 0) {
                        std::cout << "right: " << n << " > " << rindex << "\n";
                        dump();
                        return false;
                    }
                }
            }

            return true;
        }

        std::vector<T> heap;
    };

    template <typename N, auto field>
    struct CmpFieldPtr {
        auto operator()(N* r1, N* r2) {
            assert(r1 && r2);
            return access_field_functor<N, field>()(*r1) - access_field_functor<N, field>()(*r2);
        }
    };

    template <typename N, auto field>
    struct GetIdxFieldPtr {
        auto operator()(N* r1) {
            assert(r1);
            return access_field_functor<N, field>()(*r1);
        }
    };

    template <typename N, auto field>
    struct SetIdxFieldPtr {
        void operator()(N* r1, int idx) {
            assert(r1);
            access_field_functor<N, field>()(*r1) = idx;
        }
    };

    template <typename N, auto field>
    struct UpdtFieldPtr {
        auto operator()(N* r1, typename std::decay<decltype(std::declval<N>().*field)>::type val) {
            assert(r1);
            const auto res = access_field_functor<N, field>()(*r1) - val;
            access_field_functor<N, field>()(*r1) = val;
            return res;
        }
    };

    template <typename N, auto findex, auto fvalue>
    class BinaryHeapPtr
        : public BinaryHeap<N*, CmpFieldPtr<N, fvalue>, GetIdxFieldPtr<N, findex>, SetIdxFieldPtr<N, findex>, UpdtFieldPtr<N, fvalue>> { };

}  // namespace cobra

#endif
// ---- (continuing movegen/MoveGenerators.hpp) -------------------------------------------------------------------

// =====================================================================================================================
// base/Flat2DVector.hpp
// =====================================================================================================================
#ifndef _FILO2_FLAT2DVECTOR_HPP_
#define _FILO2_FLAT2DVECTOR_HPP_

#include <vector>

namespace cobra {

    template <typename T>
    class Flat2DVector {
    public:
        Flat2DVector() : rows(0), cols(0) { }

        inline void resize(size_t rows_, size_t cols_) {
            rows = rows_;
            cols = cols_;
            data.resize(rows * cols, 0);
        }

        inline void at(const int i, const int j, T value) {
            data[i * cols + j] = value;
        }

        inline T at(const int i, const int j) const {
            return data[i * cols + j];
        }

    private:
        std::vector<T> data;

        size_t rows;
        size_t cols;
    };

}  // namespace cobra

#endif
// ---- (continuing movegen/MoveGenerators.hpp) -------------------------------------------------------------------

// =====================================================================================================================
// base/SparseIntSet.hpp
// =====================================================================================================================
#ifndef _FILO2_SPARSEINTSET_HPP_
#define _FILO2_SPARSEINTSET_HPP_

#include <cassert>
#include <cmath>
#include <vector>

namespace cobra {

    class SparseIntSet {

    public:
        explicit SparseIntSet(unsigned int entries_num) {
            flags.resize(entries_num);
        }

        SparseIntSet(const SparseIntSet& other) {
            flags = other.flags;
        }

        SparseIntSet& operator=(const SparseIntSet& other) {
            flags = other.flags;
            return *this;
        }

        inline void insert(int value) {
            const auto already_here = contains(value);
            if (!already_here) {
                insert_without_checking_existance(value);
            }
        }

        inline void insert_without_checking_existance(int value) {
            assert(value < static_cast<int>(flags.size()));
            flags[value] = true;
            elements.push_back(value);
        }

        inline bool contains(int value) const {
            assert(value < static_cast<int>(flags.size()));
            return flags[value];
        }

        void clear() {
            for (auto value : elements) {
                assert(value < static_cast<int>(flags.size()));
                flags[value] = false;
            }
            elements.clear();
        }

        const std::vector<int>& get_elements() const {
            return elements;
        }

        unsigned int size() const {
            return elements.size();
        }

    private:
        std::vector<bool> flags;
        std::vector<int> elements;
    };

}  // namespace cobra

#endif
// ---- (continuing movegen/MoveGenerators.hpp) -------------------------------------------------------------------

// =====================================================================================================================
// base/VectorView.hpp
// =====================================================================================================================
#ifndef _FILO2_VECTORVIEW_HPP_
#define _FILO2_VECTORVIEW_HPP_



#include <iterator>
namespace cobra {

    // Apply a function to a random access range online, without modifying the underlying values.
    template <typename IterT, template <typename T> class OpTmpl>
    class VectorView {
        using UnaryOp = OpTmpl<typename std::iterator_traits<IterT>::value_type>;

        static_assert(std::is_same_v<typename std::iterator_traits<IterT>::iterator_category, std::random_access_iterator_tag>,
                      "The iterator type need to be a random_access_iterator or "
                      "a pointer.");

    public:
        class custom_const_iterator {
        public:
            custom_const_iterator(IterT _original) : original(_original){};

            inline auto operator*() {
                return UnaryOp()(*original);
            }

            inline auto operator++() {
                ++original;
                return *this;
            }

            inline auto operator->() {
                return original;
            }

            inline auto operator-(int x) const {
                return custom_const_iterator(original - x);
            }

            inline auto operator-(custom_const_iterator x) const {
                return original - x.original;
            }

            inline auto operator!=(custom_const_iterator x) {
                return x.original != original;
            }

            inline auto operator==(custom_const_iterator x) {
                return x.original == original;
            }

        private:
            IterT original;
        };

        VectorView(IterT _first, IterT _last) : first(_first), last(_last){};

        inline auto operator[](size_t index) const {
            return UnaryOp()(first[index]);
        }

        inline auto at(size_t index) const {
            return UnaryOp()(first[index]);
        }

        inline auto begin() const {
            return custom_const_iterator(first);
        }

        inline auto end() const {
            return custom_const_iterator(last);
        }

        inline auto size() const {
            return std::distance(first, last);
        }

    private:
        IterT first;
        IterT last;
    };
}  // namespace cobra

#endif
// ---- (continuing movegen/MoveGenerators.hpp) -------------------------------------------------------------------

namespace cobra {

    // Simple generator of incremental numbers.
    class TimestampGenerator : private NonCopyable<TimestampGenerator> {
    public:
        TimestampGenerator() = default;
        inline unsigned long get() {
            return value;
        }
        inline void increment() {
            ++value;
        }

    private:
        unsigned long value = 0;
    };

    // Class representing a move generator or static move descriptor.
    class MoveGenerator : private NonCopyable<MoveGenerator> {
    public:
        MoveGenerator(int i, int j) : i(i), j(j) { }

        inline auto get_first_vertex() const {
            return i;
        }
        inline auto get_second_vertex() const {
            return j;
        }
        inline auto get_delta() const {
            return delta;
        }
        inline auto set_delta(double value) {
            delta = value;
        }
        inline auto get_heap_index() const {
            return heap_index;
        }
        inline auto set_heap_index(int index) {
            heap_index = index;
        }
        inline bool is_computed_for_ejch() const {
            return computed_for_ejch;
        }
        inline void set_computed_for_ejch(bool value) {
            computed_for_ejch = value;
        }

    private:
        int i;
        int j;
        double delta = 0.0;
        int heap_index = -1;
        bool computed_for_ejch = false;
    };

    struct MGCompare {
        auto operator()(MoveGenerator* mg1, MoveGenerator* mg2) {
            assert(mg1 && mg2);
            return mg1->get_delta() - mg2->get_delta();
        }
    };

    struct MGGetIdx {
        auto operator()(MoveGenerator* mg1) {
            assert(mg1);
            return mg1->get_heap_index();
        }
    };

    struct MGSetIdx {
        void operator()(MoveGenerator* mg1, int idx) {
            assert(mg1);
            mg1->set_heap_index(idx);
        }
    };

    struct MGUpdate {
        auto operator()(MoveGenerator* mg1, double delta) {
            assert(mg1);
            const auto res = mg1->get_delta() - delta;
            mg1->set_delta(delta);
            return res;
        }
    };

    // Heap data structure specialized to contain move generators.
    class MoveGeneratorsHeap
        : private NonCopyable<MoveGeneratorsHeap>
        , private BinaryHeap<MoveGenerator*, MGCompare, MGGetIdx, MGSetIdx, MGUpdate, -1> {

        typedef BinaryHeap<MoveGenerator*, MGCompare, MGGetIdx, MGSetIdx, MGUpdate> BHeap;

    public:
        MoveGeneratorsHeap() = default;
        MoveGeneratorsHeap(const MoveGeneratorsHeap& other) = delete;


        void reset() {
            BHeap::reset();
        }
        bool is_empty() const {
            return BHeap::empty();
        }
        void insert(MoveGenerator* mg) {
            BHeap::insert(mg);
        }
        MoveGenerator* get() {
            return BHeap::get();
        }
        void remove(int heap_index) {
            BHeap::remove(heap_index);
        }
        void change_value(int heap_index, double value) {
            BHeap::update(heap_index, value);
        };
        int size() const {
            return BHeap::size();
        };
        MoveGenerator* spy(int heap_index) {
            return BHeap::spy(heap_index);
        }

        static const int unheaped = -1;

    private:
        void dump() override {
            for (auto n = 0; n < size(); n++) {
                const auto& move = spy(n);
                std::cout << "[" << n << "] (" << move->get_first_vertex() << ", " << move->get_second_vertex()
                          << ") delta = " << move->get_delta() << " heap index = " << move->get_heap_index() << "\n";
            }
        }
    };

    // K-nearest neighbors move generators.
    class MoveGenerators : private NonCopyable<MoveGenerators> {
    public:
        // `parallel_construction` enables an OpenMP loop for large instances. Pass false when constructing from worker
        // threads (the decomposition builds one MoveGenerators per sub-problem concurrently): an OpenMP region started from
        // a std::thread is not nested, so every worker would start a full team, oversubscribing the cores.
        MoveGenerators(const Instance& instance, int k, bool parallel_construction = true)
            :  // -1 as neighbors[0] == i and we skip (i, i) move gens.
            max_num_neighbors(std::min(k, instance.get_vertices_num() - 1))
            , heap(MoveGeneratorsHeap())
            , vertex_timestamp(instance.get_vertices_num(), 0)
            , vertices_in_updated_moves(instance.get_vertices_num())
            , unique_endpoints(instance.get_vertices_num()) {

            update_bits.resize(instance.get_vertices_num(), 2);

            base_move_indices_involving.resize(instance.get_vertices_num());
            active_move_indices_involving_1st.resize(instance.get_vertices_num());
            current_num_neighbors.resize(instance.get_vertices_num(), 0);

            const int neighbors_begin = 1;
            const int neighbors_end = neighbors_begin + max_num_neighbors;

            // The cutoff for a vertex is queried by every reverse candidate.
            // Compute it once instead of repeating the same distance and
            // square root for each of those candidates.
            std::vector<double> cutoff_costs(instance.get_vertices_num());
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(parallel_construction && instance.get_vertices_num() >= 10000)
#endif
            for (int i = instance.get_vertices_begin(); i < instance.get_vertices_end(); ++i) {
                const auto& neighbors = instance.get_granular_neighbors_of(i);
                cutoff_costs[i] = instance.get_cost(i, neighbors[neighbors_end - 1]);
            }

            const size_t estimated_moves = static_cast<size_t>(instance.get_vertices_num()) * max_num_neighbors;
            moves.reserve(std::min<size_t>(estimated_moves * 2, 35000000ULL));
            edge_costs.reserve(std::min<size_t>(estimated_moves, 17500000ULL));
            for (int i = instance.get_vertices_begin(); i < instance.get_vertices_end(); ++i) {
                base_move_indices_involving[i].reserve(max_num_neighbors + 2);
            }

            for (int i = instance.get_vertices_begin(); i < instance.get_vertices_end(); ++i) {
                const auto& ineighbors = instance.get_granular_neighbors_of(i);

                for (int p = neighbors_begin; p < neighbors_end; ++p) {
                    assert(p < static_cast<int>(ineighbors.size()));
                    const int j = ineighbors[p];
                    const double cost = instance.get_cost(i, j);

                    const auto insert = [this, cost](int a, int b) {
                        const int base_idx = moves.size();
                        assert(base_idx == get_base_move_generator_index(base_idx));
                        moves.emplace_back(a, b);
                        moves.emplace_back(b, a);
                        edge_costs.emplace_back(cost);
                        assert(std::fabs(get_edge_cost(moves[base_idx]) - cost) < 0.01);
                        assert(std::fabs(get_edge_cost(moves[base_idx + 1]) - cost) < 0.01);
                        base_move_indices_involving[a].emplace_back(base_idx);
                        base_move_indices_involving[b].emplace_back(base_idx);
                        assert(moves[base_idx].get_first_vertex() == a);
                        assert(moves[base_idx + 1].get_first_vertex() == b);
                    };

                    assert(i != j);
                    if (i < j) {
                        insert(i, j);
                        continue;
                    }

                    const auto& jneighbors = instance.get_granular_neighbors_of(j);

                    const double cij = cost;
                    const double cjn = cutoff_costs[j];
                    if (cij > cjn) {
                        insert(j, i);
                        continue;
                    }

                    if (std::fabs(cij - cjn) < 0.00001) {
                        bool add = true;
                        for (int idx : base_move_indices_involving[j]) {
                            if (moves[idx].get_second_vertex() == i) {
                                add = false;
                                break;
                            }
                        }

                        if (add) {
                            insert(j, i);
                        }
                        continue;
                    }
                }
            }

            for (int i = instance.get_vertices_begin(); i < instance.get_vertices_end(); ++i) {
                std::sort(base_move_indices_involving[i].begin(), base_move_indices_involving[i].end(), [this](int a, int b) {
                    const auto& a_move = get(a);
                    const double a_cost = get_edge_cost(a_move);

                    const auto& b_move = get(b);
                    const double b_cost = get_edge_cost(b_move);

                    return a_cost < b_cost;
                });
            }

            // We only consider base indices (thus size / 2).
            move_active_in_1st.resize(moves.size() / 2, false);
            move_active_in_2nd.resize(moves.size() / 2, false);
        }

        inline MoveGenerator& get(int idx) {
            assert(idx >= 0 && idx < static_cast<int>(moves.size()));
            return moves[idx];
        }

        inline const MoveGenerator& get(int idx) const {
            assert(idx >= 0 && idx < static_cast<int>(moves.size()));
            return moves[idx];
        }


        inline const auto& get_move_generator_indices_involving_1st(int vertex) const {
            return active_move_indices_involving_1st[vertex];
        }

        inline auto get_move_generator_indices_involving_2nd(int vertex) const {
            const auto& v = active_move_indices_involving_1st[vertex];
            return VectorView<decltype(v.begin()), twin_functor>(v.begin(), v.end());
        }

        inline auto get_move_generator_indices_involving(int vertex) const {
            const auto& v = active_move_indices_involving_1st[vertex];
            return VectorView<decltype(v.begin()), base_functor>(v.begin(), v.end());
        }

        void set_active_percentage(std::vector<double>& percentage, std::vector<int>& vertices) {
            vertices_getting_updated.clear();
            vertices_in_updated_moves.clear();

            for (const int vertex : vertices) {
                // Convert the percentage to the number of neighbors to consider.
                const int num_neigbors = std::round(percentage[vertex] * max_num_neighbors);
                assert(num_neigbors <= static_cast<int>(base_move_indices_involving[vertex].size()));

                // Check if we are already using the requested number of neighbors.
                if (num_neigbors == current_num_neighbors[vertex]) {
                    continue;
                }

                vertices_getting_updated.push_back(vertex);

                if (num_neigbors < current_num_neighbors[vertex]) {
                    for (int n = num_neigbors; n < current_num_neighbors[vertex]; ++n) {
                        const int idx = base_move_indices_involving[vertex][n];
                        const MoveGenerator& move = moves[idx];

                        assert(is_active_in(move, vertex));
                        set_not_active_in(move, vertex);

                        vertices_in_updated_moves.insert(move.get_first_vertex());
                        vertices_in_updated_moves.insert(move.get_second_vertex());
                    }
                } else {
                    for (int n = current_num_neighbors[vertex]; n < num_neigbors; ++n) {
                        const int idx = base_move_indices_involving[vertex][n];
                        const MoveGenerator& move = moves[idx];

                        assert(!is_active_in(move, vertex));
                        set_active_in(move, vertex);

                        vertices_in_updated_moves.insert(move.get_first_vertex());
                        vertices_in_updated_moves.insert(move.get_second_vertex());
                    }
                }

                current_num_neighbors[vertex] = num_neigbors;
            }

            unique_move_generators.clear();
            unique_endpoints.clear();

            for (const int vertex : vertices_in_updated_moves.get_elements()) {
                unique_move_generators.clear();
                unique_endpoints.clear();

                // We need to scan all base move indices as some movegen may be active due to the other vertex.
                for (int base_idx : base_move_indices_involving[vertex]) {
                    assert(base_idx == get_base_move_generator_index(base_idx));
                    const auto& move = moves[base_idx];

                    if (!is_active_in_any(move)) {
                        continue;
                    }

                    const int idx = vertex == move.get_first_vertex() ? base_idx : get_twin_move_generator_index(base_idx);

                    const int j = moves[idx].get_second_vertex();
                    if (!unique_endpoints.contains(j)) {
                        unique_endpoints.insert_without_checking_existance(j);
                        unique_move_generators.push_back(idx);
                    }
                }
                active_move_indices_involving_1st[vertex] = unique_move_generators;
            }
        }

        inline MoveGeneratorsHeap& get_heap() {
            return heap;
        }

        static inline int get_twin_move_generator_index(int index) {
            return index ^ 1;
        }

        static inline int get_base_move_generator_index(int index) {
            return index & ~1;
        }

        inline TimestampGenerator& get_timestamp_generator() {
            return timegen;
        }

        inline std::vector<unsigned long>& get_vertex_timestamp() {
            return vertex_timestamp;
        }

        inline Flat2DVector<bool>& get_update_bits() {
            return update_bits;
        }

        inline double get_edge_cost(const MoveGenerator& move) {
            return edge_costs[(&move - moves.data()) / 2];
        }

        inline size_t size() {
            return moves.size();
        }

    private:
        // Sets that move is active because of vertex.
        inline void set_active_in(const MoveGenerator& move, int vertex) {
            const int idx = (&move - moves.data()) / 2;
            assert(vertex == move.get_first_vertex() || vertex == move.get_second_vertex());
            if (vertex == move.get_first_vertex()) {
                move_active_in_1st[idx] = true;
            } else {
                move_active_in_2nd[idx] = true;
            }
        }

        // Sets that move is no longer active because of vertex.
        inline void set_not_active_in(const MoveGenerator& move, int vertex) {
            const int idx = (&move - moves.data()) / 2;
            assert(vertex == move.get_first_vertex() || vertex == move.get_second_vertex());
            if (vertex == move.get_first_vertex()) {
                move_active_in_1st[idx] = false;
            } else {
                move_active_in_2nd[idx] = false;
            }
        }

        inline bool is_active_in(const MoveGenerator& move, int vertex) const {
            const int idx = (&move - moves.data()) / 2;
            assert(vertex == move.get_first_vertex() || vertex == move.get_second_vertex());
            return vertex == move.get_first_vertex() ? move_active_in_1st[idx] : move_active_in_2nd[idx];
        }

        inline bool is_active_in_any(const MoveGenerator& move) const {
            const int idx = (&move - moves.data()) / 2;
            return move_active_in_1st[idx] || move_active_in_2nd[idx];
        }

        const int max_num_neighbors;

        // Vector of move generators. In even position it contains move gen (i, j), and in odd positions move gen (j, i).
        std::vector<MoveGenerator> moves;

        // Containes all the even indexed move generator indices associated with every vertex.
        // Use get_twin_move_generator_index to get the twin move generator index.
        std::vector<std::vector<int>> base_move_indices_involving;

        // Indices of *active* move generators (i, j) for every vertex i.
        std::vector<std::vector<int>> active_move_indices_involving_1st;

        // Edge cost of the associated move generator. Since costs are symmetric and we are storing both move generators (ij) and (ji)
        // consecutively, the vector edge_cost contains c(ij)=c(ji) once only.
        std::vector<double> edge_costs;

        // For every vertex, the number of neighbors currently active
        std::vector<int> current_num_neighbors;

        // For every move generators, these vectors track whether they are active because of node i (first), node j (second), or both.
        std::vector<bool> move_active_in_1st;
        std::vector<bool> move_active_in_2nd;

        // Stores ordered move generators during local search applications.
        MoveGeneratorsHeap heap;

        // The `updated_bits` are used by local search operators to identify whether `(i, j)`, `(j, i)` or both require an update upon a
        // move execution.
        Flat2DVector<bool> update_bits;

        // Used by local search operators to identify whether move generators of a given vertex have already been updated.
        std::vector<unsigned long> vertex_timestamp;
        TimestampGenerator timegen;

        // The variables below are stored here to avoid re-allocations.
        // Vertices that are updated given the current number of neighbors and the required one (computed from the percentage vector).
        std::vector<int> vertices_getting_updated;
        SparseIntSet vertices_in_updated_moves;
        std::vector<int> unique_move_generators;
        SparseIntSet unique_endpoints;
    };


}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// solution/Solution.hpp
// =====================================================================================================================
#ifndef _FILO2_SOLUTION_HPP_
#define _FILO2_SOLUTION_HPP_

#include <fstream>
#include <iostream>
#include <vector>


// =====================================================================================================================
// base/FixedSizeValueStack.hpp
// =====================================================================================================================
#ifndef _FILO2_FIXEDSIZEVALUESTACK_HPP_
#define _FILO2_FIXEDSIZEVALUESTACK_HPP_

#include <cassert>
#include <functional>

namespace cobra {

    template <class T>
    class FixedSizeValueStack {
    public:
        explicit FixedSizeValueStack(int dimension, std::function<T(int index)> array_initializer) {
            assert(dimension > 0);
            array.resize(dimension);
            capacity = dimension;
            begin = 0;
            initializer = array_initializer;
            reset();
        }

        ~FixedSizeValueStack() = default;

        FixedSizeValueStack<T>& operator=(const FixedSizeValueStack<T>& other) {
            assert(capacity == other.capacity);

            for (int i = 0; i < capacity; i++) {
                array[i] = other.array[i];
            }
            begin = other.begin;
            initializer = other.initializer;
            return *this;
        }

        T get() {
            assert(begin < capacity);
            auto item = array[begin];
            begin++;
            return item;
        }

        void push(T item) {
            begin--;
            assert(begin >= 0);
            array[begin] = item;
        }

        void reset() {
            for (int i = 0; i < capacity; i++) {
                array[i] = initializer(i);
            }
            begin = 0;
        }

        int size() const {
            return capacity - begin;
        }

        bool is_empty() {
            return begin == capacity;
        }

    private:
        std::vector<T> array;
        int begin = 0;
        int capacity;
        std::function<T(int)> initializer = nullptr;
    };

}  // namespace cobra

#endif
// ---- (continuing solution/Solution.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// base/LRUCache.hpp
// =====================================================================================================================
#ifndef _FILO2_LRUCACHE_HPP_
#define _FILO2_LRUCACHE_HPP_

#include <cassert>
#include <vector>


namespace cobra {

    class LRUCache {

    public:
        LRUCache(int capacity_, int vertices_num_) : cache_size(capacity_), cache(vertices_num_), counter(0) { }

        LRUCache(const LRUCache& other)
            : cache_size(other.cache_size), cache(other.cache), counter(other.counter), head(other.head), tail(other.tail) { }

        LRUCache& operator=(const LRUCache& other) {
            cache_size = other.cache_size;
            cache = other.cache;
            counter = other.counter;
            head = other.head;
            tail = other.tail;
            return *this;
        }

        void insert(int vertex) {

            if (cache[vertex].used) {

                remove(vertex);
                splay_on_top(vertex);

            } else {

                // Reached the cache size, evict the least recently used entry.
                if (counter == cache_size) {
                    remove(tail);
                } else {
                    counter++;
                }
                // Move the recently accessed entry to top.
                splay_on_top(vertex);
            }
        }

        void clear() {
            counter = 0;

            auto curr = head;
            while (curr != Entry::dummy_vertex) {
                const auto next = cache[curr].next;
                cache[curr].used = false;
                cache[curr].next = Entry::dummy_vertex;
                cache[curr].prev = Entry::dummy_vertex;
                curr = next;
            }

            head = Entry::dummy_vertex;
            tail = Entry::dummy_vertex;
        }

        int size() const {
            return counter;
        }

        bool empty() const {
            return counter == 0;
        }

        inline int begin() const {
            return head;
        }
        inline int last() const {
            return tail;
        }
        inline int get_next(int vertex) const {
            return cache[vertex].next;
        }
        inline int get_prev(int vertex) const {
            return cache[vertex].prev;
        }

        inline int end() const {
            return Entry::dummy_vertex;
        }

    private:
        class Entry {
        public:
            int prev = dummy_vertex;
            int next = dummy_vertex;
            bool used = false;
            static constexpr int dummy_vertex = -1;
        };

        int cache_size;
        std::vector<Entry> cache;
        int counter = 0;
        int head = Entry::dummy_vertex;
        int tail = Entry::dummy_vertex;

        inline void remove(int vertex) {

            assert(vertex != Entry::dummy_vertex);
            assert(cache[vertex].used);

            const auto prevEntry = cache[vertex].prev;
            const auto nextEntry = cache[vertex].next;

            // Head remove.
            if (prevEntry == Entry::dummy_vertex) {
                head = nextEntry;
            } else {
                cache[prevEntry].next = nextEntry;
            }

            // Tail remove.
            if (nextEntry == Entry::dummy_vertex) {
                tail = prevEntry;
            } else {
                cache[nextEntry].prev = prevEntry;
            }

            cache[vertex].used = false;
            cache[vertex].prev = Entry::dummy_vertex;
            cache[vertex].next = Entry::dummy_vertex;
        }

        inline void splay_on_top(int vertex) {

            assert(vertex != Entry::dummy_vertex);
            assert(!cache[vertex].used);

            cache[vertex].used = true;

            cache[vertex].next = head;
            if (head != Entry::dummy_vertex) {
                cache[head].prev = vertex;
            }
            head = vertex;
            cache[vertex].prev = Entry::dummy_vertex;

            if (tail == Entry::dummy_vertex) {
                tail = head;
            }
        }
    };

}  // namespace cobra

#endif
// ---- (continuing solution/Solution.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// base/macro.hpp
// =====================================================================================================================
#ifndef _FILO2_MACRO_HPP_
#define _FILO2_MACRO_HPP_

#if defined(_MSC_VER)
    #define likely(condition) (condition)
    #define unlikely(condition) (condition)
    #define __attribute__(x)
#else
    #define likely(condition) __builtin_expect(static_cast<bool>(condition), 1)
    #define unlikely(condition) __builtin_expect(static_cast<bool>(condition), 0)
#endif

#endif
// ---- (continuing solution/Solution.hpp) ------------------------------------------------------------------------

namespace cobra {

    // Class representing a CVRP solution.
    // A few highlevel notes:
    // - Route is not a first class concept (e.g., there is no Route class, but all operations on routes go through this Solution class).
    // - Routes are stored as doubly linked lists (implemented with a prev and next vectors).
    // - There is a single depot, and this makes it quite a special node since it belongs to all routes, but it cannot be used to identify
    // any specific route. For this reason, there are methods such as `get_route_index` that either take a single customer in input or two
    // vertices: the vertex for which we are interested in getting the route index, and a fallback that is a vertex (different from the
    // previous one), that should be used in case the former is the depot.
    class Solution {

    public:
        // Dummy value used to identify an invalid customer.
        static inline const int dummy_vertex = -1;

        // Dummy value used to identify an invalid route.
        static inline const int dummy_route = 0;

        explicit Solution(const Instance &instance_) : Solution(instance_, instance_.get_vertices_num()) { }

        Solution(const Instance &instance_, int history_len)
            : instance(instance_)
            , solution_cost(INFINITY)
            , max_number_routes(instance_.get_vertices_num() + 1)
            , routes_pool(max_number_routes - 1, [](int index) { return index + 1; })
            , depot_node({Solution::dummy_route, 0})
            , routes_list(max_number_routes)
            , customers_list(instance_.get_vertices_num())
            , cache(history_len, instance_.get_vertices_num()) { }

        Solution(const Solution &source)
            : instance(source.instance)
            , solution_cost(INFINITY)
            , max_number_routes(instance.get_vertices_num() + 1)
            , routes_pool(max_number_routes - 1, [](int index) { return index + 1; })
            , depot_node({Solution::dummy_route, 0})
            , routes_list(max_number_routes)
            , customers_list(instance.get_vertices_num())
            , cache(source.cache) {
            copy(source);
        }

        ~Solution() = default;

        Solution &operator=(const Solution &source) {
            if (this == &source) {
                return *this;
            }
            copy(source);
            return *this;
        }

        bool operator==(const Solution &other) const {
            if (std::fabs(solution_cost - other.solution_cost) >= 0.01) {
                return false;
            }
            for (int i = instance.get_customers_begin(); i < instance.get_customers_end(); ++i) {
                if (get_prev_vertex(i) != other.get_prev_vertex(i) || get_next_vertex(i) != other.get_next_vertex(i)) {
                    return false;
                }
            }
            return true;
        }

        bool operator!=(const Solution &other) const {
            return !(*this == other);
        }

        // Reset a solution. Currently a newly constructed solution object needs to be reset before usage. That's ugly and must be fixed.
        // Why is the solution cost set to infinity in the constructor? Weird.
        void reset() {

            solution_cost = 0.0;

            routes_pool.reset();

            depot_node.first_route = Solution::dummy_route;
            depot_node.num_routes = 0;

            for (int r = 0; r < max_number_routes; r++) {
                reset_route(r);
            }

            for (int i = 0; i < instance.get_vertices_num(); i++) {
                reset_vertex(i);
            }

            cache.clear();

            undo_list1.clear();
            do_list1.clear();
            do_list2.clear();
        }

        // Returns the solution cost.
        inline double get_cost() const {
            return solution_cost;
        }

        // Returns the number of routes in the solution.
        inline int get_routes_num() const {
            return depot_node.num_routes;
        }

        // Builds a one-customer route and returns the route index.
        template <bool record_action = true>
        int build_one_customer_route(const int customer) {

            assert(!is_customer_in_solution(customer));
            assert(customer != instance.get_depot());

            const auto route = request_route();

            if constexpr (record_action) {
                do_list1.emplace_back(Action::create_one_customer_route(route, customer));
                undo_list1.emplace_back(Action::remove_one_customer_route(route, customer));
            }

            customers_list[customer].prev = instance.get_depot();
            customers_list[customer].next = instance.get_depot();
            customers_list[customer].route_ptr = route;
            customers_list[customer].c_prev_curr = instance.get_cost(instance.get_depot(), customer);

            // Head insert the route in the list.
            const auto next_route = depot_node.first_route;
            routes_list[route].next = next_route;
            depot_node.first_route = route;
            routes_list[route].prev = Solution::dummy_route;
            routes_list[next_route].prev = route;

            routes_list[route].first_customer = customer;
            routes_list[route].last_customer = customer;
            routes_list[route].load = instance.get_demand(customer);
            routes_list[route].size = 1;
            routes_list[route].c_prev_curr = customers_list[customer].c_prev_curr;

            solution_cost += 2.0 * customers_list[customer].c_prev_curr;

            cache.insert(customer);

            routes_list[route].needs_cumulative_load_update = true;

            return route;
        }

        // Returns the index of the route serving the given customer. Returns Solution::dummy_route if the customer is not served.
        inline int get_route_index(const int customer) const {
            assert(customer != instance.get_depot());
            return customers_list[customer].route_ptr;
        }

        // Returns the index of the route serving the given vertex. If the vertex is the depot, the fallback is used to identify the route
        // index.
        inline int get_route_index(const int vertex, const int fallback) const {
            if (unlikely(vertex == instance.get_depot())) {
                return customers_list[fallback].route_ptr;
            } else {
                return customers_list[vertex].route_ptr;
            }
        }

        // Returns the load of the given route.
        inline int get_route_load(const int route) const {
            return routes_list[route].load;
        }

        // Returns the index of the first route in the solution.
        inline int get_first_route() const {
            return depot_node.first_route;
        }

        // Returns the index of the next route in the list of routes.
        inline int get_next_route(const int route) const {
            return routes_list[route].next;
        }

        // Returns the index after the last route. Useful to check for termination when looping through routes.
        inline int get_end_route() const {
            return dummy_route;
        }

        // Returns whether the route does not serve any customer. Note that empty routes must always be removed from the solution.
        inline bool is_route_empty(const int route) const {
            return routes_list[route].load == 0;
        }

        // Removes the vertex from the given route.
        template <bool record_action = true>
        double remove_vertex(const int route, const int vertex) {

            assert(contains_vertex(route, vertex));

            if constexpr (record_action) {
                do_list1.emplace_back(Action::remove_vertex(route, vertex));
                undo_list1.emplace_back(Action::insert_vertex(route, get_next_vertex(route, vertex), vertex));
            }

            if (unlikely(vertex == instance.get_depot())) {

                assert(!is_route_empty(route));

                const auto next = routes_list[route].first_customer;
                const auto prev = routes_list[route].last_customer;

                cache.insert(vertex);
                cache.insert(prev);
                cache.insert(next);

                set_prev_vertex_ptr(route, next, prev);
                set_next_vertex_ptr(route, prev, next);

                routes_list[route].first_customer = Solution::dummy_vertex;
                routes_list[route].last_customer = Solution::dummy_vertex;

                assert(next != instance.get_depot());
                customers_list[next].c_prev_curr = instance.get_cost(prev, next);

                const auto delta = +customers_list[next].c_prev_curr - instance.get_cost(prev, vertex) - instance.get_cost(vertex, next);

                solution_cost += delta;

                routes_list[route].needs_cumulative_load_update = true;

                return delta;

            } else {

                assert(contains_vertex(route, vertex));
                assert(instance.get_depot() != vertex);

                const auto next = customers_list[vertex].next;
                const auto prev = customers_list[vertex].prev;

                cache.insert(vertex);
                cache.insert(prev);
                cache.insert(next);

                if (vertex == routes_list[route].first_customer) {
                    routes_list[route].first_customer = next;
                    set_prev_vertex_ptr(route, next, instance.get_depot());  // Next might be the root of the route.
                } else if (vertex == routes_list[route].last_customer) {
                    routes_list[route].last_customer = prev;
                    set_next_vertex_ptr(route, prev, instance.get_depot());  // Prev might be the root of the route.
                } else {
                    customers_list[prev].next = next;  // If vertex != route.first_customer, then prev is not the root.
                    customers_list[next].prev = prev;  // If vertex != route.last_customer, then next is not the root.
                }

                routes_list[route].load -= instance.get_demand(vertex);
                routes_list[route].size -= 1;

                const auto c_prev_next = instance.get_cost(prev, next);

                if (next == instance.get_depot()) {
                    routes_list[route].c_prev_curr = c_prev_next;
                } else {
                    customers_list[next].c_prev_curr = c_prev_next;
                }

                const auto delta = +c_prev_next - instance.get_cost(prev, vertex) - instance.get_cost(vertex, next);

                solution_cost += delta;

                // TODO: is this really necessary?
                reset_vertex(vertex);

                routes_list[route].needs_cumulative_load_update = true;

                return delta;
            }
        }

        // Removes the route from the solution. The route must be empty.
        template <bool record_action = true>
        void remove_route(const int route) {
            assert(is_route_empty(route));

            if constexpr (record_action) {
                do_list1.emplace_back(Action::remove_route(route));
                undo_list1.emplace_back(Action::create_route(route));
            }

            release_route(route);
        }

        // Returns the first customer of the route.
        inline int get_first_customer(const int route) const {
            return routes_list[route].first_customer;
        }

        // Returns the last customer of the route.
        inline int get_last_customer(const int route) const {
            return routes_list[route].last_customer;
        }

        // Returns the customer after the given one in its route.
        inline int get_next_vertex(const int customer) const {
            assert(customer != instance.get_depot());
            return customers_list[customer].next;
        }

        // Returns the vertex after the given one in its route. Vertex must belong to route. This is the right method if vertex might be the
        // depot.
        inline int get_next_vertex(const int route, const int vertex) const {
            assert(contains_vertex(route, vertex));
            if (unlikely(vertex == instance.get_depot())) {
                return routes_list[route].first_customer;
            } else {
                return customers_list[vertex].next;
            }
        }

        // Returns the customer before the given one in its route.
        inline int get_prev_vertex(const int customer) const {
            assert(customer != instance.get_depot());
            return customers_list[customer].prev;
        }

        // Returns the vertex before the given one in its route. Vertex must belong to route. This is the right method if vertex might be
        // the depot.
        inline int get_prev_vertex(const int route, const int vertex) const {
            assert(contains_vertex(route, vertex));
            if (unlikely(vertex == instance.get_depot())) {
                return get_last_customer(route);
            } else {
                return get_prev_vertex(vertex);
            }
        }

        // Inserts `vertex` before `where` in `route`. `where` must belong to `route` and `vertex` must be unserved.
        template <bool record_action = true>
        void insert_vertex_before(const int route, const int where, const int vertex) {

            if constexpr (record_action) {
                do_list1.emplace_back(Action::insert_vertex(route, where, vertex));
                undo_list1.emplace_back(Action::remove_vertex(route, vertex));
            }

            assert(where != vertex);

            if (unlikely(vertex == instance.get_depot())) {

                assert(routes_list[route].first_customer == Solution::dummy_vertex);
                assert(routes_list[route].last_customer == Solution::dummy_vertex);
                assert(where != instance.get_depot());

                assert(!is_route_empty(route));

                const auto prev = customers_list[where].prev;

                cache.insert(prev);
                cache.insert(where);

                assert(prev != instance.get_depot());

                routes_list[route].first_customer = where;
                routes_list[route].last_customer = prev;

                customers_list[prev].next = instance.get_depot();
                customers_list[where].prev = instance.get_depot();

                routes_list[route].c_prev_curr = instance.get_cost(prev, instance.get_depot());

                double old_cost_prev_where = customers_list[where].c_prev_curr;
                customers_list[where].c_prev_curr = instance.get_cost(instance.get_depot(), where);

                const auto delta = +routes_list[route].c_prev_curr + customers_list[where].c_prev_curr - old_cost_prev_where;

                solution_cost += delta;

            } else {

                assert(!is_customer_in_solution(vertex));
                assert(vertex != instance.get_depot());

                const auto prev = get_prev_vertex(route, where);

                cache.insert(prev);
                cache.insert(where);

                customers_list[vertex].next = where;
                customers_list[vertex].prev = prev;
                customers_list[vertex].route_ptr = route;

                set_next_vertex_ptr(route, prev, vertex);
                set_prev_vertex_ptr(route, where, vertex);

                double old_cost_prev_where;
                const auto c_vertex_where = instance.get_cost(vertex, where);
                if (where == instance.get_depot()) {
                    old_cost_prev_where = routes_list[route].c_prev_curr;
                    routes_list[route].c_prev_curr = c_vertex_where;
                } else {
                    old_cost_prev_where = customers_list[where].c_prev_curr;
                    customers_list[where].c_prev_curr = c_vertex_where;
                }
                customers_list[vertex].c_prev_curr = instance.get_cost(prev, vertex);

                const auto delta = +customers_list[vertex].c_prev_curr + c_vertex_where - old_cost_prev_where;

                solution_cost += delta;
                routes_list[route].load += instance.get_demand(vertex);
                routes_list[route].size += 1;
            }

            routes_list[route].needs_cumulative_load_update = true;
        }

        // Reverses the sub-path identified by vertex_begin and vertex_end.
        template <bool record_action = true>
        void reverse_route_path(const int route, const int vertex_begin, const int vertex_end) {

            if constexpr (record_action) {
                do_list1.emplace_back(Action::reverse_route_path(route, vertex_begin, vertex_end));
                undo_list1.emplace_back(Action::reverse_route_path(route, vertex_end, vertex_begin));
            }

            assert(vertex_begin != vertex_end);

            const auto pre = get_prev_vertex(route, vertex_begin);
            const auto stop = get_next_vertex(route, vertex_end);

            const auto c_pre_begin = get_cost_prev_vertex(route, vertex_begin);

            const double c_pre_vertex_end = instance.get_cost(pre, vertex_end);
            const double c_vertex_begin_stop = instance.get_cost(stop, vertex_begin);

            cache.insert(pre);
            cache.insert(stop);

            auto curr = vertex_begin;
            do {

                cache.insert(curr);

                const auto prev = get_prev_vertex(route, curr);
                const auto next = get_next_vertex(route, curr);

                if (curr == instance.get_depot()) {
                    routes_list[route].last_customer = next;
                    routes_list[route].first_customer = prev;
                    assert(next != instance.get_depot());
                    routes_list[route].c_prev_curr = customers_list[next].c_prev_curr;
                } else {
                    customers_list[curr].prev = next;
                    customers_list[curr].next = prev;
                    customers_list[curr].c_prev_curr = get_cost_prev_vertex(route, next);
                }

                curr = next;

            } while (curr != stop);

            if (vertex_end == pre && vertex_begin == stop) {
                // `vertex_begin` and `vertex_end` are contiguous.
                if (vertex_end == instance.get_depot()) {
                    routes_list[route].c_prev_curr = c_pre_begin;
                } else {
                    customers_list[vertex_end].c_prev_curr = c_pre_begin;
                }
            } else {

                set_next_vertex_ptr(route, vertex_begin, stop);
                set_next_vertex_ptr(route, pre, vertex_end);

                if (vertex_end == instance.get_depot()) {
                    routes_list[route].last_customer = pre;
                    routes_list[route].c_prev_curr = c_pre_vertex_end;
                } else {
                    customers_list[vertex_end].prev = pre;
                    customers_list[vertex_end].c_prev_curr = c_pre_vertex_end;
                }

                if (stop == instance.get_depot()) {
                    routes_list[route].last_customer = vertex_begin;
                    routes_list[route].c_prev_curr = c_vertex_begin_stop;
                } else {
                    customers_list[stop].prev = vertex_begin;
                    customers_list[stop].c_prev_curr = c_vertex_begin_stop;
                }
            }

            const auto delta = -instance.get_cost(pre, vertex_begin) - instance.get_cost(vertex_end, stop) + c_pre_vertex_end +
                               c_vertex_begin_stop;

            solution_cost += delta;

            routes_list[route].needs_cumulative_load_update = true;
        }

        // Appends the customer of `route_to_append` to `route` and removes `route_to_append` from the solution.
        int append_route(const int route, const int route_to_append) {

            const int route_end = routes_list[route].last_customer;
            const int route_to_append_start = routes_list[route_to_append].first_customer;

            assert(route_end != instance.get_depot());
            assert(route_to_append_start != instance.get_depot());

            customers_list[route_end].next = route_to_append_start;
            customers_list[route_to_append_start].prev = route_end;
            customers_list[route_to_append_start].c_prev_curr = instance.get_cost(route_end, route_to_append_start);

            routes_list[route].last_customer = routes_list[route_to_append].last_customer;
            routes_list[route].load += routes_list[route_to_append].load;
            routes_list[route].size += routes_list[route_to_append].size;
            routes_list[route].c_prev_curr = routes_list[route_to_append].c_prev_curr;

            const double delta = +customers_list[route_to_append_start].c_prev_curr - instance.get_cost(route_end, instance.get_depot()) -
                                 instance.get_cost(instance.get_depot(), route_to_append_start);

            solution_cost += delta;

            cache.insert(route_end);

            for (int curr = route_to_append_start; curr != instance.get_depot(); curr = customers_list[curr].next) {
                customers_list[curr].route_ptr = route;

                cache.insert(curr);
            }

            release_route(route_to_append);

            routes_list[route].needs_cumulative_load_update = true;

            return route;
        }

        // Generate a string representation of the given route.
        std::string to_string(const int route) const {
            std::string str;
            str += "[" + std::to_string(route) + "] ";
            str += std::to_string(instance.get_depot()) + " ";
            for (int curr = routes_list[route].first_customer; curr != instance.get_depot(); curr = customers_list[curr].next) {
                str += std::to_string(curr) + " ";
            }
            str += std::to_string(instance.get_depot());
            return str;
        }

        // Prints a string representation of the given route.
        void print(const int route) const {
            if (is_missing_depot(route)) {
                std::cout << "Route " << route << " is in an INCONSISTENT state: missing the depot. It cannot be accessed without it.\n";
            } else {
                std::cout << to_string(route) << " (" << get_route_load(route) << ") " << get_route_cost(route) << "\n";
            }
        }

        // Prints the solution.
        void print() const {
            for (auto route = depot_node.first_route; route != Solution::dummy_route; route = routes_list[route].next) {
                print(route);
            }
            std::cout << "Solution cost = " << solution_cost << "\n";
        }

        // Returns the route's cumulative load before the given customer included.
        inline int get_route_load_before_included(const int customer) {
            assert(customer != instance.get_depot());
            const int route = customers_list[customer].route_ptr;
            if (routes_list[route].needs_cumulative_load_update) {
                update_cumulative_route_loads(route);
                routes_list[route].needs_cumulative_load_update = false;
            }
            return customers_list[customer].load_before;
        }

        // Returns the route's cumulative load after the given customer included.
        inline int get_route_load_after_included(const int customer) {
            assert(customer != instance.get_depot());
            const int route = customers_list[customer].route_ptr;
            if (routes_list[route].needs_cumulative_load_update) {
                update_cumulative_route_loads(route);
                routes_list[route].needs_cumulative_load_update = false;
            }
            return customers_list[customer].load_after;
        }

        // Returns whether the given route index is currently served in the solution.
        inline bool is_route_in_solution(const int route) const {
            return routes_list[route].in_solution;
        }

        // Returns whether the given customer is currently served in the solution.
        inline bool is_customer_in_solution(const int customer) const {
            assert(customer != instance.get_depot());
            return customers_list[customer].route_ptr != Solution::dummy_route;
        }

        // Returns whether the given vertex is currently served in the solution. Use this method, if vertex could be the depot.
        inline bool is_vertex_in_solution(const int vertex) const {
            return vertex == instance.get_depot() || is_customer_in_solution(vertex);
        }

        // Returns whether the given vertex is served by route. Alwats returns true when vertex is the depot.
        inline bool contains_vertex(const int route, const int vertex) const {
            assert(vertex >= instance.get_vertices_begin() && vertex < instance.get_vertices_end() && route >= 0 &&
                   route < max_number_routes);
            return customers_list[vertex].route_ptr == route || vertex == instance.get_depot();
        }

        // Returns the number of customers served by the given route.
        inline int get_route_size(const int route) const {
            return routes_list[route].size;
        }

        // Swaps the customers [iNext, ..., lastCustomer(iRoute)] from `iRoute`  and [j, lastCustomer(jRoute)] from `jRoute`.
        //
        // [iRoute] = depot, o, o, o, i, iNext, o, o, o, depot
        //                              \ /
        //                               X___
        //                              /    |
        // [jRoute] = depot, o, o, o, jPrev, j, o, o, o, depot
        //
        // Definitely not the best picture, but this replaces (i, iNext) with (i, j) and (jPrev, j) with (jPrev, jNext).
        void swap_tails(const int i, const int iRoute, const int j, const int jRoute) {

            assert(i != instance.get_depot());
            assert(j != instance.get_depot());
            assert(iRoute != jRoute);
            assert(contains_vertex(iRoute, i));
            assert(contains_vertex(jRoute, j));

            const auto iNext = customers_list[i].next;

            auto curr = j;
            while (curr != instance.get_depot()) {
                const auto next = customers_list[curr].next;
                remove_vertex(jRoute, curr);
                insert_vertex_before(iRoute, iNext, curr);
                curr = next;
            }

            curr = iNext;
            while (curr != instance.get_depot()) {
                const auto next = customers_list[curr].next;
                remove_vertex(iRoute, curr);
                insert_vertex_before(jRoute, instance.get_depot(), curr);
                curr = next;
            }

            routes_list[iRoute].needs_cumulative_load_update = true;
            routes_list[jRoute].needs_cumulative_load_update = true;
        }

        // Replaces (i, iNext) with (i, j) and reverts (depot, j). Replaces (j, jNext) with (iNext, jNext) and reverts (iNext, depot).
        //
        // [iRoute] = depot, o, o, o, i  iNext<-o<-o<-o<-depot
        //                            |     |
        //                            |     |
        // [jRoute] = depot<-o<-o<-o<-j  jNext, o, o, o, depot
        void split(const int i, const int iRoute, const int j, const int jRoute) {

            assert(i != instance.get_depot());
            assert(j != instance.get_depot());

            const auto iNext = customers_list[i].next;
            const auto jNext = customers_list[j].next;

            auto curr = j;
            while (curr != instance.get_depot()) {
                const auto prev = customers_list[curr].prev;
                remove_vertex(jRoute, curr);
                insert_vertex_before(iRoute, iNext, curr);
                curr = prev;
            }

            auto before = jNext;
            curr = iNext;
            while (curr != instance.get_depot()) {
                const auto next = customers_list[curr].next;
                remove_vertex(iRoute, curr);
                insert_vertex_before(jRoute, before, curr);
                before = curr;
                curr = next;
            }

            routes_list[iRoute].needs_cumulative_load_update = true;
            routes_list[jRoute].needs_cumulative_load_update = true;
        }

        // Returns the cost of the arc (prev, vertex) where prev is the predecessor of vertex in route. Vertex must be served by route. Use
        // this method if vertex could be the depot.
        inline double get_cost_prev_vertex(int route, int vertex) const {
            if (vertex == instance.get_depot()) {
                return routes_list[route].c_prev_curr;
            } else {
                return customers_list[vertex].c_prev_curr;
            }
        }

        // Returns the cost of the arc (prev, customer) where prev is the predecessor of customer in route. Customer must be served by
        // route.
        inline double get_cost_prev_customer(int customer) const {
            assert(customer != instance.get_depot());
            return customers_list[customer].c_prev_curr;
        }

        // Returns the cost of the arc (prev, depot) where prev is the predecessor of depot in route.
        inline double get_cost_prev_depot(int route) const {
            return routes_list[route].c_prev_curr;
        }

        // Returns the route cost. This is currently a linear procedure in the instance size. Use with caution!
        double get_route_cost(const int route) const {
            int curr = routes_list[route].first_customer;
            double sum = instance.get_cost(instance.get_depot(), curr);
            while (curr != instance.get_depot()) {
                const int next = customers_list[curr].next;
                sum += instance.get_cost(curr, next);
                curr = next;
            }

            return sum;
        }

        // Clears the set of recently modified vertices.
        inline void clear_svc() {
            cache.clear();
        }

        // Returns the cache containing recently modified vertices. Note that it is not safe to perform any operations on the solution while
        // iterating the returned set, so store the elements somewhere else if necessary.
        inline const LRUCache &get_svc() const {
            return cache;
        }

        // Returns the first element in the set of recently modified vertices.
        inline int get_svc_begin() const {
            return cache.begin();
        }

        // Returns the element after the given one in the set of recently modified vertices.
        inline int get_svc_next(const int i) const {
            return cache.get_next(i);
        }

        // Returns an invalid vertex, useful to terminate iteration over the cache.
        inline int get_svc_end() const {
            return cache.end();
        }

        // Returns the number of elements in the set of recently modified vertices.
        inline int get_svc_size() const {
            return cache.size();
        }

        // Returns whether the route does not violate load constraints.
        inline bool is_load_feasible(const int route) const {
            return routes_list[route].load <= instance.get_vehicle_capacity();
        }

        // Returns whether the solution does not violate load constraints.
        inline bool is_load_feasible() const {
            for (auto r = get_first_route(); r != dummy_route; r = get_next_route(r)) {
                if (!is_load_feasible(r)) {
                    return false;
                }
            }
            return true;
        }

        // Stores the solution to file.
        static void store_to_file(const cobra::Instance &instance, const cobra::Solution &solution, const std::string &path) {
            auto out_stream = std::ofstream(path);
            for (auto route = solution.get_first_route(), idx = 1; route != cobra::Solution::dummy_route;
                 route = solution.get_next_route(route), idx++) {
                out_stream << "Route #" << idx << ":";
                for (auto customer = solution.get_first_customer(route); customer != instance.get_depot();
                     customer = solution.get_next_vertex(customer)) {
                    out_stream << " " << std::to_string(customer);
                }
                out_stream << "\n";
            }
            out_stream << "Cost " << std::to_string(solution.get_cost());
        }

        // Applies the do-list 1 to solution.
        void apply_do_list1(Solution &solution) const {
            assert(solution.is_feasible());
            for (int i = 0; i < static_cast<int>(do_list1.size()); ++i) {
                apply_action(solution, do_list1[i]);
            }
            assert(solution.is_feasible());
        }

        // Applied the do-list 2 to solution.
        void apply_do_list2(Solution &solution) const {
            assert(solution.is_feasible());
            for (int i = 0; i < static_cast<int>(do_list2.size()); ++i) {
                apply_action(solution, do_list2[i]);
            }
            assert(solution.is_feasible());
        }

        // Appends the do-list 1 to the do-list 2.
        void append_do_list1_to_do_list2() {
            for (const auto &entry : do_list1) {
                do_list2.emplace_back(entry);
            }
        }

        // Applies the undo-list 1 to solution.
        void apply_undo_list1(Solution &solution) const {
            assert(solution.is_feasible());
            for (int i = static_cast<int>(undo_list1.size()) - 1; i >= 0; --i) {
                apply_action(solution, undo_list1[i]);
            }
            assert(solution.is_feasible());
        }

        // Clears the do-list 1.
        inline void clear_do_list1() {
            do_list1.clear();
        }

        // Clears the do-list 2.
        inline void clear_do_list2() {
            do_list2.clear();
        }

        // Clears the undo-list 1.
        inline void clear_undo_list1() {
            undo_list1.clear();
        }


        // Returns whether the solution is CVRP feasible. This is a very expensive procedure. Must only be used for debugging purposes.
        bool is_feasible(const bool error_on_load_infeasible = true, const bool verbose = false) const;

    private:
        // Performs a deep copy a the given source solution. It should not really be used too often if the instance is big.
        void copy(const Solution &source) {

#ifndef NDEBUG
            std::cout << "WARNING: performing a full solution copy could be very expensive. Consider using do/undo lists.\n";
#endif

            routes_pool = source.routes_pool;
            depot_node = source.depot_node;
            customers_list = source.customers_list;
            routes_list = source.routes_list;
            solution_cost = source.solution_cost;
            cache = source.cache;
        }

        void reset_route(const int route) {
            routes_list[route].load = 0;
            routes_list[route].size = 0;
            routes_list[route].first_customer = Solution::dummy_vertex;
            routes_list[route].last_customer = Solution::dummy_vertex;
            routes_list[route].prev = Solution::dummy_route;
            routes_list[route].next = Solution::dummy_route;
            routes_list[route].needs_cumulative_load_update = true;
            routes_list[route].in_solution = false;
        }

        void reset_vertex(const int customer) {
            customers_list[customer].next = Solution::dummy_vertex;
            customers_list[customer].prev = Solution::dummy_vertex;
            customers_list[customer].route_ptr = Solution::dummy_route;
        }

        inline void set_next_vertex_ptr(const int route, const int vertex, const int next) {
            if (unlikely(vertex == instance.get_depot())) {
                routes_list[route].first_customer = next;
            } else {
                customers_list[vertex].next = next;
            }
        }

        inline void set_prev_vertex_ptr(const int route, const int vertex, const int prev) {
            if (unlikely(vertex == instance.get_depot())) {
                routes_list[route].last_customer = prev;
            } else {
                customers_list[vertex].prev = prev;
            }
        }

        inline int request_route() {
            assert(!routes_pool.is_empty());

            const auto route = routes_pool.get();
            routes_list[route].in_solution = true;

            depot_node.num_routes++;

            return route;
        }

        inline void release_route(const int route) {

            const auto prevRoute = routes_list[route].prev;
            const auto nextRoute = routes_list[route].next;

            routes_list[prevRoute].next = nextRoute;
            routes_list[nextRoute].prev = prevRoute;
            depot_node.num_routes--;

            // Head remove.
            if (depot_node.first_route == route) {
                depot_node.first_route = nextRoute;
            }

            reset_route(route);

            routes_pool.push(route);
        }

        inline bool is_missing_depot(const int route) const {
            return get_first_customer(route) == Solution::dummy_vertex;
        }

        void update_cumulative_route_loads(const int route) {

            assert(!is_route_empty(route));

            auto prev = routes_list[route].first_customer;

            customers_list[prev].load_before = instance.get_demand(prev);
            customers_list[prev].load_after = routes_list[route].load;

            auto curr = customers_list[prev].next;

            while (curr != instance.get_depot()) {

                customers_list[curr].load_before = customers_list[prev].load_before + instance.get_demand(curr);
                customers_list[curr].load_after = customers_list[prev].load_after - instance.get_demand(prev);

                prev = curr;
                curr = customers_list[curr].next;
            }
        }

        // Structure representing the depot.
        struct DepotNode {
            // Index of the first route in the route linked list.
            int first_route;
            // Current number of routes in the route linked list.
            int num_routes;
        };

        // Structure representing a customer.
        struct CustomerNode {
            // Index of the next customer in the route.
            int next;
            // Index of the previous customer in the route.
            int prev;
            // Index of the route serving this customer.
            int route_ptr;
            // Cumulative load sum from this customer up to the depot in this route.
            int load_after;
            // Cumulative load sum from the depot up to this customer (included) in this route.
            int load_before;
            // Cost of the arc (prev, this customer) where prev is the predecessor of this customer.
            double c_prev_curr;
        };

        // Structure representing a route.
        struct RouteNode {
            // Index of the first customer in the route.
            int first_customer;
            // Index of the last customer in the route.
            int last_customer;
            // Overall load of the route.
            int load;
            // Index of the next route in solution.
            int next;
            // Index of the previous route in solution.
            int prev;
            // Number of customers in the route.
            int size;
            // Whether customers of this route require an update to their `load_after` and `load_before`.
            bool needs_cumulative_load_update;
            // Whether this route is in solution.
            bool in_solution;
            // Cost of the arc (depot, last customer in this route).
            double c_prev_curr;
        };

        const Instance &instance;
        double solution_cost;

        // TODO: Is this really necessary?
        const int max_number_routes;

        FixedSizeValueStack<int> routes_pool;
        struct DepotNode depot_node;
        std::vector<RouteNode> routes_list;
        std::vector<CustomerNode> customers_list;
        cobra::LRUCache cache;

        enum class ActionType {
            INSERT_VERTEX,
            REMOVE_VERTEX,
            CREATE_ROUTE,
            REMOVE_ROUTE,
            REVERSE_ROUTE_PATH,
            CREATE_ONE_CUSTOMER_ROUTE,
            REMOVE_ONE_CUSTOMER_ROUTE
        };

        class Action {
        public:
            static Action insert_vertex(int route, int where, int vertex) {
                return Action(ActionType::INSERT_VERTEX, route, vertex, where);
            }
            static Action remove_vertex(int route, int vertex) {
                return Action(ActionType::REMOVE_VERTEX, route, vertex, Solution::dummy_vertex);
            }
            static Action create_route(int route) {
                return Action(ActionType::CREATE_ROUTE, route, Solution::dummy_vertex, Solution::dummy_vertex);
            }
            static Action remove_route(int route) {
                return Action(ActionType::REMOVE_ROUTE, route, Solution::dummy_vertex, Solution::dummy_vertex);
            }
            static Action reverse_route_path(int route, int begin, int end) {
                return Action(ActionType::REVERSE_ROUTE_PATH, route, begin, end);
            }
            static Action create_one_customer_route(int route, int customer) {
                return Action(ActionType::CREATE_ONE_CUSTOMER_ROUTE, route, customer, Solution::dummy_vertex);
            }
            static Action remove_one_customer_route(int route, int customer) {
                return Action(ActionType::REMOVE_ONE_CUSTOMER_ROUTE, route, customer, Solution::dummy_vertex);
            }
            ActionType type;
            int route;
            int i, j;

        private:
            Action(ActionType type, int route, int i, int j) : type(type), route(route), i(i), j(j) { }
        };

        // This is not very nice.
        std::vector<Action> undo_list1;
        std::vector<Action> do_list1;
        std::vector<Action> do_list2;

        static void apply_action(Solution &solution, const Action &action) {

            switch (action.type) {
            case ActionType::INSERT_VERTEX:
                if (solution.is_route_in_solution(action.route)) {
                    solution.insert_vertex_before<false>(action.route, action.j, action.i);
                } else {
                    assert(action.j == 0);  // depot
                    solution.build_one_customer_route<false>(action.i);
                }
                break;
            case ActionType::REMOVE_VERTEX:
                solution.remove_vertex<false>(action.route, action.i);
                break;
            case ActionType::CREATE_ROUTE:
                assert(!solution.is_route_in_solution(action.route));
#ifndef NDEBUG
                {
                    int route = solution.request_route();
                    assert(route == action.route);
                    solution.release_route(route);
                }
#endif
                break;
            case ActionType::REMOVE_ROUTE:
                assert(solution.is_route_empty(action.route));
                solution.remove_route<false>(action.route);
                break;
            case ActionType::REVERSE_ROUTE_PATH:
                solution.reverse_route_path<false>(action.route, action.i, action.j);
                break;
            case ActionType::CREATE_ONE_CUSTOMER_ROUTE:
                solution.build_one_customer_route<false>(action.i);
                break;
            case ActionType::REMOVE_ONE_CUSTOMER_ROUTE:
                assert(action.i != solution.instance.get_depot());
                assert(solution.is_customer_in_solution(action.i));
                assert(solution.is_route_in_solution(action.route));
                assert(solution.get_route_index(action.i) == action.route);
                solution.remove_vertex<false>(action.route, action.i);
                assert(solution.is_route_empty(action.route));
                solution.remove_route<false>(action.route);
                break;
            }
        }
    };

}  // namespace cobra


#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/AbstractOperator.hpp
// =====================================================================================================================
#ifndef _FILO2_ABSTRACTOPERATOR_HPP_
#define _FILO2_ABSTRACTOPERATOR_HPP_


// Update bits are used to restrict the update of SMDs for asymmetric neighborhoods. After a local search move is executed, if
// `updated_bits.at(i, UPDATE_BITS_FIRST)` is true for an affected vertex `i` identifies that move generators `(i, j)` where `i` is in first
// position need to be updated. Similarly, `updated_bits.at(i, UPDATE_BITS_SECOND)` identifies that move generators `(j, i)` where `i` is
// the second vertex require an update.
//
// For more info refer to Appendix B.2.0.1 of the FILO paper.
#define UPDATE_BITS_FIRST (0)
#define UPDATE_BITS_SECOND (1)

namespace cobra {

    // An abstract local search operator based on SMDs and GNs.
    class AbstractOperator : public NonCopyable<AbstractOperator> {
    public:
        AbstractOperator(const Instance& instance_, MoveGenerators& moves_, double tolerance_)
            : instance(instance_), moves(moves_), heap(moves.get_heap()), tolerance(tolerance_), update_bits(moves_.get_update_bits()) { }
        virtual ~AbstractOperator() = default;

        // Applies the operator to `solution`.
        virtual bool apply_rough_best_improvement(Solution& solution) = 0;

    protected:
        // Performs some setup useful during a local search cycle, if necessary.
        virtual void pre_processing(Solution& solution) = 0;

        // Computes the effect of `move` to `solution` without caring about whether its application would make `solution` infeasible. This
        // function is currently used only for debug purposes. For the actual move cost computation see for example `symmetric_init`.
        virtual double compute_cost(const Solution& solution, const MoveGenerator& move) = 0;

        // Returns whether applying `move` to `solution` would create a feasible solution.
        virtual bool is_feasible(Solution& solution, const MoveGenerator& move) = 0;

        // Applies `move` to `solution` and populates `affected_vertices` with the vertices `i` for which at least one move generator `(i,
        // j)` or `(j, i)` require an update.
        virtual void execute(Solution& solution, const MoveGenerator& move, SparseIntSet& affected_vertices) = 0;

        // Performs some final cleanup at the end of the local search cycle, if necessary.
        virtual void post_processing(Solution& solution) = 0;

        const Instance& instance;
        MoveGenerators& moves;
        MoveGeneratorsHeap& heap;
        const double tolerance;

        // It allows to identify whether `(i, j)`, `(j, i)` or both require an update after a move execution. Values are set during
        // `execute` for vertices affected by the move application. This data structure is shared across operator to minimize memory
        // occupation.
        Flat2DVector<bool>& update_bits;
    };

    // A base local search operator containing code which is operator independent such as SMDs initialization, update and search logic.
    // Templating is used to perform compile time inheritance.
    template <class T, bool handle_partial_solutions = false>
    class CommonOperator : public T {

    public:
        CommonOperator(const Instance& instance_, MoveGenerators& moves_, double tolerance_)
            : T(instance_, moves_, tolerance_)
            , timegen(moves_.get_timestamp_generator())
            , affected_vertices(instance_.get_vertices_num()) { }

        // Applies a local search cycle to `solution` and returns whether there were some improvements.
        bool apply_rough_best_improvement(Solution& solution) {
            T::heap.reset();

            T::pre_processing(solution);

            initialize_descriptors(solution);
            assert(__check_deltas(solution));


            auto improved = false;

            auto index = 0;

            while (index < T::heap.size()) {
                auto& move = *T::heap.spy(index++);

                if constexpr (handle_partial_solutions) {
                    if (!solution.is_vertex_in_solution(move.get_first_vertex()) ||
                        !solution.is_vertex_in_solution(move.get_second_vertex())) {
                        continue;
                    }
                }

                if (!T::is_feasible(solution, move)) {
                    continue;
                }

#ifndef NDEBUG
                auto old_cost = solution.get_cost();
#endif

                T::execute(solution, move, affected_vertices);

                assert(old_cost > solution.get_cost());
                assert(solution.is_feasible());

                improved = true;
                index = 0;

                descriptors_update(solution);
                assert(__check_deltas(solution));

                affected_vertices.clear();
            }

            T::post_processing(solution);

            return improved;
        }


    private:
        // Check the delta of heaped moves.
        bool __check_deltas(Solution& solution) {
            for (int i = 0; i < T::heap.size(); ++i) {
                auto& move = *T::heap.spy(i);

                if (!T::is_feasible(solution, move)) {
                    // Skip non feasible moves since the delta is wrong for inter-route only moves such as split and tails when i and j
                    // belong to the same route.
                    continue;
                }
                if (std::fabs(move.get_delta() - T::compute_cost(solution, move)) > 0.01) {
                    std::cout << "Operator: " << typeid(this).name() << "\n";
                    std::cout << "Error: delta cost mismatch!!\n";
                    std::cout << "Stored = " << move.get_delta() << "\n";
                    std::cout << "Computed = " << T::compute_cost(solution, move) << "\n";
                    int i = move.get_first_vertex();
                    int j = move.get_second_vertex();
                    std::cout << "\ti=" << i << "\n";
                    std::cout << "\tj=" << j << "\n";
                    int i_route = solution.get_route_index(i, j);
                    int j_route = solution.get_route_index(j, i);
                    solution.print(i_route);
                    solution.print(j_route);
                    return false;
                }
            }
            return true;
        }

        // Initializes SMDs at the beginning of a new local search cycle.
        inline void initialize_descriptors(const Solution& solution) {
            if constexpr (T::is_symmetric) {
                symmetric_init(solution);
            } else {
                asymmetric_init(solution);
            }
        }

        // Performs an initialization for a symmetric operator. Thus only one between (i, j) and (j, i) will be initialized and used during
        // the search.
        inline void symmetric_init(const Solution& solution) {
            const auto currenttime = timegen.get() + 1;
            auto& vtimestamp = T::moves.get_vertex_timestamp();

            auto depot = false;

            // Consider only moves involving vertices in the SVC.
            for (auto i = solution.get_svc_begin(); i != solution.get_svc_end(); i = solution.get_svc_next(i)) {

                if constexpr (handle_partial_solutions) {
                    if (!solution.is_vertex_in_solution(i)) {
                        continue;
                    }
                }

                // Postpone depot handling. This way we have better chances to compact move generators and reuse cached data.
                if (i == T::instance.get_depot()) {
                    depot = true;
                    continue;
                }

                // Compute a partial move application.
                const auto icache = T::prepare_cache12(solution, i);

                // Iterate over move generators `(i, j)` so as to exploit `icache`.
                for (auto move_i1st_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                    const auto& move_i1st = T::moves.get(move_i1st_index);
                    const auto j = move_i1st.get_second_vertex();

                    if constexpr (handle_partial_solutions) {
                        if (!solution.is_vertex_in_solution(j)) {
                            continue;
                        }
                    }

                    // Skip the move if we have already processed move `(j, i)`. This could happen since we might have both `i` and `j` in
                    // the SVC.
                    if (vtimestamp[j] == currenttime) {
                        continue;
                    }

                    // Always consider a fixed move generator between `(i, j)` and `(j, i)` identified by the base index.
                    const auto move_index = MoveGenerators::get_base_move_generator_index(move_i1st_index);
                    auto& move = T::moves.get(move_index);

                    // Compute the remaining partial move application.
                    const auto jcache = j == T::instance.get_depot() ? T::prepare_cache12(solution, j, i) : T::prepare_cache12(solution, j);

                    const auto delta = T::compute_cost(move, icache, jcache);

                    move.set_delta(delta);
                    move.set_heap_index(MoveGeneratorsHeap::unheaped);
                    if (move.get_delta() < -T::tolerance) {
                        T::heap.insert(&move);
                    }
                }

                vtimestamp[i] = currenttime;
            }

            // Do the same as above for the depot. Not super dry true.
            if (depot) {

                const auto i = T::instance.get_depot();

                for (auto move_i1st_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                    const auto& move_i1st = T::moves.get(move_i1st_index);
                    const auto j = move_i1st.get_second_vertex();

                    if constexpr (handle_partial_solutions) {
                        if (!solution.is_vertex_in_solution(j)) {
                            continue;
                        }
                    }

                    if (vtimestamp[j] == currenttime) {
                        continue;
                    }

                    const auto move_index = MoveGenerators::get_base_move_generator_index(move_i1st_index);
                    auto& move = T::moves.get(move_index);

                    const auto icache = T::prepare_cache12(solution, i, j);
                    // Note that since `i` is the depot, `j` cannot be the depot.
                    const auto jcache = T::prepare_cache12(solution, j);

                    const auto delta = T::compute_cost(move, icache, jcache);
                    move.set_delta(delta);
                    move.set_heap_index(MoveGeneratorsHeap::unheaped);
                    if (move.get_delta() < -T::tolerance) {
                        T::heap.insert(&move);
                    }
                }

                vtimestamp[i] = currenttime;
            }

            timegen.increment();
        }

        // Performs an initialization for an asymmetric operator. Both (i, j) and (j, i) are initialized and used throghout the search.
        inline void asymmetric_init(const Solution& solution) {

            const auto currenttime = timegen.get() + 1;

            auto& vtimestamp = T::moves.get_vertex_timestamp();

            auto depot = false;

            // To make the local search localized, we only consider move generators for which at least one between `i` and `j` are cached.
            for (auto i = solution.get_svc_begin(); i != solution.get_svc_end(); i = solution.get_svc_next(i)) {

                if constexpr (handle_partial_solutions) {
                    if (!solution.is_vertex_in_solution(i)) {
                        continue;
                    }
                }

                // Postpone depot handling. This way we have better chances to compact move generators and reuse cached data.
                if (i == T::instance.get_depot()) {
                    depot = true;
                    continue;
                }

                // Compute a partial move application where `i` is either the first vertex or the second vertex.
                const auto icache = T::prepare_cache12(solution, i);

                for (const auto move_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                    auto& move = T::moves.get(move_index);

                    const auto j = move.get_second_vertex();

                    if constexpr (handle_partial_solutions) {
                        if (!solution.is_vertex_in_solution(j)) {
                            continue;
                        }
                    }

                    // Skip the move if we have already processed move `(j, i)`. This could happen since we might have both `i` and `j` in
                    // the SVC.
                    if (vtimestamp[j] == currenttime) {
                        continue;
                    }

                    // Compute a partial move application where `j` is either the first or the second vertex.
                    const auto jcache = j == T::instance.get_depot() ? T::prepare_cache12(solution, j, i) : T::prepare_cache12(solution, j);

                    // Compute the actual move generator delta for (i, j) and (j, i).
                    const auto [delta1, delta2] = T::compute_cost_pair(move, icache, jcache);

                    move.set_delta(delta1);
                    move.set_heap_index(MoveGeneratorsHeap::unheaped);
                    if (move.get_delta() < -T::tolerance) {
                        T::heap.insert(&move);
                    }

                    const auto twin_move_index = MoveGenerators::get_twin_move_generator_index(move_index);
                    auto& twin_move = T::moves.get(twin_move_index);
                    twin_move.set_delta(delta2);
                    twin_move.set_heap_index(MoveGeneratorsHeap::unheaped);
                    if (twin_move.get_delta() < -T::tolerance) {
                        T::heap.insert(&twin_move);
                    }
                }

                vtimestamp[i] = currenttime;
            }

            if (depot) {

                const auto i = T::instance.get_depot();

                for (const auto move_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                    auto& move = T::moves.get(move_index);

                    const auto j = move.get_second_vertex();

                    if constexpr (handle_partial_solutions) {
                        if (!solution.is_vertex_in_solution(j)) {
                            continue;
                        }
                    }

                    if (vtimestamp[j] == currenttime) {
                        continue;
                    }

                    const auto icache = T::prepare_cache12(solution, i, j);
                    // Vertex `j` cannot be the depot since `i` is the depot.
                    const auto jcache = T::prepare_cache12(solution, j);

                    const auto [delta1, delta2] = T::compute_cost_pair(move, icache, jcache);

                    move.set_delta(delta1);
                    move.set_heap_index(MoveGeneratorsHeap::unheaped);
                    if (move.get_delta() < -T::tolerance) {
                        T::heap.insert(&move);
                    }

                    const auto twin_move_index = MoveGenerators::get_twin_move_generator_index(move_index);
                    auto& twin_move = T::moves.get(twin_move_index);
                    twin_move.set_delta(delta2);
                    twin_move.set_heap_index(MoveGeneratorsHeap::unheaped);
                    if (twin_move.get_delta() < -T::tolerance) {
                        T::heap.insert(&twin_move);
                    }
                }

                vtimestamp[i] = currenttime;
            }

            timegen.increment();
        }

        // Updates affected SMDs once a move is applied.
        inline void descriptors_update(const Solution& solution) {

            if constexpr (T::is_symmetric) {
                symmetric_update(solution);
            } else {
                asymmetric_update(solution);
            }
        }

        // Performs the update for a symmetric operator.
        inline void symmetric_update(const Solution& solution) {

            const auto currenttime = timegen.get() + 1;

            auto& vtimestamp = T::moves.get_vertex_timestamp();

            const auto heap_insert = [this](MoveGenerator& move, double delta) {
                if (delta > -T::tolerance) {

                    if (move.get_heap_index() != MoveGeneratorsHeap::unheaped) {
                        T::heap.remove(move.get_heap_index());
                    }

                    move.set_delta(delta);
                } else {

                    if (move.get_heap_index() == MoveGeneratorsHeap::unheaped) {
                        move.set_delta(delta);
                        T::heap.insert(&move);
                    } else {
                        T::heap.change_value(move.get_heap_index(), delta);
                    }
                }
            };

            auto depot = false;
            for (auto i : affected_vertices.get_elements()) {

                if constexpr (handle_partial_solutions) {
                    if (!solution.is_vertex_in_solution(i)) {
                        continue;
                    }
                }

                // Postpone depot handling. This way we have better chances to compact move generators and reuse cached data.
                if (i == T::instance.get_depot()) {
                    depot = true;
                    continue;
                }

                // Compute a partial move application.
                auto icache = T::prepare_cache12(solution, i);

                // Iterate over move generators `(i, j)` so as to exploit `icache`.
                for (auto move_i1st_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                    const auto& move_i1st = T::moves.get(move_i1st_index);
                    const auto j = move_i1st.get_second_vertex();

                    if constexpr (handle_partial_solutions) {
                        if (!solution.is_vertex_in_solution(j)) {
                            continue;
                        }
                    }

                    // Skip the move if we have already processed move `(j, i)`. This could happen since we might have both `i` and `j` in
                    // the SVC.
                    if (vtimestamp[j] == currenttime) {
                        continue;
                    }

                    // Always consider a fixed move generator between `(i, j)` and `(j, i)` identified by the base index.
                    const auto move_index = MoveGenerators::get_base_move_generator_index(move_i1st_index);
                    auto& move = T::moves.get(move_index);

                    const auto jcache = j == T::instance.get_depot() ? T::prepare_cache12(solution, j, i) : T::prepare_cache12(solution, j);

                    const auto delta = T::compute_cost(move, icache, jcache);
                    heap_insert(move, delta);
                }
            }

            if (depot) {

                const auto i = T::instance.get_depot();

                for (auto move_i1st_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                    const auto& move_i1st = T::moves.get(move_i1st_index);
                    const auto j = move_i1st.get_second_vertex();

                    if constexpr (handle_partial_solutions) {
                        if (!solution.is_vertex_in_solution(j)) {
                            continue;
                        }
                    }

                    if (vtimestamp[j] == currenttime) {
                        continue;
                    }

                    const auto move_index = MoveGenerators::get_base_move_generator_index(move_i1st_index);
                    auto& move = T::moves.get(move_index);

                    const auto icache = T::prepare_cache12(solution, i, j);
                    // Note that `j` cannot be the depot.
                    const auto jcache = T::prepare_cache12(solution, j);

                    const auto delta = T::compute_cost(move, icache, jcache);
                    heap_insert(move, delta);
                }

                vtimestamp[i] = currenttime;
            }

            timegen.increment();
        }


        inline void asymmetric_update(const Solution& solution) {

            const auto currenttime = timegen.get() + 1;

            auto& vtimestamp = T::moves.get_vertex_timestamp();

            const auto heap_insert = [this](MoveGenerator& move, double delta) {
                if (delta > -T::tolerance) {

                    if (move.get_heap_index() != MoveGeneratorsHeap::unheaped) {
                        T::heap.remove(move.get_heap_index());
                    }

                    move.set_delta(delta);
                } else {

                    if (move.get_heap_index() == MoveGeneratorsHeap::unheaped) {
                        move.set_delta(delta);
                        T::heap.insert(&move);
                    } else {
                        T::heap.change_value(move.get_heap_index(), delta);
                    }
                }
            };

            auto depot = false;
            for (auto i : affected_vertices.get_elements()) {

                if constexpr (handle_partial_solutions) {
                    if (!solution.is_vertex_in_solution(i)) {
                        continue;
                    }
                }

                // Postpone depot handling. This way we have better chances to compact move generators and reuse cached data.
                if (i == T::instance.get_depot()) {
                    depot = true;
                    continue;
                }

                const auto iupij = T::update_bits.at(i, UPDATE_BITS_FIRST);
                const auto iupji = T::update_bits.at(i, UPDATE_BITS_SECOND);

                // Perform a restricted update guided by the update bits state.
                if (iupij && iupji) {  // Update both `(i, j)` and `(j, i)`.

                    const auto icache = T::prepare_cache12(solution, i);

                    for (const auto move_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                        auto& move = T::moves.get(move_index);
                        const auto j = move.get_second_vertex();

                        if constexpr (handle_partial_solutions) {
                            if (!solution.is_vertex_in_solution(j)) {
                                continue;
                            }
                        }

                        // Move generators `(j, i)` and `(i, j)` may have been already updated. We need to check since update bits are not
                        // symmetric.
                        if (vtimestamp[j] == currenttime) {

                            const auto jupji = T::update_bits.at(j, UPDATE_BITS_FIRST);
                            const auto jupij = T::update_bits.at(j, UPDATE_BITS_SECOND);

                            if (jupji && jupij) {
                                // Both `(i, j)` and `(j, i)` were already updated.
                            } else if (jupji) {  // Move generator `(j, i)` was already updated, thus update `(i, j)` only.

                                const auto jcache = j == T::instance.get_depot() ? T::prepare_cache2(solution, j, i)
                                                                                 : T::prepare_cache2(solution, j);
                                const auto delta = T::compute_cost(move, icache, jcache);

                                heap_insert(move, delta);

                            } else if (jupij) {  // Move generator `(i, j)` was already updated, thus update `(j, i)` only.

                                const auto jcache = j == T::instance.get_depot() ? T::prepare_cache1(solution, j, i)
                                                                                 : T::prepare_cache1(solution, j);

                                const auto twin_move_index = MoveGenerators::get_twin_move_generator_index(move_index);
                                auto& twin_move = T::moves.get(twin_move_index);

                                const auto twin_delta = T::compute_cost(twin_move, jcache, icache);

                                heap_insert(twin_move, twin_delta);
                            }

                        } else {  // Move generators involving `j` were not updated before. Update both `(i, j)` and `(j, i)`.

                            const auto jcache = j == T::instance.get_depot() ? T::prepare_cache12(solution, j, i)
                                                                             : T::prepare_cache12(solution, j);

                            const auto twin_move_index = MoveGenerators::get_twin_move_generator_index(move_index);
                            auto& twin_move = T::moves.get(twin_move_index);

                            const auto [delta1, delta2] = T::compute_cost_pair(twin_move, icache, jcache);

                            heap_insert(move, delta1);
                            heap_insert(twin_move, delta2);
                        }
                    }

                } else if (iupij) {  // Update only `(i, j)`.

                    const auto icache = T::prepare_cache1(solution, i);

                    for (const auto move_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                        auto& move = T::moves.get(move_index);
                        const auto j = move.get_second_vertex();

                        if constexpr (handle_partial_solutions) {
                            if (!solution.is_vertex_in_solution(j)) {
                                continue;
                            }
                        }

                        if (vtimestamp[j] != currenttime ||               // Move gen of vertex `j` not process before ...
                            (vtimestamp[j] == currenttime &&              // ... or ...
                             !T::update_bits.at(j, UPDATE_BITS_SECOND)))  // move gen of vertex `j` were processed but `(i, j)` was not
                                                                          // updated because not required.
                        {

                            const auto jcache = j == T::instance.get_depot() ? T::prepare_cache2(solution, j, i)
                                                                             : T::prepare_cache2(solution, j);
                            const auto delta = T::compute_cost(move, icache, jcache);

                            heap_insert(move, delta);
                        }
                    }

                } else if (iupji) {  // Update only `(j, i)`.

                    const auto icache = T::prepare_cache2(solution, i);

                    for (const auto move_index : T::moves.get_move_generator_indices_involving_2nd(i)) {

                        auto& move = T::moves.get(move_index);
                        const auto j = move.get_first_vertex();

                        if constexpr (handle_partial_solutions) {
                            if (!solution.is_vertex_in_solution(j)) {
                                continue;
                            }
                        }

                        if (vtimestamp[j] != currenttime ||              // Move gen of vertex `j` not process before ...
                            (vtimestamp[j] == currenttime &&             // ... or ...
                             !T::update_bits.at(j, UPDATE_BITS_FIRST)))  // move gen of vertex `j` were processed but `(j, i)` was not
                                                                         // updated because not required.
                        {

                            const auto jcache = j == T::instance.get_depot() ? T::prepare_cache1(solution, j, i)
                                                                             : T::prepare_cache1(solution, j);
                            const auto delta = T::compute_cost(move, jcache, icache);

                            heap_insert(move, delta);
                        }
                    }
                }

                vtimestamp[i] = currenttime;
            }

            // Same as above but for the depot.
            if (depot) {

                const auto i = T::instance.get_depot();

                const auto iupij = T::update_bits.at(i, UPDATE_BITS_FIRST);
                const auto iupji = T::update_bits.at(i, UPDATE_BITS_SECOND);

                if (iupij && iupji) {

                    for (const auto move_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                        auto& move = T::moves.get(move_index);

                        const auto j = move.get_second_vertex();

                        if constexpr (handle_partial_solutions) {
                            if (!solution.is_vertex_in_solution(j)) {
                                continue;
                            }
                        }

                        if (vtimestamp[j] == currenttime) {

                            const auto jupji = T::update_bits.at(j, UPDATE_BITS_FIRST);
                            const auto jupij = T::update_bits.at(j, UPDATE_BITS_SECOND);

                            if (jupji && jupij) {
                            } else if (jupji) {

                                const auto icache = T::prepare_cache1(solution, i, j);
                                const auto jcache = T::prepare_cache2(solution, j);
                                const auto delta = T::compute_cost(move, icache, jcache);

                                heap_insert(move, delta);

                            } else if (jupij) {

                                const auto twin_move_index = MoveGenerators::get_twin_move_generator_index(move_index);
                                auto& twin_move = T::moves.get(twin_move_index);

                                const auto icache = T::prepare_cache2(solution, i, j);
                                const auto jcache = T::prepare_cache1(solution, j);
                                const auto twin_delta = T::compute_cost(twin_move, jcache, icache);

                                heap_insert(twin_move, twin_delta);
                            }

                        } else {

                            const auto icache = T::prepare_cache12(solution, i, j);
                            const auto jcache = T::prepare_cache12(solution, j);
                            const auto [delta1, delta2] = T::compute_cost_pair(move, icache, jcache);

                            heap_insert(move, delta1);

                            const auto twin_move_index = MoveGenerators::get_twin_move_generator_index(move_index);
                            auto& twin_move = T::moves.get(twin_move_index);
                            heap_insert(twin_move, delta2);
                        }
                    }

                } else if (iupij) {


                    for (const auto move_index : T::moves.get_move_generator_indices_involving_1st(i)) {

                        auto& move = T::moves.get(move_index);
                        const auto j = move.get_second_vertex();

                        if constexpr (handle_partial_solutions) {
                            if (!solution.is_vertex_in_solution(j)) {
                                continue;
                            }
                        }

                        if (vtimestamp[j] != currenttime || (vtimestamp[j] == currenttime && !T::update_bits.at(j, UPDATE_BITS_SECOND))) {

                            const auto icache = T::prepare_cache1(solution, i, j);
                            const auto jcache = T::prepare_cache2(solution, j);
                            const auto delta = T::compute_cost(move, icache, jcache);
                            heap_insert(move, delta);
                        }
                    }

                } else if (iupji) {

                    for (const auto move_index : T::moves.get_move_generator_indices_involving_2nd(i)) {

                        auto& move = T::moves.get(move_index);
                        const auto j = move.get_first_vertex();

                        if constexpr (handle_partial_solutions) {
                            if (!solution.is_vertex_in_solution(j)) {
                                continue;
                            }
                        }

                        if (vtimestamp[j] != currenttime || (vtimestamp[j] == currenttime && !T::update_bits.at(j, UPDATE_BITS_FIRST))) {

                            const auto icache = T::prepare_cache2(solution, i, j);
                            const auto jcache = T::prepare_cache1(solution, j);
                            const auto delta = T::compute_cost(move, jcache, icache);
                            heap_insert(move, delta);
                        }
                    }
                }

                vtimestamp[i] = currenttime;
            }

            // Reset the update bits associated with affected vertices.
            for (auto i : affected_vertices.get_elements()) {
                T::update_bits.at(i, UPDATE_BITS_FIRST, false);
                T::update_bits.at(i, UPDATE_BITS_SECOND, false);
            }

            timegen.increment();
        }

        // Generate unique increasing numbers to tag updates.
        TimestampGenerator& timegen;

        // Set of vertices affected by a move application. This set together with `update_bits` define the move generators requiring an
        // update.
        SparseIntSet affected_vertices;
    };


}  // namespace cobra
#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/EjectionChain.hpp
// =====================================================================================================================
#ifndef _F4D_EJECTIONCHAIN_HPP_
#define _F4D_EJECTIONCHAIN_HPP_


// =====================================================================================================================
// base/BitMatrix.hpp
// =====================================================================================================================
#ifndef _FILO2_BITMATRIX_HPP_
#define _FILO2_BITMATRIX_HPP_

#include <cmath>
#include <vector>


// =====================================================================================================================
// base/SmallFlatSet.hpp
// =====================================================================================================================
#ifndef _FILO2_SMALLFLATSET_HPP_
#define _FILO2_SMALLFLATSET_HPP_


#include <cstddef>

namespace cobra {

    template <typename Value, Value emptyValue, int maxSize, class op = identity_functor<Value>>
    class SmallFlatSet {

        static_assert(maxSize > 0, "Needs a positive value size.");
        static_assert(std::is_integral_v<decltype(maxSize)>, "Needs a integral type for maxSize");
        static_assert(maxSize * 5 / 4 <= (1 << 16), "Choose a smalle maxSize.");
        static constexpr int next2pow(int v) {
            v--;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            return ++v;
        }
        static_assert(next2pow(maxSize * 5 / 4) * sizeof(Value) <= (1 << 16), "Maximum memory occupation of 65KB.");

    public:
        class custom_iterator {
            friend class SmallFlatSet<Value, emptyValue, maxSize, op>;

        private:
            custom_iterator(Value* _base, Value* _end) : base(_base), end(_end) {
                while (base != end && *base == emptyValue) ++base;
            };

        public:
            inline auto& operator*() {
                return *base;
            }

            inline auto operator->() {
                return base;
            }

            inline auto& operator++() {
                do {
                    ++base;
                } while (base != end && *base == emptyValue);
                return *this;
            }

            inline auto operator!=(const custom_iterator x) {
                return x.base != base;
            }

            inline auto operator==(const custom_iterator x) {
                return x.base == base;
            }

        private:
            Value* base;
            const Value* end;
        };

    public:
        SmallFlatSet() {
            for (auto& p : buffer) p = emptyValue;
        };

        inline Value& find(const Value v) {
            auto index = op()(v) & realSizem1;
            auto value = buffer[index];
            while (value != v && value != emptyValue) {
                index = (index + 1) & realSizem1;
                value = buffer[index];
            }
            return buffer[index];
        }

        inline bool insert(const Value v) {
            auto& candidate_place = find(v);
            if (candidate_place != emptyValue) return false;  // Element already there.

            candidate_place = v;
            return true;
        }

        inline bool insert_or_assign(const Value v) {
            auto& candidate_place = find(v);
            candidate_place = v;

            return true;
        }

        inline auto& operator[](Value v) {
            auto& value = find(v);
            value = v;  // No check on sz, we need to decide if we want to check or not.
            return value;
        }

        inline void clear() {
            for (auto& p : buffer) p = emptyValue;
        }

        inline size_t count(Value v) {
            return static_cast<size_t>(find(v) != emptyValue);
        }

        inline auto begin() {
            return custom_iterator(buffer, buffer + realSize);
        };

        inline auto end() {
            return custom_iterator(buffer + realSize, buffer + realSize);
        };

    private:
        // Why 5/4 do you ask? Clearly a well thought value, not at all the nearest
        // small fraction that transform 25 to ~32.
        constexpr static int realSize = next2pow(maxSize * 5 / 4);
        constexpr static int realSizem1 = realSize - 1;

    public:
        Value buffer[realSize];
    };

}  // namespace cobra

#endif
// ---- (continuing base/BitMatrix.hpp) ---------------------------------------------------------------------------

namespace cobra {
    template <int maxSize>
    class BitMatrix : NonCopyable<BitMatrix<maxSize>> {
    public:
        BitMatrix(int rows) : data(rows) { }

        inline void reset(int row) {
            data[row].clear();
        }

        inline void set(int row, int entry) {
            data[row].insert(entry);
        }

        inline bool is_set(int row, int entry) {
            return static_cast<bool>(data[row].count(entry));
        }

        inline void overwrite(int source_row, int destination_row) {
            data[destination_row] = data[source_row];
        }

        inline auto& get_set_entries_possibly_with_duplicates(int row) {
            return data[row];
        }

    private:
        std::vector<SmallFlatSet<unsigned int, static_cast<unsigned int>(~0), maxSize>> data;
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/EjectionChain.hpp) ----------------------------------------------------------------

// =====================================================================================================================
// base/SmallFlatMap.hpp
// =====================================================================================================================
#ifndef _FILO2_SMALLFLATMAP_HPP_
#define _FILO2_SMALLFLATMAP_HPP_


#include <cstddef>
#include <utility>

namespace cobra {

    template <typename Key, typename Value, Key emptyKey, int maxSize, class op = identity_functor<Key>>
    class SmallFlatMap {

        using KVpair = std::pair<Key, Value>;
        using KVpair_ptr = KVpair*;

        static_assert(maxSize > 0, "Needs a positive value size.");
        static_assert(std::is_integral_v<decltype(maxSize)>, "Needs a integral type for maxSize");
        static_assert(maxSize * 5 / 4 <= (1 << 16), "Choose a smaller maxSize.");
        static constexpr int next2pow(int v) {
            v--;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            return ++v;
        }
        static_assert(next2pow(maxSize * 5 / 4) * sizeof(KVpair) <= (1 << 16), "Maximum memory occupation of 65KB.");

    public:
        class custom_iterator {
            friend class SmallFlatMap<Key, Value, emptyKey, maxSize, op>;

        private:
            custom_iterator(KVpair_ptr _base, KVpair_ptr _end) : base(_base), end(_end) {
                while (base != end && base->first == emptyKey) ++base;
            };

        public:
            inline auto& operator*() {
                return *base;
            }

            inline auto operator->() {
                return base;
            }

            inline auto& operator++() {
                do {
                    ++base;
                } while (base != end && base->first == emptyKey);
                return *this;
            }

            inline auto operator!=(const custom_iterator x) {
                return x.base != base;
            }

            inline auto operator==(const custom_iterator x) {
                return x.base == base;
            }

        private:
            KVpair_ptr base;
            const KVpair_ptr end;
        };

    public:
        SmallFlatMap() {
            for (auto& p : buffer) p.first = emptyKey;
        };

        inline std::pair<Key, Value>& find(const Key k) {
            auto index = op()(k) & realSizem1;
            auto key = buffer[index].first;
            while (key != k && key != emptyKey) {
                index = (index + 1) & realSizem1;
                key = buffer[index].first;
            }
            return buffer[index];
        }

        inline bool insert(const Key k, const Value v) {
            auto& candidate_place = find(k);
            if (candidate_place.first != emptyKey) return false;  // Element already there.

            candidate_place = {k, v};
            return true;
        }

        inline auto& operator[](Key k) {
            auto& kv = find(k);
            kv.first = k;  // No check on sz, we need to decide if we want to check or not.
            return kv.second;
        }

        inline void clear() {
            for (auto& p : buffer) p.first = emptyKey;
        }

        inline size_t count(Key k) {
            return static_cast<size_t>(find(k).first != emptyKey);
        }

        inline auto begin() {
            return custom_iterator(buffer, buffer + realSize);
        };

        inline auto end() {
            return custom_iterator(buffer + realSize, buffer + realSize);
        };

    private:
        // Why 5/4 do you ask? Clearly a well thought value, not at all the nearest
        // small fraction that transform 25 to ~32.
        constexpr static int realSize = next2pow(maxSize * 5 / 4);
        constexpr static int realSizem1 = realSize - 1;

    public:
        std::pair<Key, Value> buffer[realSize];
    };
}  // namespace cobra

#endif
// ---- (continuing localsearch/EjectionChain.hpp) ----------------------------------------------------------------

namespace cobra {

    // An implementation of AbstractOperator for the ejection chain local search operator.
    template <int max_relocation_nodes = 25>
    class EjectionChain : public AbstractOperator {

    public:
        static constexpr bool is_symmetric = false;

        EjectionChain(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_), forbidden_i(max_relocation_nodes), forbidden_j(max_relocation_nodes) {
            relocation_nodes.resize(max_relocation_nodes);
        }

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            auto delta = 0.0;

            if (j != iNext) {
                delta = -solution.get_cost_prev_vertex(iRoute, i) - solution.get_cost_prev_vertex(iRoute, iNext) +
                        this->instance.get_cost(iPrev, iNext) - solution.get_cost_prev_vertex(jRoute, j) +
                        this->instance.get_cost(jPrev, i) + moves.get_edge_cost(move);
            }

            return delta;
        }

        // The feasibility step for the ejection chain is more complex than that of other operators. In this context, we use the move
        // generator as the starting point for a tree of relocations.
        bool is_feasible(Solution &solution, const MoveGenerator &generating_move) override {

            // Relocate node index: number of generated tree nodes.
            short rni = 0;

            // Reset the index of the feasible relocation chain.
            feasible_rni = -1;

            // We first check whether the current `generating_move` is already a feasible relocate move. If it is the case, we just apply it
            // without further searching for ejection chains.
            // The following code is into a block to avoid hiding subsequent variables.
            {

                auto i = generating_move.get_first_vertex();
                auto j = generating_move.get_second_vertex();

                auto iRoute = solution.get_route_index(i, j);
                auto jRoute = solution.get_route_index(j, i);

                auto iPrev = solution.get_prev_vertex(iRoute, i);
                auto iNext = solution.get_next_vertex(iRoute, i);
                auto jPrev = solution.get_prev_vertex(jRoute, j);

                assert(j != iNext);

                relocation_nodes[rni].move = &generating_move;

                if (iRoute == jRoute ||
                    (solution.get_route_load(jRoute) + this->instance.get_demand(i) <= this->instance.get_vehicle_capacity())) {
                    feasible_rni = 0;
                    relocation_nodes[0].predecessor = -1;
                    forbidden_i.reset(0);
                    forbidden_j.reset(0);
                    forbidden_i.set(0, iPrev);
                    forbidden_i.set(0, i);
                    forbidden_i.set(0, iNext);
                    forbidden_i.set(0, jPrev);
                    forbidden_i.set(0, j);
                    return true;
                }

                // If `generating_move` is not feasible by itself, we start a relocation chain.
                relocation_nodes[rni].delta_sum = generating_move.get_delta();

                forbidden_i.reset(rni);
                forbidden_i.set(rni, iPrev);
                forbidden_i.set(rni, jPrev);

                forbidden_j.reset(rni);
                forbidden_j.set(rni, i);
                forbidden_j.set(rni, iNext);
                forbidden_j.set(rni, j);

                relocation_nodes[rni].modified_routes_loads.clear();
                relocation_nodes[rni].modified_routes_loads[iRoute] = solution.get_route_load(iRoute) - this->instance.get_demand(i);
                relocation_nodes[rni].modified_routes_loads[jRoute] = solution.get_route_load(jRoute) + this->instance.get_demand(i);
                relocation_nodes[rni].predecessor = -1;

                relo_heap.reset();
                relo_heap.insert(&relocation_nodes[rni]);
                rni++;
            }

            while (!relo_heap.empty()) {

                auto &curr = *relo_heap.get();
                const auto curr_index = index_of(relocation_nodes, curr);

                // Retrieve the route from which we would like to remove some vertex.
                const auto iRoute = solution.get_route_index(curr.move->get_second_vertex());

                // Retrieve the updated `iRoute` load (`iRoute` will always be in the map).
                assert(curr.modified_routes_loads.count(iRoute));
                const auto iRoute_load = curr.modified_routes_loads[iRoute];

                // Scan `iRoute` searching for customers that when removed will make the route feasible.
                for (auto i = solution.get_first_customer(iRoute); i != this->instance.get_depot(); i = solution.get_next_vertex(i)) {

                    // Check whether removing `i` is enough to restore the `iRoute` feasibility.
                    const auto iDemand = this->instance.get_demand(i);
                    if (iRoute_load - iDemand > this->instance.get_vehicle_capacity()) {
                        continue;
                    }

                    // Check whether `i` can be removed. This takes into account route segments that were already involved in some changes.
                    // For them we do not allow further edits.
                    if (forbidden_i.is_set(curr_index, i) || forbidden_j.is_set(curr_index, i)) {
                        continue;
                    }

                    const auto iPrev = solution.get_prev_vertex(iRoute, i);
                    const auto iNext = solution.get_next_vertex(iRoute, i);

                    // Since we removed the explicit cost matrix, every access to `instance.get_cost` is extremely expensive. Especially
                    // because here it is happening in the core of this loop. We are thus using all possible ways to postpone or cache
                    // accesses to the cost matrix.
                    bool iCost_computed = false;
                    double iCost = 0.0;

                    // Retrieve active move generators where `i` is the first vertex.
                    for (const auto move_index : this->moves.get_move_generator_indices_involving_1st(i)) {

                        auto &move = this->moves.get(move_index);
                        assert(move.get_first_vertex() == i);

                        const auto j = move.get_second_vertex();

                        // Make sure `j` can the target of a relocation.
                        if (j == this->instance.get_depot() || forbidden_j.is_set(curr_index, j)) {
                            continue;
                        }

                        // We want to relocate into a different route to make space in the current one.
                        const auto jRoute = solution.get_route_index(j);
                        if (jRoute == iRoute) {
                            continue;
                        }

                        // We might have already worker with `jRoute`, we thus need to retrieve the updated load.
                        auto jRoute_load = [&] {
                            if (const auto &pair = curr.modified_routes_loads.find(jRoute); pair.first != 0) {
                                return pair.second;
                            } else {
                                return solution.get_route_load(jRoute);
                            }
                        }();

                        const auto jPrev = solution.get_prev_vertex(jRoute, j);

                        // The above cycle scans active move generators `(i, j)` that might not be initialized. We can easily check that by
                        // checking whether
                        // 1. the given move generator is heaped or
                        // 2. the move generator is not in the heap but its value was previously computed and updated.
                        if (move.get_heap_index() == MoveGeneratorsHeap::unheaped && !move.is_computed_for_ejch()) {

                            if (!iCost_computed) {
                                iCost = -solution.get_cost_prev_customer(i) - solution.get_cost_prev_vertex(iRoute, iNext) +
                                        this->instance.get_cost(iPrev, iNext);
                                iCost_computed = true;
                            }

                            const auto correct_delta = iCost - solution.get_cost_prev_customer(j) + this->instance.get_cost(jPrev, i) +
                                                       this->moves.get_edge_cost(move);
                            move.set_delta(correct_delta);
                            move.set_computed_for_ejch(true);
                            computed_for_ejch.emplace_back(move_index);
                        }
                        assert(std::abs(move.get_delta() - this->compute_cost(solution, move)) < 0.01);

                        // As a pruning strategy we only consider relocations that keep the chain improving.
                        if (move.get_delta() + curr.delta_sum > -this->tolerance) {
                            continue;
                        }

                        // If we reach this point it means that move `(i, j)` restores `iRoute` feasibily (possibly violating the `jRoute`
                        // one). We thus create a relocation node.
                        relocation_nodes[rni].move = &move;
                        relocation_nodes[rni].delta_sum = curr.delta_sum + move.get_delta();

                        forbidden_i.overwrite(curr_index, rni);
                        forbidden_i.set(rni, iPrev);
                        forbidden_i.set(rni, jPrev);

                        forbidden_j.overwrite(curr_index, rni);
                        forbidden_j.set(rni, i);
                        forbidden_j.set(rni, iNext);
                        forbidden_j.set(rni, j);

                        relocation_nodes[rni].modified_routes_loads = curr.modified_routes_loads;
                        relocation_nodes[rni].modified_routes_loads[iRoute] = iRoute_load - iDemand;
                        relocation_nodes[rni].modified_routes_loads[jRoute] = jRoute_load + iDemand;

                        relocation_nodes[rni].predecessor = curr_index;
                        relo_heap.insert(&relocation_nodes[rni]);

                        // If also `jRoute` is feasible we have found a feasible chain!
                        if (jRoute_load + iDemand <= this->instance.get_vehicle_capacity()) {
                            feasible_rni = rni;
                            goto end;
                        }

                        rni++;

                        if (rni == max_relocation_nodes) {
                            goto end;
                        }
                    }
                }
            }

        end:
            return feasible_rni != -1;
        }

        inline void execute(Solution &solution, __attribute__((unused)) const MoveGenerator &generating_move,
                            SparseIntSet &affected_vertices) override {

            for (auto i : forbidden_i.get_set_entries_possibly_with_duplicates(feasible_rni)) {
                affected_vertices.insert(i);
            }
            for (auto j : forbidden_j.get_set_entries_possibly_with_duplicates(feasible_rni)) {
                affected_vertices.insert(j);
            }

            // Reset some cached deltas associated with affected vertices.
            for (const int i : affected_vertices.get_elements()) {
                for (const int move_index : moves.get_move_generator_indices_involving(i)) {
                    moves.get(move_index).set_computed_for_ejch(false);
                    moves.get(move_index + 1).set_computed_for_ejch(false);
                }
            }

            for (auto ptr = feasible_rni; ptr != -1; ptr = relocation_nodes[ptr].predecessor) {
                const auto &move = relocation_nodes[ptr].move;

                const auto i = move->get_first_vertex();
                const auto j = move->get_second_vertex();

                const auto iRoute = solution.get_route_index(i, j);
                const auto jRoute = solution.get_route_index(j, i);

                this->update_bits.at(solution.get_prev_vertex(iRoute, i), UPDATE_BITS_FIRST, true);
                this->update_bits.at(i, UPDATE_BITS_FIRST, true);
                this->update_bits.at(i, UPDATE_BITS_SECOND, true);
                const auto iNext = solution.get_next_vertex(iRoute, i);
                this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
                this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
                this->update_bits.at(j, UPDATE_BITS_FIRST, true);
                this->update_bits.at(j, UPDATE_BITS_SECOND, true);
                this->update_bits.at(solution.get_prev_vertex(jRoute, j), UPDATE_BITS_FIRST, true);

                solution.remove_vertex(iRoute, i);
                solution.insert_vertex_before(jRoute, j, i);

                if (solution.is_route_empty(iRoute)) {
                    solution.remove_route(iRoute);
                }
            }

            assert(solution.is_feasible());
        }

        void post_processing(__attribute__((unused)) Solution &solution) override {
            // Reset remaining cached deltas.
            for (const int move_index : computed_for_ejch) {
                const int base_index = move_index & (~1);
                const int twin_index = base_index + 1;
                moves.get(base_index).set_computed_for_ejch(false);
                moves.get(twin_index).set_computed_for_ejch(false);
            }
            computed_for_ejch.clear();
        }

        struct Cache12 {
            int v, prev, next;
            double vrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);

            // c.v = i in (i, j)
            c.vrem = -solution.get_cost_prev_customer(c.v) - solution.get_cost_prev_vertex(route, c.next) +
                     this->instance.get_cost(c.prev, c.next);
            // c.v = j in (i, j)
            c.prevrem = -solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {
            assert(backup != instance.get_depot());

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);

            // c.v = i in (i, j)
            c.vrem = -solution.get_cost_prev_depot(route) - solution.get_cost_prev_customer(c.next) +
                     this->instance.get_cost(c.prev, c.next);
            // c.v = j in (i, j)
            c.prevrem = -solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto delta1 = j.v != i.next ? i.vrem + j.prevrem + this->instance.get_cost(j.prev, i.v) + c_iv_jv : 0.0;
            const auto delta2 = i.v != j.next ? j.vrem + i.prevrem + this->instance.get_cost(i.prev, j.v) + c_iv_jv : 0.0;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, next;
            double vrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);

            c.vrem = -solution.get_cost_prev_customer(c.v) - solution.get_cost_prev_vertex(route, c.next) +
                     this->instance.get_cost(c.prev, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            assert(backup != instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.vrem = -solution.get_cost_prev_depot(route) - solution.get_cost_prev_customer(c.next) +
                     this->instance.get_cost(c.prev, c.next);
            return c;
        }

        struct Cache2 {
            int v, prev;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.prevrem = -solution.get_cost_prev_customer(c.v);
            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            assert(backup != instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevrem = -solution.get_cost_prev_depot(route);
            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {
            return j.v != i.next ? i.vrem + j.prevrem + this->instance.get_cost(j.prev, i.v) + this->moves.get_edge_cost(move) : 0.0;
        }

    private:
        static constexpr int heap_unheaped = -1;
        static constexpr auto max_chain_length = max_relocation_nodes;

        // Relocation node.
        struct Relocation {
            short heap_index = heap_unheaped;
            short predecessor = 0;
            double delta_sum = 0.0;
            const MoveGenerator *move = nullptr;
            SmallFlatMap<int, int, 0, 25> modified_routes_loads;
        };

        BitMatrix<2 * max_chain_length + 3> forbidden_i;
        BitMatrix<3 * max_chain_length> forbidden_j;

        std::vector<Relocation> relocation_nodes;
        short feasible_rni;

        std::vector<int> computed_for_ejch;

        BinaryHeapPtr<Relocation, &Relocation::heap_index, &Relocation::delta_sum> relo_heap;
        inline int index_of(std::vector<Relocation> &nodes, Relocation &node) {
            return &node - nodes.data();
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/OneOneExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_ONEONEEXCHANGE_HPP_
#define _FILO2_ONEONEEXCHANGE_HPP_


namespace cobra {

    class OneOneExchange : public AbstractOperator {

    public:
        OneOneExchange(const Instance& instance_, MoveGenerators& moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution& solution) override { }

        inline double compute_cost(const Solution& solution, const MoveGenerator& move) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);

            const auto iRem = -solution.get_cost_prev_vertex(iRoute, i) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jPrevRem = -solution.get_cost_prev_vertex(jRoute, jPrev) - solution.get_cost_prev_vertex(jRoute, j);
            const auto iAdd = +this->instance.get_cost(jPrevPrev, i) + this->instance.get_cost(i, j);
            const auto jPrevAdd = +this->instance.get_cost(iPrev, jPrev) + this->instance.get_cost(jPrev, iNext);

            return iAdd + jPrevAdd + iRem + jPrevRem;
        }

        inline bool is_feasible(Solution& solution, const MoveGenerator& move) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto i_route = solution.get_route_index(i, j);
            const auto j_route = solution.get_route_index(j, i);

            const auto j_prev = solution.get_prev_vertex(j_route, j);


            return (i_route != j_route && j_prev != this->instance.get_depot() &&
                    solution.get_route_load(i_route) - this->instance.get_demand(i) + this->instance.get_demand(j_prev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(j_route) - this->instance.get_demand(j_prev) + this->instance.get_demand(i) <=
                        this->instance.get_vehicle_capacity()) ||
                   (i_route == j_route && i != j_prev && j_prev != solution.get_next_vertex(i_route, i));
        }

        inline void execute(Solution& solution, const MoveGenerator& move, SparseIntSet& storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jNext = solution.get_next_vertex(jRoute, j);

            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);

            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);

            solution.remove_vertex(iRoute, i);
            solution.insert_vertex_before(jRoute, j, i);

            solution.remove_vertex(jRoute, jPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrev);
        }

        void post_processing(__attribute__((unused)) Solution& solution) override { }

        struct Cache12 {
            int v, prev, next, prevprev;
            double vrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution& solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);

            // c.v = i in (i, j)
            c.vrem = -solution.get_cost_prev_customer(c.v) - solution.get_cost_prev_vertex(route, c.next);
            // c.v = j in (i, j)
            c.prevrem = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution& solution, int vertex, int backup) {
            assert(backup != instance.get_depot());

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);

            // c.v = i in (i, j)
            c.vrem = -solution.get_cost_prev_depot(route) - solution.get_cost_prev_customer(c.next);
            // c.v = j in (i, j)
            c.prevrem = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator& move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto c_iprev_jprev = this->instance.get_cost(i.prev, j.prev);

            const auto delta1 = this->instance.get_cost(j.prevprev, i.v) + c_iv_jv + c_iprev_jprev +
                                this->instance.get_cost(j.prev, i.next) + i.vrem + j.prevrem;
            const auto delta2 = this->instance.get_cost(i.prevprev, j.v) + c_iv_jv + c_iprev_jprev +
                                this->instance.get_cost(i.prev, j.next) + j.vrem + i.prevrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, next;
            double vrem;
        };

        inline Cache1 prepare_cache1(const Solution& solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(vertex);
            c.prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.vrem = -solution.get_cost_prev_customer(c.v) - solution.get_cost_prev_vertex(route, c.next);
            return c;
        }

        inline Cache1 prepare_cache1(const Solution& solution, int vertex, int backup) {
            assert(backup != instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.vrem = -solution.get_cost_prev_depot(route) - solution.get_cost_prev_customer(c.next);
            return c;
        }

        struct Cache2 {
            int v, prev, prevprev;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution& solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevrem = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_customer(c.v);
            return c;
        }

        inline Cache2 prepare_cache2(const Solution& solution, int vertex, int backup) {
            assert(backup != instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevrem = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_depot(route);
            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator& move, const C1 i, const C2 j) {

            const auto delta = this->instance.get_cost(j.prevprev, i.v) + this->moves.get_edge_cost(move) +
                               this->instance.get_cost(i.prev, j.prev) + this->instance.get_cost(j.prev, i.next) + i.vrem + j.prevrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/OneZeroExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_ONEZEROEXCHANGE_HPP_
#define _FILO2_ONEZEROEXCHANGE_HPP_


namespace cobra {

    class OneZeroExchange : public AbstractOperator {

    public:
        OneZeroExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            return -solution.get_cost_prev_vertex(iRoute, i) - solution.get_cost_prev_vertex(iRoute, iNext) +
                   this->instance.get_cost(iPrev, iNext) - solution.get_cost_prev_vertex(jRoute, j) + this->instance.get_cost(jPrev, i) +
                   this->instance.get_cost(i, j);
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            return (iRoute != jRoute &&
                    solution.get_route_load(jRoute) + this->instance.get_demand(i) <= this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != solution.get_next_vertex(iRoute, i));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(jPrev);
            storage.insert(j);

            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);

            solution.remove_vertex(iRoute, i);
            solution.insert_vertex_before(jRoute, j, i);

            if (solution.is_route_empty(iRoute)) {
                solution.remove_route(iRoute);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, next;
            double vrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(vertex);
            c.prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);

            // c.v = i in (i, j)
            c.vrem = -solution.get_cost_prev_customer(c.v) - solution.get_cost_prev_vertex(route, c.next) +
                     this->instance.get_cost(c.prev, c.next);
            // c.v = j in (i, j)
            c.prevrem = -solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);

            // c.v = i in (i, j)
            c.vrem = -solution.get_cost_prev_depot(route) - solution.get_cost_prev_customer(c.next) +
                     this->instance.get_cost(c.prev, c.next);
            // c.v = j in (i, j)
            c.prevrem = -solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto delta1 = i.vrem + j.prevrem + this->instance.get_cost(j.prev, i.v) + c_iv_jv;
            const auto delta2 = j.vrem + i.prevrem + this->instance.get_cost(i.prev, j.v) + c_iv_jv;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, next;
            double vrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            const auto route = solution.get_route_index(vertex);
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.vrem = -solution.get_cost_prev_customer(c.v) - solution.get_cost_prev_vertex(route, c.next) +
                     this->instance.get_cost(c.prev, c.next);
            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.vrem = -solution.get_cost_prev_depot(route) - solution.get_cost_prev_customer(c.next) +
                     this->instance.get_cost(c.prev, c.next);
            return c;
        }

        struct Cache2 {
            int v, prev;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.prevrem = -solution.get_cost_prev_customer(c.v);
            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevrem = -solution.get_cost_prev_depot(route);
            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {
            return i.vrem + j.prevrem + this->instance.get_cost(j.prev, i.v) + this->moves.get_edge_cost(move);
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevThreeOneExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTHREEONEEXCHANGE_HPP_
#define _FILO2_REVTHREEONEEXCHANGE_HPP_


namespace cobra {

    class RevThreeOneExchange : public AbstractOperator {
    public:
        RevThreeOneExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jNext) - solution.get_cost_prev_vertex(jRoute, jNextNext);

            const auto iSequenceAdd = +this->instance.get_cost(jNextNext, iPrevPrev) + this->instance.get_cost(i, j);
            const auto jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jNext) + this->instance.get_cost(jNext, iNext);

            return iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    jNext != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jNext) + this->instance.get_demand(i) +
                            this->instance.get_demand(iPrev) + this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jNext) - this->instance.get_demand(i) -
                            this->instance.get_demand(iPrev) - this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && j != iPrevPrev && jNext != iPrevPrev &&
                    jNext != solution.get_prev_vertex(iRoute, iPrevPrev));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);
            const auto iPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);
            const auto jNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNext);

            storage.insert(iPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);
            storage.insert(jNextNextNextNext);

            this->update_bits.at(iPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, jNextNext, i);
            solution.insert_vertex_before(jRoute, jNextNext, iPrev);
            solution.insert_vertex_before(jRoute, jNextNext, iPrevPrev);

            solution.remove_vertex(jRoute, jNext);

            solution.insert_vertex_before(iRoute, iNext, jNext);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next, prevprev, prevprevprev, nextnext;
            double sequrem, nextrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.nextnext = solution.get_next_vertex(route, c.next);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);

            // c.v = i in (i, j)
            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next;
            // c.v = j in (i, j)
            c.nextrem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnext);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {


            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.nextnext = solution.get_next_vertex(c.next);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);

            // c.v = i in (i, j)
            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next;
            // c.v = j in (i, j)
            c.nextrem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnext);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto c_inext_jnext = this->instance.get_cost(j.next, i.next);

            const auto delta1 = this->instance.get_cost(j.nextnext, i.prevprev) + c_iv_jv +
                                this->instance.get_cost(i.prevprevprev, j.next) + c_inext_jnext + i.sequrem + j.nextrem;
            const auto delta2 = this->instance.get_cost(i.nextnext, j.prevprev) + c_iv_jv +
                                this->instance.get_cost(j.prevprevprev, i.next) + c_inext_jnext + j.sequrem + i.nextrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, next, prevprev, prevprevprev;
            double sequrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);
            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);
            return c;
        }

        struct Cache2 {
            int v, next, nextnext;
            double nextrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);
            c.nextnext = solution.get_next_vertex(route, c.next);
            c.nextrem = -solution.get_cost_prev_vertex(route, c.next) - solution.get_cost_prev_vertex(route, c.nextnext);
            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            c.nextnext = solution.get_next_vertex(c.next);
            c.nextrem = -solution.get_cost_prev_customer(c.next) - solution.get_cost_prev_vertex(route, c.nextnext);
            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {
            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto c_inext_jnext = this->instance.get_cost(j.next, i.next);

            return this->instance.get_cost(j.nextnext, i.prevprev) + c_iv_jv + this->instance.get_cost(i.prevprevprev, j.next) +
                   c_inext_jnext + i.sequrem + j.nextrem;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevThreeThreeExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTHREETHREEEXCHANGE_HPP_
#define _FILO2_REVTHREETHREEEXCHANGE_HPP_


namespace cobra {

    template <bool reverse_both_strings = false>
    class RevThreeThreeExchange : public AbstractOperator {
    public:
        RevThreeThreeExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);
            const auto jNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNext);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jNext) -
                                      solution.get_cost_prev_vertex(jRoute, jNextNextNextNext);

            const auto iSequenceAdd = +this->instance.get_cost(jNextNextNextNext, iPrevPrev) + this->instance.get_cost(i, j);

            double jSequenceAdd;
            if constexpr (reverse_both_strings) {
                jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jNextNextNext) + this->instance.get_cost(jNext, iNext);
            } else {
                jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jNext) + this->instance.get_cost(jNextNextNext, iNext);
            }

            return iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    jNext != this->instance.get_depot() && jNextNext != this->instance.get_depot() &&
                    jNextNextNext != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jNext) - this->instance.get_demand(jNextNext) -
                            this->instance.get_demand(jNextNextNext) + this->instance.get_demand(i) + this->instance.get_demand(iPrev) +
                            this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jNext) + this->instance.get_demand(jNextNext) +
                            this->instance.get_demand(jNextNextNext) - this->instance.get_demand(i) - this->instance.get_demand(iPrev) -
                            this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && j != iPrevPrev && jNext != iPrevPrev && jNextNext != iPrevPrev &&
                    jNextNextNext != iPrevPrev && jNextNextNext != solution.get_prev_vertex(iRoute, iPrevPrev));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);
            const auto iPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrev);
            const auto iPrevPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrevPrev);
            const auto iPrevPrevPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrevPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);


            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);
            const auto jNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNext);
            const auto jNextNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNextNext);
            const auto jNextNextNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNextNextNext);

            storage.insert(iPrevPrevPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrevPrevPrev);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);
            storage.insert(jNextNextNextNext);
            storage.insert(jNextNextNextNextNext);
            storage.insert(jNextNextNextNextNextNext);

            this->update_bits.at(iPrevPrevPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrevPrev, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, jNextNextNextNext, i);
            solution.insert_vertex_before(jRoute, jNextNextNextNext, iPrev);
            solution.insert_vertex_before(jRoute, jNextNextNextNext, iPrevPrev);

            solution.remove_vertex(jRoute, jNext);
            solution.remove_vertex(jRoute, jNextNext);
            solution.remove_vertex(jRoute, jNextNextNext);


            if constexpr (reverse_both_strings) {
                solution.insert_vertex_before(iRoute, iNext, jNextNextNext);
                solution.insert_vertex_before(iRoute, iNext, jNextNext);
                solution.insert_vertex_before(iRoute, iNext, jNext);
            } else {
                solution.insert_vertex_before(iRoute, iNext, jNext);
                solution.insert_vertex_before(iRoute, iNext, jNextNext);
                solution.insert_vertex_before(iRoute, iNext, jNextNextNext);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next, prevprev, prevprevprev, nextnextnext, nextnextnextnext;
            double seq1rem, seq2rem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            const auto nextnext = solution.get_next_vertex(route, c.next);
            c.nextnextnext = solution.get_next_vertex(route, nextnext);
            c.nextnextnextnext = solution.get_next_vertex(route, c.nextnextnext);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);

            // c.v = i in (i, j)
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next;
            // c.v = j in (i, j)
            c.seq2rem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnextnext);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            const auto nextnext = solution.get_next_vertex(c.next);
            c.nextnextnext = solution.get_next_vertex(route, nextnext);
            c.nextnextnextnext = solution.get_next_vertex(route, c.nextnextnext);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);

            // c.v = i in (i, j)
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next;
            // c.v = j in (i, j)
            c.seq2rem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnextnext);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            double seq2add;
            double seq1add;
            if constexpr (reverse_both_strings) {
                const auto c_inext_jnext = this->instance.get_cost(i.next, j.next);
                seq2add = +this->instance.get_cost(i.prevprevprev, j.nextnextnext) + c_inext_jnext;
                seq1add = +this->instance.get_cost(j.prevprevprev, i.nextnextnext) + c_inext_jnext;
            } else {
                seq2add = +this->instance.get_cost(i.prevprevprev, j.next) + this->instance.get_cost(j.nextnextnext, i.next);
                seq1add = +this->instance.get_cost(j.prevprevprev, i.next) + this->instance.get_cost(i.nextnextnext, j.next);
            }

            const auto delta1 = +this->instance.get_cost(j.nextnextnextnext, i.prevprev) + c_iv_jv + seq2add + i.seq1rem + j.seq2rem;
            const auto delta2 = +this->instance.get_cost(i.nextnextnextnext, j.prevprev) + c_iv_jv + seq1add + j.seq1rem + i.seq2rem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, next, prevprev, prevprevprev;
            double seq1rem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);
            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {

            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, next, nextnextnext, nextnextnextnext;
            double seq2rem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);
            const auto nextnext = solution.get_next_vertex(route, c.next);
            c.nextnextnext = solution.get_next_vertex(route, nextnext);
            c.nextnextnextnext = solution.get_next_vertex(route, c.nextnextnext);
            c.seq2rem = -solution.get_cost_prev_vertex(route, c.next) - solution.get_cost_prev_vertex(route, c.nextnextnextnext);
            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {

            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            const auto nextnext = solution.get_next_vertex(c.next);
            c.nextnextnext = solution.get_next_vertex(route, nextnext);
            c.nextnextnextnext = solution.get_next_vertex(route, c.nextnextnext);
            c.seq2rem = -solution.get_cost_prev_customer(c.next) - solution.get_cost_prev_vertex(route, c.nextnextnextnext);
            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            double seq2add;
            if constexpr (reverse_both_strings) {
                const auto c_inext_jnext = this->instance.get_cost(i.next, j.next);
                seq2add = +this->instance.get_cost(i.prevprevprev, j.nextnextnext) + c_inext_jnext;
            } else {
                seq2add = +this->instance.get_cost(i.prevprevprev, j.next) + this->instance.get_cost(j.nextnextnext, i.next);
            }

            const auto delta = +this->instance.get_cost(j.nextnextnextnext, i.prevprev) + c_iv_jv + seq2add + i.seq1rem + j.seq2rem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevThreeTwoExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTHREETWOEXCHANGE_HPP_
#define _FILO2_REVTHREETWOEXCHANGE_HPP_


namespace cobra {

    template <bool reverse_both_strings = false>
    class RevThreeTwoExchange : public AbstractOperator {
    public:
        RevThreeTwoExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jNext) - solution.get_cost_prev_vertex(jRoute, jNextNextNext);

            const auto iSequenceAdd = +this->instance.get_cost(jNextNextNext, iPrevPrev) + this->instance.get_cost(i, j);

            double jSequenceAdd;
            if constexpr (reverse_both_strings) {
                jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jNextNext) + this->instance.get_cost(jNext, iNext);
            } else {
                jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jNext) + this->instance.get_cost(jNextNext, iNext);
            }

            return iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    jNext != this->instance.get_depot() && jNextNext != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jNext) - this->instance.get_demand(jNextNext) +
                            this->instance.get_demand(i) + this->instance.get_demand(iPrev) + this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jNext) + this->instance.get_demand(jNextNext) -
                            this->instance.get_demand(i) - this->instance.get_demand(iPrev) - this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && j != iPrevPrev && jNext != iPrevPrev && jNextNext != iPrevPrev &&
                    jNextNext != solution.get_prev_vertex(iRoute, iPrevPrev));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);
            const auto iPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrev);
            const auto iPrevPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);
            const auto jNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNext);
            const auto jNextNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNextNext);

            storage.insert(iPrevPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);
            storage.insert(jNextNextNextNext);
            storage.insert(jNextNextNextNextNext);

            this->update_bits.at(iPrevPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, jNextNextNext, i);
            solution.insert_vertex_before(jRoute, jNextNextNext, iPrev);
            solution.insert_vertex_before(jRoute, jNextNextNext, iPrevPrev);

            solution.remove_vertex(jRoute, jNext);
            solution.remove_vertex(jRoute, jNextNext);


            if constexpr (reverse_both_strings) {
                solution.insert_vertex_before(iRoute, iNext, jNextNext);
                solution.insert_vertex_before(iRoute, iNext, jNext);
            } else {
                solution.insert_vertex_before(iRoute, iNext, jNext);
                solution.insert_vertex_before(iRoute, iNext, jNextNext);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next, prevprev, prevprevprev, nextnext, nextnextnext;
            double seq1rem, seq2rem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.nextnext = solution.get_next_vertex(route, c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);

            // c.v = i in (i, j)
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next;
            // c.v = j in (i, j)
            c.seq2rem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.nextnext = solution.get_next_vertex(c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);

            // c.v = i in (i, j)
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next;
            // c.v = j in (i, j)
            c.seq2rem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            double seq2add;
            double seq1add;
            if constexpr (reverse_both_strings) {
                const auto c_inext_jnext = this->instance.get_cost(i.next, j.next);
                seq2add = this->instance.get_cost(i.prevprevprev, j.nextnext) + c_inext_jnext;
                seq1add = this->instance.get_cost(j.prevprevprev, i.nextnext) + c_inext_jnext;
            } else {
                seq2add = this->instance.get_cost(i.prevprevprev, j.next) + this->instance.get_cost(j.nextnext, i.next);
                seq1add = this->instance.get_cost(j.prevprevprev, i.next) + this->instance.get_cost(i.nextnext, j.next);
            }

            const auto delta1 = this->instance.get_cost(j.nextnextnext, i.prevprev) + c_iv_jv + seq2add + i.seq1rem + j.seq2rem;
            const auto delta2 = this->instance.get_cost(i.nextnextnext, j.prevprev) + c_iv_jv + seq1add + j.seq1rem + i.seq2rem;


            return {delta1, delta2};
        }

        struct Cache1 {
            int v, next, prevprev, prevprevprev;
            double seq1rem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {

            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            c.seq1rem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, next, nextnext, nextnextnext;
            double seq2rem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.nextnext = solution.get_next_vertex(route, c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            c.seq2rem = -solution.get_cost_prev_vertex(route, c.next) - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {

            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            c.nextnext = solution.get_next_vertex(c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            c.seq2rem = -solution.get_cost_prev_customer(c.next) - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            double seq2add;
            if constexpr (reverse_both_strings) {
                const auto c_inext_jnext = this->instance.get_cost(i.next, j.next);
                seq2add = this->instance.get_cost(i.prevprevprev, j.nextnext) + c_inext_jnext;
            } else {
                seq2add = this->instance.get_cost(i.prevprevprev, j.next) + this->instance.get_cost(j.nextnext, i.next);
            }

            const auto delta = this->instance.get_cost(j.nextnextnext, i.prevprev) + c_iv_jv + seq2add + i.seq1rem + j.seq2rem;

            return delta;
        }
    };


}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevThreeZeroExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTHREEZEROEXCHANGE_HPP_
#define _FILO2_REVTHREEZEROEXCHANGE_HPP_


namespace cobra {

    class RevThreeZeroExchange : public AbstractOperator {
    public:
        RevThreeZeroExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jNext);
            const auto iSequenceAdd = +this->instance.get_cost(jNext, iPrevPrev) + this->instance.get_cost(i, j);
            const auto iFilling = +this->instance.get_cost(iPrevPrevPrev, iNext);

            return iSequenceAdd + iFilling + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);


            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) + this->instance.get_demand(i) + this->instance.get_demand(iPrev) +
                            this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && j != iPrevPrev && j != solution.get_prev_vertex(iRoute, iPrevPrev));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);


            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);

            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);  // because of reversal
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);  // because of reversal
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, jNext, i);
            solution.insert_vertex_before(jRoute, jNext, iPrev);
            solution.insert_vertex_before(jRoute, jNext, iPrevPrev);

            if (solution.is_route_empty(iRoute)) {
                solution.remove_route(iRoute);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next, prevprev, prevprevprev;
            double sequrem, nextrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);

            // c.v = i in (i, j)
            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next + this->instance.get_cost(c.prevprevprev, c.next);
            // c.v = j in (i, j)
            c.nextrem = -c_v_next;

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);

            // c.v = i in (i, j)
            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - c_v_next + this->instance.get_cost(c.prevprevprev, c.next);
            // c.v = j in (i, j)
            c.nextrem = -c_v_next;

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto delta1 = this->instance.get_cost(j.next, i.prevprev) + c_iv_jv + i.sequrem + j.nextrem;
            const auto delta2 = this->instance.get_cost(i.next, j.prevprev) + c_iv_jv + j.sequrem + i.nextrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prevprev;
            double sequrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            const auto next = solution.get_next_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            const auto prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, next) +
                        this->instance.get_cost(prevprevprev, next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {

            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            const auto next = solution.get_first_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            const auto prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            c.sequrem = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(next) +
                        this->instance.get_cost(prevprevprev, next);

            return c;
        }

        struct Cache2 {
            int v, next;
            double nextrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);

            c.nextrem = -solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {

            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);

            c.nextrem = -solution.get_cost_prev_customer(c.next);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto delta = this->instance.get_cost(j.next, i.prevprev) + c_iv_jv + i.sequrem + j.nextrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevTwoOneExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTWOONEEXCHANGE_HPP_
#define _FILO2_REVTWOONEEXCHANGE_HPP_


namespace cobra {

    class RevTwoOneExchange : public AbstractOperator {
    public:
        RevTwoOneExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jPrevRem = -solution.get_cost_prev_vertex(jRoute, jNext) - solution.get_cost_prev_vertex(jRoute, jNextNext);

            const auto iSequenceAdd = +this->instance.get_cost(jNextNext, iPrev) + this->instance.get_cost(i, j);
            const auto jNextAdd = +this->instance.get_cost(iPrevPrev, jNext) + this->instance.get_cost(jNext, iNext);

            const auto delta = iSequenceAdd + jNextAdd + iSequenceRem + jPrevRem;

            return delta;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto jNext = solution.get_next_vertex(jRoute, j);


            return (iRoute != jRoute && iPrev != this->instance.get_depot() && jNext != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jNext) + this->instance.get_demand(iPrev) +
                            this->instance.get_demand(i) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jNext) - this->instance.get_demand(iPrev) -
                            this->instance.get_demand(i) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && j != iPrevPrev && jNext != iPrevPrev);
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);


            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);

            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(jRoute, jNext);
            solution.insert_vertex_before(iRoute, iNext, jNext);

            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);

            solution.insert_vertex_before(jRoute, jNextNext, i);
            solution.insert_vertex_before(jRoute, jNextNext, iPrev);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, next, nextnext;
            double seqrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);
            c.nextnext = solution.get_next_vertex(route, c.next);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);
            c.seqrem = -solution.get_cost_prev_vertex(route, c.prev) - c_v_next;
            c.prevrem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnext);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);
            c.nextnext = solution.get_next_vertex(c.next);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);
            c.seqrem = -solution.get_cost_prev_customer(c.prev) - c_v_next;
            c.prevrem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnext);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto c_inext_jnext = this->instance.get_cost(i.next, j.next);

            const auto iSequenceAdd = +this->instance.get_cost(j.nextnext, i.prev) + c_iv_jv;
            const auto jSequenceAdd = +this->instance.get_cost(i.nextnext, j.prev) + c_iv_jv;

            const auto jNextAdd = +this->instance.get_cost(i.prevprev, j.next) + c_inext_jnext;
            const auto iNextAdd = +this->instance.get_cost(j.prevprev, i.next) + c_inext_jnext;


            const auto delta1 = iSequenceAdd + jNextAdd + i.seqrem + j.prevrem;
            const auto delta2 = jSequenceAdd + iNextAdd + j.seqrem + i.prevrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, prevprev, next;
            double seqrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);
            c.seqrem = -solution.get_cost_prev_vertex(route, c.prev) - c_v_next;

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);
            c.seqrem = -solution.get_cost_prev_customer(c.prev) - c_v_next;

            return c;
        }

        struct Cache2 {
            int v, next, nextnext;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.nextnext = solution.get_next_vertex(route, c.next);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);
            c.prevrem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnext);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            c.nextnext = solution.get_next_vertex(c.next);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);
            c.prevrem = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnext);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.nextnext, i.prev) + this->moves.get_edge_cost(move);
            const auto jNextAdd = +this->instance.get_cost(i.prevprev, j.next) + this->instance.get_cost(j.next, i.next);

            const auto delta = iSequenceAdd + jNextAdd + i.seqrem + j.prevrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevTwoTwoExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTWOTWOEXCHANGE_HPP_
#define _FILO2_REVTWOTWOEXCHANGE_HPP_


namespace cobra {

    template <bool reverse_both_strings = false>
    class RevTwoTwoExchange : public AbstractOperator {
    public:
        RevTwoTwoExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jNext) - solution.get_cost_prev_vertex(jRoute, jNextNextNext);

            const auto iSequenceAdd = +this->instance.get_cost(jNextNextNext, iPrev) + this->instance.get_cost(i, j);

            double jSequenceAdd;
            if constexpr (reverse_both_strings) {
                jSequenceAdd = +this->instance.get_cost(iPrevPrev, jNextNext) + this->instance.get_cost(jNext, iNext);
            } else {
                jSequenceAdd = +this->instance.get_cost(iPrevPrev, jNext) + this->instance.get_cost(jNextNext, iNext);
            }

            const auto delta = iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;

            return delta;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);


            return (iRoute != jRoute && iPrev != this->instance.get_depot() && jNext != this->instance.get_depot() &&
                    jNextNext != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jNext) - this->instance.get_demand(jNextNext) +
                            this->instance.get_demand(i) + this->instance.get_demand(iPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jNext) + this->instance.get_demand(jNextNext) -
                            this->instance.get_demand(i) - this->instance.get_demand(iPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && jNext != iPrev && jNextNext != iPrev &&
                    jNextNext != solution.get_prev_vertex(iRoute, iPrev));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);
            const auto iPrevPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrevPrev);

            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);
            const auto jNextNextNextNext = solution.get_next_vertex(jRoute, jNextNextNext);


            storage.insert(iPrevPrevPrevPrev);
            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);
            storage.insert(jNextNextNextNext);

            this->update_bits.at(iPrevPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);

            solution.insert_vertex_before(jRoute, jNextNextNext, i);
            solution.insert_vertex_before(jRoute, jNextNextNext, iPrev);

            solution.remove_vertex(jRoute, jNext);
            solution.remove_vertex(jRoute, jNextNext);

            if constexpr (reverse_both_strings) {
                solution.insert_vertex_before(iRoute, iNext, jNextNext);
                solution.insert_vertex_before(iRoute, iNext, jNext);
            } else {
                solution.insert_vertex_before(iRoute, iNext, jNext);
                solution.insert_vertex_before(iRoute, iNext, jNextNext);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, next, nextnext, nextnextnext;
            double seqrem1, seqrem2;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);
            c.nextnext = solution.get_next_vertex(route, c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);
            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prev) - c_v_next;
            c.seqrem2 = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);
            c.nextnext = solution.get_next_vertex(c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);
            c.seqrem1 = -solution.get_cost_prev_customer(c.prev) - c_v_next;
            c.seqrem2 = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto iSequenceAdd1 = +this->instance.get_cost(j.nextnextnext, i.prev) + c_iv_jv;
            const auto jSequenceAdd2 = +this->instance.get_cost(i.nextnextnext, j.prev) + c_iv_jv;

            double jSequenceAdd1, iSequenceAdd2;
            if constexpr (reverse_both_strings) {
                const auto c_inext_jnext = this->instance.get_cost(i.next, j.next);
                jSequenceAdd1 = +this->instance.get_cost(i.prevprev, j.nextnext) + c_inext_jnext;
                iSequenceAdd2 = +this->instance.get_cost(j.prevprev, i.nextnext) + c_inext_jnext;
            } else {
                jSequenceAdd1 = +this->instance.get_cost(i.prevprev, j.next) + this->instance.get_cost(j.nextnext, i.next);
                iSequenceAdd2 = +this->instance.get_cost(j.prevprev, i.next) + this->instance.get_cost(i.nextnext, j.next);
            }

            const auto delta1 = iSequenceAdd1 + jSequenceAdd1 + i.seqrem1 + j.seqrem2;
            const auto delta2 = jSequenceAdd2 + iSequenceAdd2 + j.seqrem1 + i.seqrem2;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, prevprev, next;
            double seqrem1;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);
            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prev) - c_v_next;

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);
            c.seqrem1 = -solution.get_cost_prev_customer(c.prev) - c_v_next;

            return c;
        }

        struct Cache2 {
            int v, next, nextnext, nextnextnext;
            double seqrem2;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.nextnext = solution.get_next_vertex(route, c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            const auto c_v_next = solution.get_cost_prev_vertex(route, c.next);
            c.seqrem2 = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            c.nextnext = solution.get_next_vertex(c.next);
            c.nextnextnext = solution.get_next_vertex(route, c.nextnext);

            const auto c_v_next = solution.get_cost_prev_customer(c.next);
            c.seqrem2 = -c_v_next - solution.get_cost_prev_vertex(route, c.nextnextnext);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.nextnextnext, i.prev) + this->moves.get_edge_cost(move);

            double jSequenceAdd;
            if constexpr (reverse_both_strings) {
                jSequenceAdd = +this->instance.get_cost(i.prevprev, j.nextnext) + this->instance.get_cost(j.next, i.next);
            } else {
                jSequenceAdd = +this->instance.get_cost(i.prevprev, j.next) + this->instance.get_cost(j.nextnext, i.next);
            }

            const auto delta = iSequenceAdd + jSequenceAdd + i.seqrem1 + j.seqrem2;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/RevTwoZeroExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_REVTWOZEROEXCHANGE_HPP_
#define _FILO2_REVTWOZEROEXCHANGE_HPP_


namespace cobra {

    class RevTwoZeroExchange : public AbstractOperator {
    public:
        RevTwoZeroExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);

            return -solution.get_cost_prev_vertex(iRoute, iPrev) - solution.get_cost_prev_vertex(iRoute, iNext) +
                   this->instance.get_cost(iPrevPrev, iNext) - solution.get_cost_prev_vertex(jRoute, jNext) +
                   this->instance.get_cost(i, j) + this->instance.get_cost(iPrev, jNext);
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) + this->instance.get_demand(i) + this->instance.get_demand(iPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && iPrev != j && j != solution.get_prev_vertex(iRoute, iPrev));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();


            const auto iRoute = solution.get_route_index(i, j);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);

            const auto jRoute = solution.get_route_index(j, i);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);

            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);  // predecessor of iPrev changes due to the reversal
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);


            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, i);
            solution.insert_vertex_before(jRoute, jNext, i);
            solution.insert_vertex_before(jRoute, jNext, iPrev);

            if (solution.is_route_empty(iRoute)) {
                solution.remove_route(iRoute);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, next;
            double seqrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            const auto prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);

            c.prevrem = -solution.get_cost_prev_vertex(route, c.next);
            c.seqrem = -solution.get_cost_prev_vertex(route, c.prev) + c.prevrem + this->instance.get_cost(prevprev, c.next);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            const auto prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);

            c.prevrem = -solution.get_cost_prev_customer(c.next);
            c.seqrem = -solution.get_cost_prev_customer(c.prev) + c.prevrem + this->instance.get_cost(prevprev, c.next);


            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto iSequenceAdd = c_iv_jv + this->instance.get_cost(i.prev, j.next);
            const auto jSequenceAdd = c_iv_jv + this->instance.get_cost(j.prev, i.next);

            const auto delta1 = iSequenceAdd + i.seqrem + j.prevrem;
            const auto delta2 = jSequenceAdd + j.seqrem + i.prevrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev;
            double seqrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            const auto prevprev = solution.get_prev_vertex(route, c.prev);
            const auto next = solution.get_next_vertex(c.v);

            c.seqrem = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_vertex(route, next) +
                       this->instance.get_cost(prevprev, next);


            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            const auto prevprev = solution.get_prev_vertex(c.prev);
            const auto next = solution.get_first_customer(route);

            c.seqrem = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_customer(next) +
                       this->instance.get_cost(prevprev, next);


            return c;
        }

        struct Cache2 {
            int v, next;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);

            c.prevrem = -solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {

            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);

            c.prevrem = -solution.get_cost_prev_customer(c.next);

            return c;
        }


        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->moves.get_edge_cost(move) + this->instance.get_cost(i.prev, j.next);

            const auto delta = iSequenceAdd + i.seqrem + j.prevrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/SplitExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_SPLITEXCHANGE_HPP_
#define _FILO2_SPLITEXCHANGE_HPP_


namespace cobra {

    class SplitExchange : public AbstractOperator {
    public:
        SplitExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = true;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto jNext = solution.get_next_vertex(jRoute, j);

            return -solution.get_cost_prev_vertex(iRoute, iNext) + this->instance.get_cost(i, j) -
                   solution.get_cost_prev_vertex(jRoute, jNext) + this->instance.get_cost(jNext, iNext);
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);


            return iRoute != jRoute && (solution.get_route_load_before_included(i) + solution.get_route_load_before_included(j) <=
                                            this->instance.get_vehicle_capacity() &&
                                        solution.get_route_load_after_included(j) - this->instance.get_demand(j) +
                                                solution.get_route_load_after_included(i) - this->instance.get_demand(i) <=
                                            this->instance.get_vehicle_capacity());
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            assert(solution.get_first_customer(iRoute) != this->instance.get_depot());
            assert(solution.get_first_customer(jRoute) != this->instance.get_depot());

            storage.insert(this->instance.get_depot());
            for (auto curr = i; curr != this->instance.get_depot(); curr = solution.get_next_vertex(curr)) {
                storage.insert(curr);
            }

            const auto jNextNext = solution.get_next_vertex(jRoute, solution.get_next_vertex(j));
            const auto jStop = jNextNext == solution.get_first_customer(jRoute) ? this->instance.get_depot()
                                                                                : jNextNext;  // handle special case
            for (auto curr = solution.get_first_customer(jRoute); curr != jStop; curr = solution.get_next_vertex(curr)) {
                storage.insert(curr);
            }


            solution.split(i, iRoute, j, jRoute);

            if (solution.is_route_empty(iRoute)) {
                solution.remove_route(iRoute);
            }

            if (solution.is_route_empty(jRoute)) {
                solution.remove_route(jRoute);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next;
            double seqrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);

            c.seqrem = -solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);

            c.seqrem = -solution.get_cost_prev_customer(c.next);

            return c;
        }


        inline double compute_cost(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto iSequenceAdd = this->moves.get_edge_cost(move) + this->instance.get_cost(j.next, i.next);

            const auto delta = iSequenceAdd + i.seqrem + j.seqrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/TailsExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_TAILSEXCHANGE_HPP_
#define _FILO2_TAILSEXCHANGE_HPP_


namespace cobra {

    class TailsExchange : public AbstractOperator {
    public:
        TailsExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            const auto delta = -solution.get_cost_prev_vertex(iRoute, iNext) + this->instance.get_cost(i, j) -
                               solution.get_cost_prev_vertex(jRoute, j) + this->instance.get_cost(jPrev, iNext);

            return delta;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);


            return iRoute != jRoute &&
                   // iRoute != jRoute if both i and j are different from the depot
                   solution.get_route_load_before_included(i) + solution.get_route_load_after_included(j) <=
                       this->instance.get_vehicle_capacity() &&
                   solution.get_route_load_before_included(j) - this->instance.get_demand(j) + solution.get_route_load_after_included(i) -
                           this->instance.get_demand(i) <=
                       this->instance.get_vehicle_capacity();
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iNext = solution.get_next_vertex(i);
            const auto jPrev = solution.get_prev_vertex(j);

            const auto i_route = solution.get_route_index(i);
            const auto j_route = solution.get_route_index(j);

            storage.insert(i);
            storage.insert(iNext);
            storage.insert(jPrev);
            storage.insert(j);

            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);

            solution.swap_tails(i, i_route, j, j_route);

            if (solution.is_route_empty(i_route)) {
                solution.remove_route(i_route);
            }

            if (solution.is_route_empty(j_route)) {
                solution.remove_route(j_route);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next, prev;
            double seq1rem, seq2rem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.next = solution.get_next_vertex(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.next);
            c.seq2rem = -solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            c.prev = solution.get_last_customer(route);
            c.seq1rem = -solution.get_cost_prev_customer(c.next);
            c.seq2rem = -solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto delta1 = i.seq1rem + c_iv_jv + j.seq2rem + this->instance.get_cost(j.prev, i.next);
            const auto delta2 = j.seq1rem + c_iv_jv + i.seq2rem + this->instance.get_cost(i.prev, j.next);

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, next;
            double seq1rem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);
            c.seq1rem = -solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);
            c.seq1rem = -solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, prev;
            double seq2rem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.seq2rem = -solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.seq2rem = -solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto delta1 = i.seq1rem + c_iv_jv + j.seq2rem + this->instance.get_cost(j.prev, i.next);

            return delta1;
        }
    };

}  // namespace cobra
#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/ThreeOneExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_THREEONEEXCHANGE_HPP_
#define _FILO2_THREEONEEXCHANGE_HPP_


namespace cobra {

    class ThreeOneExchange : public AbstractOperator {
    public:
        ThreeOneExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jPrev) - solution.get_cost_prev_vertex(jRoute, j);

            const auto iSequenceAdd = +this->instance.get_cost(jPrevPrev, iPrevPrev) + this->instance.get_cost(i, j);
            const auto jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jPrev) + this->instance.get_cost(jPrev, iNext);

            return iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    jPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jPrev) + this->instance.get_demand(i) +
                            this->instance.get_demand(iPrev) + this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jPrev) - this->instance.get_demand(i) -
                            this->instance.get_demand(iPrev) - this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && i != jPrev && i != solution.get_prev_vertex(jRoute, jPrev) && j != iPrev && j != iPrevPrev);
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);

            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);

            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, j, iPrevPrev);
            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            solution.remove_vertex(jRoute, jPrev);

            solution.insert_vertex_before(iRoute, iNext, jPrev);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, prevprevprev, next;
            double seqrem1, seqrem2;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);
            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);
            c.seqrem2 = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto c_iprevprev_jprevprev = this->instance.get_cost(i.prevprev, j.prevprev);

            const auto iSequenceAdd1 = +c_iprevprev_jprevprev + c_iv_jv;
            const auto jSequenceAdd2 = +c_iprevprev_jprevprev + c_iv_jv;

            const auto jSequenceAdd1 = +this->instance.get_cost(i.prevprevprev, j.prev) + this->instance.get_cost(j.prev, i.next);
            const auto iSequenceAdd2 = +this->instance.get_cost(j.prevprevprev, i.prev) + this->instance.get_cost(i.prev, j.next);

            const auto delta1 = iSequenceAdd1 + jSequenceAdd1 + i.seqrem1 + j.seqrem2;
            const auto delta2 = iSequenceAdd2 + jSequenceAdd2 + j.seqrem1 + i.seqrem2;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prevprev, prevprevprev, next;
            double seqrem1;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, prev, prevprev;
            double seqrem2;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);

            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(route, c.prev);

            c.seqrem2 = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.prevprev, i.prevprev) + this->moves.get_edge_cost(move);
            const auto jSequenceAdd = +this->instance.get_cost(i.prevprevprev, j.prev) + this->instance.get_cost(j.prev, i.next);

            const auto delta = iSequenceAdd + jSequenceAdd + i.seqrem1 + j.seqrem2;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/ThreeThreeExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_THREETHREEEXCHANGE_HPP_
#define _FILO2_THREETHREEEXCHANGE_HPP_


namespace cobra {

    class ThreeThreeExchange : public AbstractOperator {
    public:
        ThreeThreeExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);
            const auto jPrevPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrevPrev);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jPrevPrevPrev) - solution.get_cost_prev_vertex(jRoute, j);

            const auto iSequenceAdd = +this->instance.get_cost(jPrevPrevPrevPrev, iPrevPrev) + this->instance.get_cost(i, j);
            const auto jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jPrevPrevPrev) + this->instance.get_cost(jPrev, iNext);

            const auto delta = iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;

            return delta;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    jPrev != this->instance.get_depot() && jPrevPrev != this->instance.get_depot() &&
                    jPrevPrevPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jPrev) - this->instance.get_demand(jPrevPrev) -
                            this->instance.get_demand(jPrevPrevPrev) + this->instance.get_demand(i) + this->instance.get_demand(iPrev) +
                            this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jPrev) + this->instance.get_demand(jPrevPrev) +
                            this->instance.get_demand(jPrevPrevPrev) - this->instance.get_demand(i) - this->instance.get_demand(iPrev) -
                            this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && i != jPrev && i != jPrevPrev && i != jPrevPrevPrev &&
                    solution.get_next_vertex(iRoute, i) != jPrevPrevPrev && j != iPrev && j != iPrevPrev);
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);
            const auto iNextNextNextNext = solution.get_next_vertex(iRoute, iNextNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);
            const auto jPrevPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);
            const auto jNextNextNext = solution.get_next_vertex(jRoute, jNextNext);


            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(iNextNextNextNext);
            storage.insert(jPrevPrevPrevPrev);
            storage.insert(jPrevPrevPrev);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);
            storage.insert(jNextNextNext);

            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNextNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNextNextNext, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, j, iPrevPrev);
            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            solution.remove_vertex(jRoute, jPrev);
            solution.remove_vertex(jRoute, jPrevPrev);
            solution.remove_vertex(jRoute, jPrevPrevPrev);

            solution.insert_vertex_before(iRoute, iNext, jPrevPrevPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrevPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrev);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, prevprevprev, prevprevprevprev, next;
            double seqrem1, seqrem2;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.prevprevprevprev = solution.get_prev_vertex(route, c.prevprevprev);
            c.next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);
            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprevprev) - solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.prevprevprevprev = solution.get_prev_vertex(route, c.prevprevprev);
            c.next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);
            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprevprev) - solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto c_iprevprevprev_jprevprevprev = this->instance.get_cost(i.prevprevprev, j.prevprevprev);

            const auto delta1 = this->instance.get_cost(j.prevprevprevprev, i.prevprev) + c_iv_jv + c_iprevprevprev_jprevprevprev +
                                this->instance.get_cost(j.prev, i.next) + i.seqrem1 + j.seqrem2;
            const auto delta2 = this->instance.get_cost(i.prevprevprevprev, j.prevprev) + c_iv_jv + c_iprevprevprev_jprevprevprev +
                                this->instance.get_cost(i.prev, j.next) + j.seqrem1 + i.seqrem2;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prevprev, prevprevprev, next;
            double seqrem1;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, prev, prevprevprev, prevprevprevprev;
            double seqrem2;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            const auto prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, prevprev);
            c.prevprevprevprev = solution.get_prev_vertex(route, c.prevprevprev);

            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprevprev) - solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            const auto prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, prevprev);
            c.prevprevprevprev = solution.get_prev_vertex(route, c.prevprevprev);

            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprevprev) - solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto c_iprevprevprev_jprevprevprev = this->instance.get_cost(i.prevprevprev, j.prevprevprev);

            const auto delta = this->instance.get_cost(j.prevprevprevprev, i.prevprev) + c_iv_jv + c_iprevprevprev_jprevprevprev +
                               this->instance.get_cost(j.prev, i.next) + i.seqrem1 + j.seqrem2;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/ThreeTwoExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_THREETWOEXCHANGE_HPP_
#define _FILO2_THREETWOEXCHANGE_HPP_


namespace cobra {

    class ThreeTwoExchange : public AbstractOperator {
    public:
        ThreeTwoExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jPrevPrev) - solution.get_cost_prev_vertex(jRoute, j);

            const auto iSequenceAdd = +this->instance.get_cost(jPrevPrevPrev, iPrevPrev) + this->instance.get_cost(i, j);
            const auto jSequenceAdd = +this->instance.get_cost(iPrevPrevPrev, jPrevPrev) + this->instance.get_cost(jPrev, iNext);

            return iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    jPrev != this->instance.get_depot() && jPrevPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jPrev) - this->instance.get_demand(jPrevPrev) +
                            this->instance.get_demand(i) + this->instance.get_demand(iPrev) + this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jPrev) + this->instance.get_demand(jPrevPrev) -
                            this->instance.get_demand(i) - this->instance.get_demand(iPrev) - this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()

                        ) ||
                   (iRoute == jRoute && i != jPrev && i != jPrevPrev && i != jPrevPrevPrev && j != iPrev && j != iPrevPrev);
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);


            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrevPrevPrev);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);

            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, j, iPrevPrev);
            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            solution.remove_vertex(jRoute, jPrev);
            solution.remove_vertex(jRoute, jPrevPrev);

            solution.insert_vertex_before(iRoute, iNext, jPrevPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrev);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, prevprevprev, next;
            double seqrem1, seqrem2;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {

            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_next_vertex(c.v);

            const auto c_prevprevprev_prevprev = solution.get_cost_prev_vertex(route, c.prevprev);
            c.seqrem1 = -c_prevprevprev_prevprev - solution.get_cost_prev_vertex(route, c.next);
            c.seqrem2 = -c_prevprevprev_prevprev - solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_first_customer(route);

            const auto c_prevprevprev_prevprev = solution.get_cost_prev_vertex(route, c.prevprev);
            c.seqrem1 = -c_prevprevprev_prevprev - solution.get_cost_prev_customer(c.next);
            c.seqrem2 = -c_prevprevprev_prevprev - solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto delta1 = this->instance.get_cost(j.prevprevprev, i.prevprev) + c_iv_jv +
                                this->instance.get_cost(i.prevprevprev, j.prevprev) + this->instance.get_cost(j.prev, i.next) + i.seqrem1 +
                                j.seqrem2;
            const auto delta2 = this->instance.get_cost(i.prevprevprev, j.prevprev) + c_iv_jv +
                                this->instance.get_cost(j.prevprevprev, i.prevprev) + this->instance.get_cost(i.prev, j.next) + j.seqrem1 +
                                i.seqrem2;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prevprev, prevprevprev, next;
            double seqrem1;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_next_vertex(c.v);

            const auto c_prevprevprev_prevprev = solution.get_cost_prev_vertex(route, c.prevprev);
            c.seqrem1 = -c_prevprevprev_prevprev - solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_first_customer(route);

            const auto c_prevprevprev_prevprev = solution.get_cost_prev_vertex(route, c.prevprev);
            c.seqrem1 = -c_prevprevprev_prevprev - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, prev, prevprev, prevprevprev;
            double seqrem2;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            const auto c_prevprevprev_prevprev = solution.get_cost_prev_vertex(route, c.prevprev);
            c.seqrem2 = -c_prevprevprev_prevprev - solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            const auto c_prevprevprev_prevprev = solution.get_cost_prev_vertex(route, c.prevprev);
            c.seqrem2 = -c_prevprevprev_prevprev - solution.get_cost_prev_depot(route);


            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto delta = this->instance.get_cost(j.prevprevprev, i.prevprev) + c_iv_jv +
                               this->instance.get_cost(i.prevprevprev, j.prevprev) + this->instance.get_cost(j.prev, i.next) + i.seqrem1 +
                               j.seqrem2;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/ThreeZeroExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_THREEZEROEXCHANGE_HPP_
#define _FILO2_THREEZEROEXCHANGE_HPP_


namespace cobra {

    class ThreeZeroExchange : public AbstractOperator {
    public:
        ThreeZeroExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrevPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, j);
            const auto iSequenceAdd = +this->instance.get_cost(jPrev, iPrevPrev) + this->instance.get_cost(i, j);
            const auto iFilling = +this->instance.get_cost(iPrevPrevPrev, iNext);

            return iSequenceAdd + iFilling + iSequenceRem + jSequenceRem;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);


            return (iRoute != jRoute && iPrev != this->instance.get_depot() && iPrevPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) + this->instance.get_demand(i) + this->instance.get_demand(iPrev) +
                            this->instance.get_demand(iPrevPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != iPrev && j != iPrevPrev && j != solution.get_next_vertex(iRoute, i));
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iPrevPrevPrev = solution.get_prev_vertex(iRoute, iPrevPrev);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            storage.insert(iPrevPrevPrev);
            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);

            this->update_bits.at(iPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_FIRST, true);

            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, iPrevPrev);

            solution.insert_vertex_before(jRoute, j, iPrevPrev);
            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            if (solution.is_route_empty(iRoute)) {
                solution.remove_route(iRoute);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev;
            double seqrem1, seqrem2;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            const auto prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            const auto next = solution.get_next_vertex(c.v);
            // filling
            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, next) +
                        this->instance.get_cost(prevprevprev, next);
            c.seqrem2 = -solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            const auto prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            const auto next = solution.get_first_customer(route);
            // filling
            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(next) +
                        this->instance.get_cost(prevprevprev, next);
            c.seqrem2 = -solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto iSequenceAdd = +this->instance.get_cost(j.prev, i.prevprev) + c_iv_jv;
            const auto jSequenceAdd = +this->instance.get_cost(i.prev, j.prevprev) + c_iv_jv;

            const auto delta1 = iSequenceAdd + i.seqrem1 + j.seqrem2;
            const auto delta2 = jSequenceAdd + j.seqrem1 + i.seqrem2;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prevprev;
            double seqrem1;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            const auto prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, prev);
            const auto prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            const auto next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_vertex(route, next) +
                        this->instance.get_cost(prevprevprev, next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            const auto prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(prev);
            const auto prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            const auto next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(next) +
                        this->instance.get_cost(prevprevprev, next);

            return c;
        }

        struct Cache2 {
            int v, prev;
            double seqrem2;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);

            c.seqrem2 = -solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);

            c.seqrem2 = -solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.prev, i.prevprev) + this->moves.get_edge_cost(move);

            const auto delta = iSequenceAdd + i.seqrem1 + j.seqrem2;

            return delta;
        }
    };


}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/TwoOneExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_TWOONEEXCHANGE_HPP_
#define _FILO2_TWOONEEXCHANGE_HPP_


namespace cobra {

    class TwoOneExchange : public AbstractOperator {
    public:
        TwoOneExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jPrevRem = -solution.get_cost_prev_vertex(jRoute, jPrev) - solution.get_cost_prev_vertex(jRoute, j);

            const auto iSequenceAdd = +this->instance.get_cost(jPrevPrev, iPrev) + this->instance.get_cost(i, j);
            const auto jPrevAdd = +this->instance.get_cost(iPrevPrev, jPrev) + this->instance.get_cost(jPrev, iNext);

            const auto delta = iSequenceAdd + jPrevAdd + iSequenceRem + jPrevRem;

            return delta;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() && jPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jPrev) + this->instance.get_demand(iPrev) +
                            this->instance.get_demand(i) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jPrev) - this->instance.get_demand(iPrev) -
                            this->instance.get_demand(i) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && i != jPrev && solution.get_next_vertex(iRoute, i) != jPrev && iPrev != j);
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jNext = solution.get_next_vertex(jRoute, j);


            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);


            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);


            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);

            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            solution.remove_vertex(jRoute, jPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrev);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, next;
            double seqrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);

            const auto c_prevprev_prev = solution.get_cost_prev_vertex(route, c.prev);
            c.seqrem = -c_prevprev_prev - solution.get_cost_prev_vertex(route, c.next);
            c.prevrem = -c_prevprev_prev - solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);

            const auto c_prevprev_prev = solution.get_cost_prev_customer(c.prev);
            c.seqrem = -c_prevprev_prev - solution.get_cost_prev_customer(c.next);
            c.prevrem = -c_prevprev_prev - solution.get_cost_prev_depot(route);


            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto iSequenceAdd = +this->instance.get_cost(j.prevprev, i.prev) + c_iv_jv;
            const auto jSequenceAdd = +this->instance.get_cost(i.prevprev, j.prev) + c_iv_jv;

            const auto jPrevAdd = +this->instance.get_cost(i.prevprev, j.prev) + this->instance.get_cost(j.prev, i.next);
            const auto iPrevAdd = +this->instance.get_cost(j.prevprev, i.prev) + this->instance.get_cost(i.prev, j.next);

            const auto delta1 = iSequenceAdd + jPrevAdd + i.seqrem + j.prevrem;
            const auto delta2 = jSequenceAdd + iPrevAdd + j.seqrem + i.prevrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, prevprev, next;
            double seqrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);

            const auto c_prevprev_prev = solution.get_cost_prev_vertex(route, c.prev);
            c.seqrem = -c_prevprev_prev - solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);

            const auto c_prevprev_prev = solution.get_cost_prev_customer(c.prev);
            c.seqrem = -c_prevprev_prev - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, prev, prevprev;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);

            const auto c_prevprev_prev = solution.get_cost_prev_vertex(route, c.prev);
            c.prevrem = -c_prevprev_prev - solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);

            const auto c_prevprev_prev = solution.get_cost_prev_customer(c.prev);
            c.prevrem = -c_prevprev_prev - solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.prevprev, i.prev) + this->moves.get_edge_cost(move);
            const auto jPrevAdd = +this->instance.get_cost(i.prevprev, j.prev) + this->instance.get_cost(j.prev, i.next);

            const auto delta = iSequenceAdd + jPrevAdd + i.seqrem + j.prevrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/TwoOptExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_TWOOPTEXCHANGE_HPP_
#define _FILO2_TWOOPTEXCHANGE_HPP_


namespace cobra {

    class TwoOptExchange : public AbstractOperator {
    public:
        TwoOptExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = true;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto jNext = solution.get_next_vertex(jRoute, j);

            return -solution.get_cost_prev_vertex(iRoute, iNext) + this->instance.get_cost(i, j) -
                   solution.get_cost_prev_vertex(jRoute, jNext) + this->instance.get_cost(jNext, iNext);
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            return iRoute == jRoute;
        }

        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);

            assert(solution.get_first_customer(iRoute) != this->instance.get_depot());

            const auto jNextNext = solution.get_next_vertex(iRoute, solution.get_next_vertex(iRoute, j));
            // Selective update of i, iNext, j, jNext that are directly involved and of the reversed part only in which prev & next pointer
            // where changed use the do-while for very short tour (4 vertices) in which jNextNext equal i.
            auto curr = i;
            do {
                storage.insert(curr);
                curr = solution.get_next_vertex(iRoute, curr);
            } while (curr != jNextNext);

            const auto iNext = solution.get_next_vertex(iRoute, i);

            solution.reverse_route_path(iRoute, iNext, j);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, next;
            double seqrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            c.next = solution.get_next_vertex(c.v);
            const auto route = solution.get_route_index(c.v);
            c.seqrem = -solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.next = solution.get_first_customer(route);

            c.seqrem = -solution.get_cost_prev_customer(c.next);

            return c;
        }

        inline double compute_cost(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto iSequenceAdd = this->moves.get_edge_cost(move) + this->instance.get_cost(j.next, i.next);
            return iSequenceAdd + i.seqrem + j.seqrem;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/TwoTwoExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_TWOTWOEXCHANGE_HPP_
#define _FILO2_TWOTWOEXCHANGE_HPP_


namespace cobra {

    class TwoTwoExchange : public AbstractOperator {
    public:
        TwoTwoExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);

            const auto iSequenceRem = -solution.get_cost_prev_vertex(iRoute, iPrev) - solution.get_cost_prev_vertex(iRoute, iNext);
            const auto jSequenceRem = -solution.get_cost_prev_vertex(jRoute, jPrevPrev) - solution.get_cost_prev_vertex(jRoute, j);

            const auto iSequenceAdd = +this->instance.get_cost(jPrevPrevPrev, iPrev) + this->instance.get_cost(i, j);
            const auto jSequenceAdd = +this->instance.get_cost(iPrevPrev, jPrevPrev) + this->instance.get_cost(jPrev, iNext);

            const auto delta = iSequenceAdd + jSequenceAdd + iSequenceRem + jSequenceRem;

            return delta;
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);


            return (iRoute != jRoute && iPrev != this->instance.get_depot() && jPrev != this->instance.get_depot() &&
                    jPrevPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) - this->instance.get_demand(jPrev) - this->instance.get_demand(jPrevPrev) +
                            this->instance.get_demand(i) + this->instance.get_demand(iPrev) <=
                        this->instance.get_vehicle_capacity() &&
                    solution.get_route_load(iRoute) + this->instance.get_demand(jPrev) + this->instance.get_demand(jPrevPrev) -
                            this->instance.get_demand(i) - this->instance.get_demand(iPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && i != jPrev && i != jPrevPrev && solution.get_next_vertex(iRoute, i) != jPrevPrev && j != iPrev);
        }


        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);
            const auto iNextNextNext = solution.get_next_vertex(iRoute, iNextNext);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jPrevPrev = solution.get_prev_vertex(jRoute, jPrev);
            const auto jPrevPrevPrev = solution.get_prev_vertex(jRoute, jPrevPrev);

            const auto jNext = solution.get_next_vertex(jRoute, j);
            const auto jNextNext = solution.get_next_vertex(jRoute, jNext);

            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(iNextNextNext);
            storage.insert(jPrevPrevPrev);
            storage.insert(jPrevPrev);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);
            storage.insert(jNextNext);

            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(i, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNextNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrevPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrevPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNextNext, UPDATE_BITS_SECOND, true);

            solution.remove_vertex(iRoute, i);
            solution.remove_vertex(iRoute, iPrev);

            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            solution.remove_vertex(jRoute, jPrev);
            solution.remove_vertex(jRoute, jPrevPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrevPrev);
            solution.insert_vertex_before(iRoute, iNext, jPrev);
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev, prevprev, prevprevprev, next;
            double seqrem1, seqrem2;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_vertex(route, c.next);
            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);
            c.next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_customer(c.next);
            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);
            const auto c_iprevprev_jprevprev = this->instance.get_cost(i.prevprev, j.prevprev);

            const auto iSequenceAdd1 = +this->instance.get_cost(j.prevprevprev, i.prev) + c_iv_jv;
            const auto jSequenceAdd2 = +this->instance.get_cost(i.prevprevprev, j.prev) + c_iv_jv;

            const auto jSequenceAdd1 = +c_iprevprev_jprevprev + this->instance.get_cost(j.prev, i.next);
            const auto iSequenceAdd2 = +c_iprevprev_jprevprev + this->instance.get_cost(i.prev, j.next);

            const auto delta1 = iSequenceAdd1 + jSequenceAdd1 + i.seqrem1 + j.seqrem2;
            const auto delta2 = jSequenceAdd2 + iSequenceAdd2 + j.seqrem1 + i.seqrem2;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev, prevprev, next;
            double seqrem1;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.next = solution.get_next_vertex(c.v);

            c.seqrem1 = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_vertex(route, c.next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.next = solution.get_first_customer(route);

            c.seqrem1 = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_customer(c.next);

            return c;
        }

        struct Cache2 {
            int v, prev, prevprev, prevprevprev;
            double seqrem2;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            c.prevprev = solution.get_prev_vertex(route, c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevprev = solution.get_prev_vertex(c.prev);
            c.prevprevprev = solution.get_prev_vertex(route, c.prevprev);

            c.seqrem2 = -solution.get_cost_prev_vertex(route, c.prevprev) - solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.prevprevprev, i.prev) + this->moves.get_edge_cost(move);
            const auto jSequenceAdd = +this->instance.get_cost(i.prevprev, j.prevprev) + this->instance.get_cost(j.prev, i.next);

            const auto delta = iSequenceAdd + jSequenceAdd + i.seqrem1 + j.seqrem2;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

// =====================================================================================================================
// localsearch/TwoZeroExchange.hpp
// =====================================================================================================================
#ifndef _FILO2_TWOZEROEXCHANGE_HPP_
#define _FILO2_TWOZEROEXCHANGE_HPP_


namespace cobra {

    class TwoZeroExchange : public AbstractOperator {
    public:
        TwoZeroExchange(const Instance &instance_, MoveGenerators &moves_, double tolerance_)
            : AbstractOperator(instance_, moves_, tolerance_) { }

        static constexpr bool is_symmetric = false;

    protected:
        inline void pre_processing(__attribute__((unused)) Solution &solution) override { }

        inline double compute_cost(const Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);

            return -solution.get_cost_prev_vertex(iRoute, iPrev) - solution.get_cost_prev_vertex(iRoute, iNext) +
                   this->instance.get_cost(iPrevPrev, iNext) - solution.get_cost_prev_vertex(jRoute, j) +
                   this->instance.get_cost(jPrev, iPrev) + this->instance.get_cost(i, j);
        }

        bool is_feasible(Solution &solution, const MoveGenerator &move) override {
            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);
            const auto jRoute = solution.get_route_index(j, i);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);

            return (iRoute != jRoute && iPrev != this->instance.get_depot() &&
                    solution.get_route_load(jRoute) + this->instance.get_demand(i) + this->instance.get_demand(iPrev) <=
                        this->instance.get_vehicle_capacity()) ||
                   (iRoute == jRoute && j != solution.get_next_vertex(iRoute, i) && iPrev != j);
        }


        inline void execute(Solution &solution, const MoveGenerator &move, SparseIntSet &storage) override {

            const auto i = move.get_first_vertex();
            const auto j = move.get_second_vertex();

            const auto iRoute = solution.get_route_index(i, j);

            const auto iPrev = solution.get_prev_vertex(iRoute, i);
            const auto iPrevPrev = solution.get_prev_vertex(iRoute, iPrev);
            const auto iNext = solution.get_next_vertex(iRoute, i);
            const auto iNextNext = solution.get_next_vertex(iRoute, iNext);

            const auto jRoute = solution.get_route_index(j, i);

            const auto jPrev = solution.get_prev_vertex(jRoute, j);
            const auto jNext = solution.get_next_vertex(jRoute, j);

            storage.insert(iPrevPrev);
            storage.insert(iPrev);
            storage.insert(i);
            storage.insert(iNext);
            storage.insert(iNextNext);
            storage.insert(jPrev);
            storage.insert(j);
            storage.insert(jNext);

            this->update_bits.at(iPrevPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iPrev, UPDATE_BITS_SECOND, true);
            this->update_bits.at(i, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(iNext, UPDATE_BITS_SECOND, true);
            this->update_bits.at(iNextNext, UPDATE_BITS_FIRST, true);
            this->update_bits.at(jPrev, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_FIRST, true);
            this->update_bits.at(j, UPDATE_BITS_SECOND, true);
            this->update_bits.at(jNext, UPDATE_BITS_FIRST, true);

            solution.remove_vertex(iRoute, iPrev);
            solution.remove_vertex(iRoute, i);
            solution.insert_vertex_before(jRoute, j, iPrev);
            solution.insert_vertex_before(jRoute, j, i);

            if (solution.is_route_empty(iRoute)) {
                solution.remove_route(iRoute);
            }
        }

        void post_processing(__attribute__((unused)) Solution &solution) override { }

        struct Cache12 {
            int v, prev;
            double seqrem, prevrem;
        };

        inline Cache12 prepare_cache12(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            const auto prevprev = solution.get_prev_vertex(route, c.prev);
            const auto next = solution.get_next_vertex(c.v);

            c.seqrem = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_vertex(route, next) +
                       this->instance.get_cost(prevprev, next);
            c.prevrem = -solution.get_cost_prev_customer(c.v);

            return c;
        }


        inline Cache12 prepare_cache12(const Solution &solution, int vertex, int backup) {

            auto c = Cache12();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            const auto prevprev = solution.get_prev_vertex(c.prev);
            const auto next = solution.get_first_customer(route);

            c.seqrem = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_customer(next) +
                       this->instance.get_cost(prevprev, next);
            c.prevrem = -solution.get_cost_prev_depot(route);

            return c;
        }

        inline std::pair<double, double> compute_cost_pair(const MoveGenerator &move, const struct Cache12 i, const struct Cache12 j) {

            const auto c_iv_jv = this->moves.get_edge_cost(move);

            const auto iSequenceAdd = +this->instance.get_cost(j.prev, i.prev) + c_iv_jv;
            const auto jSequenceAdd = +this->instance.get_cost(i.prev, j.prev) + c_iv_jv;

            const auto delta1 = iSequenceAdd + i.seqrem + j.prevrem;
            const auto delta2 = jSequenceAdd + j.seqrem + i.prevrem;

            return {delta1, delta2};
        }

        struct Cache1 {
            int v, prev;
            double seqrem;
        };

        inline Cache1 prepare_cache1(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(c.v);
            c.prev = solution.get_prev_vertex(c.v);
            const auto prevprev = solution.get_prev_vertex(route, c.prev);
            const auto next = solution.get_next_vertex(c.v);

            c.seqrem = -solution.get_cost_prev_vertex(route, c.prev) - solution.get_cost_prev_vertex(route, next) +
                       this->instance.get_cost(prevprev, next);

            return c;
        }

        inline Cache1 prepare_cache1(const Solution &solution, int vertex, int backup) {
            auto c = Cache1();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            const auto prevprev = solution.get_prev_vertex(c.prev);
            const auto next = solution.get_first_customer(route);

            c.seqrem = -solution.get_cost_prev_customer(c.prev) - solution.get_cost_prev_customer(next) +
                       this->instance.get_cost(prevprev, next);

            return c;
        }

        struct Cache2 {
            int v, prev;
            double prevrem;
        };

        inline Cache2 prepare_cache2(const Solution &solution, int vertex) {
            assert(vertex != this->instance.get_depot());
            auto c = Cache2();
            c.v = vertex;
            c.prev = solution.get_prev_vertex(c.v);
            c.prevrem = -solution.get_cost_prev_customer(c.v);

            return c;
        }

        inline Cache2 prepare_cache2(const Solution &solution, int vertex, int backup) {
            auto c = Cache2();
            c.v = vertex;
            const auto route = solution.get_route_index(backup);
            c.prev = solution.get_last_customer(route);
            c.prevrem = -solution.get_cost_prev_depot(route);

            return c;
        }

        template <typename C1, typename C2>
        inline double compute_cost(const MoveGenerator &move, const C1 i, const C2 j) {

            const auto iSequenceAdd = +this->instance.get_cost(j.prev, i.prev) + this->moves.get_edge_cost(move);

            const auto delta = iSequenceAdd + i.seqrem + j.prevrem;

            return delta;
        }
    };

}  // namespace cobra

#endif
// ---- (continuing localsearch/LocalSearch.hpp) ------------------------------------------------------------------

namespace cobra {

    // Supported local search operators.
    enum Operator {
        E10,
        E11,
        E20,
        E21,
        E22,
        E30,
        E31,
        E32,
        E33,
        SPLIT,
        TAILS,
        TWOPT,
        EJCH,
        RE20,
        RE21,
        RE22B,
        RE22S,
        RE30,
        RE31,
        RE32B,
        RE32S,
        RE33B,
        RE33S,
    };

    // General VND interface.
    class VariableNeighborhoodDescentInterface : private NonCopyable<VariableNeighborhoodDescentInterface> {
    public:
        // Applies the VND to the given solution.
        virtual void apply(Solution& solution) = 0;
    };

    // VND interface implementation as RVND.
    template <bool handle_partial_solutions = false>
    class RandomizedVariableNeighborhoodDescent : public VariableNeighborhoodDescentInterface {
    public:
        RandomizedVariableNeighborhoodDescent(const Instance& instance_, MoveGenerators& moves_, const std::vector<Operator>& operator_list,
                                              std::mt19937& rand_engine_, double tolerance = 0.01)
            : instance(instance_), moves(moves_), rand_engine(rand_engine_) {

            OperatorInitTable[E10] = [this, tolerance]() {
                return new CommonOperator<OneZeroExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E11] = [this, tolerance]() {
                return new CommonOperator<OneOneExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E20] = [this, tolerance]() {
                return new CommonOperator<TwoZeroExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E21] = [this, tolerance]() {
                return new CommonOperator<TwoOneExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E22] = [this, tolerance]() {
                return new CommonOperator<TwoTwoExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E30] = [this, tolerance]() {
                return new CommonOperator<ThreeZeroExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E31] = [this, tolerance]() {
                return new CommonOperator<ThreeOneExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E32] = [this, tolerance]() {
                return new CommonOperator<ThreeTwoExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[E33] = [this, tolerance]() {
                return new CommonOperator<ThreeThreeExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[SPLIT] = [this, tolerance]() {
                return new CommonOperator<SplitExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[TAILS] = [this, tolerance]() {
                return new CommonOperator<TailsExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[TWOPT] = [this, tolerance]() {
                return new CommonOperator<TwoOptExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[EJCH] = [this, tolerance]() {
                if constexpr (handle_partial_solutions) {
                    std::cout << "EjectionChain is not supported for partial solutions\n";
                    exit(1);
                }
                return new CommonOperator<EjectionChain<25>, false>(instance, moves, tolerance);
            };
            OperatorInitTable[RE20] = [this, tolerance]() {
                return new CommonOperator<RevTwoZeroExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE21] = [this, tolerance]() {
                return new CommonOperator<RevTwoOneExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE22B] = [this, tolerance]() {
                return new CommonOperator<RevTwoTwoExchange<true>, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE22S] = [this, tolerance]() {
                return new CommonOperator<RevTwoTwoExchange<false>, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE30] = [this, tolerance]() {
                return new CommonOperator<RevThreeZeroExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE31] = [this, tolerance]() {
                return new CommonOperator<RevThreeOneExchange, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE32B] = [this, tolerance]() {
                return new CommonOperator<RevThreeTwoExchange<true>, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE32S] = [this, tolerance]() {
                return new CommonOperator<RevThreeTwoExchange<false>, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE33B] = [this, tolerance]() {
                return new CommonOperator<RevThreeThreeExchange<true>, handle_partial_solutions>(instance, moves, tolerance);
            };
            OperatorInitTable[RE33S] = [this, tolerance]() {
                return new CommonOperator<RevThreeThreeExchange<false>, handle_partial_solutions>(instance, moves, tolerance);
            };

            for (auto op : operator_list) {
                auto ptr = OperatorInitTable[op]();
                operators.push_back(ptr);
            }
        }

        virtual ~RandomizedVariableNeighborhoodDescent() {
            for (auto op : operators) {
                delete op;
            }
        }

        void apply(Solution& solution) override {

            std::shuffle(operators.begin(), operators.end(), rand_engine);

            // Instead of re-applying all the operators if some improvement is found, we just perform a single. This does not harm quality
            // too much and saves some computing time.
            for (auto& op : operators) {
                op->apply_rough_best_improvement(solution);
            }

            assert(solution.is_feasible());
        }

    private:
        const Instance& instance;
        MoveGenerators& moves;
        std::mt19937& rand_engine;
        std::unordered_map<Operator, std::function<AbstractOperator*()>> OperatorInitTable;
        std::vector<AbstractOperator*> operators;
    };

    // Links together VNDs.
    class VariableNeighborhoodDescentComposer {

    public:
        VariableNeighborhoodDescentComposer(double tolerance_) : tolerance(tolerance_){};

        void append(VariableNeighborhoodDescentInterface* vnd) {
            tiers.push_back(vnd);
        }

        void sequential_apply(Solution& solution) {

        __again__:
            for (auto n = 0u; n < tiers.size(); n++) {
                const auto curr_cost = solution.get_cost();
                tiers[n]->apply(solution);
                if (n > 0 && solution.get_cost() + tolerance < curr_cost) {
                    goto __again__;
                }
            }
        }

    private:
        const double tolerance;
        std::vector<VariableNeighborhoodDescentInterface*> tiers;
    };


}  // namespace cobra


#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// knn/GroupKnnBackend.hpp
// =====================================================================================================================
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
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// opt/Decomposition.hpp
// =====================================================================================================================
#ifndef _FILO2_DECOMPOSITION_HPP_
#define _FILO2_DECOMPOSITION_HPP_

// Route-based spatial decomposition of FILO2's improvement phases (RouteMin and CoreOpt), executed in parallel.
//
// Rationale. On very large instances every RouteMin / CoreOpt iteration only touches a small, spatially localized set
// of vertices (FILO2's selective vertex caching makes this explicit). Two regions far apart in the plane therefore
// interact very weakly, and they can be optimized simultaneously. Each decomposition round:
//   1. partitions the *routes* of the current solution into compact groups by recursive bisection of the route
//      centroids along a randomly rotated frame (a different rotation every round moves the boundaries);
//   2. turns every group into an independent CVRP sub-instance (same depot, the group's customers). Neighbor lists are
//      exact k-NN queries inside the group, answered by a uniform grid built over the group. Only the short granular lists
//      needed by the move generators are built eagerly; the long lists used by ruin & recreate are built on first
//      access, since an iteration only touches a few vertices. Hence the global instance only needs short neighbor
//      lists (for Clarke & Wright), which removes the dominant memory and preprocessing cost on million-customer
//      instances;
//   3. optimizes all sub-instances concurrently. In CoreOpt the simulated-annealing temperature follows the window of the
//      global schedule that corresponds to the round, and FILO2's per-vertex adaptive state (gamma, gamma counters,
//      omega) is carried across rounds;
//   4. writes the best sub-solutions back. CoreOpt sub-solutions are never worse than the routes they started from, so
//      the global objective is monotonically non-increasing during CoreOpt.
//
// Every sub-problem uses its own RNG seeded by (seed, phase/round, group index), so the result does not depend on the
// number of threads or on thread scheduling.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <future>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <vector>


// =====================================================================================================================
// knn/PointGrid.hpp
// =====================================================================================================================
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
// ---- (continuing opt/Decomposition.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// opt/CoreOpt.hpp
// =====================================================================================================================
#ifndef _FILO2_COREOPT_HPP_
#define _FILO2_COREOPT_HPP_

// Re-entrant FILO2 core optimization (ruin & recreate + HRVND + simulated annealing).
//
// This is a faithful re-implementation of the CoreOpt loop in main.cpp, with two differences that make it usable on
// sub-problems of a spatial decomposition:
//   1. The simulated-annealing temperature runs from `t_start` to `t_end` (a window of the global schedule) instead
//      of from the initial to the final temperature.
//   2. The per-vertex adaptive state (gamma, gamma_counter, omega) is passed in and returned, so that it survives
//      across decomposition rounds exactly as it would survive across iterations of a single global run.
//
// No global or static mutable state is used: several CoreOpt instances can run concurrently on different
// Instance/MoveGenerators/Solution objects.

#include <chrono>
#include <cmath>
#include <random>
#include <vector>


// =====================================================================================================================
// opt/RuinAndRecreate.hpp
// =====================================================================================================================
#ifndef _FILO2_RUINANDRECREATE_HPP_
#define _FILO2_RUINANDRECREATE_HPP_

#include <algorithm>
#include <random>


class RuinAndRecreate {

public:
    RuinAndRecreate(const cobra::Instance& instance_, std::mt19937& rand_engine_)
        : instance(instance_)
        , rand_engine(rand_engine_)
        , boolean_dist(std::uniform_int_distribution(0, 1))
        , customers_distribution(instance.get_customers_begin(), instance.get_customers_end() - 1)
        , rand_uniform(0, 3)
        , routes(instance.get_vertices_num()) { }

    int apply(cobra::Solution& solution, std::vector<int>& omega) {

        assert(solution.is_feasible());

        removed.clear();
        routes.clear();

        auto seed = customers_distribution(rand_engine);

        const auto N = omega[seed];

        auto curr = seed;

        for (auto n = 0; n < N; n++) {

            assert(curr != instance.get_depot());

            auto next = cobra::Solution::dummy_vertex;

            auto route = solution.get_route_index(curr);

            removed.push_back(curr);
            routes.insert(route);

            if (solution.get_route_size(route) > 1 && boolean_dist(rand_engine)) {
                // Move within the current route.

                if (boolean_dist(rand_engine)) {
                    next = solution.get_next_vertex(curr);
                    if (next == instance.get_depot()) {
                        next = solution.get_next_vertex(route, next);
                    }
                } else {
                    next = solution.get_prev_vertex(curr);
                    if (next == instance.get_depot()) {
                        next = solution.get_prev_vertex(route, next);
                    }
                }

            } else {
                // Jump to a neighbor route.

                if (boolean_dist(rand_engine)) {
                    // It could be a route that we have not yet visited.

                    for (auto m = 1u; m < instance.get_neighbors_of(curr).size(); m++) {
                        const auto neighbor = instance.get_neighbors_of(curr)[m];
                        if (neighbor == instance.get_depot() || !solution.is_customer_in_solution(neighbor) ||
                            routes.contains(solution.get_route_index(neighbor))) {
                            continue;
                        }
                        next = neighbor;
                        break;
                    }

                } else {
                    // It could be any route, even one where we have already removed some customers.

                    for (auto m = 1u; m < instance.get_neighbors_of(curr).size(); m++) {
                        const auto neighbor = instance.get_neighbors_of(curr)[m];
                        if (neighbor == instance.get_depot() || !solution.is_customer_in_solution(neighbor)) {
                            continue;
                        }
                        next = neighbor;
                        break;
                    }
                }
            }

            assert(next != instance.get_depot());

            solution.remove_vertex(route, curr);
            if (solution.is_route_empty(route)) {
                solution.remove_route(route);
            }

            if (next == cobra::Solution::dummy_vertex) {
                break;
            }

            curr = next;
        }

        // Shuffle customers around a little.
        switch (rand_uniform(rand_engine)) {
        case 0:
            std::shuffle(removed.begin(), removed.end(), rand_engine);
            break;
        case 1:
            std::sort(removed.begin(), removed.end(), [this](int a, int b) { return instance.get_demand(a) > instance.get_demand(b); });
            break;
        case 2:
            std::sort(removed.begin(), removed.end(), [this](int a, int b) {
                return instance.get_cost(a, instance.get_depot()) > instance.get_cost(b, instance.get_depot());
            });
            break;
        case 3:
            std::sort(removed.begin(), removed.end(), [this](int a, int b) {
                return instance.get_cost(a, instance.get_depot()) < instance.get_cost(b, instance.get_depot());
            });
            break;
        }

        assert(solution.is_feasible());

        // Insert removed customers back into the solution.
        for (auto customer : removed) {

            assert(customer != instance.get_depot());

            auto best_route = cobra::Solution::dummy_route;
            auto best_where = cobra::Solution::dummy_vertex;
            auto best_cost = std::numeric_limits<double>::max();

            const auto& neighbors = instance.get_neighbors_of(customer);
            routes.clear();

            // We only try to insert customers back into routes serving neighboring customers. That's not necessarily the smartest choice,
            // especially for very long routes, but seems to be working well enough.
            for (int n = 1; n < static_cast<int>(neighbors.size()); n++) {
                int where = neighbors[n];
                if (where == instance.get_depot() || !solution.is_customer_in_solution(where)) continue;
                routes.insert(solution.get_route_index(where));
            }

            const auto c_customer_depot = instance.get_cost(customer, instance.get_depot());

            for (auto route : routes.get_elements()) {

                if (solution.get_route_load(route) + instance.get_demand(customer) > instance.get_vehicle_capacity()) {
                    continue;
                }

                for (auto where = solution.get_first_customer(route); where != instance.get_depot();
                     where = solution.get_next_vertex(where)) {

                    const auto prev = solution.get_prev_vertex(where);

                    const auto cost = -solution.get_cost_prev_customer(where) + instance.get_cost(prev, customer) +
                                      instance.get_cost(customer, where);

                    if (cost < best_cost) {

                        best_cost = cost;
                        best_route = route;
                        best_where = where;
                    }
                }

                const auto cost = -solution.get_cost_prev_depot(route) + instance.get_cost(solution.get_last_customer(route), customer) +
                                  c_customer_depot;

                if (cost < best_cost) {

                    best_cost = cost;
                    best_route = route;
                    best_where = instance.get_depot();
                }
            }

            if (best_route == solution.get_end_route() || (2.0 * c_customer_depot < best_cost)) {
                solution.build_one_customer_route(customer);
            } else {
                solution.insert_vertex_before(best_route, best_where, customer);
            }

            assert(solution.is_feasible());
        }

        return seed;
    }

private:
    const cobra::Instance& instance;
    std::mt19937& rand_engine;
    std::uniform_int_distribution<int> boolean_dist;
    std::uniform_int_distribution<int> customers_distribution;
    std::uniform_int_distribution<int> rand_uniform;
    std::vector<int> removed;
    cobra::SparseIntSet routes;
};

#endif
// ---- (continuing opt/CoreOpt.hpp) ------------------------------------------------------------------------------

namespace cobra {

    struct CoreOptSettings {
        // Iterations executed by this call.
        long long iterations = 0;
        // Iteration budget used by the sparsification-reset rule (FILO2's `coreopt_iterations` in
        // max_non_improving_iterations). For a sub-problem this is the budget that a global run would devote to the
        // sub-problem's vertices over the whole run, i.e. rho_total * n_sub.
        double budget_iterations = 0.0;
        double t_start = 0.0;
        double t_end = 0.0;
        double gamma_base = 0.25;
        double delta = 0.5;
        double shaking_lb = 0.375;
        double shaking_ub = 0.85;
        double tolerance = 0.01;
        // Optional time slice in seconds (time-limited mode only): the loop runs until the slice has elapsed (or
        // `iterations` are done) and the temperature follows the elapsed fraction of the slice instead of the iteration
        // count. Iteration mode (time_slice == 0) stays deterministic.
        double time_slice = 0.0;
        // Time-sliced mode only: if > 0, the sparsification budget is extrapolated from the measured speed of this call,
        // budget = (iterations per second) x budget_seconds, where budget_seconds is the thread time the sub-problem gets
        // over the whole run. This replaces `budget_iterations`, which cannot be known in advance in time-limited runs.
        double budget_seconds = 0.0;
        // Optional hard wall-clock deadline (time-limited mode only).
        bool has_deadline = false;
        std::chrono::steady_clock::time_point deadline{};
    };

    struct CoreOptStats {
        long long iterations = 0;
        long long improvements = 0;
        double initial_cost = 0.0;
        double final_cost = 0.0;
        double rr_seconds = 0.0;  // ruin & recreate
        double ls_seconds = 0.0;  // local search
    };

    // Runs CoreOpt starting from `best_solution`, which is overwritten with the best solution found.
    // `gamma`, `gamma_counter` and `omega` must have instance.get_vertices_num() entries; they are updated in place.
    inline CoreOptStats run_coreopt(const Instance& instance, MoveGenerators& move_generators, Solution& best_solution,
                                    const CoreOptSettings& settings, std::vector<double>& gamma, std::vector<int>& gamma_counter,
                                    std::vector<int>& omega, std::mt19937& rand_engine) {

        CoreOptStats stats;
        stats.initial_cost = best_solution.get_cost();
        stats.final_cost = best_solution.get_cost();

        if (settings.iterations <= 0 || instance.get_customers_num() < 2) {
            return stats;
        }

        const auto tolerance = settings.tolerance;

        auto rvnd0 = RandomizedVariableNeighborhoodDescent(
            instance, move_generators,
            {E11, E10, TAILS, SPLIT, RE22B, E22, RE20, RE21, RE22S, E21, E20, TWOPT, RE30, E30, RE33B, E33, RE31, RE32B, RE33S, E31,
             E32, RE32S},
            rand_engine, tolerance);
        auto rvnd1 = RandomizedVariableNeighborhoodDescent(instance, move_generators, {EJCH}, rand_engine, tolerance);

        auto local_search = VariableNeighborhoodDescentComposer(tolerance);
        local_search.append(&rvnd0);
        local_search.append(&rvnd1);

        best_solution.clear_do_list1();
        best_solution.clear_do_list2();
        best_solution.clear_undo_list1();

        auto neighbor = best_solution;
        neighbor.clear_do_list1();
        neighbor.clear_do_list2();
        neighbor.clear_undo_list1();

        const auto gamma_base = settings.gamma_base;
        const auto delta = settings.delta;

        auto gamma_vertices = std::vector<int>();
        gamma_vertices.reserve(instance.get_vertices_num());
        for (auto i = instance.get_vertices_begin(); i < instance.get_vertices_end(); i++) {
            gamma_vertices.emplace_back(i);
        }
        move_generators.set_active_percentage(gamma, gamma_vertices);

        auto average_number_of_vertices_accessed = Welford();
        auto ruined_customers = std::vector<int>();
        auto rr = RuinAndRecreate(instance, rand_engine);

        const auto mean_solution_arc_cost =
            neighbor.get_cost() / (static_cast<double>(instance.get_customers_num()) + 2.0 * static_cast<double>(neighbor.get_routes_num()));
        auto shaking_lb_factor = mean_solution_arc_cost * settings.shaking_lb;
        auto shaking_ub_factor = mean_solution_arc_cost * settings.shaking_ub;

        auto random_choice = std::uniform_int_distribution(0, 1);
        auto uniform_dist = std::uniform_real_distribution<double>(0.0, 1.0);

        // Simulated annealing over the window [t_start, t_end].
        double temperature = settings.t_start;
        const bool sliced = settings.time_slice > 0.0;
        const double factor =
            (!sliced && settings.t_start > 0.0 && settings.t_end > 0.0)
                ? std::pow(settings.t_end / settings.t_start, 1.0 / static_cast<double>(settings.iterations))
                : 1.0;
        const double log_ratio = (settings.t_start > 0.0 && settings.t_end > 0.0) ? std::log(settings.t_end / settings.t_start) : 0.0;
        const auto slice_start = std::chrono::steady_clock::now();

        double reference_solution_cost = neighbor.get_cost();

        for (long long iter = 0; iter < settings.iterations; iter++) {

            if (sliced) {
                const auto now = std::chrono::steady_clock::now();
                const double fraction = std::chrono::duration<double>(now - slice_start).count() / settings.time_slice;
                if (fraction >= 1.0) break;
                temperature = settings.t_start * std::exp(log_ratio * fraction);
            }
            if (settings.has_deadline && (iter & 15) == 0 && std::chrono::steady_clock::now() >= settings.deadline) {
                break;
            }

            neighbor.apply_undo_list1(neighbor);
            neighbor.clear_do_list1();
            neighbor.clear_undo_list1();
            neighbor.clear_svc();

            const auto t0 = std::chrono::steady_clock::now();
            const auto walk_seed = rr.apply(neighbor, omega);
            const auto t1 = std::chrono::steady_clock::now();

            ruined_customers.clear();
            for (auto i = neighbor.get_svc_begin(); i != neighbor.get_svc_end(); i = neighbor.get_svc_next(i)) {
                ruined_customers.emplace_back(i);
            }

            local_search.sequential_apply(neighbor);
            const auto t2 = std::chrono::steady_clock::now();
            stats.rr_seconds += std::chrono::duration<double>(t1 - t0).count();
            stats.ls_seconds += std::chrono::duration<double>(t2 - t1).count();

            average_number_of_vertices_accessed.update(static_cast<double>(neighbor.get_svc_size()));

            double budget_iterations = settings.budget_iterations;
            if (sliced && settings.budget_seconds > 0.0) {
                const double elapsed = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - slice_start).count());
                budget_iterations = static_cast<double>(iter + 1) / elapsed * settings.budget_seconds;
            }

            const auto max_non_improving_iterations =
                static_cast<int>(std::ceil(delta * budget_iterations * average_number_of_vertices_accessed.get_mean() /
                                           static_cast<double>(instance.get_vertices_num())));

            bool improved_best_solution;

            if (neighbor.get_cost() < best_solution.get_cost()) {
                improved_best_solution = true;
                stats.improvements++;

                neighbor.apply_do_list2(best_solution);
                neighbor.apply_do_list1(best_solution);
                neighbor.clear_do_list2();

                gamma_vertices.clear();
                for (auto i = neighbor.get_svc_begin(); i != neighbor.get_svc_end(); i = neighbor.get_svc_next(i)) {
                    gamma[i] = gamma_base;
                    gamma_counter[i] = 0;
                    gamma_vertices.emplace_back(i);
                }
                move_generators.set_active_percentage(gamma, gamma_vertices);

            } else {
                improved_best_solution = false;

                for (auto i = neighbor.get_svc_begin(); i != neighbor.get_svc_end(); i = neighbor.get_svc_next(i)) {
                    gamma_counter[i]++;
                    if (gamma_counter[i] >= max_non_improving_iterations) {
                        gamma[i] = std::min(gamma[i] * 2.0, 1.0);
                        gamma_counter[i] = 0;
                        gamma_vertices.clear();
                        gamma_vertices.emplace_back(i);
                        move_generators.set_active_percentage(gamma, gamma_vertices);
                    }
                }
            }

            const auto seed_shake_value = omega[walk_seed];

            if (neighbor.get_cost() > shaking_ub_factor + reference_solution_cost) {
                for (auto i : ruined_customers) {
                    if (omega[i] > seed_shake_value - 1) {
                        omega[i]--;
                    }
                }
            } else if (neighbor.get_cost() >= reference_solution_cost && neighbor.get_cost() < reference_solution_cost + shaking_lb_factor) {
                for (auto i : ruined_customers) {
                    if (omega[i] < seed_shake_value + 1) {
                        omega[i]++;
                    }
                }
            } else {
                for (auto i : ruined_customers) {
                    if (random_choice(rand_engine)) {
                        if (omega[i] > seed_shake_value - 1) {
                            omega[i]--;
                        }
                    } else {
                        if (omega[i] < seed_shake_value + 1) {
                            omega[i]++;
                        }
                    }
                }
            }

            if (neighbor.get_cost() < reference_solution_cost - temperature * std::log(uniform_dist(rand_engine))) {

                if (!improved_best_solution) {
                    neighbor.append_do_list1_to_do_list2();
                }

                neighbor.clear_do_list1();
                neighbor.clear_undo_list1();

                reference_solution_cost = neighbor.get_cost();

                const auto updated_mean_solution_arc_cost =
                    neighbor.get_cost() /
                    (static_cast<double>(instance.get_customers_num()) + 2.0 * static_cast<double>(neighbor.get_routes_num()));
                shaking_lb_factor = updated_mean_solution_arc_cost * settings.shaking_lb;
                shaking_ub_factor = updated_mean_solution_arc_cost * settings.shaking_ub;
            }

            temperature *= factor;
            stats.iterations++;
        }

        stats.final_cost = best_solution.get_cost();
        return stats;
    }

}  // namespace cobra

#endif
// ---- (continuing opt/Decomposition.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// opt/bpp.hpp
// =====================================================================================================================
#ifndef _FILO2_BPP_HPP_
#define _FILO2_BPP_HPP_

#include <algorithm>
#include <vector>


namespace bpp {

    // Fast O(N log K) greedy first-fit decreasing bin packing using a segment tree.
    inline int greedy_first_fit_decreasing(const cobra::Instance& instance) {
        const int n = instance.get_customers_num();
        if (n == 0) return 0;

        std::vector<int> customers(n);
        for (int i = 0; i < n; ++i) {
            customers[i] = instance.get_customers_begin() + i;
        }

        std::sort(customers.begin(), customers.end(),
                  [&instance](int i, int j) { return instance.get_demand(i) > instance.get_demand(j); });

        const int capacity = instance.get_vehicle_capacity();

        // Build a segment tree over at most n bins, tracking max remaining capacity in each subtree.
        int tree_size = 1;
        while (tree_size < n) {
            tree_size <<= 1;
        }

        std::vector<int> tree(2 * tree_size, 0);
        for (int i = 0; i < n; ++i) {
            tree[tree_size + i] = capacity;
        }
        for (int i = tree_size - 1; i > 0; --i) {
            tree[i] = std::max(tree[2 * i], tree[2 * i + 1]);
        }

        int used_bins = 0;
        for (int c : customers) {
            const int demand = instance.get_demand(c);
            int node = 1;
            int l = 0;
            int r = tree_size - 1;

            while (l < r) {
                const int mid = (l + r) / 2;
                if (tree[2 * node] >= demand) {
                    node = 2 * node;
                    r = mid;
                } else {
                    node = 2 * node + 1;
                    l = mid + 1;
                }
            }

            tree[node] -= demand;
            const int bin_idx = l;
            if (bin_idx + 1 > used_bins) {
                used_bins = bin_idx + 1;
            }

            // Push update back up to the root.
            node >>= 1;
            while (node > 0) {
                tree[node] = std::max(tree[2 * node], tree[2 * node + 1]);
                node >>= 1;
            }
        }

        return used_bins;
    }

}  // namespace bpp

#endif
// ---- (continuing opt/Decomposition.hpp) ------------------------------------------------------------------------

// =====================================================================================================================
// opt/routemin.hpp
// =====================================================================================================================
#ifndef _FILO2_ROUTEMIN_HPP_
#define _FILO2_ROUTEMIN_HPP_

#include <chrono>


// Route minimization procedure.
inline cobra::Solution routemin(const cobra::Instance &instance, const cobra::Solution &source, std::mt19937 &rand_engine,
                                cobra::MoveGenerators &move_generators, int kmin, int max_iter, double tolerance,
                                bool quiet = false,
                                const std::chrono::steady_clock::time_point *deadline = nullptr) {

#ifdef VERBOSE
    auto partial_time_begin = std::chrono::high_resolution_clock::now();
    auto partial_time_end = std::chrono::high_resolution_clock::now();
#endif

    // Setup the local search engine.
    auto rvnd0 = cobra::RandomizedVariableNeighborhoodDescent</*handle_partial_solutions=*/true>(
        instance, move_generators,
        {cobra::E11,   cobra::E10,   cobra::TAILS, cobra::SPLIT, cobra::RE22B, cobra::E22,  cobra::RE20,  cobra::RE21,
         cobra::RE22S, cobra::E21,   cobra::E20,   cobra::TWOPT, cobra::RE30,  cobra::E30,  cobra::RE33B, cobra::E33,
         cobra::RE31,  cobra::RE32B, cobra::RE33S, cobra::E31,   cobra::E32,   cobra::RE32S},
        rand_engine, tolerance);
    auto local_search = cobra::VariableNeighborhoodDescentComposer(tolerance);
    local_search.append(&rvnd0);

    // We are going to use all the available move generators for during this procedure.
    auto gamma_vertices = std::vector<int>();
    auto gamma = std::vector<double>(instance.get_vertices_num(), 1.0f);
    for (auto i = instance.get_vertices_begin(); i < instance.get_vertices_end(); i++) {
        gamma_vertices.emplace_back(i);
    }
    move_generators.set_active_percentage(gamma, gamma_vertices);

    auto best_solution = source;

    auto uniform_01_dist = std::uniform_real_distribution<double>(0.0f, 1.0f);
    auto customers_distribution = std::uniform_int_distribution(instance.get_customers_begin(), instance.get_customers_end() - 1);

    // The value of `t` identifies the probability for a customer to remain unserved if it cannot be inserted into the existing routes.
    const auto t_base = 1.00f;
    const auto t_end = 0.01f;
    auto t = t_base;
    auto c = std::pow(t_end / t_base, 1.0 / max_iter);

    auto removed = std::vector<int>();
    removed.reserve(instance.get_customers_num());

    auto still_removed = std::vector<int>();
    still_removed.reserve(instance.get_customers_num());

    cobra::SparseIntSet neighbor_routes(instance.get_vertices_num());

    auto solution = best_solution;

#ifdef VERBOSE
    const auto main_opt_loop_begin_time = std::chrono::high_resolution_clock::now();

    auto printer = cobra::PrettyPrinter({{"%", cobra::PrettyPrinter::Field::Type::INTEGER, 3, " "},
                                         {"Objective", cobra::PrettyPrinter::Field::Type::INTEGER, 10, " "},
                                         {"Routes", cobra::PrettyPrinter::Field::Type::INTEGER, 6, " "},
                                         {"Iter/s", cobra::PrettyPrinter::Field::Type::REAL, 7, " "},
                                         {"Eta (s)", cobra::PrettyPrinter::Field::Type::REAL, 6, " "},
                                         {"% Inf", cobra::PrettyPrinter::Field::Type::REAL, 6, " "}});

    auto number_infeasible_solutions = 0;

#endif

    for (auto iter = 0; iter < max_iter; iter++) {

        // Optional wall-clock deadline (decomposed pipeline with --time-limit).
        if (deadline != nullptr && (iter & 7) == 0 && std::chrono::steady_clock::now() >= *deadline) {
            break;
        }

#ifdef VERBOSE
        partial_time_end = std::chrono::high_resolution_clock::now();
        const auto elapsed_time = std::chrono::duration_cast<std::chrono::seconds>(partial_time_end - partial_time_begin).count();
        if (!quiet && elapsed_time > 1) {

            const auto progress = 100.0f * (iter + 1.0f) / static_cast<double>(max_iter);
            const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() -
                                                                                          main_opt_loop_begin_time)
                                             .count();
            const auto iter_per_second = static_cast<double>(iter + 1.0f) / (static_cast<double>(elapsed_seconds) + 0.01f);
            const auto remaining_iter = max_iter - iter;
            const auto estimated_rem_time = static_cast<double>(remaining_iter) / iter_per_second;
            const auto fraction_infeasible_solutions = static_cast<double>(number_infeasible_solutions) / (iter + 1.0f);

            printer.print(progress, best_solution.get_cost(), best_solution.get_routes_num(), iter_per_second, estimated_rem_time,
                          fraction_infeasible_solutions);


            partial_time_begin = std::chrono::high_resolution_clock::now();
        }
#endif

        solution.clear_svc();

        // Pick a random seed customer and use it used to identify a random route.
        auto seed = cobra::Solution::dummy_vertex;
        do {
            seed = customers_distribution(rand_engine);
        } while (!solution.is_customer_in_solution(seed));
        auto selected_routes = std::vector<int>();
        selected_routes.push_back(solution.get_route_index(seed));
        const auto &neighbors = instance.get_neighbors_of(seed);

        // Scan the neighbors of this seed customer to select a neighbor route.
        for (auto n = 1u; n < neighbors.size(); n++) {
            const auto vertex = neighbors[n];
            if (vertex == instance.get_depot()) {
                continue;
            }
            if (!solution.is_customer_in_solution(vertex)) {
                continue;
            }
            const auto route = solution.get_route_index(vertex);
            if (route != selected_routes[0]) {
                selected_routes.push_back(route);
                break;
            }
        }

        removed.clear();
        removed.insert(removed.end(), still_removed.begin(), still_removed.end());
        still_removed.clear();

        // Remove all customers from the selected routes.
        for (auto selected_route : selected_routes) {
            auto curr = solution.get_first_customer(selected_route);
            do {
                const auto next = solution.get_next_vertex(curr);
                solution.remove_vertex(selected_route, curr);
                removed.emplace_back(curr);
                curr = next;
            } while (curr != instance.get_depot());
            solution.remove_route(selected_route);
        }

        // Pick an order for the removed customers.
        if (rand_engine() % 2 == 0) {
            std::sort(removed.begin(), removed.end(),
                      [&instance](auto i, auto j) { return instance.get_demand(i) > instance.get_demand(j); });
        } else {
            std::shuffle(removed.begin(), removed.end(), rand_engine);
        }

        // Tentatively find an insertion position for the removed customers.
        for (auto i : removed) {

            auto best_route = -1;
            auto best_where = -1;
            auto best_delta = std::numeric_limits<double>::max();

            // Only consider insertion in routes serving the neighbors of the removed customer.
            // (That's not necessarily the smartest choice, especially for long routes it may not be worth considering insertion far from
            // the removed customer.)
            const auto &neighbors = instance.get_neighbors_of(i);
            neighbor_routes.clear();
            for (int n = 1; n < static_cast<int>(neighbors.size()); n++) {
                int where = neighbors[n];
                if (where == instance.get_depot() || !solution.is_customer_in_solution(where)) continue;
                neighbor_routes.insert(solution.get_route_index(where));
            }

            // Accessing the cost matrix is super expensive, cache whenever possible!
            const auto c_i_depot = instance.get_cost(i, instance.get_depot());

            for (auto route : neighbor_routes.get_elements()) {

                if (solution.get_route_load(route) + instance.get_demand(i) > instance.get_vehicle_capacity()) {
                    continue;
                }

                // Consider insertion before customer `j`.
                for (auto j = solution.get_first_customer(route); j != instance.get_depot(); j = solution.get_next_vertex(j)) {
                    const auto prev = solution.get_prev_vertex(route, j);
                    const auto delta = -solution.get_cost_prev_customer(j) + instance.get_cost(prev, i) + instance.get_cost(i, j);
                    if (delta < best_delta) {
                        best_route = route;
                        best_where = j;
                        best_delta = delta;
                    }
                }

                // Consider insertion before the depot.
                const auto delta = -solution.get_cost_prev_depot(route) + instance.get_cost(solution.get_last_customer(route), i) +
                                   c_i_depot;
                if (delta < best_delta) {
                    best_route = route;
                    best_where = instance.get_depot();
                    best_delta = delta;
                }
            }

            if (best_route == -1) {
                // If we can't find an insertion position, probabilistically leave the customer unserved.
                const auto r = uniform_01_dist(rand_engine);
                if (r > t || solution.get_routes_num() < kmin) {
                    solution.build_one_customer_route(i);
                } else {
                    still_removed.push_back(i);
                }
            } else {
                solution.insert_vertex_before(best_route, best_where, i);
            }
        }

        // Reoptimize the (partial) solution.
        local_search.sequential_apply(solution);

        if (still_removed.empty()) {
            // If there are no unserved customers, let's check whether this is a good solution!
            if (solution.get_cost() < best_solution.get_cost() ||
                (solution.get_cost() == best_solution.get_cost() && solution.get_routes_num() < best_solution.get_routes_num())) {

                solution.apply_do_list1(best_solution);
                solution.clear_do_list1();
                solution.clear_undo_list1();
                assert(best_solution == solution);

                // We are satisfied when the current solution has the estimated number of routes.
                if (best_solution.get_routes_num() <= kmin) {
                    goto end;
                }
            }

        } else {

#ifdef VERBOSE
            number_infeasible_solutions++;
#endif
        }

        if (solution.get_cost() > best_solution.get_cost()) {
            // Reset to the best solution, since we don't want to spend time exploring worsening solutions.
            solution.apply_undo_list1(solution);
            solution.clear_do_list1();
            solution.clear_undo_list1();
            assert(solution == best_solution);

            still_removed.clear();
        }

        t *= c;

        assert(solution.is_feasible());
    }

end:

    assert(best_solution.is_feasible());

    return best_solution;
}

#endif
// ---- (continuing opt/Decomposition.hpp) ------------------------------------------------------------------------

namespace cobra {

    using RouteList = std::vector<std::vector<int>>;

#ifndef FILO2_SORTED_NEIGHBOR_PREFIX
    #define FILO2_SORTED_NEIGHBOR_PREFIX 256
#endif
    // Long neighbor lists of sub-problems contain exactly the K nearest vertices, but only their first
    // kSortedNeighborPrefix entries are ordered by distance. Ruin & recreate and RouteMin only rely on the order to pick
    // the *first* eligible neighbor (found early in practice) and otherwise use the lists as sets; sorting only a prefix
    // halves the cost of a K = 1500 query.
    constexpr int kSortedNeighborPrefix = FILO2_SORTED_NEIGHBOR_PREFIX;

    // A second kind of worker for the CoreOpt rounds (in CUDA builds: the GPU SISR, cuda/GpuSisr.hpp). It optimizes a list
    // of routes for a given wall time - concurrently with the CPU threads - and returns routes that are never worse.
    struct RouteImprover {
        virtual ~RouteImprover() = default;
        virtual RouteList improve(const RouteList& routes, double seconds, double fraction_start, double fraction_end,
                                  unsigned int seed) = 0;
        virtual long long iterations() const = 0;
    };

    struct DecompositionSettings {
        int threads = 1;
        // Independent replicas per sub-problem in CoreOpt (0 = automatic: threads / sub-problems, at least 1). Results in
        // iteration mode are identical for any thread count as long as the number of replicas is the same.
        int replicas = 0;
        // Target number of customers per sub-problem (0 = automatic).
        int target_size = 0;
        // Number of CoreOpt rounds (0 = automatic).
        int rounds = 0;
        // Global-equivalent iteration budget: the decomposed run performs, in total over all sub-problems and rounds,
        // the same number of CoreOpt iterations as a sequential FILO2 run with `--coreopt-iterations total_iterations`.
        long long total_iterations = 100000;
        // Maximum neighbor list length in sub-instances (as FILO2's --neighbors-num).
        int neighbors_num = 1500;
        // Granular neighbors used by the move generators (FILO2's --granular-neighbors).
        int granular_neighbors = 25;
        int solution_cache_size = 50;
        unsigned int seed = 0;
        double t_initial = 0.0;
        double t_final = 0.0;
        CoreOptSettings coreopt;  // gamma_base, delta, shaking factors, tolerance (iterations/temperatures are set per call)
        // If > 0, CoreOpt runs for this many seconds (wall time) instead of `total_iterations`: rounds are sized from the
        // measured throughput and the simulated-annealing temperature follows the elapsed time. Not deterministic.
        double time_limit_seconds = 0.0;
        bool verbose = true;
        // Optional GPU backend (initialized with the instance coordinates) that answers the short in-group k-NN queries
        // of every round in one kernel launch; when null or failing, the CPU grids are used.
        GroupKnnBackend* gpu = nullptr;
        // Optional route improver (GPU SISR) used in time-limited CoreOpt: on large instances it receives a share of the
        // groups of every round (`improver_share` of the customers, disjoint from the CPU groups); when the groups are
        // replicated (small instances) it optimizes the whole solution as one more replica.
        RouteImprover* improver = nullptr;
        double improver_share = 0.35;
    };

    struct DecompositionStats {
        int rounds = 0;
        int target_size = 0;
        long long iterations = 0;
        double setup_seconds = 0.0;    // summed over sub-problems (thread time)
        double coreopt_seconds = 0.0;  // summed over sub-problems (thread time)
        double rr_seconds = 0.0;       // thread time in ruin & recreate
        double ls_seconds = 0.0;       // thread time in local search
        long long neighbor_lists_built = 0;  // long neighbor lists materialized on demand
        std::array<double, 4> setup_breakdown{0.0, 0.0, 0.0, 0.0};  // see SubProblem::laps
        int gpu_queries = 0;        // rounds whose granular lists came from the GPU
        double gpu_seconds = 0.0;   // wall time of those GPU queries (including transfers)
        double wall_seconds = 0.0;
    };

    inline double route_cost(const Instance& instance, const std::vector<int>& route) {
        double cost = 0.0;
        int prev = instance.get_depot();
        for (int c : route) {
            cost += instance.get_cost(prev, c);
            prev = c;
        }
        cost += instance.get_cost(prev, instance.get_depot());
        return cost;
    }

    inline double routes_cost(const Instance& instance, const RouteList& routes) {
        double cost = 0.0;
        for (const auto& r : routes) cost += route_cost(instance, r);
        return cost;
    }

    inline RouteList extract_routes(const Instance& instance, const Solution& solution) {
        RouteList routes;
        routes.reserve(solution.get_routes_num());
        for (int r = solution.get_first_route(); r != Solution::dummy_route; r = solution.get_next_route(r)) {
            std::vector<int> route;
            route.reserve(solution.get_route_size(r));
            for (int c = solution.get_first_customer(r); c != instance.get_depot(); c = solution.get_next_vertex(c)) {
                route.push_back(c);
            }
            routes.push_back(std::move(route));
        }
        return routes;
    }

    // Rebuilds `solution` from scratch so that it contains exactly `routes`. No action is recorded.
    template <typename Map>
    inline void load_routes(const Instance& instance, Solution& solution, const RouteList& routes, Map map) {
        solution.reset();
        for (const auto& route : routes) {
            if (route.empty()) continue;
            const int r = solution.template build_one_customer_route<false>(map(route[0]));
            for (std::size_t n = 1; n < route.size(); ++n) {
                solution.template insert_vertex_before<false>(r, instance.get_depot(), map(route[n]));
            }
        }
        solution.clear_svc();
    }

    inline void load_routes(const Instance& instance, Solution& solution, const RouteList& routes) {
        load_routes(instance, solution, routes, [](int v) { return v; });
    }

    class DecomposedSolver {
    public:
        DecomposedSolver(const Instance& instance_, DecompositionSettings settings_) : instance(instance_), settings(std::move(settings_)) {
            slot.assign(instance.get_vertices_num(), Slot{-1, -1});
            settings.threads = std::max(1, settings.threads);
        }

        // Simulated-annealing schedule of the whole CoreOpt run (FILO2's initial and final temperatures).
        void set_temperatures(double t_initial, double t_final) {
            settings.t_initial = t_initial;
            settings.t_final = t_final;
        }

        // Wall-clock budget of the next coreopt() call (0 = iteration mode).
        void set_time_limit(double seconds) {
            settings.time_limit_seconds = seconds;
        }

        // Sub-problem size used for `routes` (explicit setting or automatic rule).
        int target_size(const RouteList& routes) const {
            if (settings.target_size > 0) return settings.target_size;
            const int customers = instance.get_customers_num();
            const double avg_route_size = static_cast<double>(customers) / std::max<std::size_t>(1, routes.size());
            // About 32 sub-problems (>= 2 per thread on a 16-thread machine), never fewer than 2000 customers or 20 routes
            // per sub-problem, and at most 20000 customers. Chosen from a Molise pilot (sizes 1000-5000).
            int target = std::clamp(customers / 32, 2000, 20000);
            return std::max(target, static_cast<int>(std::ceil(20.0 * avg_route_size)));
        }

        // Parallel RouteMin: FILO2's route-minimization heuristic applied to every group with the group's own greedy
        // bin-packing bound, and an iteration budget proportional to the group size (a global run picks its seed customers
        // uniformly, so this matches the expected work per region). Returns the new routes.
        RouteList routemin(RouteList routes, int max_iterations, double tolerance, int passes, int first_pass = 0,
                           double time_limit_seconds = 0.0) {
            // With a time limit, every group gets a wall-clock slice proportional to its size, counted from the moment its
            // task starts (groups run in waves over the threads, so a shared deadline would starve the last waves).
            // Several passes over differently rotated partitions let routes that were separated by a group boundary in one
            // pass be merged in the next. The iteration budget is split evenly among the passes; `first_pass` offsets the
            // pass index (partition rotation and seeds) when the caller runs passes one at a time.
            passes = std::max(1, passes);
            const int customers = instance.get_customers_num();
            for (int pass = first_pass; pass < first_pass + passes; ++pass) {
                const int target = target_size(routes);
                std::mt19937 partition_rng(mix_seed(settings.seed, 0x52u + pass, 0x5bd1e995u));
                const auto groups = partition(routes, target, partition_rng);
                assign_slots(routes, groups);
                prepare_granular_rows(nullptr, /*asynchronous=*/time_limit_seconds > 0.0);

                const int num_groups = static_cast<int>(groups.size());
                std::vector<RouteList> results(num_groups);
                const double budget = static_cast<double>(max_iterations) / passes;

                parallel_for_groups(routes, groups, [&](int g) {
                    auto sub = build(routes, groups[g], g);
                    const int n = sub.instance->get_vertices_num();
                    const int kmin = bpp::greedy_first_fit_decreasing(*sub.instance);
                    if (kmin < sub.solution->get_routes_num()) {
                        const int iters = std::max(1, static_cast<int>(std::lround(budget * (n - 1) / customers)));
                        std::mt19937 rng(mix_seed(settings.seed, 0x52u + pass, static_cast<unsigned>(g)));
                        const double slice = time_limit_seconds * std::min(settings.threads, num_groups) * (n - 1) / customers;
                        const auto deadline = std::chrono::steady_clock::now() +
                                              std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(slice));
                        *sub.solution = ::routemin(*sub.instance, *sub.solution, rng, *sub.move_generators, kmin, iters, tolerance,
                                                   /*quiet=*/true, time_limit_seconds > 0.0 ? &deadline : nullptr);
                    }
                    results[g] = export_routes(sub);
                });
                finish_granular_rows();  // the background GPU query (if any) has finished before the next one
                routes = merge(results, routes.size());
            }
            return routes;
        }

        // Regional Clarke & Wright savings. The customers are partitioned into compact regions (the same rotated recursive
        // bisection used for routes, applied to one-customer routes) and the savings algorithm runs in every region
        // independently and in parallel: each region finds its customers' `cw_neighbors` nearest neighbors inside the
        // region with its own grid, sorts its savings under a total order (value, then i, then j) and performs the greedy
        // merges on light-weight arrays. Merges across region boundaries are given up; RouteMin and CoreOpt repair them.
        // Compared with the global algorithm this needs no global neighbor lists and no global sort, and the inherently
        // sequential merge loop runs once per region concurrently.
        RouteList clarke_and_wright(double lambda, int cw_neighbors) {
            Timer phase;
            RouteList singletons;
            singletons.reserve(instance.get_customers_num());
            for (int c = instance.get_customers_begin(); c < instance.get_customers_end(); ++c) singletons.push_back({c});

            const int target = std::clamp(instance.get_customers_num() / 32, 2000, 20000);
            std::mt19937 partition_rng(mix_seed(settings.seed, 0xC3u, 0x5bd1e995u));
            const auto groups = partition(singletons, target, partition_rng);
            const int num_groups = static_cast<int>(groups.size());
            std::vector<RouteList> results(num_groups);
            const int depot = instance.get_depot();
            const double partition_ms = phase.elapsed_time<std::chrono::milliseconds>();
            phase.reset();
            const int capacity = instance.get_vehicle_capacity();

            // In-region k-NN lists for all customers in one GPU query when available.
            const int cw_k = cw_neighbors + 1;
            const int* cw_rows = nullptr;
            std::vector<int> region_local(instance.get_vertices_num(), -1);
            for (int g = 0; g < num_groups; ++g) {
                int local = 0;
                for (int r : groups[g]) region_local[singletons[r][0]] = local++;
            }
            if (settings.gpu != nullptr && cw_k <= settings.gpu->max_k()) {
                std::vector<int> region(instance.get_vertices_num(), -1);
                for (int g = 0; g < num_groups; ++g)
                    for (int r : groups[g]) region[singletons[r][0]] = g;
                std::string message;
                cw_rows = settings.gpu->query(region, cw_k, -1, &message);
            }

            const double knn_ms = phase.elapsed_time<std::chrono::milliseconds>();
            phase.reset();
            parallel_for_groups(singletons, groups, [&](int g) {
                // Local ids 0..m-1 over the region's customers.
                std::vector<int> l2g;
                l2g.reserve(groups[g].size());
                for (int r : groups[g]) l2g.push_back(singletons[r][0]);
                const int m = static_cast<int>(l2g.size());

                std::vector<double> xs(m), ys(m), depot_cost(m);
                std::vector<int> demand(m);
                for (int l = 0; l < m; ++l) {
                    xs[l] = instance.get_x_coordinate(l2g[l]);
                    ys[l] = instance.get_y_coordinate(l2g[l]);
                    depot_cost[l] = instance.get_cost(depot, l2g[l]);
                    demand[l] = instance.get_demand(l2g[l]);
                }

                struct Saving {
                    double value;
                    int i;
                    int j;
                };
                std::vector<Saving> savings;
                if (m > 1) {
                    knn::PointGrid grid;
                    if (cw_rows == nullptr) grid.build(xs, ys);
                    const int k = std::min(m, cw_k);
                    savings.reserve(static_cast<std::size_t>(m) * (k - 1));
                    std::vector<int> list;
                    for (int i = 0; i < m; ++i) {
                        if (cw_rows == nullptr) {
                            grid.query(i, k, list);
                        } else {
                            const int* row = &cw_rows[static_cast<std::size_t>(l2g[i]) * cw_k];
                            list.clear();
                            for (int t = 0; t < k && row[t] >= 0; ++t) list.push_back(region_local[row[t]]);
                        }
                        for (std::size_t t = 1; t < list.size(); ++t) {
                            const int j = list[t];
                            // Each unordered pair once in canonical orientation; a pair found from both endpoints
                            // appears twice, which is harmless (the second occurrence is skipped by the merge test).
                            const int a = std::min(i, j), b = std::max(i, j);
                            savings.push_back({depot_cost[a] + depot_cost[b] - lambda * instance.get_cost(l2g[a], l2g[b]), a, b});
                        }
                    }
                    std::sort(savings.begin(), savings.end(), [](const Saving& x, const Saving& y) {
                        if (x.value != y.value) return x.value > y.value;
                        if (x.i != y.i) return x.i < y.i;
                        return x.j < y.j;
                    });
                }

                // Routes as linked lists; a route is identified by its representative (the id of its first customer at
                // creation time), stored for every member in `route_of`.
                std::vector<int> next(m, -1), route_of(m), first(m), last(m), load(m);
                for (int l = 0; l < m; ++l) {
                    route_of[l] = l;
                    first[l] = last[l] = l;
                    load[l] = demand[l];
                }
                auto append = [&](int a, int b) {  // route b appended after route a
                    next[last[a]] = first[b];
                    last[a] = last[b];
                    load[a] += load[b];
                    for (int v = first[b]; v != -1; v = next[v]) route_of[v] = a;
                };
                for (const auto& s : savings) {
                    const int ri = route_of[s.i], rj = route_of[s.j];
                    if (ri == rj || static_cast<long long>(load[ri]) + load[rj] > capacity) continue;
                    // FILO2's rule: join only at route ends, without reversing a route.
                    if (last[ri] == s.i && first[rj] == s.j) {
                        append(ri, rj);
                    } else if (last[rj] == s.j && first[ri] == s.i) {
                        append(rj, ri);
                    }
                }

                RouteList out;
                for (int l = 0; l < m; ++l) {
                    if (route_of[l] != l) continue;
                    std::vector<int> route;
                    for (int v = first[l]; v != -1; v = next[v]) route.push_back(l2g[v]);
                    out.push_back(std::move(route));
                }
                results[g] = std::move(out);
            });

            auto merged = merge(results, singletons.size());
            if (settings.verbose) {
                std::cout << "  regions: " << num_groups << " (partition " << partition_ms << " ms, "
                          << (cw_rows != nullptr ? "GPU" : "no GPU") << " k-NN " << knn_ms
                          << " ms, savings + merges " << phase.elapsed_time<std::chrono::milliseconds>() << " ms)" << std::endl;
            }
            return merged;
        }

        // Parallel decomposed CoreOpt. Optimizes `routes` in place. `gamma`, `gamma_counter` and `omega` are indexed by global
        // vertex.
        DecompositionStats coreopt(RouteList& routes, std::vector<double>& gamma, std::vector<int>& gamma_counter,
                                   std::vector<int>& omega) {

            DecompositionStats stats;
            Timer wall;

            const int customers = instance.get_customers_num();
            const int target = target_size(routes);
            stats.target_size = target;
            const bool timed = settings.time_limit_seconds > 0.0;

            // Number of groups of the first partition (all partitions have about the same number of groups). When there are
            // fewer groups than threads, every group is optimized by several independent replicas (different seeds) and the
            // best replica wins; this keeps all threads busy on small instances.
            int groups_estimate;
            {
                std::mt19937 partition_rng(mix_seed(settings.seed, 0, 0x5bd1e995u));
                groups_estimate = static_cast<int>(partition(routes, target, partition_rng).size());
            }
            const int replicas =
                settings.replicas > 0 ? settings.replicas : std::max(1, settings.threads / std::max(1, groups_estimate));

            const double rho = static_cast<double>(settings.total_iterations) / static_cast<double>(instance.get_vertices_num());

            int rounds = settings.rounds;
            if (rounds <= 0) {
                if (replicas > 1) {
                    // Replicas synchronize at every round (all restart from the best solution): about 2000 iterations per
                    // replica and round, between 5 and 50 rounds.
                    rounds = std::clamp(static_cast<int>(std::lround(rho * customers / 2000.0)), 5, 50);
                } else {
                    // Aim at ~300 iterations per sub-problem per round, between 4 and 200 rounds.
                    rounds = static_cast<int>(std::lround(rho * std::min(target, customers) / 300.0));
                    rounds = std::clamp(rounds, 4, 200);
                }
            }

            double cost = routes_cost(instance, routes);

            const auto saved_flags = std::cout.flags();
            const auto saved_precision = std::cout.precision();
            if (settings.verbose) {
                std::cout << "Decomposed COREOPT: ";
                if (timed) {
                    std::cout << settings.time_limit_seconds << " s";
                } else {
                    std::cout << settings.total_iterations << " global-equivalent iterations, " << rounds << " rounds";
                }
                std::cout << ", ~" << target << " customers per sub-problem, " << replicas << " replica(s) per sub-problem, "
                          << settings.threads << " threads.\n";
                std::cout << std::setw(6) << "Round" << std::setw(8) << "Tasks" << std::setw(16) << "Objective" << std::setw(9)
                          << "Routes" << std::setw(10) << "Time(s)" << std::setw(12) << "Iter/s";
                if (settings.improver != nullptr) std::cout << std::setw(14) << "GPU iter/s";
                std::cout << "\n";
                std::cout << std::fixed << std::setprecision(1);
            }

            // Time mode: round length and the measured throughput (iterations per customer and second of wall time).
            const double round_seconds = timed ? std::clamp(settings.time_limit_seconds / 10.0, 0.25, 15.0) : 0.0;
            double throughput = 0.0;
            const double ratio = settings.t_final / settings.t_initial;
            auto temperature = [&](double fraction) { return settings.t_initial * std::pow(ratio, std::clamp(fraction, 0.0, 1.0)); };

            const auto coreopt_deadline =
                std::chrono::steady_clock::now() +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(settings.time_limit_seconds));
            for (int round = 0;; ++round) {
                double fraction_start, fraction_end;
                double round_length = 0.0;  // time mode: wall-clock length of this round
                double round_rho;  // iterations per customer for every task of this round
                double total_rho;  // estimated iterations per customer over the whole run (sparsification rule)
                const double elapsed = wall.elapsed_time<std::chrono::milliseconds>() / 1000.0;
                if (timed) {
                    const double remaining = settings.time_limit_seconds - elapsed;
                    // A final shorter round is still worth its set-up cost unless very little time is left.
                    if (round > 0 && remaining < 0.15 * round_seconds) break;
                    if (remaining <= 0.0) break;
                    const double length = round > 0 ? std::min(round_seconds, remaining) : round_seconds;
                    // Tasks run for time slices (below); round_rho only bounds the iterations as a safety net.
                    round_length = length;
                    round_rho = 1e9;
                    fraction_start = elapsed / settings.time_limit_seconds;
                    fraction_end = (elapsed + length) / settings.time_limit_seconds;
                    // Estimated iterations per customer over the whole run, for FILO2's sparsification rule (measured
                    // from the previous rounds; a rough guess for the first one).
                    total_rho = throughput > 0.0 ? throughput * settings.time_limit_seconds : 0.002 * settings.time_limit_seconds;
                } else {
                    if (round >= rounds) break;
                    round_rho = rho / rounds;
                    total_rho = rho;
                    fraction_start = static_cast<double>(round) / rounds;
                    fraction_end = static_cast<double>(round + 1) / rounds;
                }
                const double t_start = temperature(fraction_start);
                const double t_end = temperature(fraction_end);

                std::mt19937 partition_rng(mix_seed(settings.seed, round, 0x5bd1e995u));
                const auto groups = partition(routes, target, partition_rng);
                const int num_groups = static_cast<int>(groups.size());
                assign_slots(routes, groups);
                prepare_granular_rows(&stats, /*asynchronous=*/timed);

                // Heterogeneous round: the improver (GPU) works at the same time as the CPU threads. With one replica per
                // group, it gets a random subset of the groups holding about `improver_share` of the customers (the CPU
                // threads skip them); with replicas, it is one more replica of the whole solution.
                const bool use_improver = timed && settings.improver != nullptr && settings.improver_share > 0.0;
                const bool improver_replica = use_improver && (replicas > 1 || num_groups == 1);
                std::vector<char> on_improver(num_groups, 0);
                int cpu_customers = customers;
                RouteList improver_input;
                if (use_improver && !improver_replica) {
                    std::vector<int> perm(num_groups);
                    std::iota(perm.begin(), perm.end(), 0);
                    std::shuffle(perm.begin(), perm.end(), partition_rng);
                    long long given = 0;
                    for (int g : perm) {
                        if (given >= settings.improver_share * customers) break;
                        on_improver[g] = 1;
                        for (int r : groups[g]) {
                            given += static_cast<long long>(routes[r].size());
                            improver_input.push_back(routes[r]);
                        }
                    }
                    cpu_customers = std::max(1, customers - static_cast<int>(given));
                } else if (improver_replica) {
                    improver_input = routes;
                }
                std::future<RouteList> improved;
                if (use_improver && !improver_input.empty()) {
                    const unsigned seed = mix_seed(settings.seed, static_cast<unsigned>(round) + 1u, 0x6a09e667u);
                    improved = std::async(std::launch::async, [&, seed]() {
                        return settings.improver->improve(improver_input, 0.97 * round_length, fraction_start, fraction_end, seed);
                    });
                }
                int cpu_groups = 0;
                for (int g = 0; g < num_groups; ++g) cpu_groups += !on_improver[g];

                // Task t optimizes group t / replicas with replica index t % replicas.
                const int tasks = num_groups * replicas;
                struct TaskResult {
                    RouteList routes;
                    double cost = 0.0;
                    std::vector<int> l2g;
                    std::vector<double> gamma;
                    std::vector<int> gamma_counter, omega;
                    CoreOptStats stats;
                    double setup = 0.0, opt = 0.0;
                    long long built = 0;
                    std::array<double, 4> laps{0.0, 0.0, 0.0, 0.0};
                };
                std::vector<TaskResult> results(tasks);
                Timer round_timer;

                parallel_for_tasks(routes, groups, replicas, [&](int task) {
                    const int g = task / replicas;
                    const int replica = task % replicas;
                    auto& res = results[task];
                    if (on_improver[g]) return;  // optimized by the improver (GPU) in this round
                    if (timed && std::chrono::steady_clock::now() >= coreopt_deadline) {
                        // Out of time: keep the group's routes unchanged and skip the set-up (l2g stays empty, so no
                        // adaptive state is written back for this task).
                        for (int r : groups[g]) {
                            res.routes.push_back(routes[r]);
                            res.cost += route_cost(instance, routes[r]);
                        }
                        return;
                    }
                    Timer timer;
                    auto sub = build(routes, groups[g], g);
                    const int n = sub.instance->get_vertices_num();

                    res.gamma.resize(n);
                    res.gamma_counter.resize(n);
                    res.omega.resize(n);
                    for (int l = 0; l < n; ++l) {
                        res.gamma[l] = gamma[sub.l2g[l]];
                        res.gamma_counter[l] = gamma_counter[sub.l2g[l]];
                        res.omega[l] = omega[sub.l2g[l]];
                    }
                    res.setup = timer.elapsed_time<std::chrono::microseconds>() / 1e6;
                    timer.reset();

                    CoreOptSettings cs = settings.coreopt;
                    cs.iterations = std::max<long long>(1, std::llround(std::min(round_rho * (n - 1), 1e15)));
                    if (timed) {
                        // Time slice proportional to the task's size: the round's thread time (threads x length) is shared
                        // among all tasks, and no task can use more than one thread for the whole round. Every task thus
                        // ends with the round regardless of how expensive its iterations are (dense cities vs countryside).
                        const int busy = std::min(settings.threads, cpu_groups * replicas);
                        const double share = static_cast<double>(n - 1) / (static_cast<double>(cpu_customers) * replicas);
                        cs.time_slice = std::max(1e-3, std::min(round_length, round_length * busy * share));
                        // Thread time this sub-problem would get over the whole CoreOpt phase at the same share.
                        cs.budget_seconds = settings.time_limit_seconds * cs.time_slice / round_length;
                    }
                    cs.budget_iterations = total_rho * n;
                    cs.t_start = t_start;
                    cs.t_end = t_end;
                    if (timed) {
                        // Hard stop at the end of the overall CoreOpt budget, so the time limit holds even when the
                        // throughput estimate is optimistic (iterations get more expensive as the sparsification widens).
                        cs.has_deadline = true;
                        cs.deadline = coreopt_deadline;
                    }

                    std::mt19937 rng(mix_seed(settings.seed, static_cast<unsigned>(round) + 1u,
                                              static_cast<unsigned>(g) * 1024u + static_cast<unsigned>(replica)));
                    res.stats = run_coreopt(*sub.instance, *sub.move_generators, *sub.solution, cs, res.gamma, res.gamma_counter,
                                            res.omega, rng);
                    res.cost = sub.solution->get_cost();
                    res.routes = export_routes(sub);
                    res.l2g = std::move(sub.l2g);
                    res.built = *sub.lists_built;
                    res.laps = sub.laps;
                    res.opt = timer.elapsed_time<std::chrono::microseconds>() / 1e6;
                });

                const double round_wall = round_timer.elapsed_time<std::chrono::microseconds>() / 1e6;

                // Keep the best replica of every group (ties: lowest replica index) and its adaptive state.
                std::vector<RouteList> best_routes(num_groups);
                long long round_iterations = 0;
                for (int g = 0; g < num_groups; ++g) {
                    if (on_improver[g]) continue;
                    int best = g * replicas;
                    for (int r = 1; r < replicas; ++r) {
                        if (results[g * replicas + r].cost < results[best].cost - 1e-9) best = g * replicas + r;
                    }
                    auto& win = results[best];
                    for (std::size_t l = 1; l < win.l2g.size(); ++l) {  // customers only; the depot is shared
                        gamma[win.l2g[l]] = win.gamma[l];
                        gamma_counter[win.l2g[l]] = win.gamma_counter[l];
                        omega[win.l2g[l]] = win.omega[l];
                    }
                    best_routes[g] = std::move(win.routes);
                }
                for (const auto& res : results) {
                    stats.setup_seconds += res.setup;
                    stats.coreopt_seconds += res.opt;
                    stats.iterations += res.stats.iterations;
                    round_iterations += res.stats.iterations;
                    stats.rr_seconds += res.stats.rr_seconds;
                    stats.ls_seconds += res.stats.ls_seconds;
                    stats.neighbor_lists_built += res.built;
                    for (int q = 0; q < 4; ++q) stats.setup_breakdown[q] += res.laps[q];
                }
                finish_granular_rows();  // the background GPU query (if any) has finished before the next one
                if (improved.valid()) {
                    RouteList from_improver = improved.get();
                    if (improver_replica) {
                        // One more replica of the whole solution: keep it if it beats the CPU result.
                        RouteList from_cpu = merge(best_routes, routes.size());
                        routes = routes_cost(instance, from_improver) < routes_cost(instance, from_cpu) - 1e-9 ? std::move(from_improver)
                                                                                                             : std::move(from_cpu);
                    } else {
                        best_routes.push_back(std::move(from_improver));
                        routes = merge(best_routes, routes.size());
                    }
                } else {
                    routes = merge(best_routes, routes.size());
                }
                stats.rounds = round + 1;

                // Throughput in iterations per customer per second of wall time (per replica).
                if (round_wall > 0.0) {
                    const double measured = static_cast<double>(round_iterations) / replicas / cpu_customers / round_wall;
                    // Latest measurement: iterations get slower during the run, so older rounds overestimate.
                    throughput = measured;
                }

                const double new_cost = routes_cost(instance, routes);
                assert(new_cost <= cost + 1e-6);
                cost = new_cost;

                if (settings.verbose) {
                    const double el = wall.elapsed_time<std::chrono::milliseconds>() / 1000.0;
                    std::cout << std::setw(6) << round + 1 << std::setw(8) << tasks << std::setw(16) << std::setprecision(0) << cost
                              << std::setw(9) << routes.size() << std::setw(10) << std::setprecision(1) << el << std::setw(12)
                              << std::setprecision(0) << stats.iterations / std::max(1e-3, el);
                    if (settings.improver != nullptr) std::cout << std::setw(14) << settings.improver->iterations() / std::max(1e-3, el);
                    std::cout << "\n";
                }
            }

            std::cout.flags(saved_flags);
            std::cout.precision(saved_precision);
            stats.wall_seconds = wall.elapsed_time<std::chrono::milliseconds>() / 1000.0;
            return stats;
        }

    private:
        // A group turned into an independent CVRP instance with its solution and move generators.
        struct SubProblem {
            std::vector<int> l2g;  // local -> global vertex (0 = depot)
            std::unique_ptr<Instance> instance;
            std::unique_ptr<Solution> solution;
            std::unique_ptr<MoveGenerators> move_generators;
            std::shared_ptr<long long> lists_built = std::make_shared<long long>(0);
            // Construction time: data copy, grid + granular lists, instance + solution, move generators.
            std::array<double, 4> laps{0.0, 0.0, 0.0, 0.0};
        };

        // Global vertex -> (group, local index) for the current partition.
        struct Slot {
            int sub;
            int local;
        };

        static unsigned int mix_seed(unsigned int seed, unsigned int a, unsigned int b) {
            std::seed_seq seq{seed, a, b, 0x9e3779b9u};
            unsigned int out;
            seq.generate(&out, &out + 1);
            return out;
        }

        void assign_slots(const RouteList& routes, const std::vector<std::vector<int>>& groups) {
            for (int g = 0; g < static_cast<int>(groups.size()); ++g) {
                int local = 1;
                for (int r : groups[g])
                    for (int c : routes[r]) slot[c] = Slot{g, local++};
            }
        }

        // Runs `job(g)` for every group on the worker threads, largest groups first (load balancing).
        template <typename Job>
        void parallel_for_groups(const RouteList& routes, const std::vector<std::vector<int>>& groups, Job&& job) const {
            const int num_groups = static_cast<int>(groups.size());
            std::vector<int> size(num_groups, 0), order(num_groups);
            for (int g = 0; g < num_groups; ++g)
                for (int r : groups[g]) size[g] += static_cast<int>(routes[r].size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[a] > size[b]; });

            std::atomic<int> next{0};
            auto worker = [&]() {
                for (int k = next.fetch_add(1); k < num_groups; k = next.fetch_add(1)) job(order[k]);
            };
            const int nthreads = std::min(settings.threads, num_groups);
            std::vector<std::thread> pool;
            for (int t = 1; t < nthreads; ++t) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        }

        // Runs `job(task)` for task = group * replicas + replica, largest groups first (load balancing).
        template <typename Job>
        void parallel_for_tasks(const RouteList& routes, const std::vector<std::vector<int>>& groups, int replicas, Job&& job) const {
            const int num_groups = static_cast<int>(groups.size());
            const int tasks = num_groups * replicas;
            std::vector<int> size(num_groups, 0), order(tasks);
            for (int g = 0; g < num_groups; ++g)
                for (int r : groups[g]) size[g] += static_cast<int>(routes[r].size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size[a / replicas] > size[b / replicas]; });

            std::atomic<int> next{0};
            auto worker = [&]() {
                for (int k = next.fetch_add(1); k < tasks; k = next.fetch_add(1)) job(order[k]);
            };
            const int nthreads = std::min(settings.threads, tasks);
            std::vector<std::thread> pool;
            for (int t = 1; t < nthreads; ++t) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        }

        static RouteList merge(std::vector<RouteList>& results, std::size_t reserve) {
            RouteList merged;
            merged.reserve(reserve);
            for (auto& rl : results)
                for (auto& r : rl) merged.push_back(std::move(r));
            return merged;
        }

        RouteList export_routes(const SubProblem& sub) const {
            RouteList out = extract_routes(*sub.instance, *sub.solution);
            for (auto& r : out)
                for (auto& v : r) v = sub.l2g[v];
            return out;
        }

        // Partitions route indices into groups of about `target` customers by recursive bisection of route centroids in a
        // frame rotated by a random angle.
        std::vector<std::vector<int>> partition(const RouteList& routes, int target, std::mt19937& rng) const {
            const int R = static_cast<int>(routes.size());
            const double theta = std::uniform_real_distribution<double>(0.0, 3.14159265358979323846)(rng);
            const double ct = std::cos(theta), st = std::sin(theta);

            std::vector<double> cx(R), cy(R);
            std::vector<int> weight(R);
            for (int r = 0; r < R; ++r) {
                double sx = 0.0, sy = 0.0;
                for (int c : routes[r]) {
                    sx += instance.get_x_coordinate(c);
                    sy += instance.get_y_coordinate(c);
                }
                const double mx = sx / routes[r].size(), my = sy / routes[r].size();
                cx[r] = ct * mx - st * my;
                cy[r] = st * mx + ct * my;
                weight[r] = static_cast<int>(routes[r].size());
            }

            std::vector<int> idx(R);
            std::iota(idx.begin(), idx.end(), 0);
            std::vector<std::vector<int>> groups;

            // Iterative bisection with an explicit stack of [begin, end) ranges.
            std::vector<std::pair<int, int>> stack{{0, R}};
            while (!stack.empty()) {
                const auto [b, e] = stack.back();
                stack.pop_back();
                long long w = 0;
                for (int i = b; i < e; ++i) w += weight[idx[i]];
                if (w <= static_cast<long long>(target * 1.5) || e - b <= 1) {
                    groups.emplace_back(idx.begin() + b, idx.begin() + e);
                    continue;
                }
                double minx = 1e300, maxx = -1e300, miny = 1e300, maxy = -1e300;
                for (int i = b; i < e; ++i) {
                    minx = std::min(minx, cx[idx[i]]);
                    maxx = std::max(maxx, cx[idx[i]]);
                    miny = std::min(miny, cy[idx[i]]);
                    maxy = std::max(maxy, cy[idx[i]]);
                }
                const bool use_x = (maxx - minx) >= (maxy - miny);
                const auto& key = use_x ? cx : cy;
                const auto less = [&](int p, int q) { return key[p] < key[q] || (key[p] == key[q] && p < q); };
                // Split so that both sides hold a whole number of target-sized parts.
                const long long parts = std::max<long long>(2, (w + target / 2) / target);
                const long long left_parts = parts / 2;
                const long long goal = w * left_parts / parts;
                int m = b;
                if (w == e - b) {
                    // Unit weights (e.g. one-customer routes for regional Clarke & Wright): the split position is known,
                    // so a linear-time selection replaces the sort. Same split as sorting (strict total order `less`).
                    m = std::clamp(b + static_cast<int>(goal), b + 1, e - 1);
                    std::nth_element(idx.begin() + b, idx.begin() + m, idx.begin() + e, less);
                } else {
                    std::sort(idx.begin() + b, idx.begin() + e, less);
                    long long acc = 0;
                    while (m < e - 1 && acc + weight[idx[m]] <= goal) acc += weight[idx[m++]];
                    if (m == b) m = b + 1;
                }
                stack.emplace_back(m, e);
                stack.emplace_back(b, m);
            }
            return groups;
        }

        // Builds the sub-problem of group `g` (slots must have been assigned for the current partition and must stay valid
        // while the sub-problem is in use, since its long neighbor lists are produced lazily).
        SubProblem build(const RouteList& routes, const std::vector<int>& group, int /*g*/) const {
            Timer timer;
            SubProblem sub;

            // Local vertex ids: 0 = depot, then customers in route order.
            sub.l2g.push_back(instance.get_depot());
            for (int r : group)
                for (int c : routes[r]) sub.l2g.push_back(c);
            const int n = static_cast<int>(sub.l2g.size());
            const int K = std::max(1, std::min(settings.neighbors_num, n));
            const int granular_len = std::min({n, K, settings.granular_neighbors + 1});

            InstanceData data;
            data.vehicle_capacity = instance.get_vehicle_capacity();
            data.xcoords.resize(n);
            data.ycoords.resize(n);
            data.demands.resize(n);
            for (int l = 0; l < n; ++l) {
                data.xcoords[l] = instance.get_x_coordinate(sub.l2g[l]);
                data.ycoords[l] = instance.get_y_coordinate(sub.l2g[l]);
                data.demands[l] = instance.get_demand(sub.l2g[l]);
            }

            // Neighbor lists are exact k-nearest-neighbor queries inside the group, answered by a uniform grid over the group's
            // vertices. The short granular lists needed by the move generators are built eagerly; the long lists used by ruin &
            // recreate (and RouteMin) are built on first access only.
            sub.laps[0] = timer.elapsed_time<std::chrono::microseconds>() / 1e6;
            auto grid = std::make_shared<knn::PointGrid>();
            grid->build(data.xcoords, data.ycoords);

            std::vector<std::vector<int>> granular(n);
            const int* granular_rows = current_granular_rows();
            const bool from_gpu = granular_rows != nullptr && granular_row_len >= granular_len;
            for (int l = 0; l < n; ++l) {
                if (from_gpu && l > 0) {
                    // Row of the global vertex: in-group neighbors (self first, depot included), global ids.
                    const int* row = &granular_rows[static_cast<std::size_t>(sub.l2g[l]) * granular_row_len];
                    auto& list = granular[l];
                    list.reserve(granular_len);
                    for (int t = 0; t < granular_len; ++t) {
                        const int v = row[t];
                        assert(v >= 0);
                        list.push_back(v == instance.get_depot() ? 0 : slot[v].local);
                    }
                } else {
                    grid->query(l, granular_len, granular[l]);
                }
            }

            long long* built = sub.lists_built.get();
            auto provider = [grid, K, built](int l, std::vector<int>& out) {
                ++*built;
                grid->query(l, K, out, kSortedNeighborPrefix);
            };

            sub.laps[1] = timer.elapsed_time<std::chrono::microseconds>() / 1e6;
            sub.instance = std::make_unique<Instance>(Instance::make_lazy(std::move(data), std::move(granular), provider));
            sub.solution = std::make_unique<Solution>(*sub.instance, std::min(n, settings.solution_cache_size));

            RouteList local_routes;
            local_routes.reserve(group.size());
            for (int r : group) {
                std::vector<int> lr;
                lr.reserve(routes[r].size());
                for (int c : routes[r]) lr.push_back(slot[c].local);
                local_routes.push_back(std::move(lr));
            }
            load_routes(*sub.instance, *sub.solution, local_routes);

            sub.laps[2] = timer.elapsed_time<std::chrono::microseconds>() / 1e6;
            sub.move_generators = std::make_unique<MoveGenerators>(*sub.instance, settings.granular_neighbors, /*parallel_construction=*/false);
            sub.laps[3] = timer.elapsed_time<std::chrono::microseconds>() / 1e6;
            for (int q = 3; q > 0; --q) sub.laps[q] -= sub.laps[q - 1];
            return sub;
        }

        // Computes, for the current partition (slots), the granular in-group neighbor rows of all customers on the GPU.
        //
        // Synchronous mode (iteration mode, deterministic): the rows are ready when the call returns.
        // Asynchronous mode (time-limited runs): the query runs in the background while the worker threads already start
        // building sub-problems; tasks that start before the rows arrive compute their lists with the CPU grid, later
        // tasks use the GPU rows. The GPU work then costs no wall time, at the price of results depending on timing.
        // Without an engine (or on failure) all lists come from the CPU grids.
        void prepare_granular_rows(DecompositionStats* stats, bool asynchronous) {
            finish_granular_rows();
            granular_rows_sync = nullptr;
            granular_row_len = 0;
            const int k = settings.granular_neighbors + 1;
            if (settings.gpu == nullptr || k > settings.gpu->max_k()) return;
            gpu_group.assign(instance.get_vertices_num(), -1);
            for (int v = instance.get_customers_begin(); v < instance.get_customers_end(); ++v) gpu_group[v] = slot[v].sub;
            granular_row_len = k;
            auto job = [this, k, stats]() -> const int* {
                Timer timer;
                std::string message;
                const int* rows = settings.gpu->query(gpu_group, k, instance.get_depot(), &message);
                if (rows != nullptr && stats != nullptr) {
                    stats->gpu_queries++;
                    stats->gpu_seconds += timer.elapsed_time<std::chrono::microseconds>() / 1e6;
                }
                return rows;
            };
            if (asynchronous) {
                pending_rows = std::async(std::launch::async, job).share();
            } else {
                granular_rows_sync = job();
                if (granular_rows_sync == nullptr) granular_row_len = 0;
            }
        }

        // Rows usable right now (nullptr while an asynchronous query is still running, or without GPU rows).
        const int* current_granular_rows() const {
            if (pending_rows.valid()) {
                return pending_rows.wait_for(std::chrono::seconds(0)) == std::future_status::ready ? pending_rows.get() : nullptr;
            }
            return granular_rows_sync;
        }

        // Waits for a pending asynchronous query (the engine's buffer must not be reused while it runs).
        void finish_granular_rows() {
            if (pending_rows.valid()) {
                pending_rows.wait();
                pending_rows = {};
            }
        }

        const Instance& instance;
        DecompositionSettings settings;
        std::vector<Slot> slot;
        const int* granular_rows_sync = nullptr;  // n * granular_row_len global ids (GPU engine buffer), or null
        std::shared_future<const int*> pending_rows;  // asynchronous query of the current round
        std::vector<int> gpu_group;                   // group of every vertex for the GPU query (kept alive while it runs)
        int granular_row_len = 0;
    };

}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// opt/SimulatedAnnealing.hpp
// =====================================================================================================================
#ifndef _FILO2_NEIGHBORACCEPTANCE_HPP_
#define _FILO2_NEIGHBORACCEPTANCE_HPP_

#include <cmath>
#include <random>


namespace cobra {

#ifdef TIMELIMIT
    // Time-based simulated annealing helper class.
    class TimeBasedSimulatedAnnealing {

    public:
        TimeBasedSimulatedAnnealing(float initial_temperature_, float final_temperature_, std::mt19937 &rand_engine_, int time_ms)
            : rand_engine(rand_engine_), uniform_dist(0.0f, 1.0f) {

            initial_temperature = initial_temperature_;
            final_temperature = final_temperature_;
            temp_ratio = final_temperature / initial_temperature;
            period = time_ms;
        }


        bool accept(double solution_cost, const cobra::Solution &neighbor, int elapsed_time_ms) {
            const double temperature = initial_temperature * std::pow(temp_ratio, elapsed_time_ms / static_cast<double>(period));
            return neighbor.get_cost() < solution_cost - temperature * std::log(uniform_dist(rand_engine));
        }

        double get_temperature(int elapsed_time_ms) const {
            return initial_temperature * std::pow(temp_ratio, static_cast<double>(elapsed_time_ms) / static_cast<double>(period));
        }

        void decrease_temperature() { }

    private:
        double initial_temperature;
        double final_temperature;
        double temp_ratio;
        int period;

        std::mt19937 &rand_engine;
        std::uniform_real_distribution<double> uniform_dist;
    };
#else
    // Simulated annealing helper class.
    class SimulatedAnnealing {
    public:
        SimulatedAnnealing(double initial_temperature_, double final_temperature_, std::mt19937 &rand_engine_, int max_iter)
            : rand_engine(rand_engine_), uniform_dist(0.0, 1.0) {

            initial_temperature = initial_temperature_;
            final_temperature = final_temperature_;
            period = max_iter;

            temperature = initial_temperature;
            factor = std::pow(final_temperature / initial_temperature, 1.0 / static_cast<double>(period));
        }

        void decrease_temperature() {
            temperature *= factor;
        }

        bool accept(const double reference_solution_cost, const Solution &neighbor) {
            return neighbor.get_cost() < reference_solution_cost - temperature * std::log(uniform_dist(rand_engine));
        }

        double get_temperature() const {
            return temperature;
        }

    private:
        double initial_temperature;
        double final_temperature;
        double temperature;
        int period;

        std::mt19937 &rand_engine;
        std::uniform_real_distribution<double> uniform_dist;

        double factor;
    };
#endif

}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// =====================================================================================================================
// solution/savings.hpp
// =====================================================================================================================
#ifndef _FILO2_SOLUTIONALGORITHMS_HPP_
#define _FILO2_SOLUTIONALGORITHMS_HPP_


namespace cobra {

    // Limited savings algorithm.
    inline void clarke_and_wright(const Instance &instance, Solution &solution, const double lambda, int neighbors_num) {

        solution.reset();

        for (auto i = instance.get_customers_begin(); i < instance.get_customers_end(); i++) {
            solution.build_one_customer_route</*record_acion=*/false>(i);
        }
        assert(solution.is_feasible());

        neighbors_num = std::min(instance.get_customers_num() - 1, neighbors_num);

        struct Saving {
            int i;
            int j;
            double value;
        };

        auto savings = std::vector<Saving>();

        const int depot = instance.get_depot();
        std::vector<double> depot_costs(instance.get_vertices_num());
        for (int i = instance.get_customers_begin(); i < instance.get_customers_end(); ++i) {
            depot_costs[i] = instance.get_cost(i, depot);
        }

        // Each customer owns a disjoint output range. Count first so workers
        // can fill those ranges without locks or concurrent vector growth.
        const int first = instance.get_customers_begin();
        const int last = instance.get_customers_end();
        std::vector<std::size_t> offsets(static_cast<std::size_t>(last) + 1, 0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(last - first >= 10000)
#endif
        for (int i = first; i < last; ++i) {
            const auto &ineighbors = instance.get_neighbors_of(i);
            unsigned int added = 0;
            for (std::size_t n = 1; added < static_cast<unsigned int>(neighbors_num) && n < ineighbors.size(); ++n) {
                added += i < ineighbors[n];
            }
            offsets[i + 1] = added;
        }
        for (int i = first; i < last; ++i) {
            offsets[i + 1] += offsets[i];
        }
        savings.resize(offsets[last]);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(last - first >= 10000)
#endif
        for (int i = first; i < last; ++i) {
            const auto &ineighbors = instance.get_neighbors_of(i);
            std::size_t position = offsets[i];
            for (std::size_t n = 1; position < offsets[i + 1] && n < ineighbors.size(); ++n) {
                const int j = ineighbors[n];
                if (i < j) {
                    const double value = depot_costs[i] + depot_costs[j] - lambda * instance.get_cost(i, j);
                    savings[position++] = {i, j, value};
                }
            }
        }

        // Keep the original FILO2 comparison and std::sort ordering. Tied
        // savings can lead to different route merges if a parallel sort
        // permutes them, even though their numeric values are equal.
        std::sort(savings.begin(), savings.end(),
                  [](const Saving &a, const Saving &b) { return a.value > b.value; });

#ifdef VERBOSE
        Timer timer;
#endif

        for (std::size_t n = 0; n < savings.size(); ++n) {

            const auto &saving = savings[n];

            const auto i = saving.i;
            const auto j = saving.j;

            const auto iRoute = solution.get_route_index(i);
            const auto jRoute = solution.get_route_index(j);

            if (iRoute == jRoute) {
                continue;
            }

            if (solution.get_last_customer(iRoute) == i && solution.get_first_customer(jRoute) == j &&
                solution.get_route_load(iRoute) + solution.get_route_load(jRoute) <= instance.get_vehicle_capacity()) {

                solution.append_route(iRoute, jRoute);


            } else if (solution.get_last_customer(jRoute) == j && solution.get_first_customer(iRoute) == i &&
                       solution.get_route_load(iRoute) + solution.get_route_load(jRoute) <= instance.get_vehicle_capacity()) {

                solution.append_route(jRoute, iRoute);
            }

#ifdef VERBOSE
            if (timer.elapsed_time<std::chrono::seconds>() > 2) {
                std::cout << "Progress: " << 100.0 * (n + 1) / savings.size() << "%, Solution cost: " << solution.get_cost() << " \n";
                timer.reset();
            }
#endif
        }
        assert(solution.is_feasible());
    }

}  // namespace cobra

#endif
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

#ifdef _OPENMP
    #include <omp.h>
#endif

#ifdef FILO2_USE_CUDA

// =====================================================================================================================
// cuda/GpuSisr.hpp
// =====================================================================================================================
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
// ---- (continuing main.cpp) -------------------------------------------------------------------------------------

// The GPU SISR as the second kind of worker of the decomposed CoreOpt rounds.
class GpuSisrImprover : public cobra::RouteImprover {
public:
    filo2_cuda::GpuSisr sisr;
    cobra::RouteList improve(const cobra::RouteList& routes, double seconds, double fraction_start, double fraction_end,
                             unsigned int seed) override {
        return sisr.improve(routes, seconds, fraction_start, fraction_end, seed);
    }
    long long iterations() const override {
        return sisr.iterations();
    }
};
#endif

#ifdef GUI
// (skipped: Renderer.hpp)
#endif

// File name of `pathname` (handles both '/' and, on Windows, '\' separators).
auto get_basename(const std::string& pathname) -> std::string {
    return std::filesystem::path(pathname).filename().string();
}

// Writes the `.out` (objective, seconds) and `.vrp.sol` files.
static void store_results(const Parameters& params, const cobra::Instance& instance, const cobra::Solution& best_solution,
                          cobra::Timer& global_timer) {
    // Millisecond resolution (FILO2 originally printed whole seconds).
    const double global_time_elapsed = global_timer.elapsed_time<std::chrono::milliseconds>() / 1000.0;

#ifdef VERBOSE
    std::cout << "\n";
    std::cout << "Best solution found:\n";
    std::cout << "obj = " << best_solution.get_cost() << ", n. routes = " << best_solution.get_routes_num() << "\n";

    std::cout << "\n";
    std::cout << "Run completed in " << global_time_elapsed << " seconds ";
#endif

    const auto outfile = params.get_outpath() + get_basename(params.get_instance_path()) + "_seed-" + std::to_string(params.get_seed()) +
                         ".out";

    std::filesystem::create_directories(params.get_outpath());

    auto out_stream = std::ofstream(outfile);
    out_stream << std::setprecision(10);
    out_stream << best_solution.get_cost() << "\t" << global_time_elapsed << "\n";
    cobra::Solution::store_to_file(
        instance, best_solution,
        params.get_outpath() + get_basename(params.get_instance_path()) + "_seed-" + std::to_string(params.get_seed()) + ".vrp.sol");

#ifdef VERBOSE
    std::cout << "\n";
    std::cout << "Results stored in\n";
    std::cout << " - " << outfile << "\n";
    std::cout << " - "
              << params.get_outpath() + get_basename(params.get_instance_path()) + "_seed-" + std::to_string(params.get_seed()) + ".vrp.sol"
              << "\n";
#endif

}


#ifndef TIMELIMIT
// Parallel pipeline: regional Clarke & Wright, decomposed ROUTEMIN, decomposed COREOPT. Uses the same SA schedule,
// adaptive-state initialization and (global-equivalent) iteration budgets as the sequential FILO2 pipeline.
static int run_decomposed(const Parameters& params, const cobra::Instance& instance, cobra::Solution& best_solution,
                          cobra::Timer& global_timer) {
    auto rand_engine = std::mt19937(params.get_seed());
    const auto tolerance = params.get_tolerance();

    cobra::DecompositionSettings ds;
    ds.threads = params.get_threads() > 0 ? params.get_threads() : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    ds.target_size = params.get_decomp_size();
    ds.rounds = params.get_decomp_rounds();
    ds.replicas = params.get_replicas();
    ds.total_iterations = params.get_coreopt_iterations();
    ds.neighbors_num = params.get_neighbors_num();
    ds.granular_neighbors = params.get_sparsification_rule_neighbors();
    ds.solution_cache_size = params.get_solution_cache_size();
    ds.seed = static_cast<unsigned int>(params.get_seed());
    ds.coreopt.gamma_base = params.get_gamma_base();
    ds.coreopt.delta = params.get_delta();
    ds.coreopt.shaking_lb = params.get_shaking_lb_factor();
    ds.coreopt.shaking_ub = params.get_shaking_ub_factor();
    ds.coreopt.tolerance = tolerance;
    #ifdef VERBOSE
    ds.verbose = true;
    #else
    ds.verbose = false;
    #endif

    // GPU-resident k-NN engine for the in-region neighbor queries of every round (CPU grid fallback otherwise). In CUDA
    // builds it is linked in; other builds load it from the filo2_cuda shared library if present.
    std::unique_ptr<cobra::GroupKnnBackend> gpu;
    {
        std::string message = "disabled by --gpu 0";
        if (params.get_gpu()) {
            std::vector<double> xs(instance.get_vertices_num()), ys(instance.get_vertices_num());
            for (int v = 0; v < instance.get_vertices_num(); ++v) {
                xs[v] = instance.get_x_coordinate(v);
                ys[v] = instance.get_y_coordinate(v);
            }
            gpu = cobra::make_gpu_knn_backend(xs, ys, &message);
        }
        ds.gpu = gpu.get();
    #ifdef VERBOSE
        std::cout << (gpu ? "GPU k-NN engine ready: " + gpu->description() + ".\n"
                          : "GPU k-NN engine unavailable (" + message + "); using CPU grids.\n");
    #endif
    }

    #ifdef FILO2_USE_CUDA
    // GPU SISR: optimizes a share of the groups of every CoreOpt round concurrently with the CPU threads.
    std::unique_ptr<GpuSisrImprover> improver;
    if (params.get_gpu() && params.get_gpu_share() > 0.0 && params.get_time_limit() > 0.0) {
        const int n = instance.get_vertices_num();
        std::vector<double> xs(n), ys(n);
        std::vector<int> demand(n);
        for (int v = 0; v < n; ++v) {
            xs[v] = instance.get_x_coordinate(v);
            ys[v] = instance.get_y_coordinate(v);
            demand[v] = instance.get_demand(v);
        }
        filo2_cuda::GpuSisrSettings gs;
        gs.temperature = params.get_gpu_temperature();
        std::string message;
        improver = std::make_unique<GpuSisrImprover>();
        if (improver->sisr.init(xs, ys, demand, instance.get_vehicle_capacity(), gs, message)) {
            ds.improver = improver.get();
            ds.improver_share = params.get_gpu_share();
        } else {
            improver.reset();
        }
        #ifdef VERBOSE
        std::cout << (ds.improver ? "GPU SISR ready (share " + std::to_string(ds.improver_share) + ").\n"
                                  : "GPU SISR unavailable (" + message + ").\n");
        #endif
    }
    #endif
    auto solver = cobra::DecomposedSolver(instance, ds);

    cobra::Timer timer;
    auto routes = solver.clarke_and_wright(params.get_cw_lambda(), params.get_cw_neighbors());
    cobra::load_routes(instance, best_solution, routes);
    #ifdef VERBOSE
    std::cout << "Regional CLARKE&WRIGHT done in " << timer.elapsed_time<std::chrono::milliseconds>() / 1000.0
              << " s: obj = " << best_solution.get_cost() << ", n. routes = " << best_solution.get_routes_num() << ".\n\n";
    #endif
    timer.reset();
    const auto kmin = bpp::greedy_first_fit_decreasing(instance);
    if (kmin < static_cast<int>(routes.size())) {
    #ifdef VERBOSE
        std::cout << "Running ROUTEMIN (" << (params.get_decomp_routemin() > 0 ? "decomposed" : "sequential") << ", bound "
                  << kmin << " routes).\n";
    #endif
        if (params.get_decomp_routemin() > 0) {
            // Decomposed RouteMin: one pass with a large budget (40x the global iteration budget of the sequential
            // RouteMin). Every group stops at its own bin-packing bound; with --time-limit, every group also gets a time slice
            // of 30% of the limit. On Lazio (1M customers, 60 s) budgets of 1x/3x/10x/40x gave final objectives of
            // 3158.3M/3156.2M/3154.1M/3152.7M (80x: no further route reduction, less CoreOpt time), and one long pass
            // beat several shorter passes on rotated partitions (3153.3M). Further passes are only run in iteration mode
            // while they still remove routes (up to --decomp-routemin passes).
            constexpr int budget_factor = 40;
            const bool timed = params.get_time_limit() > 0.0;
            const double time_cap = timed ? params.get_routemin_share() * params.get_time_limit() -
                                                global_timer.elapsed_time<std::chrono::milliseconds>() / 1000.0
                                          : 0.0;
            // With a time limit, RouteMin is skipped entirely when its share has already been used by the earlier phases.
            const int max_passes = timed ? (time_cap > 0.0 ? 1 : 0) : params.get_decomp_routemin();
            for (int pass = 0; pass < max_passes; ++pass) {
                const auto before = routes.size();
                routes = solver.routemin(routes, budget_factor * params.get_routemin_iterations(), tolerance, 1, pass,
                                         timed ? time_cap : 0.0);
        #ifdef VERBOSE
                std::cout << "  pass " << pass + 1 << ": obj = " << cobra::routes_cost(instance, routes) << ", n. routes = "
                          << routes.size() << " (" << timer.elapsed_time<std::chrono::milliseconds>() / 1000.0 << " s)" << std::endl;
        #endif
                if (routes.size() >= before || static_cast<int>(routes.size()) <= kmin) break;
            }
        } else {
            // Original sequential ROUTEMIN on the whole instance.
            auto move_generators = cobra::MoveGenerators(instance, params.get_sparsification_rule_neighbors());
            // With a time limit the sequential RouteMin also stops at 30% of the limit.
            const auto deadline =
                std::chrono::steady_clock::now() +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(std::max(
                    0.0, params.get_routemin_share() * params.get_time_limit() - global_timer.elapsed_time<std::chrono::milliseconds>() / 1000.0)));
            best_solution = routemin(instance, best_solution, rand_engine, move_generators, kmin, params.get_routemin_iterations(),
                                     tolerance, /*quiet=*/false, params.get_time_limit() > 0.0 ? &deadline : nullptr);
            routes = cobra::extract_routes(instance, best_solution);
        }
    #ifdef VERBOSE
        std::cout << "Done in " << timer.elapsed_time<std::chrono::milliseconds>() / 1000.0
                  << " s: obj = " << cobra::routes_cost(instance, routes) << ", n. routes = " << routes.size() << ".\n\n";
    #endif
    }

    auto vertices_dist = std::uniform_int_distribution(instance.get_vertices_begin(), instance.get_vertices_end() - 1);
    cobra::Welford welf;
    for (int i = 0; i < instance.get_vertices_num(); ++i) {
        welf.update(instance.get_cost(vertices_dist(rand_engine), vertices_dist(rand_engine)));
    }
    const double t_initial = welf.get_mean() * params.get_sa_initial_factor();
    solver.set_temperatures(t_initial, t_initial * params.get_sa_final_factor());

    auto gamma = std::vector<double>(instance.get_vertices_num(), params.get_gamma_base());
    auto gamma_counter = std::vector<int>(instance.get_vertices_num(), 0);
    const auto omega_base = std::max(1, static_cast<int>(std::ceil(std::log(instance.get_vertices_num()))));
    auto omega = std::vector<int>(instance.get_vertices_num(), omega_base);

    if (params.get_time_limit() > 0.0) {
        // Whole-run wall-clock limit: CoreOpt gets what is left after preprocessing, construction and RouteMin, minus a
        // margin for writing the results.
        const double elapsed = global_timer.elapsed_time<std::chrono::milliseconds>() / 1000.0;
        // Covers the overrun of the last round and writing the results (about 1 s on 1M customers).
        const double margin = 1.0 + 0.015 * params.get_time_limit();
        solver.set_time_limit(std::max(0.05, params.get_time_limit() - elapsed - margin));
    }
    const auto dstats = solver.coreopt(routes, gamma, gamma_counter, omega);
    cobra::load_routes(instance, best_solution, routes);

    #ifdef VERBOSE
    std::cout << "\nDecomposed COREOPT done in " << dstats.wall_seconds << " s (" << dstats.iterations << " iterations; thread time "
              << dstats.setup_seconds << " s setup, " << dstats.coreopt_seconds << " s optimization: " << dstats.rr_seconds
              << " s ruin&recreate, " << dstats.ls_seconds << " s local search; " << dstats.neighbor_lists_built
              << " long neighbor lists built; setup = " << dstats.setup_breakdown[0] << " s copy, " << dstats.setup_breakdown[1]
              << " s grid+granular, " << dstats.setup_breakdown[2] << " s instance+solution, " << dstats.setup_breakdown[3]
              << " s movegen; GPU: " << dstats.gpu_queries << " rounds, " << dstats.gpu_seconds << " s).\n";
    #endif
    (void)dstats;
    store_results(params, instance, best_solution, global_timer);
    return EXIT_SUCCESS;
}
#endif


// Few notes:
// - Inputs are never checked when the solver is compiled in release mode. There are just a lot of assertions checked in debug mode.
int main(int argc, char* argv[]) {

#ifndef NDEBUG
    std::cout << "******************************\n";
    std::cout << "Probably running in DEBUG mode\n";
    std::cout << "******************************\n\n";
#endif

    cobra::Timer global_timer;
#ifdef VERBOSE
    cobra::Timer timer;
#endif

    const auto params = Parameters(argc, argv);

#ifdef VERBOSE
    std::cout << "Pre-processing the instance.\n";
    timer.reset();
#endif
    int preprocessing_threads = 1;
#ifdef _OPENMP
    preprocessing_threads = omp_get_max_threads();
#endif
    int global_neighbors_num = params.get_neighbors_num();
#ifndef TIMELIMIT
    if (params.get_decomp() && params.get_decomp_routemin() > 0) {
        // Every stage of the decomposed pipeline (regional Clarke & Wright, RouteMin, CoreOpt) computes exact k-NN lists
        // inside its own regions, so no global neighbor lists are needed (on Lazio, 1M customers, the global lists were
        // 6 GB and took 28 s). Only the trivial self-list is built. The sequential-RouteMin ablation keeps them.
        global_neighbors_num = 1;
    }
#endif
    std::optional<cobra::Instance> maybe_instance =
        cobra::Instance::make(params.get_instance_path(), global_neighbors_num, preprocessing_threads);
#ifdef VERBOSE
    std::cout << "Done in " << timer.elapsed_time<std::chrono::seconds>() << " seconds.\n\n";
#endif

    if (!maybe_instance.has_value()) {
        return EXIT_FAILURE;
    }

    const cobra::Instance instance = std::move(maybe_instance.value());

    auto best_solution = cobra::Solution(instance, std::min(instance.get_vertices_num(), params.get_solution_cache_size()));

#ifdef VERBOSE
    std::cout << "Running CLARKE&WRIGHT to generate an initial solution.\n";
    timer.reset();
#endif
#ifndef TIMELIMIT
    if (params.get_decomp()) {
        // Parallel pipeline: regional Clarke & Wright, decomposed ROUTEMIN and COREOPT (opt/Decomposition.hpp).
        return run_decomposed(params, instance, best_solution, global_timer);
    }
#endif
    cobra::clarke_and_wright(instance, best_solution, params.get_cw_lambda(), params.get_cw_neighbors());
#ifdef VERBOSE
    std::cout << "Done in " << timer.elapsed_time<std::chrono::seconds>() << " seconds.\n";
    std::cout << "Initial solution: obj = " << best_solution.get_cost() << ", n. of routes = " << best_solution.get_routes_num() << ".\n\n";
#endif

    auto k = params.get_sparsification_rule_neighbors();

#ifdef VERBOSE
    std::cout << "Setting up MOVEGENERATORS data structures.\n";
    timer.reset();
#endif

    auto move_generators = cobra::MoveGenerators(instance, k);

#ifdef VERBOSE
    std::cout << "Done in " << timer.elapsed_time<std::chrono::seconds>() << " seconds.\n";
    const auto tot_arcs = static_cast<unsigned long>(instance.get_vertices_num()) * static_cast<unsigned long>(instance.get_vertices_num());
    const auto move_gen_num = move_generators.size();
    const auto move_gen_perc = 100.0 * static_cast<double>(move_gen_num) / static_cast<double>(tot_arcs);
    std::cout << "Using at most " << move_generators.size() << " move-generators out of " << tot_arcs << " total arcs ";
    std::cout << std::fixed;
    std::cout << std::setprecision(5);
    std::cout << "(approx. " << move_gen_perc << "%)\n\n";
    std::cout << std::defaultfloat;
#endif


#ifdef VERBOSE
    std::cout << "Computing a greedy upper bound on the n. of routes.\n";
    timer.reset();
#endif

    auto kmin = bpp::greedy_first_fit_decreasing(instance);

#ifdef VERBOSE
    std::cout << "Done in " << timer.elapsed_time<std::chrono::milliseconds>() << " milliseconds.\n";
    std::cout << "Around " << kmin << " routes should do the job.\n\n";
#endif

    auto rand_engine = std::mt19937(params.get_seed());
    const auto tolerance = params.get_tolerance();

    if (kmin < best_solution.get_routes_num()) {

        const auto routemin_iterations = params.get_routemin_iterations();

#ifdef VERBOSE
        std::cout << "Running ROUTEMIN heuristic for at most " << routemin_iterations << " iterations.\n";
        std::cout << "Starting solution: obj = " << best_solution.get_cost() << ", n. of routes = " << best_solution.get_routes_num()
                  << ".\n";
        timer.reset();
#endif

        best_solution = routemin(instance, best_solution, rand_engine, move_generators, kmin, routemin_iterations, tolerance);

#ifdef VERBOSE
        std::cout << "Final solution: obj = " << best_solution.get_cost() << ", n. routes = " << best_solution.get_routes_num() << "\n";
        std::cout << "Done in " << timer.elapsed_time<std::chrono::seconds>() << " seconds.\n\n";
#endif
    }



    auto rvnd0 = cobra::RandomizedVariableNeighborhoodDescent(
        instance, move_generators,
        {cobra::E11,   cobra::E10,   cobra::TAILS, cobra::SPLIT, cobra::RE22B, cobra::E22,  cobra::RE20,  cobra::RE21,
         cobra::RE22S, cobra::E21,   cobra::E20,   cobra::TWOPT, cobra::RE30,  cobra::E30,  cobra::RE33B, cobra::E33,
         cobra::RE31,  cobra::RE32B, cobra::RE33S, cobra::E31,   cobra::E32,   cobra::RE32S},
        rand_engine, tolerance);

    auto rvnd1 = cobra::RandomizedVariableNeighborhoodDescent(instance, move_generators, {cobra::EJCH}, rand_engine, tolerance);

    auto local_search = cobra::VariableNeighborhoodDescentComposer(tolerance);
    local_search.append(&rvnd0);
    local_search.append(&rvnd1);

#ifdef TIMELIMIT
    const int optimization_seconds = params.get_optimization_seconds();
    const int optimization_milliseconds = 1000 * optimization_seconds;
#else
    const auto coreopt_iterations = params.get_coreopt_iterations();
#endif

    auto neighbor = best_solution;

    const auto gamma_base = params.get_gamma_base();
    auto gamma = std::vector<double>(instance.get_vertices_num(), gamma_base);
    auto gamma_counter = std::vector<int>(instance.get_vertices_num(), 0);

    const auto delta = params.get_delta();
    auto average_number_of_vertices_accessed = cobra::Welford();

    auto gamma_vertices = std::vector<int>();
    for (auto i = instance.get_vertices_begin(); i < instance.get_vertices_end(); i++) {
        gamma_vertices.emplace_back(i);
    }
    move_generators.set_active_percentage(gamma, gamma_vertices);

    auto ruined_customers = std::vector<int>();

    auto rr = RuinAndRecreate(instance, rand_engine);

    const auto intensification_lb = params.get_shaking_lb_factor();
    const auto intensification_ub = params.get_shaking_ub_factor();

    const auto mean_solution_arc_cost = neighbor.get_cost() / (static_cast<double>(instance.get_customers_num()) +
                                                               2.0 * static_cast<double>(neighbor.get_routes_num()));

    auto shaking_lb_factor = mean_solution_arc_cost * intensification_lb;
    auto shaking_ub_factor = mean_solution_arc_cost * intensification_ub;

#ifdef VERBOSE
    std::cout << "Shaking LB = " << shaking_lb_factor << "\n";
    std::cout << "Shaking UB = " << shaking_ub_factor << "\n";
#endif

    const auto omega_base = std::max(1, static_cast<int>(std::ceil(std::log(instance.get_vertices_num()))));
    auto omega = std::vector<int>(instance.get_vertices_num(), omega_base);
    auto random_choice = std::uniform_int_distribution(0, 1);

    auto vertices_dist = std::uniform_int_distribution(instance.get_vertices_begin(), instance.get_vertices_end() - 1);
    cobra::Welford welf;
    for (int i = 0; i < instance.get_vertices_num(); ++i) {
        welf.update(instance.get_cost(vertices_dist(rand_engine), vertices_dist(rand_engine)));
    }

    const auto sa_initial_temperature = welf.get_mean() * params.get_sa_initial_factor();
    const auto sa_final_temperature = sa_initial_temperature * params.get_sa_final_factor();

#ifdef TIMELIMIT
    const int coreopt_seconds = optimization_seconds - global_timer.elapsed_time<std::chrono::seconds>();
    auto sa = cobra::TimeBasedSimulatedAnnealing(sa_initial_temperature, sa_final_temperature, rand_engine, coreopt_seconds * 1000);
#else
    auto sa = cobra::SimulatedAnnealing(sa_initial_temperature, sa_final_temperature, rand_engine, coreopt_iterations);
#endif

#ifdef VERBOSE
    std::cout << "Simulated annealing temperature goes from " << sa_initial_temperature << " to " << sa_final_temperature << ".\n\n";
#endif


#ifdef VERBOSE
    #ifdef TIMELIMIT
    std::cout << "Running COREOPT for " << std::max(0, coreopt_seconds) << " seconds.\n";
    #else
    std::cout << "Running COREOPT for " << coreopt_iterations << " iterations.\n";
    #endif

    auto welford_rac_before_shaking = cobra::Welford();
    auto welford_rac_after_shaking = cobra::Welford();
    auto welford_local_optima = cobra::Welford();
    auto welford_shaken_solutions = cobra::Welford();
    auto printer = cobra::PrettyPrinter({{"%", cobra::PrettyPrinter::Field::Type::REAL, 5, " "},
                                         {"Iterations", cobra::PrettyPrinter::Field::Type::INTEGER, 10, " "},
                                         {"Objective", cobra::PrettyPrinter::Field::Type::INTEGER, 10, " "},
                                         {"Routes", cobra::PrettyPrinter::Field::Type::INTEGER, 6, " "},
                                         {"Iter/s", cobra::PrettyPrinter::Field::Type::REAL, 10, " "},
                                         {"Eta (s)", cobra::PrettyPrinter::Field::Type::REAL, 10, " "},
                                         {"RR (micro)", cobra::PrettyPrinter::Field::Type::REAL, 10, " "},
                                         {"LS (micro)", cobra::PrettyPrinter::Field::Type::REAL, 10, " "},
                                         {"Gamma", cobra::PrettyPrinter::Field::Type::REAL, 5, " "},
                                         {"Omega", cobra::PrettyPrinter::Field::Type::REAL, 6, " "},
                                         {"Temp", cobra::PrettyPrinter::Field::Type::REAL, 6, " "}});

    auto elapsed_minutes = 0UL;
    timer.reset();
    cobra::Timer coreopt_timer;

    cobra::Welford welford_rr;
    cobra::Welford welford_ls;

#endif


#ifdef GUI
    auto renderer = Renderer(instance, neighbor.get_cost());
#endif

    // Cost of the working solution, from which neighbor is obtained after shaking and local search.
    double reference_solution_cost = neighbor.get_cost();

#ifdef TIMELIMIT
    for (auto iter = 0; static_cast<int>(global_timer.elapsed_time<std::chrono::milliseconds>()) <= optimization_milliseconds; iter++) {
#else
    for (auto iter = 0; iter < coreopt_iterations; iter++) {
#endif

        neighbor.apply_undo_list1(neighbor);
        neighbor.clear_do_list1();
        neighbor.clear_undo_list1();
        neighbor.clear_svc();

#ifdef VERBOSE
        if (global_timer.elapsed_time<std::chrono::minutes>() >= elapsed_minutes + 5) {
            printer.notify("Optimizing for " + std::to_string(global_timer.elapsed_time<std::chrono::minutes>()) + " minutes.");
            elapsed_minutes += 5;
        }

        cobra::Timer rr_timer;
#endif

        const auto walk_seed = rr.apply(neighbor, omega);


#ifdef VERBOSE
        const auto rr_time = rr_timer.elapsed_time<std::chrono::microseconds>();
        welford_rr.update(rr_time);
#endif

#ifdef GUI
        const auto shaken_solution_cost = neighbor.get_cost();
#endif

        ruined_customers.clear();
        for (auto i = neighbor.get_svc_begin(); i != neighbor.get_svc_end(); i = neighbor.get_svc_next(i)) {
            ruined_customers.emplace_back(i);
        }

#ifdef VERBOSE
        welford_rac_after_shaking.update(static_cast<double>(neighbor.get_svc_size()));
        welford_shaken_solutions.update(neighbor.get_cost());

        cobra::Timer ls_timer;
#endif

        local_search.sequential_apply(neighbor);

#ifdef VERBOSE
        const auto ls_time = ls_timer.elapsed_time<std::chrono::microseconds>();
        welford_ls.update(ls_time);
#endif

#ifdef GUI

        const auto local_optimum_cost = neighbor.get_cost();
#endif

        average_number_of_vertices_accessed.update(static_cast<double>(neighbor.get_svc_size()));

#ifdef TIMELIMIT
        const int avg_iters_sec = (iter + 1.0) / (coreopt_timer.elapsed_time<std::chrono::seconds>() + 0.01);
        const int remaining_sec = coreopt_seconds - coreopt_timer.elapsed_time<std::chrono::seconds>();
        const int estimated_remaining_iters = avg_iters_sec * remaining_sec;
        const int estimated_total_iters = 1 + iter + estimated_remaining_iters;

        const int max_non_improving_iterations = static_cast<int>(std::ceil(
            delta * static_cast<double>(estimated_total_iters) * static_cast<double>(average_number_of_vertices_accessed.get_mean()) /
            static_cast<double>(instance.get_vertices_num())));
#else
        auto max_non_improving_iterations = static_cast<int>(std::ceil(delta * static_cast<double>(coreopt_iterations) *
                                                                       static_cast<double>(average_number_of_vertices_accessed.get_mean()) /
                                                                       static_cast<double>(instance.get_vertices_num())));
#endif

#ifdef GUI
        if (iter % 1000 == 0) {
            renderer.draw(best_solution, neighbor.get_svc(), move_generators);
        }
#endif

#ifdef VERBOSE
        welford_rac_before_shaking.update(static_cast<double>(neighbor.get_svc_size()));
        welford_local_optima.update(neighbor.get_cost());
#endif

        bool improved_best_solution;

        if (neighbor.get_cost() < best_solution.get_cost()) {

            // best_solution = solution;

            improved_best_solution = true;

            neighbor.apply_do_list2(best_solution);
            neighbor.apply_do_list1(best_solution);  // latest changes
            neighbor.clear_do_list2();

            assert(best_solution == neighbor);


            gamma_vertices.clear();
            for (auto i = neighbor.get_svc_begin(); i != neighbor.get_svc_end(); i = neighbor.get_svc_next(i)) {
                gamma[i] = gamma_base;
                gamma_counter[i] = 0;
                gamma_vertices.emplace_back(i);
            }
            move_generators.set_active_percentage(gamma, gamma_vertices);

#ifdef VERBOSE
            welford_local_optima.reset();
            welford_local_optima.update(neighbor.get_cost());
            welford_shaken_solutions.reset();
            welford_shaken_solutions.update(neighbor.get_cost());
#endif

        } else {

            improved_best_solution = false;

            for (auto i = neighbor.get_svc_begin(); i != neighbor.get_svc_end(); i = neighbor.get_svc_next(i)) {
                gamma_counter[i]++;
                if (gamma_counter[i] >= max_non_improving_iterations) {
                    gamma[i] = std::min(gamma[i] * 2.0, 1.0);
                    gamma_counter[i] = 0;
                    gamma_vertices.clear();
                    gamma_vertices.emplace_back(i);
                    move_generators.set_active_percentage(gamma, gamma_vertices);
                }
            }
        }

        const auto seed_shake_value = omega[walk_seed];

        if (neighbor.get_cost() > shaking_ub_factor + reference_solution_cost) {
            for (auto i : ruined_customers) {
                if (omega[i] > seed_shake_value - 1) {
                    omega[i]--;
                }
            }
        } else if (neighbor.get_cost() >= reference_solution_cost && neighbor.get_cost() < reference_solution_cost + shaking_lb_factor) {
            for (auto i : ruined_customers) {
                if (omega[i] < seed_shake_value + 1) {
                    omega[i]++;
                }
            }
        } else {
            for (auto i : ruined_customers) {
                if (random_choice(rand_engine)) {
                    if (omega[i] > seed_shake_value - 1) {
                        omega[i]--;
                    }
                } else {
                    if (omega[i] < seed_shake_value + 1) {
                        omega[i]++;
                    }
                }
            }
        }

#ifdef TIMELIMIT
        if (sa.accept(reference_solution_cost, neighbor, coreopt_timer.elapsed_time<std::chrono::milliseconds>())) {
#else
        if (sa.accept(reference_solution_cost, neighbor)) {
#endif

            if (!improved_best_solution) {
                neighbor.append_do_list1_to_do_list2();
            }

            neighbor.clear_do_list1();
            neighbor.clear_undo_list1();

            reference_solution_cost = neighbor.get_cost();

            const auto updated_mean_solution_arc_cost = neighbor.get_cost() / (static_cast<double>(instance.get_customers_num()) +
                                                                               2.0 * static_cast<double>(neighbor.get_routes_num()));
            shaking_lb_factor = updated_mean_solution_arc_cost * intensification_lb;
            shaking_ub_factor = updated_mean_solution_arc_cost * intensification_ub;
        }

        sa.decrease_temperature();

#ifdef GUI
        renderer.add_trajectory_point(shaken_solution_cost, local_optimum_cost, reference_solution_cost, best_solution.get_cost());
#endif

#ifdef VERBOSE
        if (timer.elapsed_time<std::chrono::seconds>() > 1) {
            timer.reset();

            auto gamma_mean = 0.0;
            for (auto i = instance.get_vertices_begin(); i < instance.get_vertices_end(); i++) {
                gamma_mean += gamma[i];
            }
            gamma_mean = (gamma_mean / static_cast<double>(instance.get_vertices_num()));

            auto omega_mean = 0.0;
            for (auto i = instance.get_customers_begin(); i < instance.get_customers_end(); i++) {
                omega_mean += omega[i];
            }
            omega_mean /= static_cast<double>(instance.get_customers_num());

    #ifdef TIMELIMIT
            const int elapsed_time_ms = coreopt_timer.elapsed_time<std::chrono::milliseconds>();
            const auto progress = 100.0f * (elapsed_time_ms / 1000.0) / coreopt_seconds;

            printer.print(progress, iter + 1, best_solution.get_cost(), best_solution.get_routes_num(), avg_iters_sec, remaining_sec,
                          welford_rr.get_mean(), welford_ls.get_mean(), gamma_mean, omega_mean, sa.get_temperature(elapsed_time_ms));
    #else

            const auto progress = 100.0 * (iter + 1.0) / coreopt_iterations;
            const auto elapsed_seconds = coreopt_timer.elapsed_time<std::chrono::seconds>();
            const auto iter_per_second = static_cast<double>(iter + 1) / (static_cast<double>(elapsed_seconds) + 0.01);
            const auto remaining_iter = coreopt_iterations - iter;
            const auto estimated_rem_time = static_cast<double>(remaining_iter) / iter_per_second;

            printer.print(progress, iter + 1, best_solution.get_cost(), best_solution.get_routes_num(), iter_per_second, estimated_rem_time,
                          welford_rr.get_mean(), welford_ls.get_mean(), gamma_mean, omega_mean, sa.get_temperature());
    #endif
        }
#endif
    }

    store_results(params, instance, best_solution, global_timer);

    return EXIT_SUCCESS;
}

// =====================================================================================================================
// instance/Instance.cpp
// =====================================================================================================================

#include <algorithm>
#include <iostream>
#include <utility>


// =====================================================================================================================
// base/KDTree.hpp
// =====================================================================================================================
#ifndef _FILO2_KDTREE_HPP_
#define _FILO2_KDTREE_HPP_

#include <array>
#include <queue>
#include <vector>

namespace cobra {

    // A simple implementation of a kd-tree based on https://github.com/cdalitz/kdtree-cpp.
    class KDTree {
    public:
        KDTree(const std::vector<double>& xcoords, const std::vector<double>& ycoords);
        ~KDTree();

        // Retrieves the k nearest neighbors of point (x, y).
        std::vector<int> GetNearestNeighbors(double x, double y, int k) const;

    private:
        // A 2D point representation.
        struct Point {
            Point(int index, double x, double y);
            // Point index.
            int index;
            // x and y coordinates.
            std::array<double, 2> coords;
        };

        // A KDTree node representation.
        struct Node {
            Node();
            ~Node();
            // Cut dimension: 0 for the x coordinate, 1 for the y one.
            int cutdim;
            // Child nodes.
            Node *left, *right;
            // Node bounding box.
            std::array<double, 2> lobound, hibound;
            // Index of the point in nodes vector.
            int point_index;
        };
        Node* root = nullptr;

        // Heap node representation.
        struct HeapNode {
            HeapNode(int point_index, double distance);
            // Index of the point in nodes vector.
            int point_index;
            // Distance of this neighbor from the input point.
            double distance;
        };

        // Heap node comparator.
        struct HeapNodeComparator {
            bool operator()(const HeapNode& a, const HeapNode& b) const;
        };

        // Max heap used to retrieve the set of nearest neighbors of a given point.
        using KDTreeHeap = std::priority_queue<HeapNode, std::vector<HeapNode>, HeapNodeComparator>;

        // Builds the tree using nodes indexed from begin to end excluded.
        Node* BuildTree(int depth, int begin, int end, const std::array<double, 2>& lobound, const std::array<double, 2>& hibound);

        bool SearchNeighbors(Node* tree, KDTreeHeap& heap, const std::array<double, 2>& point, int k) const;

        bool BoundsOverlapBall(const std::array<double, 2>& point, double dist, Node* node) const;
        bool BallWithinBounds(const std::array<double, 2>& point, double dist, KDTree::Node* node) const;

        std::vector<Point> nodes;
    };

}  // namespace cobra

#endif
// ---- (continuing instance/Instance.cpp) ------------------------------------------------------------------------

#ifdef FILO2_USE_CUDA

// =====================================================================================================================
// cuda/CudaGridKnn.hpp
// =====================================================================================================================
#ifndef FILO2_CUDA_GRID_KNN_HPP
#define FILO2_CUDA_GRID_KNN_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>


// =====================================================================================================================
// cuda/CudaMemoryPlan.hpp
// =====================================================================================================================
#ifndef FILO2_CUDA_MEMORY_PLAN_HPP
#define FILO2_CUDA_MEMORY_PLAN_HPP

#include <cstddef>
#include <cstdint>
#include <limits>

namespace filo2_cuda {

// A host-only description of the allocations made by CudaGridKnn.cu.  Keep
// this type free of CUDA headers: it is intentionally usable by a normal
// C++17 build and by the boundary/overflow tests on a machine without nvcc.
struct CudaMemoryPlan {
    std::uint64_t n = 0;
    std::uint64_t k = 0;
    std::uint64_t cells = 0;
    std::uint64_t batch_queries = 0;

    std::uint64_t coordinates_bytes = 0;  // x and y, both double[N]
    std::uint64_t point_ids_bytes = 0;    // int[N]
    std::uint64_t offsets_bytes = 0;      // int[cells + 1]
    std::uint64_t scratch_ids_bytes = 0;  // int[batch * k]
    std::uint64_t scratch_dist_bytes = 0; // double[batch * k]
    std::uint64_t total_bytes = 0;

    bool ok = false;
    const char* error = nullptr;
};

constexpr std::uint64_t kCudaDefaultMemoryCeilingBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;

namespace detail {

constexpr bool add_overflow(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return true;
    *out = a + b;
    return false;
}

constexpr bool mul_overflow(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return true;
    *out = a * b;
    return false;
}

inline bool add_field(std::uint64_t* total, std::uint64_t value) {
    return add_overflow(*total, value, total);
}

}  // namespace detail

// Compute the exact device allocation ledger for one batch.  The CUDA path
// calls this before its first cudaMalloc.  This function intentionally uses
// uint64_t arithmetic throughout so malformed or adversarial N/k values
// cannot wrap into an apparently-small allocation.
inline CudaMemoryPlan make_cuda_memory_plan(std::uint64_t n, std::uint64_t k,
                                            std::uint64_t cells,
                                            std::uint64_t batch_queries) {
    CudaMemoryPlan plan;
    plan.n = n;
    plan.k = k;
    plan.cells = cells;
    plan.batch_queries = batch_queries;
    if (n == 0 || k == 0 || batch_queries == 0 || cells == 0) {
        plan.error = "N, k, cells, and batch_queries must all be non-zero";
        return plan;
    }
    std::uint64_t cell_count_plus_one = 0;
    if (detail::add_overflow(cells, 1, &cell_count_plus_one)) {
        plan.error = "grid offset count overflows uint64_t";
        return plan;
    }
    if (n > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        plan.error = "N or grid cell count does not fit the 32-bit CUDA index representation";
        return plan;
    }
    if (cells > static_cast<std::uint64_t>(std::numeric_limits<int>::max() - 1)) {
        plan.error = "N or grid cell count does not fit the 32-bit CUDA index representation";
        return plan;
    }

    if (detail::mul_overflow(n, 2ULL * sizeof(double), &plan.coordinates_bytes) ||
        detail::mul_overflow(n, sizeof(int), &plan.point_ids_bytes) ||
        detail::mul_overflow(cell_count_plus_one, sizeof(int), &plan.offsets_bytes)) {
        plan.error = "static grid allocation size overflows uint64_t";
        return plan;
    }
    std::uint64_t batch_k = 0;
    if (detail::mul_overflow(batch_queries, k, &batch_k) ||
        detail::mul_overflow(batch_k, sizeof(int), &plan.scratch_ids_bytes) ||
        detail::mul_overflow(batch_k, sizeof(double), &plan.scratch_dist_bytes)) {
        plan.error = "per-batch scratch allocation size overflows uint64_t";
        return plan;
    }
    plan.total_bytes = 0;
    if (detail::add_field(&plan.total_bytes, plan.coordinates_bytes) ||
        detail::add_field(&plan.total_bytes, plan.point_ids_bytes) ||
        detail::add_field(&plan.total_bytes, plan.offsets_bytes) ||
        detail::add_field(&plan.total_bytes, plan.scratch_ids_bytes) ||
        detail::add_field(&plan.total_bytes, plan.scratch_dist_bytes)) {
        plan.error = "total CUDA allocation size overflows uint64_t";
        return plan;
    }
    plan.ok = true;
    return plan;
}

// Return the largest batch that fits under available_bytes.  available_bytes
// is expected to have already had the explicit safety reserve removed by the
// caller.  The function never returns zero for a valid query if even one
// query fits; this makes the CUDA caller's batch loop easy to audit.
inline std::uint64_t max_cuda_batch_for_budget(std::uint64_t n, std::uint64_t k,
                                               std::uint64_t cells,
                                               std::uint64_t available_bytes,
                                               std::uint64_t requested_cap = 32768) {
    if (n == 0 || k == 0 || cells == 0 || available_bytes == 0 || requested_cap == 0) return 0;
    const CudaMemoryPlan one = make_cuda_memory_plan(n, k, cells, 1);
    if (!one.ok || one.total_bytes > available_bytes) return 0;
    const std::uint64_t static_bytes = one.total_bytes - one.scratch_ids_bytes - one.scratch_dist_bytes;
    const std::uint64_t per_query = one.scratch_ids_bytes + one.scratch_dist_bytes;
    if (per_query == 0 || available_bytes < static_bytes) return 0;
    std::uint64_t by_budget = (available_bytes - static_bytes) / per_query;
    if (by_budget == 0) return 0;
    if (by_budget > n) by_budget = n;
    if (by_budget > requested_cap) by_budget = requested_cap;
    // Guard the arithmetic in case this helper is changed to use a different
    // allocation set in the future.
    while (by_budget > 0) {
        const CudaMemoryPlan candidate = make_cuda_memory_plan(n, k, cells, by_budget);
        if (candidate.ok && candidate.total_bytes <= available_bytes) return by_budget;
        --by_budget;
    }
    return 0;
}

}  // namespace filo2_cuda

#endif
// ---- (continuing cuda/CudaGridKnn.hpp) -------------------------------------------------------------------------

namespace filo2_cuda {

enum class CudaGridKnnStatus {
    Success,
    NoDevice,
    Error,
};

struct CudaGridKnnResult {
    CudaGridKnnStatus status = CudaGridKnnStatus::Error;
    std::string message;

    bool succeeded() const { return status == CudaGridKnnStatus::Success; }
};

struct CudaGridKnnOptions {
    // Zero selects the deterministic sqrt(N) uniform-grid heuristic.  A
    // positive value is useful for controlled GPU experiments.
    double cell_size = 0.0;

    // The worker uses one CUDA thread per query and a bounded [id,distance]
    // max-heap in slot-major batch scratch.  A 4096-query cap bounds launch
    // latency and host staging while still exposing many blocks.  That value
    // was chosen without empirical verification — benchmark batch size first.
    std::uint64_t max_batch_queries = 32768;

    // Eight GiB is the default ceiling, independently of total device RAM.
    // FILO2_CUDA_MEMORY_CEILING_MB, when set, overrides this value in MiB.
    std::uint64_t memory_ceiling_bytes = kCudaDefaultMemoryCeilingBytes;

    // Keep this explicit reserve out of the allocation budget so driver and
    // unrelated application allocations do not consume the last bytes.
    std::uint64_t memory_reserve_bytes = 256ULL * 1024ULL * 1024ULL;

    // Target average occupancy of a non-empty spatial cell.  Using a little
    // more than one point per cell greatly reduces empty-ring traversal for
    // large k while retaining a cheap conservative grid lower bound.  This
    // field is last to preserve aggregate initialization of older options.
    double target_cell_occupancy = 8.0;
};

// Builds a compact host grid, processes query points in GPU batches, and
// writes exactly min(k, N) IDs per row.  The source point is always row[0],
// matching FILO2's existing neighbor-list invariant, including ties.
//
// This header deliberately contains no CUDA includes.  Consumers may compile
// and link their normal CPU path without the CUDA toolkit; the implementation
// is supplied by CudaGridKnn.cu only in the opt-in CUDA build.
CudaGridKnnResult compute_cuda_grid_knn(const std::vector<double>& xs,
                                        const std::vector<double>& ys,
                                        int k,
                                        std::vector<std::vector<int>>& out,
                                        const CudaGridKnnOptions& options = {});

}  // namespace filo2_cuda

#endif
// ---- (continuing instance/Instance.cpp) ------------------------------------------------------------------------
#endif

namespace cobra {

    // static
    std::optional<Instance> Instance::make(const std::string& filepath, int neighbors_num, int threads_num,
                                           const std::vector<std::vector<int>>& neighbors_) {

        Timer parse_timer;
        Parser parser(filepath);

        std::optional<InstanceData> maybe_data = parser.Parse();
        if (!maybe_data.has_value()) {
            std::cerr << "Error: cannot read or parse instance file '" << filepath
                      << "' (expected a CVRPLIB file with DIMENSION, CAPACITY, NODE_COORD_SECTION and DEMAND_SECTION).\n";
            return std::nullopt;
        }
#ifdef VERBOSE
        std::cout << "  parsing: " << parse_timer.elapsed_time<std::chrono::milliseconds>() << " ms\n";
#endif
        Timer knn_timer;
        auto instance = Instance(std::move(maybe_data.value()), neighbors_num, threads_num, neighbors_);
#ifdef VERBOSE
        std::cout << "  neighbor lists: " << knn_timer.elapsed_time<std::chrono::milliseconds>() << " ms\n";
#endif
        return instance;
    }

    // static
    Instance Instance::make(const InstanceData& data, int num_neighbors, int threads_num,
                            const std::vector<std::vector<int>>& neighbors_) {
        return Instance(data, num_neighbors, threads_num, neighbors_);
    }

    // static
    Instance Instance::make(InstanceData&& data, int num_neighbors, int threads_num,
                            const std::vector<std::vector<int>>& neighbors_) {
        return Instance(std::move(data), num_neighbors, threads_num, neighbors_);
    }

    // static
    Instance Instance::make_with_neighbors(InstanceData&& data, std::vector<std::vector<int>>&& neighbors_) {
        return Instance(std::move(data), std::move(neighbors_), ProvidedNeighborsTag{});
    }

    // static
    Instance Instance::make_lazy(InstanceData&& data, std::vector<std::vector<int>>&& granular, NeighborProvider provider) {
        const auto n = data.xcoords.size();
        Instance instance(std::move(data), std::vector<std::vector<int>>(n), ProvidedNeighborsTag{});
        instance.lazy_neighbors = true;
        instance.neighbors_ready.assign(n, 0);
        instance.granular_neighbors = std::move(granular);
        instance.neighbor_provider = std::move(provider);
        return instance;
    }

    Instance::Instance(InstanceData&& data, std::vector<std::vector<int>>&& neighbors_, ProvidedNeighborsTag) {
        vehicle_capacity = data.vehicle_capacity;
        xcoords = std::move(data.xcoords);
        ycoords = std::move(data.ycoords);
        demands = std::move(data.demands);
        depot_costs.resize(xcoords.size());
        for (std::size_t i = 0; i < xcoords.size(); ++i) {
            const double dx = xcoords[i] - xcoords[get_depot()];
            const double dy = ycoords[i] - ycoords[get_depot()];
            depot_costs[i] = fastround(std::sqrt(dx * dx + dy * dy));
        }
        assert(neighbors_.size() == xcoords.size());
        neighbors = std::move(neighbors_);
    }

    Instance::Instance(InstanceData data, int neighbors_num, int threads_num,
                       const std::vector<std::vector<int>>& neighbors_) {

        neighbors_num = std::max(0, std::min(neighbors_num, static_cast<int>(data.demands.size())));

        // Copy info from parsed data.
        vehicle_capacity = data.vehicle_capacity;
        xcoords = std::move(data.xcoords);
        ycoords = std::move(data.ycoords);
        demands = std::move(data.demands);

        // Cache the depot distance row that is repeatedly queried by
        // initial construction, savings, routemin, and ruin-and-recreate.
        depot_costs.resize(xcoords.size());
        if (!xcoords.empty()) {
            for (std::size_t i = 0; i < xcoords.size(); ++i) {
                const double dx = xcoords[i] - xcoords[get_depot()];
                const double dy = ycoords[i] - ycoords[get_depot()];
                depot_costs[i] = fastround(std::sqrt(dx * dx + dy * dy));
            }
        }

        if (!neighbors_.empty()) {
            assert(static_cast<int>(neighbors_.size()) == get_vertices_num());
#ifndef NDEBUG
            for (int i = get_vertices_begin(); i < get_vertices_end(); ++i) {
                assert(!neighbors_[i].empty());
            }
#endif
            neighbors = neighbors_;
            return;
        }

        neighbors.resize(get_vertices_num());

#ifdef FILO2_USE_CUDA
        // The CUDA implementation has the same row layout as FILO2's
        // existing neighbor lists: one vector per vertex, sorted by the
        // coordinate distance, with the query vertex in position zero.  A
        // CUDA build is still allowed to run on a CPU-only host: the API
        // reports NoDevice (or Error), and the OpenMP kd-tree code below
        // remains the authoritative fallback.
        std::vector<std::vector<int>> cuda_neighbors;
        const auto cuda_result = filo2_cuda::compute_cuda_grid_knn(
            xcoords, ycoords, neighbors_num, cuda_neighbors);
        bool cuda_shape_is_valid =
            cuda_neighbors.size() == static_cast<std::size_t>(get_vertices_num());
        if (cuda_shape_is_valid && get_vertices_num() > 0) {
            const std::size_t n = static_cast<std::size_t>(get_vertices_num());
            const std::size_t samples[] = {0, n / 4, n / 2, 3 * n / 4, n - 1};
            for (std::size_t s : samples) {
                if (cuda_neighbors[s].size() != static_cast<std::size_t>(neighbors_num) ||
                    (neighbors_num > 0 && cuda_neighbors[s].front() != static_cast<int>(s))) {
                    cuda_shape_is_valid = false;
                    break;
                }
            }
        }
        if (cuda_result.succeeded() && cuda_shape_is_valid) {
            neighbors = std::move(cuda_neighbors);
            return;
        }

        std::cerr << "WARNING: CUDA neighbor-list preprocessing unavailable; "
                     "falling back to CPU kd-tree path";
        if (!cuda_result.message.empty()) {
            std::cerr << " (" << cuda_result.message << ")";
        }
        std::cerr << ".\n";
#endif

        auto set_first_neighbor = [&](const int i) {
            if (neighbors[i][0] != i) {
                const auto self = std::find(neighbors[i].begin() + 1, neighbors[i].end(), i);
                if (self == neighbors[i].end()) {
                    neighbors[i].back() = i;
                    std::swap(neighbors[i].front(), neighbors[i].back());
                } else {
                    std::iter_swap(neighbors[i].begin(), self);
                }
            }
        };

        KDTree kd_tree(xcoords, ycoords);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) num_threads(threads_num)
#endif
        for (int i = get_vertices_begin(); i < get_vertices_end(); ++i) {
            neighbors[i] = kd_tree.GetNearestNeighbors(xcoords[i], ycoords[i], neighbors_num);
            if (neighbors_num > 0) {
                set_first_neighbor(i);
                assert(neighbors[i][0] == i);
            }
        }
    }

}  // namespace cobra

// =====================================================================================================================
// instance/Parser.cpp
// =====================================================================================================================

#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

// fscanf performs a formatted-library call for every scalar in a million
// customer instance. Keep the same token-oriented grammar, but amortize I/O
// through a large buffer and parse the small set of numeric fields locally.
class FastScanner {
public:
    explicit FastScanner(FILE* file) : file_(file) { }

    bool next_token(char* output, std::size_t capacity) {
        if (capacity == 0) return false;

        int character = get();
        while (character != EOF && is_space(character)) character = get();
        if (character == EOF) return false;

        // Treat ':' as punctuation even when a TSPLIB producer writes
        // "NAME:" instead of "NAME :".
        if (character == ':') {
            if (capacity < 2) return false;
            output[0] = ':';
            output[1] = '\0';
            return true;
        }

        std::size_t length = 0;
        bool fits = true;
        do {
            if (character == ':') {
                pending_ = character;
                break;
            }
            if (length + 1 < capacity) {
                output[length] = static_cast<char>(character);
            } else {
                fits = false;
            }
            ++length;
            character = get();
        } while (character != EOF && !is_space(character));

        // Keep the delimiter for skip_line(). This matters when a header
        // value is immediately followed by its newline: consuming that
        // newline here would make the subsequent line skip the next header.
        if (character != EOF) pending_ = character;

        if (fits) output[length] = '\0';
        return fits;
    }

    bool next_int(int* value) {
        char token[32];
        if (!next_token(token, sizeof(token))) return false;
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(token, &end, 10);
        if (errno == ERANGE || end == token || *end != '\0' ||
            parsed < INT_MIN || parsed > INT_MAX) {
            return false;
        }
        *value = static_cast<int>(parsed);
        return true;
    }

    bool next_double(double* value) {
        // TSPLIB coordinate values are short decimal tokens. 128 bytes also
        // leaves room for a signed exponent and spellings such as "nan".
        char token[128];
        if (!next_token(token, sizeof(token))) return false;
        errno = 0;
        char* end = nullptr;
        const double parsed = std::strtod(token, &end);
        if (errno == ERANGE || end == token || *end != '\0') return false;
        *value = parsed;
        return true;
    }

    void skip_line() {
        int character = get();
        while (character != EOF && character != '\n') character = get();
    }

private:
    static bool is_space(int character) {
        return character == ' ' || character == '\t' || character == '\n' ||
               character == '\r' || character == '\f' || character == '\v';
    }

    int get() {
        if (pending_ != EOF) {
            const int character = pending_;
            pending_ = EOF;
            return character;
        }
        if (position_ == size_) {
            size_ = std::fread(buffer_, 1, sizeof(buffer_), file_);
            position_ = 0;
            if (size_ == 0) return EOF;
        }
        return static_cast<unsigned char>(buffer_[position_++]);
    }

    FILE* file_;
    char buffer_[1 << 16];
    std::size_t position_ = 0;
    std::size_t size_ = 0;
    int pending_ = EOF;
};

class FileGuard {
public:
    explicit FileGuard(FILE* file) : file_(file) { }
    ~FileGuard() {
        if (file_ != nullptr) std::fclose(file_);
    }

private:
    FILE* file_;
};

}  // namespace

namespace cobra {

    Parser::Parser(const std::string& filepath) : filepath(filepath) { }

    std::optional<InstanceData> Parser::Parse() {

        FILE* file = fopen(filepath.c_str(), "r");

        if (!file) {
            return std::nullopt;
        }

        FileGuard file_guard(file);
        FastScanner scanner(file);
        InstanceData data;
        char token[128];

        const auto expect = [&scanner, &token](const char* expected) {
            return scanner.next_token(token, sizeof(token)) && std::strcmp(token, expected) == 0;
        };
        const auto expect_colon = [&scanner, &token]() {
            return scanner.next_token(token, sizeof(token)) && std::strcmp(token, ":") == 0;
        };

        // Header: "KEY : value" (or "KEY: value") lines in any order until NODE_COORD_SECTION. Only DIMENSION and CAPACITY
        // are required; NAME, COMMENT, TYPE, EDGE_WEIGHT_TYPE and any other key are skipped.
        int matrix_size = 0;
        bool have_dimension = false, have_capacity = false;
        for (;;) {
            if (!scanner.next_token(token, sizeof(token))) return std::nullopt;
            if (std::strcmp(token, "NODE_COORD_SECTION") == 0) {
                scanner.skip_line();
                break;
            }
            std::size_t length = std::strlen(token);
            const bool colon_attached = length > 0 && token[length - 1] == ':';
            if (colon_attached) token[--length] = '\0';
            const bool is_dimension = std::strcmp(token, "DIMENSION") == 0;
            const bool is_capacity = std::strcmp(token, "CAPACITY") == 0;
            if (!colon_attached && !expect_colon()) return std::nullopt;
            if (is_dimension) {
                if (!scanner.next_int(&matrix_size) || matrix_size <= 0) return std::nullopt;
                have_dimension = true;
            } else if (is_capacity) {
                if (!scanner.next_int(&data.vehicle_capacity)) return std::nullopt;
                have_capacity = true;
            }
            scanner.skip_line();
        }
        if (!have_dimension || !have_capacity) return std::nullopt;

        data.xcoords.resize(static_cast<std::size_t>(matrix_size));
        data.ycoords.resize(static_cast<std::size_t>(matrix_size));

        int vertex_index = 0;
        for (int i = 0; i < matrix_size; ++i) {
            if (!scanner.next_int(&vertex_index) || !scanner.next_double(&data.xcoords[static_cast<std::size_t>(i)]) ||
                !scanner.next_double(&data.ycoords[static_cast<std::size_t>(i)])) {
                return std::nullopt;
            }
        }

        if (!expect("DEMAND_SECTION")) return std::nullopt;
        scanner.skip_line();

        data.demands.resize(static_cast<std::size_t>(matrix_size));
        for (int i = 0; i < matrix_size; ++i) {
            if (!scanner.next_int(&vertex_index) || !scanner.next_int(&data.demands[static_cast<std::size_t>(i)])) {
                return std::nullopt;
            }
        }

        return data;
    }

}  // namespace cobra

// =====================================================================================================================
// solution/Solution.cpp
// =====================================================================================================================

#include <algorithm>
#include <iostream>
#include <set>

namespace cobra {

    bool Solution::is_feasible(const bool error_on_load_infeasible, const bool verbose) const {

        std::vector<std::pair<std::string, int>> errors;
        std::vector<std::pair<std::string, int>> warnings;

        auto inconsistent_routes = std::set<int>();

        auto customers_already_visited_in_solution = std::set<int>();

        auto total_load = 0;
        double total_cost = 0.0;

        int number_of_routes = 0;

        // Count how many times each vertex is a predecessor or successor of some other vertex.
        auto predecessor_times = std::vector<std::vector<int>>(instance.get_vertices_num());
        auto successor_times = std::vector<std::vector<int>>(instance.get_vertices_num());

        for (auto route = get_first_route(); route != Solution::dummy_route; route = get_next_route(route)) {

            number_of_routes++;

            if (is_route_empty(route)) {
                errors.emplace_back("Route " + std::to_string(route) + " is in solution but empty", __LINE__);
            }

            auto customers_already_visited_in_route = std::set<int>();

            auto initial_and_final_vertex = instance.get_depot();

            if (is_missing_depot(route)) {

                warnings.emplace_back(" Route " + std::to_string(route) +
                                          " misses the depot. It is in an inconsistent state and there is no safe way to access it "
                                          "until depot is re-inserted",
                                      __LINE__);
                inconsistent_routes.insert(route);

                // There is no simple way to access this route right now, the only way is to
                // scan vertices to find a customer belonging to this route
                for (auto c = instance.get_customers_begin(); c < instance.get_customers_end(); c++) {
                    if (customers_list[c].route_ptr == route) {
                        initial_and_final_vertex = c;
                        break;
                    }
                }
            }

            auto route_load = 0;
            double route_cost = 0.0;
            auto route_size = 0;

            auto curr = initial_and_final_vertex;
            auto next = Solution::dummy_vertex;
            do {

                // Check for double visits.
                if (customers_already_visited_in_route.count(curr)) {
                    errors.emplace_back("Vertex " + std::to_string(curr) + " in route " + std::to_string(route) +
                                            " is visited more than once within this route",
                                        __LINE__);
                    break;
                }

                // Check for double visits.
                if (curr != instance.get_depot() && customers_already_visited_in_solution.count(curr)) {
                    errors.emplace_back("Vertex " + std::to_string(curr) + " in route " + std::to_string(route) +
                                            " is visited more than once in the solution",
                                        __LINE__);
                }

                next = get_next_vertex(route, curr);
                const auto prev = get_prev_vertex(route, curr);

                // Check costs.
                if (curr == instance.get_depot()) {
                    if (std::fabs(routes_list[route].c_prev_curr - instance.get_cost(prev, curr)) > 0.01) {
                        errors.emplace_back(
                            "Vertex " + std::to_string(curr) + " in route " + std::to_string(route) + " has wrong predecessor cost",
                            __LINE__);
                    }
                } else {
                    if (std::fabs(customers_list[curr].c_prev_curr - instance.get_cost(prev, curr)) > 0.01) {
                        errors.emplace_back(
                            "Vertex " + std::to_string(curr) + " in route " + std::to_string(route) + " has wrong predecessor cost",
                            __LINE__);
                    }
                }

                // Check first customer.
                if (prev == instance.get_depot() && routes_list[route].first_customer != curr) {
                    errors.emplace_back(
                        "Vertex " + std::to_string(curr) + " in route " + std::to_string(route) +
                            " has predecessor depot but it is not the first customer of the route which is instead vertex " +
                            std::to_string(routes_list[route].first_customer),
                        __LINE__);
                }

                // Check last customer.
                if (next == instance.get_depot() && routes_list[route].last_customer != curr) {
                    errors.emplace_back("Vertex " + std::to_string(curr) + " in route " + std::to_string(route) +
                                            " has successor depot but it is not the last customer of the route which is instead vertex " +
                                            std::to_string(routes_list[route].last_customer),
                                        __LINE__);
                }

                // Check linking pointers.
                if (curr != get_prev_vertex(route, next)) {
                    errors.emplace_back("Vertex " + std::to_string(curr) + " in route " + std::to_string(route) + " has successor " +
                                            std::to_string(next) + " but the predecessor of " + std::to_string(next) +
                                            " is instead vertex " + std::to_string(get_prev_vertex(route, next)),
                                        __LINE__);
                }

                if (curr != get_next_vertex(route, prev)) {
                    errors.emplace_back("Vertex " + std::to_string(curr) + " in route " + std::to_string(route) + " has predecessor " +
                                            std::to_string(prev) + " but the successor of " + std::to_string(prev) + " is instead vertex " +
                                            std::to_string(get_next_vertex(route, prev)),
                                        __LINE__);
                }

                if (curr != instance.get_depot() && customers_list[curr].route_ptr != route) {
                    errors.emplace_back("Vertex " + std::to_string(curr) + " in route " + std::to_string(route) + " has a route pointer " +
                                            std::to_string(customers_list[curr].route_ptr),
                                        __LINE__);
                }

                predecessor_times[prev].emplace_back(curr);
                successor_times[next].emplace_back(curr);

                customers_already_visited_in_route.insert(curr);
                customers_already_visited_in_solution.insert(curr);

                route_load += instance.get_demand(curr);
                route_cost += instance.get_cost(curr, next);
                if (curr != instance.get_depot()) {
                    route_size++;
                }

                curr = next;

            } while (next != initial_and_final_vertex);

            // Return arc.
            route_cost += instance.get_cost(curr, initial_and_final_vertex);

            if (route_load != routes_list[route].load) {
                errors.emplace_back("Route " + std::to_string(route) + " has a computed load of " + std::to_string(route_load) +
                                        " but the stored one is " + std::to_string(routes_list[route].load),
                                    __LINE__);
            }

            if (route_load > instance.get_vehicle_capacity()) {
                const auto message = "Route " + std::to_string(route) + " has a load of " + std::to_string(route_load) +
                                     " but the vehicle capacity is " + std::to_string(instance.get_vehicle_capacity());
                if (error_on_load_infeasible) {
                    errors.emplace_back(message, __LINE__);
                } else {
                    warnings.emplace_back(message, __LINE__);
                }
            }

            if (route_size != routes_list[route].size) {
                errors.emplace_back("Route " + std::to_string(route) + " has a computed size of " + std::to_string(route_size) +
                                        " but the stored one is " + std::to_string(routes_list[route].size),
                                    __LINE__);
            }

            total_load += route_load;
            total_cost += route_cost;
        }

        for (auto route = get_first_route(); route != Solution::dummy_route; route = get_next_route(route)) {
            if (is_missing_depot(route)) {
                if (!routes_list[route].needs_cumulative_load_update) {
                    errors.emplace_back("Route " + std::to_string(route) + " misses the depot but has cumulative load up to date.",
                                        __LINE__);
                }
            } else {
                if (!routes_list[route].needs_cumulative_load_update) {

                    std::vector<int> load_before(routes_list[route].size, 0);
                    std::vector<int> load_after(routes_list[route].size, 0);

                    auto prev = routes_list[route].first_customer;

                    int i = 0;
                    load_before[i] = instance.get_demand(prev);
                    if (customers_list[prev].load_before != load_before[i]) {
                        errors.emplace_back(
                            "Load before mismatch at customer " + std::to_string(prev) + " of route " + std::to_string(route) + ".",
                            __LINE__);
                    }
                    load_after[i] = routes_list[route].load;
                    if (customers_list[prev].load_after != load_after[i]) {
                        errors.emplace_back(
                            "Load after mismatch at customer " + std::to_string(prev) + " of route " + std::to_string(route) + ".",
                            __LINE__);
                    }
                    ++i;

                    auto curr = customers_list[prev].next;

                    while (curr != instance.get_depot()) {
                        load_before[i] = load_before[i - 1] + instance.get_demand(curr);
                        if (customers_list[curr].load_before != load_before[i]) {
                            errors.emplace_back(
                                "Load before mismatch at customer " + std::to_string(curr) + " of route " + std::to_string(route) + ".",
                                __LINE__);
                        }
                        load_after[i] = load_after[i - 1] - instance.get_demand(prev);
                        if (customers_list[curr].load_after != load_after[i]) {
                            errors.emplace_back(
                                "Load after mismatch at customer " + std::to_string(curr) + " of route " + std::to_string(route) + ".",
                                __LINE__);
                        }
                        ++i;
                        prev = curr;
                        curr = customers_list[curr].next;
                    }
                }
            }
        }

        if (number_of_routes != depot_node.num_routes) {
            errors.emplace_back("Mismatch between stored number of routes " + std::to_string(depot_node.num_routes) +
                                    " and the actual number " + std::to_string(number_of_routes),
                                __LINE__);
        }

        if (static_cast<int>(predecessor_times[instance.get_depot()].size()) != depot_node.num_routes) {
            std::sort(predecessor_times[instance.get_depot()].begin(), predecessor_times[instance.get_depot()].end());
            std::string vertices;
            for (int vertex : predecessor_times[instance.get_depot()]) {
                vertices += std::to_string(vertex) + " ";
            }
            errors.emplace_back("Depot is predecessor of " + std::to_string(predecessor_times[instance.get_depot()].size()) +
                                    " other vertices when it should be of exactly " + std::to_string(depot_node.num_routes) +
                                    ". Depot is predecessor of " + vertices,
                                __LINE__);
        }

        if (static_cast<int>(successor_times[instance.get_depot()].size()) != depot_node.num_routes) {
            std::sort(successor_times[instance.get_depot()].begin(), successor_times[instance.get_depot()].end());
            std::string vertices;
            for (int vertex : successor_times[instance.get_depot()]) {
                vertices += std::to_string(vertex) + " ";
            }
            errors.emplace_back("Depot is successor of " + std::to_string(successor_times[instance.get_depot()].size()) +
                                    " other vertices when it should be of exactly " + std::to_string(depot_node.num_routes) +
                                    ". Depot is successor of " + vertices,
                                __LINE__);
        }

        for (auto i = instance.get_customers_begin(); i < instance.get_customers_end(); i++) {
            if (predecessor_times[i].size() > 1UL) {
                std::sort(predecessor_times[i].begin(), predecessor_times[i].end());
                std::string vertices;
                for (int vertex : predecessor_times[i]) {
                    vertices += std::to_string(vertex) + " ";
                }
                errors.emplace_back("Vertex " + std::to_string(i) + " in route " + std::to_string(customers_list[i].route_ptr) +
                                        " is predecessor of " + std::to_string(predecessor_times[i].size()) +
                                        " other vertices when it should be of exactly 1. Vertex " + std::to_string(i) +
                                        " is predecessor of " + vertices,
                                    __LINE__);
            }
            if (successor_times[i].size() > 1UL) {
                std::sort(successor_times[i].begin(), successor_times[i].end());
                std::string vertices;
                for (int vertex : successor_times[i]) {
                    vertices += std::to_string(vertex) + " ";
                }
                errors.emplace_back("Vertex " + std::to_string(i) + " in route " + std::to_string(customers_list[i].route_ptr) +
                                        " is successor of " + std::to_string(successor_times[i].size()) +
                                        " other vertices  when it should be of exactly 1. Vertex " + std::to_string(i) +
                                        " is predecessor of " + vertices,
                                    __LINE__);
            }
        }

        auto customers_not_served = std::vector<int>();
        auto customers_not_served_load = 0;
        for (auto i = instance.get_customers_begin(); i < instance.get_customers_end(); i++) {
            if (!is_customer_in_solution(i)) {
                customers_not_served.push_back(i);
                customers_not_served_load += instance.get_demand(i);
            } else {
                if (routes_list[customers_list[i].route_ptr].first_customer <= instance.get_depot() ||
                    routes_list[customers_list[i].route_ptr].first_customer >= instance.get_vertices_end()) {
                    errors.emplace_back("Vertex " + std::to_string(i) + " in route " + std::to_string(customers_list[i].route_ptr) +
                                            " belongs to a route for which the first customer is " +
                                            std::to_string(routes_list[customers_list[i].route_ptr].first_customer),
                                        __LINE__);
                }
                if (routes_list[customers_list[i].route_ptr].last_customer <= instance.get_depot() ||
                    routes_list[customers_list[i].route_ptr].last_customer >= instance.get_vertices_end()) {
                    errors.emplace_back("Vertex " + std::to_string(i) + " in route " + std::to_string(customers_list[i].route_ptr) +
                                            " belongs to a route for which the last customer is " +
                                            std::to_string(routes_list[customers_list[i].route_ptr].last_customer),
                                        __LINE__);
                }
                const auto route = customers_list[i].route_ptr;
                auto found = false;
                for (auto curr = get_first_customer(route); curr != instance.get_depot(); curr = get_next_vertex(curr)) {
                    if (curr == i) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    errors.emplace_back("Vertex " + std::to_string(i) + " in route " + std::to_string(customers_list[i].route_ptr) +
                                            " cannot be found by scanning the route",
                                        __LINE__);
                }
            }
        }

        if (!customers_not_served.empty()) {

            warnings.emplace_back("There are " + std::to_string(customers_not_served.size()) + " customers not served", __LINE__);
        }

        auto instance_demand_sum = 0;
        for (int i = instance.get_customers_begin(); i < instance.get_customers_end(); ++i) {
            instance_demand_sum += instance.get_demand(i);
        }
        if (total_load + customers_not_served_load != instance_demand_sum) {
            errors.emplace_back("The load of served customers is " + std::to_string(total_load) +
                                    " but the sum of the load of all customers is " + std::to_string(instance_demand_sum),
                                __LINE__);
        }

        if (std::fabs(get_cost() - total_cost) >= 0.5) {
            errors.emplace_back("The solution has a computed cost of " + std::to_string(total_cost) + " but the stored one is " +
                                    std::to_string(get_cost()),
                                __LINE__);
        }

        if (!errors.empty() || verbose) {
            std::cout << "== BEGIN OF SOLUTION FEASIBILITY CHECK REPORT ==\n";
        }

        if (!errors.empty()) {
            if (errors.size() == 1) {
                std::cout << "There is 1 error\n";
            } else {
                std::cout << "There are " << errors.size() << " errors\n";
            }
            for (const auto &entry : errors) {
                const auto message = entry.first;
                const auto line = entry.second;
                std::cout << "+ LINE " << line << " + " << message << "\n";
            }
        }

        if (!errors.empty() || verbose) {
            if (warnings.size() == 1) {
                std::cout << "There is 1 warning\n";
            } else {
                std::cout << "There are " << warnings.size() << " warnings\n";
            }
            for (const auto &entry : warnings) {
                const auto message = entry.first;
                const auto line = entry.second;
                std::cout << "+ LINE " << line << " + " << message << "\n";
            }
        }

        if (!errors.empty() || verbose) {
            std::cout << "== END OF SOLUTION FEASIBILITY CHECK REPORT ==\n";
        }

        return errors.empty();
    }


}  // namespace cobra

// =====================================================================================================================
// base/KDTree.cpp
// =====================================================================================================================

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

namespace cobra {

    KDTree::KDTree(const std::vector<double>& xcoords, const std::vector<double>& ycoords) {

        assert(xcoords.size() == ycoords.size());

        std::array<double, 2> lobound = {std::numeric_limits<double>::max(), std::numeric_limits<double>::max()};
        std::array<double, 2> hibound = {std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest()};

        for (int i = 0; i < static_cast<int>(xcoords.size()); ++i) {
            lobound[0] = std::min(lobound[0], xcoords[i]);
            lobound[1] = std::min(lobound[1], ycoords[i]);
            hibound[0] = std::max(hibound[0], xcoords[i]);
            hibound[1] = std::max(hibound[1], ycoords[i]);
            nodes.emplace_back(i, xcoords[i], ycoords[i]);
        }

        root = BuildTree(0, 0, nodes.size(), lobound, hibound);
    }

    KDTree::~KDTree() {
        delete root;
    }

    KDTree::Point::Point(int index, double x, double y) : index(index), coords({x, y}) { }

    KDTree::Node::Node() = default;
    KDTree::Node::~Node() {
        delete left;
        delete right;
    }

    KDTree::HeapNode::HeapNode(int point_index, double distance) : point_index(point_index), distance(distance) { }

    bool KDTree::HeapNodeComparator::operator()(const KDTree::HeapNode& a, const KDTree::HeapNode& b) const {
        return a.distance < b.distance;
    }

    KDTree::Node* KDTree::BuildTree(int depth, int begin, int end, const std::array<double, 2>& lobound,
                                    const std::array<double, 2>& hibound) {

        const int dimension = depth % 2;

        KDTree::Node* node = new KDTree::Node();
        node->cutdim = dimension;
        node->left = nullptr;
        node->right = nullptr;
        node->lobound = lobound;
        node->hibound = hibound;

        if (end - begin <= 1) {
            node->point_index = begin;
        } else {
            int median = (begin + end) / 2;
            std::nth_element(nodes.begin() + begin, nodes.begin() + median, nodes.begin() + end,
                             [dimension](const Point& a, const Point& b) { return a.coords[dimension] < b.coords[dimension]; });
            node->point_index = median;

            const int cutval = nodes[median].coords[dimension];

            if (median - begin > 0) {
                std::array<double, 2> next_hibound = hibound;
                next_hibound[dimension] = cutval;
                node->left = BuildTree(depth + 1, begin, median, node->lobound, next_hibound);
            }

            if (end - median > 1) {
                std::array<double, 2> next_lobound = lobound;
                next_lobound[dimension] = cutval;
                node->right = BuildTree(depth + 1, median + 1, end, next_lobound, hibound);
            }
        }

        return node;
    }

    std::vector<int> KDTree::GetNearestNeighbors(double x, double y, int k) const {

        KDTreeHeap heap;

        SearchNeighbors(root, heap, {x, y}, k);

        std::vector<int> neighbors(k);

        while (!heap.empty()) {
            const HeapNode& heap_node = heap.top();
            neighbors[--k] = nodes[heap_node.point_index].index;
            heap.pop();
        }

        return neighbors;
    }

    double ComputeDistance(const std::array<double, 2>& a, const std::array<double, 2>& b) {
        return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
    }

    double ComputeCoordinateDistance(double a, double b) {
        return (a - b) * (a - b);
    }

    bool KDTree::BoundsOverlapBall(const std::array<double, 2>& point, double dist, KDTree::Node* node) const {

        double distsum = 0;

        for (int i = 0; i < static_cast<int>(point.size()); ++i) {
            if (point[i] < node->lobound[i]) {
                distsum += ComputeCoordinateDistance(point[i], node->lobound[i]);
                if (distsum > dist) return false;
            } else if (point[i] > node->hibound[i]) {
                distsum += ComputeCoordinateDistance(point[i], node->hibound[i]);
                if (distsum > dist) return false;
            }
        }

        return true;
    }

    bool KDTree::BallWithinBounds(const std::array<double, 2>& point, double dist, KDTree::Node* node) const {

        for (int i = 0; i < static_cast<int>(point.size()); ++i) {
            if (ComputeCoordinateDistance(point[i], node->lobound[i]) <= dist ||
                ComputeCoordinateDistance(point[i], node->hibound[i]) <= dist) {
                return false;
            }
        }

        return true;
    }

    bool KDTree::SearchNeighbors(KDTree::Node* node, KDTree::KDTreeHeap& heap, const std::array<double, 2>& point, int k) const {

        double currdist = ComputeDistance(point, nodes[node->point_index].coords);

        if (static_cast<int>(heap.size()) < k) {
            heap.push(HeapNode(node->point_index, currdist));
        } else if (currdist < heap.top().distance) {
            heap.pop();
            heap.push(HeapNode(node->point_index, currdist));
        }

        if (point[node->cutdim] < nodes[node->point_index].coords[node->cutdim]) {
            if (node->left) {
                if (SearchNeighbors(node->left, heap, point, k)) {
                    return true;
                }
            }
        } else {
            if (node->right) {
                if (SearchNeighbors(node->right, heap, point, k)) {
                    return true;
                }
            }
        }

        double dist = static_cast<int>(heap.size()) < k ? std::numeric_limits<double>::max() : heap.top().distance;

        if (point[node->cutdim] < nodes[node->point_index].coords[node->cutdim]) {
            if (node->right && BoundsOverlapBall(point, dist, node->right)) {
                if (SearchNeighbors(node->right, heap, point, k)) {
                    return true;
                }
            }
        } else {
            if (node->left && BoundsOverlapBall(point, dist, node->left)) {
                if (SearchNeighbors(node->left, heap, point, k)) {
                    return true;
                }
            }
        }

        if (static_cast<int>(heap.size()) == k) {
            dist = heap.top().distance;
        }

        return BallWithinBounds(point, dist, node);
    }

}  // namespace cobra

// =====================================================================================================================
// knn/GridKnn.cpp
// =====================================================================================================================

// =====================================================================================================================
// knn/GridKnn.hpp
// =====================================================================================================================
#ifndef FILO2_KNN_GRID_KNN_HPP_
#define FILO2_KNN_GRID_KNN_HPP_

#include <cstddef>
#include <vector>

namespace cobra {
namespace knn {

// A coordinate-only representation is useful to both the CPU reference and
// the CUDA comparison harness.  Vertex IDs are the zero-based positions in
// the input vector; no coordinate-based renumbering is performed.
struct Point2D {
    double x;
    double y;
};

using NeighborList = std::vector<int>;
using NeighborLists = std::vector<NeighborList>;

// Compute the effective number of neighbors.  The implementation accepts an
// int to match FILO2's existing n_nn parameter and rejects negative values.
// k == 0 is valid and produces an empty list for every query.
int EffectiveK(std::size_t point_count, int k);

// Exact CPU reference implementation.  For each input point i, the result is
// sorted by (squared distance, i first on equal distance, vertex ID).  Thus
// result[i][0] is i whenever k > 0.  The grid is an acceleration structure;
// this function has the same result as BruteForceKnn for every finite input.
NeighborLists GridKnn(const std::vector<Point2D>& points, int k);

// Convenience overload matching the coordinate storage used by Instance.
NeighborLists GridKnn(const std::vector<double>& xcoords,
                      const std::vector<double>& ycoords,
                      int k);

// O(N^2) ground truth used by the executable CPU tests and by later
// GPU-vs-CPU comparison tests.  It uses precisely the same deterministic
// ordering rule as GridKnn.
NeighborLists BruteForceKnn(const std::vector<Point2D>& points, int k);
NeighborLists BruteForceKnn(const std::vector<double>& xcoords,
                            const std::vector<double>& ycoords,
                            int k);

// Lower-case aliases make the API convenient in small external test harnesses
// while retaining the FILO2-style capitalized entry points above.
inline NeighborLists grid_knn(const std::vector<Point2D>& points, int k) {
    return GridKnn(points, k);
}

inline NeighborLists brute_force_knn(const std::vector<Point2D>& points, int k) {
    return BruteForceKnn(points, k);
}

}  // namespace knn

// Also make the two principal functions available in cobra, which is the
// namespace used by the existing FILO2 code.  The nested namespace remains
// available for callers that prefer an explicit k-NN namespace.
using knn::BruteForceKnn;
using knn::GridKnn;
using knn::NeighborList;
using knn::NeighborLists;
using knn::Point2D;

}  // namespace cobra

#endif  // FILO2_KNN_GRID_KNN_HPP_
// ---- (continuing knn/GridKnn.cpp) ------------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>

namespace cobra {
namespace knn {
namespace {

using Wide = long double;

struct Candidate {
    int index;
    Wide distance;
};

// The order is deliberately independent of the order in which grid cells
// are visited.  A query vertex wins an exact distance tie with another vertex
// (self-first), then the smaller vertex ID wins all remaining ties.
bool IsBetter(const Candidate& a, const Candidate& b, int query_index) {
    if (a.distance < b.distance) return true;
    if (b.distance < a.distance) return false;
    const bool a_is_self = a.index == query_index;
    const bool b_is_self = b.index == query_index;
    if (a_is_self != b_is_self) return a_is_self;
    return a.index < b.index;
}

struct WorseFirst {
    int query_index;

    // std::priority_queue puts the element for which Compare returns false
    // against every other element at the top.  Returning true when a is
    // better than b therefore makes top() the current worst member of the
    // bounded top-k set (the same convention as std::less for a max heap).
    bool operator()(const Candidate& a, const Candidate& b) const {
        return IsBetter(a, b, query_index);
    }
};

class CandidateHeap : public std::priority_queue<Candidate,
                                                   std::vector<Candidate>,
                                                   WorseFirst> {
    using Base = std::priority_queue<Candidate, std::vector<Candidate>, WorseFirst>;

public:
    using Base::Base;

    void exchange_storage(std::vector<Candidate>& reusable) {
        this->c.swap(reusable);
    }
};

Wide SquaredDistance(const Point2D& a, const Point2D& b) {
    const Wide dx = static_cast<Wide>(a.x) - static_cast<Wide>(b.x);
    const Wide dy = static_cast<Wide>(a.y) - static_cast<Wide>(b.y);
    return dx * dx + dy * dy;
}

void ValidatePoints(const std::vector<Point2D>& points) {
    // Neighbor IDs are part of the public API as int, matching FILO2's
    // existing KDTree output.  Refuse an input that cannot be represented.
    if (points.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("GridKnn supports at most INT_MAX points");
    }
    for (const Point2D& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            throw std::invalid_argument("GridKnn requires finite coordinates");
        }
    }
}

void ValidateCoordinateArrays(const std::vector<double>& xcoords,
                              const std::vector<double>& ycoords) {
    if (xcoords.size() != ycoords.size()) {
        throw std::invalid_argument("x and y coordinate arrays must have equal size");
    }
}

struct Bounds {
    Wide min_x = 0;
    Wide max_x = 0;
    Wide min_y = 0;
    Wide max_y = 0;
};

// Uniform-grid index and storage.  Cells are retained as vectors rather than
// sorted point ranges: this keeps duplicate coordinates and vertex IDs intact
// and makes the CPU block boundaries directly traceable in the CUDA port.
class UniformGrid {
public:
    explicit UniformGrid(const std::vector<Point2D>& points) : points_(points) {
        // [CPU-1] Grid setup/binning.  The target grid has about sqrt(N)
        // cells per axis.  The cell-size heuristic is a reasoned choice, not
        // empirically verified here — benchmark this first on FILO2's data;
        // it bounds the number of allocated cells while making a roughly
        // uniform point cloud put O(1) points in a query's early rings.
        if (points_.empty()) return;

        bounds_.min_x = bounds_.max_x = static_cast<Wide>(points_[0].x);
        bounds_.min_y = bounds_.max_y = static_cast<Wide>(points_[0].y);
        for (const Point2D& point : points_) {
            const Wide x = static_cast<Wide>(point.x);
            const Wide y = static_cast<Wide>(point.y);
            bounds_.min_x = std::min(bounds_.min_x, x);
            bounds_.max_x = std::max(bounds_.max_x, x);
            bounds_.min_y = std::min(bounds_.min_y, y);
            bounds_.max_y = std::max(bounds_.max_y, y);
        }

        const Wide span_x = bounds_.max_x - bounds_.min_x;
        const Wide span_y = bounds_.max_y - bounds_.min_y;
        const Wide span = std::max(span_x, span_y);
        const Wide root = std::sqrt(static_cast<Wide>(points_.size()));
        target_axis_ = static_cast<std::size_t>(std::ceil(root));
        if (target_axis_ == 0) target_axis_ = 1;

        // A zero-span axis gets one cell.  For a nonzero span, max-span /
        // target-axis makes the number of cells on each axis no greater than
        // target-axis (the +1 is handled by the final-cell clamp below).
        if (span > 0) {
            cell_size_ = span / static_cast<Wide>(target_axis_);
            if (!(cell_size_ > 0) || !std::isfinite(cell_size_)) {
                throw std::length_error("GridKnn could not represent grid cell size");
            }
        } else {
            cell_size_ = 1;
        }

        nx_ = AxisCellCount(span_x);
        ny_ = AxisCellCount(span_y);
        if (nx_ > std::numeric_limits<std::size_t>::max() / ny_) {
            throw std::length_error("GridKnn grid cell count overflows size_t");
        }
        const std::size_t total_cells = nx_ * ny_;
        if (total_cells > std::numeric_limits<std::size_t>::max() - 1) {
            throw std::length_error("GridKnn grid cell count overflows size_t");
        }
        offsets_.assign(total_cells + 1, 0);
        std::vector<std::size_t> cell_ids(points_.size());
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const std::size_t cx = CellX(points_[i].x);
            const std::size_t cy = CellY(points_[i].y);
            const std::size_t cell = FlatIndex(cx, cy);
            cell_ids[i] = cell;
            ++offsets_[cell + 1];
        }
        for (std::size_t cell = 1; cell < offsets_.size(); ++cell) {
            offsets_[cell] += offsets_[cell - 1];
        }
        point_ids_.resize(points_.size());
        std::vector<std::size_t> write_positions(offsets_.begin(), offsets_.end() - 1);
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const std::size_t cell = cell_ids[i];
            point_ids_[write_positions[cell]++] = static_cast<int>(i);
        }
    }

    std::size_t max_ring(std::size_t cx, std::size_t cy) const {
        if (nx_ == 0 || ny_ == 0) return 0;
        return std::max(std::max(cx, nx_ - 1 - cx),
                        std::max(cy, ny_ - 1 - cy));
    }

    std::size_t nx() const { return nx_; }
    std::size_t ny() const { return ny_; }
    const Bounds& bounds() const { return bounds_; }
    Wide cell_size() const { return cell_size_; }

    std::size_t cell_begin(std::size_t cx, std::size_t cy) const {
        return offsets_[FlatIndex(cx, cy)];
    }

    std::size_t cell_end(std::size_t cx, std::size_t cy) const {
        return offsets_[FlatIndex(cx, cy) + 1];
    }

    int point_id(std::size_t position) const {
        return point_ids_[position];
    }

    std::size_t CellX(double x) const {
        return CellCoordinate(static_cast<Wide>(x), bounds_.min_x, nx_);
    }

    std::size_t CellY(double y) const {
        return CellCoordinate(static_cast<Wide>(y), bounds_.min_y, ny_);
    }

    // Visit each cell in one Chebyshev ring exactly once.  The callback gets
    // only in-range cells, so an edge query naturally has fewer cells in a
    // ring without any special cases in the caller.
    template <typename Callback>
    bool ForEachRing(std::size_t cx, std::size_t cy, std::size_t radius,
                     Callback&& callback) const {
        if (nx_ == 0 || ny_ == 0) return false;

        const std::int64_t center_x = static_cast<std::int64_t>(cx);
        const std::int64_t center_y = static_cast<std::int64_t>(cy);
        const std::int64_t r = static_cast<std::int64_t>(radius);
        bool visited = false;

        auto visit = [&](std::int64_t x, std::int64_t y) {
            if (x < 0 || y < 0 || x >= static_cast<std::int64_t>(nx_) ||
                y >= static_cast<std::int64_t>(ny_)) {
                return;
            }
            visited = true;
            callback(static_cast<std::size_t>(x), static_cast<std::size_t>(y));
        };

        if (radius == 0) {
            visit(center_x, center_y);
            return visited;
        }

        // Top and bottom edges.
        for (std::int64_t x = center_x - r; x <= center_x + r; ++x) {
            visit(x, center_y - r);
            visit(x, center_y + r);
        }
        // Left and right edges, excluding corners already visited above.
        for (std::int64_t y = center_y - r + 1; y <= center_y + r - 1; ++y) {
            visit(center_x - r, y);
            visit(center_x + r, y);
        }
        return visited;
    }

    // Distance from a point to the closed bounding box of a cell.  Every
    // point assigned to that cell is in this box, so this is a safe lower
    // bound for the exact point distance.
    Wide CellLowerBoundSquared(const Point2D& query,
                               std::size_t cx, std::size_t cy) const {
        const Wide x0 = bounds_.min_x + static_cast<Wide>(cx) * cell_size_;
        const Wide y0 = bounds_.min_y + static_cast<Wide>(cy) * cell_size_;
        const Wide x1 = (cx + 1 >= nx_) ? bounds_.max_x
                                        : bounds_.min_x + static_cast<Wide>(cx + 1) * cell_size_;
        const Wide y1 = (cy + 1 >= ny_) ? bounds_.max_y
                                        : bounds_.min_y + static_cast<Wide>(cy + 1) * cell_size_;

        const Wide qx = static_cast<Wide>(query.x);
        const Wide qy = static_cast<Wide>(query.y);
        Wide dx = 0;
        Wide dy = 0;
        if (qx < x0) dx = x0 - qx;
        else if (qx > x1) dx = qx - x1;
        if (qy < y0) dy = y0 - qy;
        else if (qy > y1) dy = qy - y1;
        // Keep the bound conservative across the rounded cell-boundary
        // arithmetic. Equality must remain searchable because the final
        // vertex-ID tie-break is part of the exact result.
        return std::nextafter(dx * dx + dy * dy, static_cast<Wide>(0));
    }

private:
    std::size_t AxisCellCount(Wide span) const {
        if (!(span > 0)) return 1;
        // Floating-point roundoff at max-span can produce target-axis + 1.
        // Clamp to preserve the allocation bound and let CellCoordinate clamp
        // the endpoint into the final cell.
        const Wide ratio = span / cell_size_;
        const Wide raw = std::floor(ratio) + 1;
        std::size_t result = raw >= static_cast<Wide>(target_axis_)
                                 ? target_axis_
                                 : static_cast<std::size_t>(raw);
        return std::max<std::size_t>(1, result);
    }

    std::size_t CellCoordinate(Wide coordinate, Wide minimum,
                               std::size_t axis_count) const {
        if (axis_count <= 1 || cell_size_ <= 0) return 0;
        const Wide raw = (coordinate - minimum) / cell_size_;
        if (!(raw > 0)) return 0;
        if (raw >= static_cast<Wide>(axis_count)) return axis_count - 1;
        const std::size_t result = static_cast<std::size_t>(raw);
        return std::min(result, axis_count - 1);
    }

    std::size_t FlatIndex(std::size_t cx, std::size_t cy) const {
        return cy * nx_ + cx;
    }

    const std::vector<Point2D>& points_;
    Bounds bounds_;
    Wide cell_size_ = 1;
    std::size_t target_axis_ = 0;
    std::size_t nx_ = 0;
    std::size_t ny_ = 0;
    std::vector<int> point_ids_;
    std::vector<std::size_t> offsets_;
};

NeighborLists MakeCoordinatePoints(const std::vector<double>& xcoords,
                                   const std::vector<double>& ycoords,
                                   int k,
                                   bool grid) {
    ValidateCoordinateArrays(xcoords, ycoords);
    std::vector<Point2D> points;
    points.reserve(xcoords.size());
    for (std::size_t i = 0; i < xcoords.size(); ++i) {
        points.push_back({xcoords[i], ycoords[i]});
    }
    return grid ? GridKnn(points, k) : BruteForceKnn(points, k);
}

}  // namespace

int EffectiveK(std::size_t point_count, int k) {
    if (k < 0) throw std::invalid_argument("k must be non-negative");
    if (point_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("GridKnn supports at most INT_MAX points");
    }
    return std::min(k, static_cast<int>(point_count));
}

NeighborLists BruteForceKnn(const std::vector<Point2D>& points, int k) {
    ValidatePoints(points);
    const int effective_k = EffectiveK(points.size(), k);
    NeighborLists result(points.size());
    if (effective_k == 0) return result;

    for (std::size_t query = 0; query < points.size(); ++query) {
        std::vector<Candidate> candidates;
        candidates.reserve(points.size());
        for (std::size_t candidate = 0; candidate < points.size(); ++candidate) {
            candidates.push_back({static_cast<int>(candidate),
                                  SquaredDistance(points[query], points[candidate])});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [query](const Candidate& a, const Candidate& b) {
                      return IsBetter(a, b, static_cast<int>(query));
                  });
        result[query].reserve(static_cast<std::size_t>(effective_k));
        for (int rank = 0; rank < effective_k; ++rank) {
            result[query].push_back(candidates[static_cast<std::size_t>(rank)].index);
        }
    }
    return result;
}

NeighborLists BruteForceKnn(const std::vector<double>& xcoords,
                            const std::vector<double>& ycoords, int k) {
    return MakeCoordinatePoints(xcoords, ycoords, k, false);
}

NeighborLists GridKnn(const std::vector<Point2D>& points, int k) {
    ValidatePoints(points);
    const int effective_k = EffectiveK(points.size(), k);
    NeighborLists result(points.size());
    if (effective_k == 0 || points.empty()) return result;

    UniformGrid grid(points);
    // Queries are independent, but each bounded heap has the same maximum
    // size. Exchange one reusable backing vector instead of allocating and
    // freeing a k-sized heap buffer for every point in the fallback path.
    std::vector<Candidate> reusable_heap_storage;
    reusable_heap_storage.reserve(static_cast<std::size_t>(effective_k));
    std::vector<Candidate> ordered;
    ordered.reserve(static_cast<std::size_t>(effective_k));

    for (std::size_t query_index = 0; query_index < points.size(); ++query_index) {
        // [CPU-2] Query/top-k initialization.  The heap is bounded throughout
        // the search; once full, top() is the exact current worst candidate.
        const int query_id = static_cast<int>(query_index);
        CandidateHeap heap(WorseFirst{query_id});
        heap.exchange_storage(reusable_heap_storage);
        const std::size_t query_cx = grid.CellX(points[query_index].x);
        const std::size_t query_cy = grid.CellY(points[query_index].y);
        const std::size_t final_ring = grid.max_ring(query_cx, query_cy);

        std::size_t radius = 0;
        for (;;) {
            // [CPU-3] Ring enumeration.  Every point is visited exactly once
            // because every nonempty cell has one Chebyshev ring number.
            grid.ForEachRing(query_cx, query_cy, radius,
                             [&](std::size_t cx, std::size_t cy) {
                                 for (std::size_t position = grid.cell_begin(cx, cy);
                                      position < grid.cell_end(cx, cy); ++position) {
                                     const int candidate_id = grid.point_id(position);
                                     // [CPU-4] Bounded candidate update.
                                     const Candidate candidate{
                                         candidate_id,
                                         SquaredDistance(points[query_index],
                                                         points[static_cast<std::size_t>(candidate_id)])};
                                     if (heap.size() < static_cast<std::size_t>(effective_k)) {
                                         heap.push(candidate);
                                     } else if (IsBetter(candidate, heap.top(), query_id)) {
                                         heap.pop();
                                         heap.push(candidate);
                                     }
                                 }
                             });

            // [CPU-5] Exact lower-bound stop.  If another ring exists, the
            // nearest possible point in all unsearched cells is attained by
            // one of the next-ring cell bounding boxes: moving farther in
            // either grid axis cannot decrease its point-to-box distance.
            // Strict inequality is required; equality remains searchable so
            // vertex-ID tie ordering cannot be lost.  If there is no next
            // ring, every cell has been enumerated and termination is exact.
            if (radius >= final_ring) break;  // explicit all-cells termination

            const std::size_t next_radius = radius + 1;
            Wide lower_bound = std::numeric_limits<Wide>::infinity();
            grid.ForEachRing(query_cx, query_cy, next_radius,
                             [&](std::size_t cx, std::size_t cy) {
                                 lower_bound = std::min(
                                     lower_bound,
                                     grid.CellLowerBoundSquared(points[query_index], cx, cy));
                             });

            if (heap.size() == static_cast<std::size_t>(effective_k) &&
                heap.top().distance < lower_bound) {
                break;
            }
            radius = next_radius;
        }

        // [CPU-6] Ordered output.  priority_queue order is intentionally not
        // exposed: sorting establishes the same deterministic order as the
        // brute-force reference regardless of ring/cell insertion order.
        ordered.clear();
        ordered.reserve(heap.size());
        while (!heap.empty()) {
            ordered.push_back(heap.top());
            heap.pop();
        }
        std::sort(ordered.begin(), ordered.end(),
                  [query_id](const Candidate& a, const Candidate& b) {
                      return IsBetter(a, b, query_id);
                  });
        result[query_index].reserve(ordered.size());
        for (const Candidate& candidate : ordered) {
            result[query_index].push_back(candidate.index);
        }

        // The heap is empty after the drain; return its capacity to the
        // reusable vector before the next query constructs its comparator.
        heap.exchange_storage(reusable_heap_storage);
    }
    return result;
}

NeighborLists GridKnn(const std::vector<double>& xcoords,
                      const std::vector<double>& ycoords, int k) {
    return MakeCoordinatePoints(xcoords, ycoords, k, true);
}

}  // namespace knn
}  // namespace cobra

// =====================================================================================================================
// knn/GroupKnnBackend.cpp
// =====================================================================================================================

#include <cstdlib>

#ifdef FILO2_USE_CUDA


// =====================================================================================================================
// cuda/CudaGroupKnn.hpp
// =====================================================================================================================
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

    private:
        struct Impl;
        std::unique_ptr<Impl> impl;
    };

}  // namespace filo2_cuda

#endif
// ---- (continuing knn/GroupKnnBackend.cpp) ----------------------------------------------------------------------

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

// =====================================================================================================================
// cuda/CudaGridKnn.cu
// =====================================================================================================================

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace filo2_cuda {
namespace {

constexpr int kThreadsPerBlock = 256;

struct HostGrid {
    double min_x = 0.0;
    double min_y = 0.0;
    double cell_size = 1.0;
    int nx = 1;
    int ny = 1;
    std::vector<int> point_ids;
    std::vector<int> offsets;
};

struct BuildResult {
    bool ok = false;
    std::string message;
    HostGrid grid;
};

std::string cuda_error(const char* operation, cudaError_t error) {
    std::ostringstream stream;
    stream << operation << " failed: " << cudaGetErrorString(error) << " ("
           << static_cast<int>(error) << ")";
    return stream.str();
}

bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t* result) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return false;
    *result = a * b;
    return true;
}

bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t* result) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) return false;
    *result = a + b;
    return true;
}

bool parse_memory_ceiling_from_env(std::uint64_t default_value, std::uint64_t* value,
                                   std::string* error) {
    *value = default_value;
    const char* env = std::getenv("FILO2_CUDA_MEMORY_CEILING_MB");
    if (env == nullptr || *env == '\0') return true;

    errno = 0;
    char* end = nullptr;
    const unsigned long long mb = std::strtoull(env, &end, 10);
    if (errno == ERANGE || end == env || *end != '\0' ||
        mb > std::numeric_limits<std::uint64_t>::max() / (1024ULL * 1024ULL)) {
        *error = "FILO2_CUDA_MEMORY_CEILING_MB must be an unsigned integer MiB value";
        return false;
    }
    *value = static_cast<std::uint64_t>(mb) * 1024ULL * 1024ULL;
    return true;
}

BuildResult build_host_grid(const std::vector<double>& xs, const std::vector<double>& ys,
                            const CudaGridKnnOptions& options) {
    BuildResult result;
    HostGrid& grid = result.grid;
    const std::size_t n = xs.size();
    if (n == 0) {
        result.message = "N must be positive";
        return result;
    }
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        result.message = "N exceeds the 32-bit index range used by the CUDA grid";
        return result;
    }

    // [CPU-1] Validate and summarize the input point set.  The CUDA path
    // deliberately rejects non-finite coordinates before allocating device
    // memory; otherwise floor(), cell IDs, and distance ordering are undefined.
    double max_x = std::numeric_limits<double>::lowest();
    double max_y = std::numeric_limits<double>::lowest();
    grid.min_x = std::numeric_limits<double>::max();
    grid.min_y = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
            result.message = "coordinates must be finite";
            return result;
        }
        grid.min_x = std::min(grid.min_x, xs[i]);
        grid.min_y = std::min(grid.min_y, ys[i]);
        max_x = std::max(max_x, xs[i]);
        max_y = std::max(max_y, ys[i]);
    }
    const double range_x = max_x - grid.min_x;
    const double range_y = max_y - grid.min_y;
    if (!std::isfinite(range_x) || !std::isfinite(range_y)) {
        result.message = "coordinate range overflows double";
        return result;
    }
    // The device stores squared Euclidean distances in double.  Refuse a
    // span that could make dx*dx + dy*dy overflow to infinity and silently
    // corrupt the ordering; the caller can then use FILO2's CPU fallback.
    const double safe_span = std::sqrt(std::numeric_limits<double>::max() / 2.0);
    if (range_x > safe_span || range_y > safe_span) {
        result.message = "coordinate span is too large for finite CUDA squared distances";
        return result;
    }

    // [CPU-1] Choose a uniform grid. A small, explicit target occupancy keeps
    // large-k queries from walking thousands of mostly empty rings while
    // preserving the exact ring/lower-bound proof in the device kernel. A
    // caller can supply a fixed positive cell_size for controlled experiments.
    if (options.cell_size < 0.0 || !std::isfinite(options.cell_size) ||
        (options.cell_size == 0.0 &&
         (options.target_cell_occupancy <= 0.0 || !std::isfinite(options.target_cell_occupancy)))) {
        result.message = "cell_size must be finite and non-negative and target occupancy must be positive";
        return result;
    }
    if (options.cell_size > 0.0) {
        grid.cell_size = options.cell_size;
    } else {
        const double target_cells =
            std::max(1.0, static_cast<double>(n) / options.target_cell_occupancy);
        const double heuristic = std::max(range_x, range_y) /
                                 std::sqrt(target_cells);
        grid.cell_size = heuristic;
    }
    if (!(grid.cell_size > 0.0) || !std::isfinite(grid.cell_size)) grid.cell_size = 1.0;

    auto axis_cells = [&](double range, int* axis, const char* axis_name) -> bool {
        if (range == 0.0) {
            *axis = 1;
            return true;
        }
        const double count = std::ceil(range / grid.cell_size);
        if (!std::isfinite(count) || count < 1.0 ||
            count > static_cast<double>(std::numeric_limits<int>::max())) {
            result.message = std::string(axis_name) + " cell count is outside the supported range";
            return false;
        }
        *axis = static_cast<int>(count);
        return true;
    };
    if (!axis_cells(range_x, &grid.nx, "x") || !axis_cells(range_y, &grid.ny, "y")) return result;

    std::uint64_t cells = 0;
    if (!checked_mul_u64(static_cast<std::uint64_t>(grid.nx),
                         static_cast<std::uint64_t>(grid.ny), &cells) ||
        cells == 0 || cells > static_cast<std::uint64_t>(std::numeric_limits<int>::max() - 1)) {
        result.message = "uniform grid has too many cells for compact 32-bit offsets";
        return result;
    }

    // Compute each cell ID once and reuse it for counting and scatter.  The
    // transient int array is only N elements (and is released before the
    // device phase); avoiding a second pair of floating-point division/floor
    // operations is worthwhile during million-point preprocessing while the
    // counting layout still removes the old O(N log N) point sort.
    auto to_axis = [&](double coordinate, double origin, int extent) -> int {
        const double ratio = (coordinate - origin) / grid.cell_size;
        // Clamp before converting to an integer.  This keeps an unexpected
        // finite/overflowed ratio or NaN from reaching an out-of-range
        // floating-to-integer conversion.
        if (!(ratio > 0.0)) return 0;
        if (ratio >= static_cast<double>(extent)) return extent - 1;
        return static_cast<int>(std::floor(ratio));
    };
    const auto cell_for_point = [&](std::size_t point) -> int {
        const int ix = to_axis(xs[point], grid.min_x, grid.nx);
        const int iy = to_axis(ys[point], grid.min_y, grid.ny);
        // `cells <= INT_MAX - 1` was checked above, so this product and sum
        // are bounded before the int arithmetic and cannot wrap.
        return iy * grid.nx + ix;
    };

    std::vector<int> cell_ids(n);
    grid.point_ids.resize(n);
    grid.offsets.assign(static_cast<std::size_t>(cells) + 1, 0);
    for (std::size_t point = 0; point < n; ++point) {
        const int cell = cell_for_point(point);
        if (cell < 0) {
            result.message = "cell index overflow";
            return result;
        }
        cell_ids[point] = cell;
        ++grid.offsets[static_cast<std::size_t>(cell) + 1];
    }
    for (std::size_t cell = 1; cell < grid.offsets.size(); ++cell) {
        grid.offsets[cell] += grid.offsets[cell - 1];
    }
    std::vector<int> write_positions(grid.offsets.begin(), grid.offsets.end() - 1);
    // Points are visited in increasing ID order, so each CSR cell is stable
    // without a comparison sort. This makes equal-distance ties deterministic
    // and matches the original (cell ID, point ID) ordering.
    for (std::size_t point = 0; point < n; ++point) {
        const int cell = cell_ids[point];
        grid.point_ids[static_cast<std::size_t>(write_positions[static_cast<std::size_t>(cell)]++)] =
            static_cast<int>(point);
    }
    result.ok = true;
    return result;
}

__device__ __forceinline__ bool better_candidate(int candidate_id, double candidate_distance,
                                                   int current_id, double current_distance,
                                                   int query_id) {
    // Match the CPU reference's lexicographic order exactly: distance is the
    // primary key, then the query itself wins an exact tie, then the smaller
    // vertex ID wins.  The self-distance is normally zero, but keeping the
    // tie condition explicit also preserves the ordering if a future metric
    // or finite-distance guard changes that assumption.
    if (candidate_distance < current_distance) return true;
    if (candidate_distance > current_distance) return false;
    if (candidate_id == query_id && current_id != query_id) return true;
    if (candidate_id != query_id && current_id == query_id) return false;
    return candidate_id < current_id;
}

// The bounded heap is a max heap under the exact inverse of the neighbor
// ordering: its root is the current worst retained candidate. This changes
// each accepted candidate from a potentially k-element global-memory shift
// into O(log k) swaps while keeping the same distance/self/ID tie rule.
__device__ __forceinline__ void heap_sift_down(int* ids, double* distances, int count,
                                                int index, int query_id) {
    for (;;) {
        const long long left_ll = static_cast<long long>(index) * 2LL + 1LL;
        if (left_ll >= count) break;
        const int left = static_cast<int>(left_ll);
        int worst_child = left;
        const int right = left + 1;
        if (right < count &&
            better_candidate(ids[left], distances[left], ids[right], distances[right], query_id)) {
            // The left child is better, so the right child is worse and must
            // be selected to preserve the max-heap invariant.
            worst_child = right;
        }
        if (!better_candidate(ids[index], distances[index], ids[worst_child],
                              distances[worst_child], query_id)) {
            break;
        }
        const int id = ids[index];
        ids[index] = ids[worst_child];
        ids[worst_child] = id;
        const double distance = distances[index];
        distances[index] = distances[worst_child];
        distances[worst_child] = distance;
        index = worst_child;
    }
}

__device__ __forceinline__ void heapify(int* ids, double* distances, int count, int query_id) {
    // The first k candidates are appended without ordering; one bottom-up
    // pass builds the bounded heap in O(k), avoiding O(k log k) sift-ups for
    // every query before the heap is full.
    for (int index = (count >> 1) - 1; index >= 0; --index) {
        heap_sift_down(ids, distances, count, index, query_id);
    }
}

__device__ __forceinline__ void insert_candidate(int* ids, double* distances, int* count, int k,
                                                  int candidate_id, double candidate_distance,
                                                  int query_id) {
    if (*count < k) {
        const int position = *count;
        ids[position] = candidate_id;
        distances[position] = candidate_distance;
        ++(*count);
        if (*count == k) heapify(ids, distances, *count, query_id);
    } else if (better_candidate(candidate_id, candidate_distance, ids[0], distances[0], query_id)) {
        ids[0] = candidate_id;
        distances[0] = candidate_distance;
        heap_sift_down(ids, distances, *count, 0, query_id);
    }
}

__device__ __forceinline__ void heap_sort_best_first(int* ids, double* distances, int count,
                                                      int query_id) {
    // Root is worst, so moving it to the end on each pass produces the exact
    // best-to-worst ordering expected by the host neighbor lists.
    for (int end = count - 1; end > 0; --end) {
        const int id = ids[0];
        ids[0] = ids[end];
        ids[end] = id;
        const double distance = distances[0];
        distances[0] = distances[end];
        distances[end] = distance;
        heap_sift_down(ids, distances, end, 0, query_id);
    }
}

__device__ __forceinline__ double point_distance(double qx, double qy, double px, double py) {
    const double dx = qx - px;
    const double dy = qy - py;
    return dx * dx + dy * dy;
}

__device__ __forceinline__ double outside_lower_bound(double qx, double qy,
                                                       int qix, int qiy, int radius,
                                                       int nx, int ny, double min_x,
                                                       double min_y, double cell_size) {
    // Do +/- radius arithmetic in 64 bits before clamping.  A deliberately
    // very fine one-dimensional grid can make qix + radius overflow int.
    const long long qix_ll = qix;
    const long long qiy_ll = qiy;
    const long long radius_ll = radius;
    const int low_x = qix_ll - radius_ll > 0 ? static_cast<int>(qix_ll - radius_ll) : 0;
    const int high_x = qix_ll + radius_ll < static_cast<long long>(nx - 1)
                           ? static_cast<int>(qix_ll + radius_ll) : nx - 1;
    const int low_y = qiy_ll - radius_ll > 0 ? static_cast<int>(qiy_ll - radius_ll) : 0;
    const int high_y = qiy_ll + radius_ll < static_cast<long long>(ny - 1)
                           ? static_cast<int>(qiy_ll + radius_ll) : ny - 1;
    double lower = CUDART_INF;
    if (low_x > 0) {
        const double delta = qx - (min_x + static_cast<double>(low_x) * cell_size);
        lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
    }
    if (high_x < nx - 1) {
        const double delta = min_x + static_cast<double>(high_x + 1) * cell_size - qx;
        lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
    }
    if (low_y > 0) {
        const double delta = qy - (min_y + static_cast<double>(low_y) * cell_size);
        lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
    }
    if (high_y < ny - 1) {
        const double delta = min_y + static_cast<double>(high_y + 1) * cell_size - qy;
        lower = fmin(lower, delta > 0.0 ? delta * delta : 0.0);
    }
    // Make the floating-point box bound conservative by one representable
    // step.  This preserves the CPU reference's "strictly closer" proof even
    // when a boundary multiplication rounds upward on the device.
    return nextafter(lower, 0.0);
}

__device__ __forceinline__ void scan_grid_cell(
        int ix, int iy, int nx, const int* __restrict__ offsets, const int* __restrict__ point_ids,
        const double* __restrict__ xs, const double* __restrict__ ys, double qx, double qy, int query,
        int k, int* __restrict__ best_ids, double* __restrict__ best_distances, int* count, double* worst_distance) {
    const int cell = iy * nx + ix;
    const int start = offsets[cell];
    const int end = offsets[cell + 1];
    for (int position = start; position < end; ++position) {
        const int point = point_ids[position];
        const double distance = point_distance(qx, qy, xs[point], ys[point]);
        // Bounded max-heap optimization: if heap is full and distance is worse than worst in heap, skip immediately
        if (*count == k && distance > *worst_distance) continue;
        insert_candidate(best_ids, best_distances, count, k, point, distance, query);
        if (*count == k) *worst_distance = best_distances[0];
    }
}

__global__ void grid_knn_kernel(const double* __restrict__ xs, const double* __restrict__ ys, const int* __restrict__ point_ids,
                                const int* __restrict__ offsets, int nx, int ny, double min_x,
                                double min_y, double cell_size, int n, int k,
                                int query_offset, int query_count, int* __restrict__ scratch_ids,
                                double* __restrict__ scratch_distances) {
    const int local_query = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_query >= query_count) return;
    const int query = query_offset + local_query;
    const double qx = xs[query];
    const double qy = ys[query];
    // [CPU-2] Query/top-k initialization.  The bounded scratch row is the
    // device equivalent of the CPU reference's empty max heap.
    const double inv_cell_size = 1.0 / cell_size;
    const double raw_qix = floor((qx - min_x) * inv_cell_size);
    const double raw_qiy = floor((qy - min_y) * inv_cell_size);
    const int qix = !(raw_qix > 0.0) ? 0
                                    : (raw_qix >= static_cast<double>(nx)
                                           ? nx - 1
                                           : static_cast<int>(raw_qix));
    const int qiy = !(raw_qiy > 0.0) ? 0
                                    : (raw_qiy >= static_cast<double>(ny)
                                           ? ny - 1
                                           : static_cast<int>(raw_qiy));

    int* best_ids = scratch_ids + static_cast<std::size_t>(local_query) * k;
    double* best_distances = scratch_distances + static_cast<std::size_t>(local_query) * k;
    int count = 0;
    double worst_distance = CUDART_INF;

    // [CPU-3] Expand the query cell ring by ring.  Each ring visits exactly
    // the newly exposed boundary cells, so no point is examined twice.
    int max_ring = qix > nx - 1 - qix ? qix : nx - 1 - qix;
    const int y_ring = qiy > ny - 1 - qiy ? qiy : ny - 1 - qiy;
    if (y_ring > max_ring) max_ring = y_ring;
    for (int radius = 0; radius <= max_ring; ++radius) {
        const long long r = radius;
        const long long raw_low_x = static_cast<long long>(qix) - r;
        const long long raw_high_x = static_cast<long long>(qix) + r;
        const long long raw_low_y = static_cast<long long>(qiy) - r;
        const long long raw_high_y = static_cast<long long>(qiy) + r;
        const int first_x = raw_low_x > 0 ? static_cast<int>(raw_low_x) : 0;
        const int last_x = raw_high_x < static_cast<long long>(nx - 1)
                               ? static_cast<int>(raw_high_x) : nx - 1;
        const int first_y = raw_low_y + 1 > 0 ? static_cast<int>(raw_low_y + 1) : 0;
        const int last_y = raw_high_y - 1 < static_cast<long long>(ny - 1)
                               ? static_cast<int>(raw_high_y - 1) : ny - 1;

        // Use the raw (unclamped) ring edges to decide whether an edge is in
        // range.  Clamping the edges first would revisit boundary cells on
        // every later ring for a query near the grid boundary, inserting the
        // same point ID more than once.  This is the device counterpart of
        // UniformGrid::ForEachRing in [CPU-3].
        if (raw_low_y >= 0 && raw_low_y < ny) {
            for (int ix = first_x; ix <= last_x; ++ix) {
                scan_grid_cell(ix, static_cast<int>(raw_low_y), nx, offsets, point_ids,
                               xs, ys, qx, qy, query, k, best_ids, best_distances, &count, &worst_distance);
            }
        }
        if (raw_high_y >= 0 && raw_high_y < ny && raw_high_y != raw_low_y) {
            for (int ix = first_x; ix <= last_x; ++ix) {
                scan_grid_cell(ix, static_cast<int>(raw_high_y), nx, offsets, point_ids,
                               xs, ys, qx, qy, query, k, best_ids, best_distances, &count, &worst_distance);
            }
        }
        if (raw_low_x >= 0 && raw_low_x < nx) {
            for (int iy = first_y; iy <= last_y; ++iy) {
                scan_grid_cell(static_cast<int>(raw_low_x), iy, nx, offsets, point_ids,
                               xs, ys, qx, qy, query, k, best_ids, best_distances, &count, &worst_distance);
            }
        }
        if (raw_high_x >= 0 && raw_high_x < nx && raw_high_x != raw_low_x) {
            for (int iy = first_y; iy <= last_y; ++iy) {
                scan_grid_cell(static_cast<int>(raw_high_x), iy, nx, offsets, point_ids,
                               xs, ys, qx, qy, query, k, best_ids, best_distances, &count, &worst_distance);
            }
        }
        if (count == k) {
            const double lower = outside_lower_bound(qx, qy, qix, qiy, radius,
                                                     nx, ny, min_x, min_y, cell_size);
            // [CPU-5] Strict inequality is intentional: equal-distance unsearched
            // points can win the ID tie-break, so they must still be visited.
            if (worst_distance < lower) break;
        }
    }

    // A valid grid visits every point and therefore reaches k candidates, but
    // keep the helper exact even if a future pruning/validation change leaves
    // a short row: the append-only prefix must be heapified before sorting.
    if (count > 1 && count < k) heapify(best_ids, best_distances, count, query);
    heap_sort_best_first(best_ids, best_distances, count, query);

    // [CPU-6] Emit the bounded list into the batch scratch row.  The host
    // copies only IDs for this batch and immediately reuses the same storage.
    for (int position = 0; position < k; ++position) {
        if (position >= count) {
            best_ids[position] = -1;
        }
    }
    (void)n;
}

bool as_size_t(std::uint64_t bytes, std::size_t* result) {
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) return false;
    *result = static_cast<std::size_t>(bytes);
    return true;
}

CudaGridKnnResult make_result(CudaGridKnnStatus status, std::string message) {
    CudaGridKnnResult result;
    result.status = status;
    result.message = std::move(message);
    return result;
}

}  // namespace

CudaGridKnnResult compute_cuda_grid_knn(const std::vector<double>& xs,
                                        const std::vector<double>& ys,
                                        int k,
                                        std::vector<std::vector<int>>& out,
                                        const CudaGridKnnOptions& options) {
    // [CPU-1] Match the reference input contract before querying the device.
    if (xs.size() != ys.size()) {
        return make_result(CudaGridKnnStatus::Error, "x and y coordinate arrays have different sizes");
    }
    if (xs.empty()) return make_result(CudaGridKnnStatus::Error, "N must be positive");
    if (k <= 0) return make_result(CudaGridKnnStatus::Error, "k must be positive");
    const std::size_t n_size = xs.size();
    const std::uint64_t effective_k = static_cast<std::uint64_t>(
        std::min<std::size_t>(static_cast<std::size_t>(k), n_size));
    if (effective_k == 0 || n_size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return make_result(CudaGridKnnStatus::Error, "N/k are outside the supported range");
    }

    int device_count = 0;
    const cudaError_t count_error = cudaGetDeviceCount(&device_count);
    if (count_error == cudaErrorNoDevice || count_error == cudaErrorInsufficientDriver ||
        (count_error == cudaSuccess && device_count == 0)) {
        return make_result(CudaGridKnnStatus::NoDevice, "no CUDA device is available; use the CPU kd-tree path");
    }
    if (count_error != cudaSuccess) return make_result(CudaGridKnnStatus::Error,
                                                        cuda_error("cudaGetDeviceCount", count_error));

    // [CPU-1] Build all host grid metadata before entering the CUDA
    // allocation section.  The sorted compact representation is shared by
    // every query batch.
    BuildResult built;
    try {
        built = build_host_grid(xs, ys, options);
    } catch (const std::bad_alloc&) {
        return make_result(CudaGridKnnStatus::Error, "host compact-grid allocation failed");
    } catch (const std::length_error& error) {
        return make_result(CudaGridKnnStatus::Error,
                           std::string("host compact-grid allocation is too large: ") + error.what());
    }
    if (!built.ok) return make_result(CudaGridKnnStatus::Error, built.message);
    HostGrid& grid = built.grid;
    const std::uint64_t cells = static_cast<std::uint64_t>(grid.nx) *
                                static_cast<std::uint64_t>(grid.ny);

    std::uint64_t ceiling = 0;
    std::string parse_error;
    if (!parse_memory_ceiling_from_env(options.memory_ceiling_bytes, &ceiling, &parse_error)) {
        return make_result(CudaGridKnnStatus::Error, parse_error);
    }
    // The CUDA API uses size_t for these values.  Keep that ABI-facing type
    // at the call boundary, then move into the checked uint64 ledger.
    std::size_t free_size = 0;
    std::size_t total_device_size = 0;
    const cudaError_t info_error = cudaMemGetInfo(&free_size, &total_device_size);
    if (info_error != cudaSuccess) return make_result(CudaGridKnnStatus::Error,
                                                       cuda_error("cudaMemGetInfo", info_error));
    const std::uint64_t free_bytes = static_cast<std::uint64_t>(free_size);
    (void)total_device_size;

    // No cudaMalloc occurs above this point.  The ledger includes every
    // allocation made below: x/y coordinates, point IDs, offsets, and both
    // per-query scratch arrays.  Explicit reserve is removed after applying
    // min(configured ceiling, cudaMemGetInfo free bytes).
    const std::uint64_t available_before_reserve = std::min(ceiling, free_bytes);
    if (options.memory_reserve_bytes >= available_before_reserve) {
        return make_result(CudaGridKnnStatus::Error,
                           "CUDA memory ceiling/free memory is smaller than the configured reserve");
    }
    const std::uint64_t available = available_before_reserve - options.memory_reserve_bytes;
    const std::uint64_t n = static_cast<std::uint64_t>(n_size);
    // One thread per query uses global [id,distance] scratch rows.  This maps
    // the CPU bounded-list steps directly and avoids a warp-wide merge plus
    // shared memory proportional to k; that traceability is why it was chosen
    // over a warp-cooperative top-k here.
    const std::uint64_t batch = max_cuda_batch_for_budget(
        n, effective_k, cells, available, options.max_batch_queries);
    if (batch == 0) {
        return make_result(CudaGridKnnStatus::Error,
                           "CUDA memory budget cannot fit static grid storage plus one query scratch row");
    }
    const CudaMemoryPlan plan = make_cuda_memory_plan(n, effective_k, cells, batch);
    if (!plan.ok || plan.total_bytes > available) {
        return make_result(CudaGridKnnStatus::Error,
                           plan.error == nullptr ? "internal CUDA memory ledger failure" : plan.error);
    }

    std::size_t coordinates_bytes = 0;
    std::size_t ids_bytes = 0;
    std::size_t offsets_bytes = 0;
    std::size_t scratch_ids_bytes = 0;
    std::size_t scratch_dist_bytes = 0;
    if (!as_size_t(plan.coordinates_bytes, &coordinates_bytes) ||
        !as_size_t(plan.point_ids_bytes, &ids_bytes) ||
        !as_size_t(plan.offsets_bytes, &offsets_bytes) ||
        !as_size_t(plan.scratch_ids_bytes, &scratch_ids_bytes) ||
        !as_size_t(plan.scratch_dist_bytes, &scratch_dist_bytes)) {
        return make_result(CudaGridKnnStatus::Error, "CUDA allocation size does not fit size_t");
    }

    // The output is intentionally allocated on the host one row at a time in
    // semantic terms, while device scratch remains only batch*k.  FILO2's
    // final neighbor list necessarily has N*k host entries; no N*k device
    // output allocation is made here.
    try {
        // Resize in place so a caller that reuses `out` retains row capacity;
        // constructing one temporary row and copying it N times adds an
        // avoidable allocation/copy pass at million-customer scale.
        out.resize(n_size);
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n_size); ++i) {
            out[i].resize(static_cast<std::size_t>(effective_k));
        }
    } catch (const std::bad_alloc&) {
        return make_result(CudaGridKnnStatus::Error, "host neighbor-list output allocation failed");
    } catch (const std::length_error&) {
        return make_result(CudaGridKnnStatus::Error, "host neighbor-list output size is too large");
    }

    double* d_coordinates = nullptr;
    double* d_x = nullptr;
    double* d_y = nullptr;
    int* d_point_ids = nullptr;
    int* d_offsets = nullptr;
    int* d_scratch_ids = nullptr;
    double* d_scratch_distances = nullptr;
    int* pinned_batch_ids = nullptr;
    int* pinned_next_batch_ids = nullptr;
    std::vector<int> fallback_batch_ids;
    auto release = [&]() {
        if (pinned_next_batch_ids != nullptr) cudaFreeHost(pinned_next_batch_ids);
        if (pinned_batch_ids != nullptr) cudaFreeHost(pinned_batch_ids);
        if (d_scratch_distances != nullptr) cudaFree(d_scratch_distances);
        if (d_scratch_ids != nullptr) cudaFree(d_scratch_ids);
        if (d_offsets != nullptr) cudaFree(d_offsets);
        if (d_point_ids != nullptr) cudaFree(d_point_ids);
        if (d_coordinates != nullptr) cudaFree(d_coordinates);
    };
    auto allocate = [&](void** pointer, std::size_t bytes, const char* name) -> CudaGridKnnResult {
        const cudaError_t error = cudaMalloc(pointer, bytes);
        if (error != cudaSuccess) {
            release();
            return make_result(CudaGridKnnStatus::Error, cuda_error(name, error));
        }
        return make_result(CudaGridKnnStatus::Success, "");
    };

    // Allocation order matches the ledger above.  This is the first actual
    // device allocation in the function.
    CudaGridKnnResult allocation_result = allocate(reinterpret_cast<void**>(&d_coordinates),
                                                    coordinates_bytes, "cudaMalloc(coordinates)");
    if (!allocation_result.succeeded()) return allocation_result;
    d_x = d_coordinates;
    d_y = d_coordinates + n_size;
    allocation_result = allocate(reinterpret_cast<void**>(&d_point_ids), ids_bytes,
                                 "cudaMalloc(d_point_ids)");
    if (!allocation_result.succeeded()) return allocation_result;
    allocation_result = allocate(reinterpret_cast<void**>(&d_offsets), offsets_bytes,
                                 "cudaMalloc(d_offsets)");
    if (!allocation_result.succeeded()) return allocation_result;
    allocation_result = allocate(reinterpret_cast<void**>(&d_scratch_ids), scratch_ids_bytes,
                                 "cudaMalloc(d_scratch_ids)");
    if (!allocation_result.succeeded()) return allocation_result;
    allocation_result = allocate(reinterpret_cast<void**>(&d_scratch_distances), scratch_dist_bytes,
                                 "cudaMalloc(d_scratch_distances)");
    if (!allocation_result.succeeded()) return allocation_result;

    auto copy_to_device = [&](void* destination, const void* source, std::size_t bytes,
                              const char* name) -> CudaGridKnnResult {
        const cudaError_t error = cudaMemcpy(destination, source, bytes, cudaMemcpyHostToDevice);
        if (error != cudaSuccess) {
            release();
            return make_result(CudaGridKnnStatus::Error, cuda_error(name, error));
        }
        return make_result(CudaGridKnnStatus::Success, "");
    };
    // The source coordinate arrays remain alive for the duration of this
    // call; avoid a second host-side x/y copy in HostGrid.
    const std::size_t coordinate_row_bytes = coordinates_bytes / 2;
    allocation_result = copy_to_device(d_x, xs.data(), coordinate_row_bytes, "cudaMemcpy(x)");
    if (!allocation_result.succeeded()) return allocation_result;
    allocation_result = copy_to_device(d_y, ys.data(), coordinate_row_bytes, "cudaMemcpy(y)");
    if (!allocation_result.succeeded()) return allocation_result;
    allocation_result = copy_to_device(d_point_ids, grid.point_ids.data(), ids_bytes,
                                       "cudaMemcpy(point_ids)");
    if (!allocation_result.succeeded()) return allocation_result;
    allocation_result = copy_to_device(d_offsets, grid.offsets.data(), offsets_bytes,
                                       "cudaMemcpy(offsets)");
    if (!allocation_result.succeeded()) return allocation_result;

    const std::size_t max_batch_ids = static_cast<std::size_t>(batch) * static_cast<std::size_t>(effective_k);
    if (cudaMallocHost(&pinned_batch_ids, max_batch_ids * sizeof(int)) != cudaSuccess) {
        pinned_batch_ids = nullptr;
        try {
            fallback_batch_ids.resize(max_batch_ids);
        } catch (...) {
            release();
            return make_result(CudaGridKnnStatus::Error, "host batch output allocation failed");
        }
    }
    // With two pinned buffers, the GPU can produce the next batch while the
    // CPU scatters the completed batch into its final neighbor rows. A second
    // allocation is optional: the existing synchronous path remains usable
    // when pinned host memory is scarce.
    if (pinned_batch_ids != nullptr && n > batch &&
        cudaMallocHost(&pinned_next_batch_ids, max_batch_ids * sizeof(int)) != cudaSuccess) {
        pinned_next_batch_ids = nullptr;
    }
    const bool pipelined = pinned_next_batch_ids != nullptr;
    auto scatter_batch = [&](std::uint64_t query_offset, std::uint64_t query_count,
                             const int* source_batch) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static)
#endif
        for (std::int64_t local = 0; local < static_cast<std::int64_t>(query_count); ++local) {
            const std::size_t query = static_cast<std::size_t>(query_offset) + static_cast<std::size_t>(local);
            const int* source = source_batch +
                                static_cast<std::size_t>(local) * static_cast<std::size_t>(effective_k);
            std::copy_n(source, static_cast<std::size_t>(effective_k), out[query].data());
        }
    };
    std::uint64_t previous_offset = 0;
    std::uint64_t previous_count = 0;
    const int* previous_batch = nullptr;
    bool use_next_buffer = false;

    for (std::uint64_t query_offset = 0; query_offset < n; query_offset += batch) {
        const std::uint64_t query_count_u64 = std::min(batch, n - query_offset);
        const int query_offset_i = static_cast<int>(query_offset);
        const int query_count = static_cast<int>(query_count_u64);
        // Avoid query_count + (block_size - 1) overflow for a caller that
        // supplies a very large batch cap near INT_MAX.
        const int blocks = query_count / kThreadsPerBlock +
                           (query_count % kThreadsPerBlock != 0 ? 1 : 0);
        grid_knn_kernel<<<blocks, kThreadsPerBlock>>>(
            d_x, d_y, d_point_ids, d_offsets, grid.nx, grid.ny, grid.min_x, grid.min_y,
            grid.cell_size, static_cast<int>(n), static_cast<int>(effective_k), query_offset_i,
            query_count, d_scratch_ids, d_scratch_distances);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) {
            release();
            return make_result(CudaGridKnnStatus::Error, cuda_error("grid_knn_kernel launch", error));
        }
        const std::size_t copied_ids = static_cast<std::size_t>(query_count_u64) *
                                       static_cast<std::size_t>(effective_k);
        int* dest_batch = pinned_batch_ids == nullptr ? fallback_batch_ids.data() :
                          (use_next_buffer ? pinned_next_batch_ids : pinned_batch_ids);
        if (pipelined) {
            error = cudaMemcpyAsync(dest_batch, d_scratch_ids,
                                    copied_ids * sizeof(int), cudaMemcpyDeviceToHost);
        } else {
            error = cudaMemcpy(dest_batch, d_scratch_ids,
                               copied_ids * sizeof(int), cudaMemcpyDeviceToHost);
        }
        if (error != cudaSuccess) {
            release();
            return make_result(CudaGridKnnStatus::Error, cuda_error("cudaMemcpy(batch IDs)", error));
        }
        if (pipelined) {
            // The previous transfer was synchronized at the end of the last
            // iteration. Its host buffer is safe to read while this kernel
            // and D2H transfer run in the default CUDA stream.
            if (previous_batch != nullptr) {
                scatter_batch(previous_offset, previous_count, previous_batch);
            }
            error = cudaStreamSynchronize(nullptr);
            if (error != cudaSuccess) {
                release();
                return make_result(CudaGridKnnStatus::Error, cuda_error("cudaStreamSynchronize(batch)", error));
            }
            previous_offset = query_offset;
            previous_count = query_count_u64;
            previous_batch = dest_batch;
            use_next_buffer = !use_next_buffer;
        } else {
            scatter_batch(query_offset, query_count_u64, dest_batch);
        }
    }
    if (pipelined) scatter_batch(previous_offset, previous_count, previous_batch);
    release();
    std::ostringstream message;
    message << "CUDA grid k-NN succeeded (N=" << n << ", k=" << effective_k
            << ", cells=" << cells << ", batch=" << batch << ", device bytes="
            << plan.total_bytes << ")";
    return make_result(CudaGridKnnStatus::Success, message.str());
}

}  // namespace filo2_cuda

// =====================================================================================================================
// cuda/CudaGroupKnn.cu
// =====================================================================================================================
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

    const int* GroupKnnEngine::query(const std::vector<int>& group, int k, int always, std::string* message) {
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

        // 6. Download into pinned memory.
        const std::size_t out_count = static_cast<std::size_t>(n) * k;
        if (out_count > m.c_hout) {
            cudaFreeHost(m.h_out);
            m.h_out = nullptr;
            m.c_hout = 0;
            if ((e = cudaMallocHost(reinterpret_cast<void**>(&m.h_out), out_count * sizeof(int))) != cudaSuccess) {
                return fail("cudaMallocHost(out)");
            }
            m.c_hout = out_count;
        }
        if ((e = cudaMemcpy(m.h_out, m.d_out, out_count * sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) {
            return fail("download(out)");
        }
        lap("download");
        return m.h_out;
    }

}  // namespace filo2_cuda

// =====================================================================================================================
// cuda/GpuSisr.cu
// =====================================================================================================================
// GPU route improvement: massively parallel SISR with local search, one warp per group of routes (see GpuSisr.hpp).
//
// Per group (packed by the host): coordinates, demands, k nearest neighbors inside the group (computed on the GPU) and
// the initial routes as a `next` array. Per warp (shared memory): the working solution as doubly linked lists through one
// sentinel node per route, route loads, positions and prefix loads, an undo journal and work lists. The scalar parts of
// an iteration are executed by all 32 lanes with identical values (warp-uniform execution); the lanes split the
// evaluation of insertion positions (one neighbor each) and of local-search moves, and the route refreshes.


#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <math_constants.h>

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

        // Returns n * K vertex ids in DEVICE memory (valid until the next query), or nullptr on failure.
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
            return d_out;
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
            d_x = d_y = d_sx = d_sy = nullptr;
            d_group = d_sgroup = d_keys = d_skeys = d_ids = d_sids = d_offsets = d_out = d_pop = nullptr;
            d_grids = nullptr;
            d_box = nullptr;
            d_temp = nullptr;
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
        std::size_t c_offsets = 0, c_out = 0, c_grids = 0, c_box = 0, c_pop = 0, c_temp = 0;
    };

}  // namespace gpu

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


namespace sisr {

    constexpr int K = gpu::kMaxK;  // neighbors per customer: lane j of the warp handles the j-th nearest neighbor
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
        long long prof[5];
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
#ifdef GPUCVRP_PROFILE  // cycles per phase of an iteration (build with -DGPUCVRP_PROFILE)
        long long prof_last = clock64();
#define PROF(i)                                  \
    do {                                         \
        const long long now_ = clock64();        \
        ts.prof[i] += now_ - prof_last;          \
        prof_last = now_;                        \
    } while (0)
#else
#define PROF(i) \
    do {        \
    } while (0)
#endif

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
            PROF(4);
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
            PROF(0);
            bool ok = W.recreate(P, removed, nrem, scratch, allow_new);
            PROF(1);
            if (ok && P.ls) {
                W.refresh_dirty(0);
                int qt = 0;
                for (int i = 0; i < nrem; ++i) W.push(removed[i], queue, qt);
                __syncwarp();
                W.local_search(queue, qt, 4 * nrem + 16);
            }
            PROF(2);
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
            PROF(3);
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

    template <typename T>
    struct Buffer {  // grow-only device buffer
        T* p = nullptr;
        std::size_t cap = 0;
        T* get(std::size_t n) {
            if (n > cap) {
                cudaFree(p);
                p = nullptr;
                if (cudaMalloc(reinterpret_cast<void**>(&p), std::max<std::size_t>(1, n) * sizeof(T)) != cudaSuccess) {
                    std::fprintf(stderr, "error: out of GPU memory (%zu bytes)\n", n * sizeof(T));
                    std::exit(1);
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
        // at most `launch_seconds`, the temperature going from t_start to t_end; returns the new routes.
        RoundResult run(const Instance& inst, gpu::Engine& knn, const Routes& routes, const std::vector<std::vector<int>>& groups,
                        int replicas, double seconds, double launch_seconds, float t_start, float t_end, const Params& P,
                        uint64_t seed, int threads) {
            const int G = static_cast<int>(groups.size());
            const int n = inst.n;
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
                const float x0 = static_cast<float>(inst.x[0]), y0 = static_cast<float>(inst.y[0]);
                auto put = [&](int node, int v) {
                    const int p = gr.off + node;
                    hx[p] = static_cast<float>(inst.x[v] - inst.x[0]);
                    hy[p] = static_cast<float>(inst.y[v] - inst.y[0]);
                    hdem[p] = v == 0 ? 0 : inst.demand[v];
                    hgid[p] = v;
                    hinit[p] = -1;
                };
                (void)x0;
                (void)y0;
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
            if (state >= (1ull << 31)) {
                std::fprintf(stderr, "error: too many task nodes\n");
                std::exit(1);
            }
            // --- upload; neighbors on the GPU --------------------------------------------------------------------------
            Data D{};
            D.x = up(bx, hx);
            D.y = up(by, hy);
            D.dem = up(bdem, hdem);
            D.init = up(binit, hinit);
            D.groups = up(bgroups, hg);
            D.tasks = up(btasks, ht);
            D.ts = up(bts, hts);
            const int* d_knn = knn.query(hgroup, K);
            if (d_knn == nullptr) {
                std::fprintf(stderr, "error: GPU k-NN failed\n");
                std::exit(1);
            }
            int* d_nbr = bnbr.get(static_cast<std::size_t>(total) * K);
            const int* d_pack = up(bpack, hpack);
            const int* d_local = up(blocal, hlocal);
            const long long items = static_cast<long long>(n) * K;
            pack_neighbors_kernel<<<static_cast<int>((items + 255) / 256), 256>>>(d_knn, d_pack, d_local, n, d_nbr);
            D.nbr = d_nbr;
            D.cur = bcur.get(state);
            D.bnxt = bbnxt.get(state);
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
            if (resident <= 0) {
                std::fprintf(stderr, "error: a group of %d nodes does not fit in shared memory\n", Nmax);
                std::exit(1);
            }
            const int waves = (T + resident - 1) / resident;
            const unsigned smem = shared_bytes(Nmax, Smax);
            const int launches = std::max(1, static_cast<int>(std::ceil(seconds / launch_seconds - 1e-9)));
            const double each = seconds / launches / waves;
            for (int k = 0; k < launches; ++k) {
                const float a = t_start * std::pow(t_end / t_start, static_cast<float>(k) / launches);
                const float b = t_start * std::pow(t_end / t_start, static_cast<float>(k + 1) / launches);
                sisr_kernel<<<T, 32, smem>>>(D, P, a, b, static_cast<long long>(each * 1e9), k == 0 ? 1 : 0);
            }
            if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
                std::fprintf(stderr, "error: GPU SISR kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                std::exit(1);
            }
            // --- read back the best copy of every group ------------------------------------------------------------------
            cudaMemcpy(hts.data(), D.ts, T * sizeof(TaskState), cudaMemcpyDeviceToHost);
            hbnxt.resize(state);
            cudaMemcpy(hbnxt.data(), D.bnxt, state * sizeof(int), cudaMemcpyDeviceToHost);
            RoundResult res;
            for (const auto& s : hts) res.iterations += s.iterations;
#ifdef GPUCVRP_PROFILE
            {
                long long tot[5] = {0, 0, 0, 0, 0};
                for (const auto& s : hts)
                    for (int i = 0; i < 5; ++i) tot[i] += s.prof[i];
                const double sum = static_cast<double>(tot[0] + tot[1] + tot[2] + tot[3] + tot[4]);
                std::printf("  profile: ruin %.1f%% recreate %.1f%% ls %.1f%% accept/undo %.1f%% other %.1f%%, %.0f cycles/iteration\n",
                            100.0 * tot[0] / sum, 100.0 * tot[1] / sum, 100.0 * tot[2] / sum, 100.0 * tot[3] / sum,
                            100.0 * tot[4] / sum, sum / std::max(1LL, res.iterations));
            }
#endif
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
            cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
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

// ----- public interface -----------------------------------------------------------------------------------------------

struct GpuSisr::Impl {
    gpu_sisr::Instance inst;
    GpuSisrSettings settings;
    gpu_sisr::gpu::Engine knn;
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
    return I.knn.init(I.inst, message);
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
