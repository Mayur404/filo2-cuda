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