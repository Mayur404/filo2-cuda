#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

#include "Parameters.hpp"
#include "base/PrettyPrinter.hpp"
#include "base/Timer.hpp"
#include "base/Welford.hpp"
#include "instance/Instance.hpp"
#include "localsearch/LocalSearch.hpp"
#include "movegen/MoveGenerators.hpp"
#include "knn/GroupKnnBackend.hpp"
#include "opt/Decomposition.hpp"
#include "opt/RuinAndRecreate.hpp"
#include "opt/SimulatedAnnealing.hpp"
#include "opt/bpp.hpp"
#include "opt/routemin.hpp"
#include "solution/Solution.hpp"
#include "solution/savings.hpp"

#ifdef _OPENMP
    #include <omp.h>
#endif

#ifdef FILO2_USE_CUDA
    #include "cuda/GpuSisr.hpp"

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
    #include "Renderer.hpp"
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
