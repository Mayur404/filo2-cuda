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
// Heterogeneous CoreOpt rounds (optional `RouteImprover`, the GPU SISR of cuda/GpuSisr.hpp in CUDA builds): with one
// replica per group, a random subset of the groups holding about `improver_share` of the customers is handed to the
// improver, which optimizes it concurrently with the CPU threads (which skip those groups); with replicas (small
// instances), the improver optimizes the whole solution as one more replica and the better result is kept.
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

#include "../base/Timer.hpp"
#include "../instance/Instance.hpp"
#include "../knn/GroupKnnBackend.hpp"
#include "../knn/PointGrid.hpp"
#include "../movegen/MoveGenerators.hpp"
#include "../solution/Solution.hpp"
#include "CoreOpt.hpp"
#include "bpp.hpp"
#include "routemin.hpp"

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
