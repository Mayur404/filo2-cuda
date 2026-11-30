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

#include "../base/Welford.hpp"
#include "../instance/Instance.hpp"
#include "../localsearch/LocalSearch.hpp"
#include "../movegen/MoveGenerators.hpp"
#include "../solution/Solution.hpp"
#include "RuinAndRecreate.hpp"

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
