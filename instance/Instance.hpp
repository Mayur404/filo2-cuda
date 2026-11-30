#ifndef _FILO2_INSTANCE_HPP_
#define _FILO2_INSTANCE_HPP_

#include <cassert>
#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "base/NonCopyable.hpp"
#include "InstanceData.hpp"
#include "Parser.hpp"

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