# FILO2-H: heterogeneous CPU + GPU optimization of very large CVRPs

This repository extends [FILO2](https://github.com/acco93/filo2), a state-of-the-art heuristic for the capacitated vehicle
routing problem (CVRP) with up to a million customers. FILO2 improves its solution on one CPU thread. Each of its
iterations changes only a small, localized part of the solution, so distant regions of a large instance hardly
interact. This solver exploits that on all the hardware of a workstation:

* the solution is split into compact **groups of routes** that are optimized independently and in parallel;
* the **CPU threads** run FILO2's own optimizer on large groups;
* at the same time, the **GPU** runs hundreds of small searches - one per warp, each on its own small group held in
  shared memory - on the rest of the solution;
* the GPU also computes the nearest-neighbor lists of every group.

On the largest instance (1,000,000 customers) a complete run takes one minute and gives a cheaper solution than FILO2's
published runs of about an hour. The whole solver is also available as **one self-contained CUDA file**,
[`cudacvrp/cudacvrp.cu`](cudacvrp/).

## How it works

```
instance ─► regional Clarke & Wright ─► decomposed RouteMin ─► heterogeneous improvement rounds ─► solution
             (CPU threads, GPU k-NN)      (CPU threads)          CPU: FILO2 CoreOpt on ~65% of the customers
                                                                 GPU: warp-level SISR on ~35%   (concurrently)
```

1. **Groups.** The routes are partitioned by recursive bisection of their centroids along a randomly rotated frame. The
   rotation changes in every round, so the group borders move and every part of the solution is eventually optimized
   together with its neighbors.
2. **Construction (CPU).** Clarke & Wright savings run independently in compact regions, in parallel.
3. **Route minimization (CPU).** FILO2's RouteMin runs on large groups (up to 20,000 customers) for at most 30% of the
   time. Fewer routes is what matters most on these tight-capacity instances, and freeing a route needs the spare
   capacity of many routes and a long sequential search: a job for fast CPU cores.
4. **Heterogeneous improvement rounds (CPU + GPU)**, until the time limit. Every round:
   * a random subset of the groups holding about 35% of the customers (`--gpu-share`) goes to the GPU, the rest to the
     CPU threads, which run FILO2's CoreOpt (ruin & recreate, local search with 23 operators, simulated annealing);
   * both work at the same time on disjoint groups and write their results back. A result is accepted only if it is not
     worse, so the cost never increases;
   * on small instances (fewer groups than threads) the GPU instead optimizes the whole solution as one more replica,
     and the better solution wins.

### The GPU search (`cuda/GpuSisr.cu`)

The GPU re-partitions its share into groups of about 256 customers (several hundred groups on large instances) and gives
each group to **one warp**:

* the group lives in **shared memory**: routes as doubly linked lists through one sentinel node per route, loads,
  positions and prefix loads, 16-bit node ids, an undo journal;
* every iteration is a **SISR** step (Slack Induction by String Removals, Christiaens & Vanden Berghe 2020): remove a
  few strings of customers around a random customer, re-insert them greedily with "blinks", then run a **local search**
  (relocate, swap, 2-opt\*, 2-opt) around the changes, and accept or undo by **simulated annealing**;
* **parallelism inside the warp**: lane *j* evaluates the insertion positions and the moves involving the customer's
  *j*-th nearest neighbor, and a warp-wide minimum (shuffles) picks the best. The scalar parts are executed by all 32
  lanes with identical values, so no lane ever waits for another;
* **capacity violations are allowed but penalized**, with a penalty adapted per warp (as in HGS), and some ruin steps
  remove a whole lightly loaded route. This lets the search move spare capacity between routes; only feasible
  solutions are recorded;
* the best solution of each group is checked in exact (double precision) arithmetic on the CPU before it is written
  back.

### The GPU neighbor engine (`cuda/CudaGroupKnn.cu`)

At every round, for all customers at once: *"which are my k nearest neighbors inside my current group?"* One uniform
grid is built per group on the device (cell keys, CUB radix sort, offsets by binary search), and one thread per customer
searches it with its best-k list in registers. Results are exact, including ties. The CPU optimizer's lists are queried
in the background while the CPU threads start working; the GPU search uses the rows directly in device memory.

## Results

Single-file build, `--time-limit 60`, one run per instance (seed 0). AMD Ryzen 7 7735HS (8 cores, 16 threads), NVIDIA
GeForce RTX 4070 Laptop GPU. All 40 solutions valid; every run 57.9–58.9 s (wall clock). Full tables, including the CPU-only
ablation: [`cudacvrp/RESULTS.md`](cudacvrp/RESULTS.md).

| Set | Size (customers) | Better than FILO2 short runs (mean of 10) | Better than FILO2 long runs (mean of 10) |
|---|---:|---:|---:|
| I (Italy), 20 instances | 20,000 – 1,000,000 | **20 / 20** (FILO2: 146–600 s) | **10 / 20** (1,900–8,000 s) |
| B (Belgium), 10 instances | 3,000 – 30,000 | **9 / 10** (98–153 s) | 2 / 10 (990–2,040 s) |
| X, 10 largest | 819 – 1,000 | **9 / 10** (66–104 s) | **6 / 10** (690–1,064 s) |

* **Lazio** (1,000,000 customers): 3,148.3 M in 59 s, against 3,157.8 M for FILO2's short runs (532 s) and 3,149.8 M for
  its long runs (3,938 s); 0.09% above the best known solution.
* **What the GPU adds** (same binary, `--gpu-share 0`): cheaper on 30 of 33 instances (all 20 of the I set; sign test
  p = 1.4·10⁻⁶). On Lazio: 3,152.2 M (CPU only) → 3,148.3 M.
* No solution beats a best known solution (I set: 0.08–0.69% above). FILO2's numbers are the means published by its
  authors (different machine); ours are single-seed runs.

## Repository layout

| Path | Content |
|---|---|
| `main.cpp`, `Parameters.hpp` | pipeline and command-line options |
| `opt/Decomposition.hpp` | groups, parallel rounds, CPU/GPU split |
| `cuda/GpuSisr.{hpp,cu}` | GPU search (warp-level SISR + local search) |
| `cuda/CudaGroupKnn.{hpp,cu}`, `knn/` | GPU and CPU nearest-neighbor engines |
| `opt/`, `localsearch/`, `movegen/`, `solution/`, `instance/`, `base/` | FILO2 (CoreOpt, RouteMin, operators, data structures) |
| `cudacvrp/` | generated single-file solver, results |
| `tools/` | benchmark runner, solution validator, comparisons, amalgamation |
| `tests/` | unit and end-to-end tests |
| `paper/` | paper draft |

## Build

Requirements: CMake ≥ 3.22, a C++17 compiler, optional OpenMP. For the GPU build: an NVIDIA GPU and the CUDA toolkit
(CUB ships with it).

```powershell
# GPU build (set CMAKE_CUDA_ARCHITECTURES for your GPU; 89 = RTX 40xx)
cmake -S . -B build-cuda -DFILO2_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
cmake --build build-cuda --config Release --parallel 8

# CPU-only build (any C++17 compiler)
cmake -S . -B build-cpu -DFILO2_USE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build-cpu --config Release --parallel 8
```

On Windows the executables are in `build-cuda/Release/` (`filo2.exe`, `cudacvrp.exe`). `build.ps1` additionally builds a
GCC solver that loads the GPU neighbor engine from a DLL (faster CPU code, but without the GPU search).

## Run

```powershell
# Whole run within 60 seconds of wall time: all CPU threads + GPU
.\build-cuda\Release\cudacvrp.exe instances/I/Lazio.vrp --time-limit 60 --outpath results-run/

# CPU only (ablation), and the deterministic iteration mode of the decomposed pipeline
.\build-cuda\Release\cudacvrp.exe instances/I/Lazio.vrp --time-limit 60 --gpu-share 0
.\build-cuda\Release\cudacvrp.exe instances/I/Lazio.vrp --coreopt-iterations 100000 --replicas 1
```

The run writes `<instance>_seed-<seed>.out` (objective and seconds) and `<instance>_seed-<seed>.vrp.sol` (routes).
`--help` lists all options. The most important ones:

| Option | Meaning |
|---|---|
| `--time-limit S` | wall-clock limit for the whole run |
| `--threads T` | CPU threads (default: all hardware threads) |
| `--gpu 0\|1` | GPU neighbor engine and GPU search (CUDA builds) |
| `--gpu-share F` | share of the customers optimized by the GPU in every round (default 0.35; 0 = CPU only) |
| `--gpu-temperature F` | initial temperature of the GPU search / mean arc cost (default 0.05) |
| `--routemin-share F` | share of the time limit for RouteMin (default 0.30) |
| `--seed N`, `--outpath DIR` | random seed, output directory |
| `--decomp 0\|1` | original sequential FILO2 (0) or the decomposed pipeline (1, default) |

Instance files use the CVRPLIB format (`DIMENSION`, `CAPACITY`, `NODE_COORD_SECTION`, `DEMAND_SECTION`; header lines in
any order).

## Tools and tests

```powershell
ctest --test-dir build-cuda -C Release --output-on-failure

python tools/validate_solution.py instances/I/Lazio.vrp results-run/Lazio.vrp_seed-0.vrp.sol
python tools/run_bench.py --exe build-cuda/Release/cudacvrp.exe --instances instances/I/*.vrp --seeds 0 1 2 `
       --label ours-60s --out bench/ -- --time-limit 60
python tools/compare.py bench/results.csv --short results/csvs/filo2-i.csv --long results/csvs/filo2-i-long.csv `
       --bks-dir results/i-bks
python tools/ablation.py --root bench/proper     # hybrid vs CPU only, see bench/proper.sh
```

* `point_grid_test`, `cuda_group_knn_test`: CPU and GPU neighbor engines against brute force (exact order, ties).
* `solver_test`: end-to-end runs on generated instances - determinism across thread counts, GPU on and off, the
  sequential pipeline, time limits, degenerate 1- and 3-customer instances; every solution is validated.
* The other tests cover the original global k-NN code.

## Limitations

* Time-limited runs depend on machine speed and scheduling; the iteration mode (`--coreopt-iterations`) is
  deterministic for a fixed `--replicas`, but the GPU search is only used in time-limited runs.
* The GPU search needs a group to fit in the shared memory of one warp (about 3,000 customers); if routes are longer
  than that, the GPU's share of a round is left unchanged.
* On small instances (≤ 1,000 customers) specialized solvers such as HGS-CVRP remain very strong.
* The comparison uses FILO2's published means (its own machine) and single-seed runs of ours.

## Attribution and license

Based on Luca Accorsi and Daniele Vigo, "Routing one million customers in a handful of minutes", *Computers & Operations
Research* 164 (2024) 106562 ([DOI](https://doi.org/10.1016/j.cor.2024.106562),
[original repository](https://github.com/acco93/filo2)). GPU search based on SISR: Jan Christiaens and Greet Vanden
Berghe, "Slack induction by string removals for vehicle routing problems", *Transportation Science* 54(2) (2020).
Instance sets: I by Accorsi & Vigo (2024), X by Uchoa et al. (2017), B by Arnold, Gendreau & Sörensen (2019).
Distributed under the [GNU General Public License v3.0](LICENSE).
