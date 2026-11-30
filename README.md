# FILO2-D: parallel, GPU-assisted decomposition of FILO2 for very large CVRPs

This repository extends [FILO2](https://github.com/acco93/filo2), a state-of-the-art heuristic for the capacitated vehicle
routing problem (CVRP) with up to a million customers. FILO2's improvement phase runs on one thread. Each of its
iterations changes only a small, localized part of the solution, so distant regions of a large instance interact very
little. FILO2-D exploits this. It splits the solution into compact groups of routes and optimizes all groups at once on
the CPU threads. A GPU engine computes the neighbor lists that every group needs.

The goal is a better solution in less time: on the largest instance (1,000,000 customers) a complete run, including
reading the file, fits in one minute.

The whole solver is also available as **one self-contained CUDA file**, [`cudacvrp/cudacvrp.cu`](cudacvrp/), generated
from these sources (see [Single-file solver](#single-file-solver)). The original sequential FILO2 pipeline is still
available with `--decomp 0`.

## How it works

```
instance ─► regional Clarke & Wright ─► decomposed RouteMin ─► decomposed CoreOpt (rounds) ─► solution
                 (CPU threads, GPU k-NN)     (CPU threads, GPU k-NN)    (CPU threads, GPU k-NN every round)
```

1. **Partitioning.** Groups of about `n/32` customers (2,000–20,000, at least 20 routes) are formed by recursive
   bisection of route centroids. The bisection frame is rotated by a random angle in every round, so the group
   boundaries move between rounds.
2. **Regional Clarke & Wright.** The savings algorithm runs independently and in parallel in compact regions of
   customers. Each region uses its own nearest-neighbor lists, its own sort and its own greedy merges. No global
   neighbor lists and no global sort are needed.
3. **Decomposed RouteMin.** FILO2's route-minimization heuristic runs in every group with the group's own bin-packing
   bound. With `--time-limit`, each group gets a time slice proportional to its size, and RouteMin uses at most 30% of
   the limit.
4. **Decomposed CoreOpt.** Each round runs FILO2's CoreOpt (ruin & recreate, then local search over 23 move
   operators, under simulated annealing) on every group concurrently. The annealing temperature follows one global
   schedule across rounds. FILO2's per-customer adaptive state (sparsification `gamma`, shaking intensity `omega`) is
   carried from round to round. A group's result is written back only if it is no worse, so the total cost never
   increases during CoreOpt. With `--time-limit`, every task of a round gets a *time slice* proportional to its group's
   size, and its annealing temperature follows its own elapsed time. Every task therefore ends with its round, even
   though iterations cost much more in dense cities than in the countryside. FILO2's sparsification budget is
   extrapolated from each task's measured speed, and a hard deadline ends the phase.
5. **Small instances.** When there are fewer groups than threads, every group is optimized by several independent
   replicas with different seeds, and the best replica wins at each round.

### Where the GPU is used

`cuda/CudaGroupKnn.cu` keeps the coordinates on the device for the whole run. At every round it answers, for all
customers at once, *"which are my k nearest neighbors inside my current group (plus the depot)?"*:

* only the group of every customer is uploaded (4 MB for 1M customers);
* one uniform grid is built **per group**, on the device. Real instances are strongly clustered, so one grid over the
  whole plane would overload the cells of dense cities. Cell keys are computed in a kernel, sorted with CUB radix sort,
  and cell offsets are found by binary search;
* one thread per customer walks rings of its group's grid. For k ≤ 32 the best-k list lives in registers (fully
  unrolled insertion); larger k uses local memory;
* results are exact, including ties (the CPU grid gives the same lists; see `tests/cuda_group_knn_test.cu`).

The engine produces the short neighbor lists of every sub-problem (k = 26) at each RouteMin and CoreOpt round, and the
k = 101 lists of regional Clarke & Wright. In time-limited runs the per-round query runs in the background while the CPU
threads start working. Tasks that start before its result arrives build their lists with the CPU grid, so the GPU work
costs no wall time. In iteration mode the query is synchronous, which keeps results deterministic. Without a GPU, or with
`--gpu 0`, exact CPU grids (`knn/PointGrid.hpp`) are used instead. The long (k = 1500) lists used by ruin & recreate are
built lazily on the CPU, only for the customers that an iteration actually touches.

The original global GPU k-NN (`cuda/CudaGridKnn.cu`) is still used by the sequential pipeline (`--decomp 0`).

## Results

Final benchmark of the single-file build `cudacvrp/cudacvrp.cu`: one run per instance (seed 0), `--time-limit 60`. AMD
Ryzen 7 7735HS (8 cores, 16 threads), NVIDIA GeForce RTX 4070 Laptop GPU, Windows 11. All 40 solutions were valid, and
every run finished in 58–59 s. Full per-instance tables: [`cudacvrp/RESULTS.md`](cudacvrp/RESULTS.md).

| Instance set | Size (customers) | Lower cost than FILO2 short runs (100k iterations) | Lower cost than FILO2 long runs (1M iterations) |
|---|---:|---:|---:|
| I (Italy), 20 instances | 20,000 – 1,000,000 | **19 / 20** (FILO2: 146–600 s each) | 3 / 20 (FILO2: 1,900–8,000 s each) |
| B (Belgium), 10 instances | 3,000 – 30,000 | **8 / 10** (98–153 s) | 0 / 10 (990–2,040 s) |
| X, 10 largest | 819 – 1,000 | **10 / 10** (66–104 s) | 1 / 10 (690–1,064 s) |

FILO2's numbers are the means over 10 seeds published by its authors, measured on their machine.

* Lazio (1,000,000 customers): 3,152.3 M in 58.3 s, against 3,157.8 M for FILO2's short runs (532 s) and 3,149.8 M for its
  long runs (3,938 s). The gap to the best-known solution is 0.22%.
* Better than FILO2's *long* runs in one minute: Puglia (−0.015%), Sicilia (−0.15%), Sardegna (−0.09%) and X-n957-k87
  (−0.02%).
* Losses against the short runs: Friuli-Venezia-Giulia (+0.05%), Leuven1 (+0.03%), Leuven2 (+0.17%).
* These are single-seed runs; several seeds would be needed to make statistical claims.

## Single-file solver

[`cudacvrp/cudacvrp.cu`](cudacvrp/) contains the whole solver (about 16,000 lines, 66 sections with a table of
contents). It is generated by `python tools/amalgamate.py`, and for the same options its output is byte-identical to the
multi-file build. [`cudacvrp/sisr_cvrp.cu`](cudacvrp/) is a separate, compact (about 1,400 lines) solver written from
scratch. It uses the same decomposition and GPU k-NN with a SISR improvement engine, and on the largest instances it is
about 0.5% worse. See [`cudacvrp/README.md`](cudacvrp/README.md).

```powershell
cmake --build build-cuda --config Release --target cudacvrp
.\build-cuda\Release\cudacvrp.exe instances/I/Lazio.vrp --time-limit 60
```

## Build

Requirements: CMake ≥ 3.22, a C++17 compiler, optional OpenMP. For the GPU build: an NVIDIA GPU and the CUDA toolkit
(CUB ships with it).

### Recommended on Windows: GCC solver + CUDA engine DLL

On Windows nvcc only works with MSVC, but GCC builds noticeably faster local-search code for this solver (about 1/3 more
CoreOpt iterations per second on Lazio). The CUDA engine therefore also ships as a shared library with a plain C interface
(`filo2_cuda.dll`, see `cuda/CudaGroupKnnApi.h`). A GCC-built solver loads it at run time and falls back to CPU grids
when it is missing or no GPU is available. `build.ps1` builds both parts (requires Visual Studio, the CUDA toolkit and
MSYS2 UCRT64 GCC):

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 -CudaArch 89
.\build-gcc\filo2.exe instances/I/Lazio.vrp --time-limit 60
```

The library is looked up next to the executable, or at the path in the `FILO2_CUDA_LIBRARY` environment variable. On
Linux the regular CUDA build (GCC host compiler) links the engine directly.

### Single-compiler builds

```powershell
# GPU build (set CMAKE_CUDA_ARCHITECTURES for your GPU; 89 = RTX 40xx)
cmake -S . -B build-cuda -DFILO2_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON
cmake --build build-cuda --config Release --parallel 8

# CPU-only build (any C++17 compiler; on Linux/MinGW GCC is used with -O3 -march=native)
cmake -S . -B build-cpu -DFILO2_USE_CUDA=OFF -DBUILD_TESTING=ON
cmake --build build-cpu --config Release --parallel 8
```

On Windows the executable is `build-cuda/Release/filo2.exe`; with single-configuration generators (Ninja, Makefiles)
it is `build-*/filo2`.

## Run

```powershell
# Whole run within 60 seconds of wall time, all hardware threads, GPU if available
.\build-cuda\Release\filo2.exe instances/I/Lazio.vrp --time-limit 60 --outpath results-run/

# Deterministic run with a fixed work budget (same result for any --threads when --replicas is fixed)
.\build-cuda\Release\filo2.exe instances/I/Lazio.vrp --coreopt-iterations 100000 --replicas 1

# Original sequential FILO2 pipeline
.\build-cuda\Release\filo2.exe instances/I/Lazio.vrp --decomp 0 --coreopt-iterations 100000
```

The run writes `<instance>_seed-<seed>.out` (objective and seconds) and `<instance>_seed-<seed>.vrp.sol` (routes) into
`--outpath`. `filo2 --help` lists all options. The most important ones:

| Option | Meaning |
|---|---|
| `--time-limit S` | wall-clock limit for the whole run (decomposed mode) |
| `--coreopt-iterations N` | work budget when no time limit is given (global-equivalent FILO2 iterations, default 100,000) |
| `--threads T` | worker threads (default: all hardware threads) |
| `--gpu 0\|1` | GPU neighbor engine (CUDA builds, or the `filo2_cuda` library) |
| `--replicas N` | CoreOpt replicas per sub-problem (0 = automatic: threads / sub-problems) |
| `--decomp 0\|1` | decomposed pipeline (default) or original sequential FILO2 |
| `--decomp-size N`, `--decomp-rounds N`, `--decomp-routemin N` | decomposition tuning (0 = automatic) |
| `--seed N`, `--outpath DIR` | random seed, output directory |

Instance files use the CVRPLIB format (`DIMENSION`, `CAPACITY`, `NODE_COORD_SECTION`, `DEMAND_SECTION`; header lines may
come in any order).

## Tools and tests

```powershell
ctest --test-dir build-cuda -C Release --output-on-failure

python tools/validate_solution.py instances/I/Lazio.vrp results-run/Lazio.vrp_seed-0.vrp.sol
python tools/run_bench.py --exe build-cuda/Release/cudacvrp.exe --instances instances/I/*.vrp --seeds 0 1 2 `
       --label ours-60s --out bench/ -- --time-limit 60
python tools/compare.py bench/results.csv --short results/csvs/filo2-i.csv --long results/csvs/filo2-i-long.csv `
       --bks-dir results/i-bks
```

* `point_grid_test`: the CPU grid against brute force (uniform, clustered, duplicate, collinear and lattice points;
  exact order, including ties).
* `cuda_group_knn_test`: the GPU group engine against the CPU grid (same exact lists), plus a timing figure.
* `cuda_grid_knn_test`, `cpu_grid_knn_test`, `kdtree_vs_gridknn_test`, `cuda_memory_plan_test`: the original global
  k-NN code.
* `solver_test`: end-to-end runs on generated instances. It checks determinism across thread counts, GPU on and off,
  the sequential pipeline, that `--time-limit` is respected, and degenerate 1- and 3-customer instances. Every solution
  is validated (coverage, capacity, recomputed cost).

## Limitations

* With `--time-limit`, results depend on machine speed and thread scheduling. Iteration mode (`--coreopt-iterations`)
  is deterministic for a fixed `--replicas`.
* Group boundaries restrict moves within a round. Rotating the partition every round lets routes on both sides of a
  boundary be optimized together in a later round, but a single round cannot move customers across groups.
* On small instances (a few hundred to a few thousand customers) the decomposition reduces to one sub-problem and the
  gain comes from parallel replicas only. Specialized solvers such as HGS-CVRP remain very strong there.
* The comparison above uses FILO2's own published numbers (on its own I instances, from a different machine) and one
  seed per instance.

## Attribution and license

Based on Luca Accorsi and Daniele Vigo, "Routing one million customers in a handful of minutes", *Computers & Operations
Research* 164 (2024) 106562 ([DOI](https://doi.org/10.1016/j.cor.2024.106562),
[original repository](https://github.com/acco93/filo2)). Instance sets: I by Accorsi & Vigo (2024), X by Uchoa et al.
(2017), B by Arnold, Gendreau & Sörensen (2019). Distributed under the [GNU General Public License v3.0](LICENSE).
