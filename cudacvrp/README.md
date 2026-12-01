# Single-file solver

[`cudacvrp.cu`](cudacvrp.cu) is the whole solver in one CUDA translation unit (about 17,600 lines, with a table of
contents at the top). It is **generated** from the repository sources by `tools/amalgamate.py`; for the same options its
output is identical to the multi-file build. Do not edit it by hand - change the sources and regenerate it:

```powershell
python tools/amalgamate.py          # writes cudacvrp/cudacvrp.cu
```

Results of the final benchmark: [`RESULTS.md`](RESULTS.md).

## Where to read what

| Section in `cudacvrp.cu` | Content |
|---|---|
| `main.cpp` | the pipeline: construction, RouteMin, heterogeneous CoreOpt rounds |
| `opt/Decomposition.hpp` | partition into groups, parallel rounds, CPU/GPU split of every round |
| `cuda/GpuSisr.cu` | the GPU search: one warp per group, SISR + local search in shared memory |
| `cuda/CudaGroupKnn.cu` | the GPU nearest-neighbor engine (per-group grids) |
| `opt/CoreOpt.hpp`, `localsearch/`, `movegen/` | FILO2's CPU optimizer (Accorsi & Vigo) |

## Build

With CMake (CUDA build): `cmake --build build-cuda --config Release --target cudacvrp`.

Directly with nvcc (replace `sm_89` by your GPU's architecture):

```powershell
# Windows, from an "x64 Native Tools" prompt (MSVC host compiler)
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "/O2 /openmp /Zc:preprocessor" cudacvrp.cu -o cudacvrp.exe
# Linux
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler "-O3 -march=native -fopenmp" cudacvrp.cu -o cudacvrp
```

## Run

```powershell
cudacvrp.exe instances/I/Lazio.vrp --time-limit 60 --outpath results/
cudacvrp.exe instances/I/Lazio.vrp --time-limit 60 --gpu-share 0     # CPU only (ablation)
```

It writes `<instance>_seed-<seed>.vrp.sol` (routes) and `.out` (objective and seconds). `cudacvrp.exe --help` lists all
options.
