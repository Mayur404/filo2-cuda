# Single-file solvers

| File | What it is | Size |
|---|---|---|
| `cudacvrp.cu` | **The final solver** in one CUDA file: decomposed FILO2 (regional Clarke & Wright, decomposed RouteMin and CoreOpt in parallel rounds) with the GPU neighbor engine. *Generated* from the repository sources by `tools/amalgamate.py`; its output is byte-identical to the multi-file build for the same options. | ~16,000 lines |
| `sisr_cvrp.cu` | An independent, compact solver written from scratch: the same decomposition and GPU k-NN, but the improvement engine is SISR (Christiaens & Vanden Berghe 2020) with an optional granular local search. Easy to read and modify. Finds the optimum of small instances quickly (X-n101-k25 in seconds), but on Lazio (1M customers, 60 s) it is about 0.5% worse than `cudacvrp.cu` (3,168.1 M vs 3,152–3,154 M). | ~1,400 lines |

Do not edit `cudacvrp.cu` by hand. Change the sources and regenerate it:

```powershell
python tools/amalgamate.py          # writes cudacvrp/cudacvrp.cu
```

## Build

With CMake (CUDA build): `cmake --build build-cuda --config Release --target cudacvrp sisr_cvrp`.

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
sisr_cvrp.exe instances/I/Lazio.vrp --time-limit 60 --outpath results/
```

Both write `<instance>_seed-<seed>.vrp.sol` and `.out` (objective and seconds), so `tools/validate_solution.py`,
`tools/run_bench.py` and `tools/compare.py` work with either. `cudacvrp.exe --help` lists all options.
