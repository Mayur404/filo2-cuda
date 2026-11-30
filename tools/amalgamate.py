"""Generates cudacvrp/cudacvrp.cu: the whole solver in one self-contained CUDA translation unit.

Usage: python tools/amalgamate.py [--out cudacvrp/cudacvrp.cu]

Starting from main.cpp, every project header ("..." include) is inlined once, at its first use, under a section banner.
The implementation files are appended afterwards. The multi-file sources remain the maintained version; this script
only reproduces them in one file, so the single file always matches the tested code.
"""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Translation units appended after main.cpp (their headers are inlined at first use).
IMPLEMENTATION_FILES = [
    "instance/Instance.cpp",
    "instance/Parser.cpp",
    "solution/Solution.cpp",
    "base/KDTree.cpp",
    "knn/GridKnn.cpp",
    "knn/GroupKnnBackend.cpp",
    "cuda/CudaGridKnn.cu",
    "cuda/CudaGroupKnn.cu",
    "cuda/GpuSisr.cu",
]
# Headers that are only used in builds that the single file does not support (OpenGL visualization).
SKIPPED = {"Renderer.hpp"}

INCLUDE = re.compile(r'^\s*#\s*include\s+"([^"]+)"')

HEADER = """\
// =====================================================================================================================
// cudacvrp.cu - parallel, GPU-assisted heuristic for very large Capacitated Vehicle Routing Problems (CVRP)
// =====================================================================================================================
//
// GENERATED FILE: produced by tools/amalgamate.py from the sources of this repository (one file, same code).
//
// What it does
// ------------
//   A heterogeneous CPU + GPU extension of FILO2 (Accorsi & Vigo, "Routing one million customers in a handful of
//   minutes", Computers & Operations Research 164, 2024), which is distributed under the GNU GPL v3; so is this file.
//   Every phase works on a route-based spatial decomposition: the routes are partitioned into compact groups (rotated
//   recursive bisection of route centroids, new borders every round) that are optimized independently and written back.
//
//   1. Regional Clarke & Wright (CPU threads): savings algorithm in every region, in-region neighbors from the GPU.
//   2. Decomposed RouteMin (CPU threads): FILO2's route minimization on large groups - the sequential, large-neighborhood
//      part of the search, where fast CPU cores are the right tool.
//   3. Heterogeneous improvement rounds until the time limit. In every round the groups are split between
//        - the CPU threads, which run FILO2's core optimization (ruin & recreate, local search with 23 granular
//          operators, simulated annealing) on about 65% of the customers, and
//        - the GPU (section "cuda/GpuSisr.cu"), which re-partitions its share (about 35%) into hundreds of small groups
//          and optimizes each one on its own warp, in shared memory: SISR ruin & recreate (Christiaens & Vanden Berghe,
//          Transportation Science 2020) plus a granular local search, simulated annealing, capacity violations penalized
//          adaptively. The 32 lanes of a warp evaluate the insertion positions / moves of 32 neighbors in parallel.
//      Both run at the same time on disjoint groups; small instances (few groups) use the GPU as one more replica of the
//      whole solution instead. Results are accepted only if not worse, so the cost never increases.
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
{toc}
// =====================================================================================================================

#define FILO2_USE_CUDA 1
#ifndef VERBOSE
    #define VERBOSE
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
    #define _CRT_SECURE_NO_WARNINGS
#endif

"""


def resolve(name, including_dir):
    for base in (including_dir, ROOT):
        candidate = (base / name).resolve()
        if candidate.exists():
            return candidate
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cudacvrp/cudacvrp.cu")
    args = ap.parse_args()

    visited = set()
    sections = []
    out = []

    def emit(path):
        rel = path.relative_to(ROOT).as_posix()
        visited.add(path)
        sections.append(rel)
        out.append("")
        out.append("// " + "=" * 117)
        out.append(f"// {rel}")
        out.append("// " + "=" * 117)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() == "#pragma once":
                continue
            m = INCLUDE.match(line)
            if m:
                name = m.group(1)
                if Path(name).name in SKIPPED:
                    out.append(f"// (skipped: {name})")
                    continue
                target = resolve(name, path.parent)
                if target is None:
                    raise SystemExit(f"{rel}: cannot resolve include {name}")
                if target not in visited:
                    emit(target)
                    out.append(f"// ---- (continuing {rel}) " + "-" * max(0, 93 - len(rel)))
                continue
            out.append(line)

    emit(ROOT / "main.cpp")
    for unit in IMPLEMENTATION_FILES:
        path = (ROOT / unit).resolve()
        if path not in visited:
            emit(path)

    toc = "\n".join(f"//   {i + 1:2d}. {s}" for i, s in enumerate(sections))
    text = HEADER.replace("{toc}", toc) + "\n".join(out) + "\n"
    target = ROOT / args.out
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target.relative_to(ROOT)}: {len(sections)} sections, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
