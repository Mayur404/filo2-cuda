# Builds the fastest Windows configuration of the solver:
#   1. the GPU neighbor engine filo2_cuda.dll with nvcc + MSVC (CUDA toolkit and Visual Studio required);
#   2. the solver filo2.exe with GCC (MSYS2 UCRT64), whose local-search code is about 1/3 faster than MSVC's on this
#      code base; it loads filo2_cuda.dll at run time and falls back to CPU grids if no GPU is available.
#
# Usage:  powershell -ExecutionPolicy Bypass -File build.ps1 [-CudaArch 89] [-Msys2 C:\msys64\ucrt64\bin]
# Result: build-gcc\filo2.exe and build-gcc\filo2_cuda.dll

param(
    [string]$CudaArch = "89",
    [string]$Msys2 = "C:\msys64\ucrt64\bin"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "== 1/2: CUDA engine (MSVC + nvcc)"
cmake -S . -B build-cuda -DFILO2_USE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CudaArch" -DBUILD_TESTING=ON
if ($LASTEXITCODE -ne 0) { throw "CUDA configure failed" }
cmake --build build-cuda --config Release --parallel 8 --target filo2_cuda
if ($LASTEXITCODE -ne 0) { throw "CUDA build failed" }

Write-Host "== 2/2: solver (GCC)"
$env:PATH = "$Msys2;$env:PATH"
cmake -S . -B build-gcc -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DFILO2_USE_CUDA=OFF -DBUILD_TESTING=ON
if ($LASTEXITCODE -ne 0) { throw "GCC configure failed" }
cmake --build build-gcc --parallel 8
if ($LASTEXITCODE -ne 0) { throw "GCC build failed" }

Copy-Item build-cuda\Release\filo2_cuda.dll build-gcc\ -Force
# The GCC runtime DLLs, so that filo2.exe also runs outside an MSYS2 shell.
foreach ($dll in @("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll", "libgomp-1.dll")) {
    $src = Join-Path $Msys2 $dll
    if (Test-Path $src) { Copy-Item $src build-gcc\ -Force }
}
Write-Host "Done: build-gcc\filo2.exe (+ filo2_cuda.dll)"
