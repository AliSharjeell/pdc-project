# Person B — CUDA

`matmul.cu` implements the existing `pdc::matmul_cuda` contract: host pointers,
row-major square FP32 matrices, naive and shared-memory tiled strategies, and
8/16/32 square thread blocks. Each call returns with C on the host and reports
H2D, kernel, D2H and allocation-inclusive total milliseconds.

From the repository root on Windows:

```powershell
# Only if a CUDA compiler is not already installed:
.\src\cuda\setup-toolchain.ps1
# Only if Windows SDK headers/libraries are missing:
.\src\cuda\setup-windows-sdk.ps1
.\src\cuda\build.ps1
.\build\cuda-check.exe
.\build\cuda-timing.exe 1025 3 --input=mixed
.\src\cuda\run-experiments.ps1
```

Visual Studio C++ Build Tools with the Windows SDK are required. The build script
discovers the x64 MSVC environment. An existing toolkit can be selected using
`-Nvcc 'C:\path\to\CUDA\bin\nvcc.exe'`. Default target is RTX 3060 (`sm_86`);
pass `-Architecture sm_XX` for another compatible device.

Linux: `sh src/cuda/build.sh`, then `./build/cuda-check` and
`./build/cuda-timing 1025 3 --input=mixed`. Override `NVCC` and `CUDA_ARCH` if needed.

Read [Person B's notes](../../docs/person-b/README.md) for timing semantics,
correctness policy, recorded results, implementation explanation and C's handoff.
These tools are B's local GPU checks/experiments; C owns the shared runner,
CSV schema, plots and final report.
