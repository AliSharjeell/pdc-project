# Dense Matrix Multiplication: A Performance Comparison of OpenMP (CPU) vs CUDA (GPU)

**Live Interactive Showcase:** **[https://pdc-matmul-showcase.vercel.app](https://pdc-matmul-showcase.vercel.app)**  
**Course:** Parallel & Distributed Computing · **Course Teacher:** Sir Zulfiqar Ali  
**Group Members:** Muhammad Saim (`23K-0708`) · Ali Sharjeel (`23K-0904`) · Mishaal Fahim (`23K-0923`)

**Goal:** multiply the same two large square matrices ($C = A \times B$, $2N^3$ FLOPs) using **sequential C++**, **OpenMP (CPU shared-memory)**, and **CUDA (GPU SIMT)**. Verify strict element-wise agreement against the sequential baseline across standard, edge, and numerical-stress workloads, then quantify execution time, speedup, parallel efficiency, throughput (GFLOPS), and CPU–GPU crossover behavior.

> Explore the live presentation site at **[pdc-matmul-showcase.vercel.app](https://pdc-matmul-showcase.vercel.app)** for the interactive matrix-size inspector, animated CPU/GPU memory & `__syncthreads()` simulator, real-ratio speed race, interactive scaling/efficiency charts, and one-click PDF downloads.

## Project Deliverables

| Deliverable | Files | Summary |
| :--- | :--- | :--- |
| **Live Interactive Showcase** | [pdc-matmul-showcase.vercel.app](https://pdc-matmul-showcase.vercel.app) · `web/` | Minimal interactive presentation site: live size inspector, memory & CUDA `__syncthreads()` simulator, speed race, and SVG benchmark explorer |
| **Project Proposal** | [proposal/PDC-Project-Proposal.pdf](proposal/PDC-Project-Proposal.pdf) | Submitted PDC project proposal (title, group members & roll numbers, OpenMP + CUDA model, sizes up to 4096, timeline) |
| **Source Code & Tests** | `include/matmul.hpp`, `src/cpu/`, `src/cuda/`, `tests/`, `benchmarks/` | Sequential C++, OpenMP (`rows`, `collapsed`, `tiled`), CUDA (`naive`, shared-memory `tiled`), 25,601+ automated checks |
| **Final Report & Figures** | [report/report.pdf](report/report.pdf) · [report/report.md](report/report.md) · `report/figures/` | Parallel design explanation, 9 figures (time, speedup, GFLOPS, thread scaling, **parallel efficiency**, schedules, tiles, CUDA blocks, GPU stages) & 5 tables |
| **Final Benchmark Data** | [results/final/benchmark.csv](results/final/benchmark.csv) · [report/figures/summary.md](report/figures/summary.md) | 510 measured rows on Intel i5-10400 + NVIDIA RTX 3060 (12 GB), **0 failures**, `max_abs_error = 0.0` |
| **Viva / Oral Defense Guide** | [docs/viva-guide.pdf](docs/viva-guide.pdf) · [docs/viva-guide.md](docs/viva-guide.md) | 60-second pitch, file walkthrough, 20 simplified Q&As, numbers cheat-sheet, and fast live-demo commands |

## Headline Results (`i5-10400 + RTX 3060`, $N = 4096$, seed `2026`)

| Implementation | Best Configuration | Mean Time | Speedup vs. Seq | Throughput | Correctness |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Sequential (C++)** | `ijk` baseline (1 thread) | 499.91 s | 1.0x | 0.275 GFLOPS | Reference |
| **OpenMP (CPU)** | `tiled / static / 12t / tile 64` | 6.85 s | **72.9x** | 20.05 GFLOPS | PASS (`0.0` err) |
| **CUDA (GPU Total)** | `tiled / 16x16` (incl. alloc + H2D + D2H) | 682.2 ms | **732.8x** | 201.47 GFLOPS | PASS (`0.0` err) |
| **CUDA (GPU Kernel)** | `tiled / 16x16` (kernel only) | 431.1 ms | **1,159.5x** | 318.79 GFLOPS | PASS (`0.0` err) |

- **Pure OpenMP thread scaling at $N=4096$ (`tiled`, tile 32, `static`):** 1t $\to$ 12t achieves **7.05x** self-speedup (**58.7%** pure thread efficiency across 6 physical cores / 12 threads; 91.0% at 4 threads).
- **CPU $\leftrightarrow$ GPU crossover:** CUDA overtakes OpenMP end-to-end between **$N = 128$** (CPU 4.1x faster) and **$N = 256$** (GPU 1.1x faster), reaching **10.0x** end-to-end faster than OpenMP at $N = 4096$.

## 1. Problem Specification & Workloads

**Input:** two square matrices $A$ and $B$, each $N \times N$ contiguous row-major `float` (`matrix[row * N + col]`).  
**Output:** one $N \times N$ matrix $C = A \times B$. Every call overwrites $C$; $A$ and $B$ remain unchanged; all three buffers are separate.

| Case | Sizes / Values | Purpose |
| :--- | :--- | :--- |
| **Quick & Unit Checks** | Sizes 1–257; identity, zeros, all-ones, signed, random, scaled | Verify exact algebra, edge bounds, overwrite semantics, invalid-input rejection |
| **Main Scaling Suite** | `128, 256, 512, 1024, 2048, 4096`; dense random in `[-1, 1]`, seed `2026` | Measure scaling; `4096` performs ~137.4B FLOPs across 192 MiB for $A/B/C$ |
| **Tile-Edge Checks** | `1025` (`mixed`), `2051` (`random`) | Verify partial edge tiles when $N$ is not divisible by tile/block size |
| **Numerical Stress** | `512`; `small` (0.01x), `large` (100x), `mixed` (0.01/1/100x) | Stress floating-point cancellation and dynamic range |

**Shared Correctness Rule:** every output element must satisfy `|actual - ref| <= 0.001 + 0.001 * |ref|` with `NaN`/`Inf` rejected. With `/fp:strict` (CPU) and explicit `__fmul_rn`/`__fadd_rn` (CUDA), all 510 final benchmark rows matched with `max_abs_error = 0.0`.

## 2. Team & Ownership

| Person | Group Member | Owns | Status & Notes |
| :--- | :--- | :--- | :--- |
| **A** | **Ali Sharjeel (`23K-0904`)** | `src/cpu/`, `tests/cpu/`, `docs/person-a/` | **Complete:** sequential `ijk`, OpenMP `rows`/`collapsed`/`tiled`, schedules & thread sweeps, 4,525 CPU checks ([notes](docs/person-a/README.md)) |
| **B** | **Muhammad Saim (`23K-0708`)** | `src/cuda/`, `docs/person-b/` | **Complete:** CUDA `naive` & shared-memory `tiled` kernels (blocks 8/16/32), separate H2D/kernel/D2H timing, 1,512 GPU checks ([notes](docs/person-b/README.md)) |
| **C** | **Mishaal Fahim (`23K-0923`)** | `benchmarks/`, `tests/shared/`, `results/`, `report/` | **Complete:** shared seeded inputs/verifier (19,564 checks), unified runner, final CSV, 9 figures, final report ([notes](docs/person-c/README.md)) |

## 3. Build, Verify & Reproduce

### CPU + OpenMP (Linux / WSL)
```sh
sh build-cpu.sh && ./build/cpu-check
sh benchmarks/build.sh && ./build/shared-check
./build/benchmark --sizes=128,256,512 --repeats=5 --cpu=focused --label=local-cpu
```

### CPU + OpenMP (Windows PowerShell with GCC/MinGW)
```powershell
.\build-cpu.ps1; .\build\cpu-check.exe
.\benchmarks\build.ps1; .\build\shared-check.exe
.\build\benchmark.exe --sizes=128,256,512 --repeats=5 --cpu=focused --label=local-cpu
```

### Unified CPU + CUDA Build & Final Benchmark (Windows RTX 3060)
```powershell
.\src\cuda\build.ps1; .\build\cuda-check.exe
.\benchmarks\build-cuda.ps1
.\benchmarks\run-final.ps1 -Label "i5-10400+RTX3060" -Exe build\benchmark-cuda.exe -Cuda
```

### Regenerate All 9 Report Figures & Summary Tables
```powershell
pip install -r benchmarks\requirements.txt
python benchmarks\plot.py --csv results\final\benchmark.csv --machine "i5-10400+RTX3060" --exclude-sizes=2051
```
