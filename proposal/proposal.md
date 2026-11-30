---
title: "PDC Project Proposal: Parallel Dense Matrix Multiplication"
subtitle: "Performance Analysis of Sequential C++, OpenMP (CPU), and CUDA (GPU)"
geometry: "margin=0.68in"
fontsize: 10pt
colorlinks: true
linkcolor: NavyBlue
header-includes: |
  \usepackage{booktabs}
  \usepackage{parskip}
  \pagenumbering{gobble}
  \setlength{\parskip}{4pt}
  \usepackage{titlesec}
  \titlespacing*{\section}{0pt}{7pt}{3pt}
---

**Course:** Parallel and Distributed Computing (PDC) \hfill **Target Platform:** Intel Core i5-10400 (6C/12T) + NVIDIA RTX 3060 (12 GB)

| Role | Group Member | Primary Ownership |
| :--- | :--- | :--- |
| **Member A** | Ali Sharjeel (23K-0904) | Sequential C++ baseline, OpenMP CPU strategies (`rows`, `collapsed`, `tiled`), CPU tests |
| **Member B** | Muhammad Saim | CUDA GPU kernels (naive & shared-memory tiled), block sweeps, GPU transfer/kernel timing |
| **Member C** | Mishaal Fahim | Shared seeded inputs, element-wise verifier, unified benchmark runner, plots, final report |

## 1. Project Overview & Objectives
Dense matrix multiplication ($C = A \times B$, requiring $2N^3$ floating-point operations) is a foundational kernel in scientific computing, graphics, and machine learning. Its $O(N^3)$ computational intensity and sensitivity to memory hierarchy make it an ideal benchmark for comparing sequential execution against shared-memory CPU parallelism and massively parallel GPU execution.

**Core Research Questions:** (1) How much speedup does OpenMP achieve over sequential C++? (2) Which CPU thread count, scheduling policy, and tile size perform best? (3) Does CUDA remain faster when host–device memory transfer times are included? (4) At what matrix size $N$ does the GPU overtake the CPU? (5) How effectively does cache/shared-memory tiling improve performance as $N$ grows?

## 2. Parallel Computing Model (Hybrid: OpenMP + CUDA)
We adopt a **hybrid multi-paradigm parallel model** comparing a sequential C++ (`ijk`) reference against two parallel architectures through a single shared C++ contract (`include/matmul.hpp`):

- **OpenMP (CPU Shared-Memory Parallelism):** Parallelizes matrix multiplication across 1, 2, 4, 8, and 12 threads using three decomposition strategies (`rows` with cache-friendly `i-k-j` traversal, `collapsed` with `collapse(2)`, and cache-blocked `tiled` with tile sizes 16, 32, and 64) and three OpenMP scheduling policies (`static`, `dynamic`, `guided`). Disjoint output ownership avoids locks and race conditions.
- **CUDA (GPU SIMT Data Parallelism):** Offloads computation to the RTX 3060 using (a) a naive kernel mapping one GPU thread per output element and (b) a shared-memory tiled kernel loading $B \times B$ tiles of $A$ and $B$ into `__shared__` memory synchronized by two `__syncthreads()` barriers, evaluated across $8\times8$, $16\times16$, and $32\times32$ thread blocks. Explicit FP32 multiply-then-add (`__fmul_rn`, `__fadd_rn`) ensures strict numerical agreement with the CPU baseline.

## 3. Large Problem Size & Verification Plan
All implementations operate on contiguous row-major single-precision (`float`) square matrices of size $N \times N$ generated from a single deterministic seed (`2026`):

- **Primary Scaling Suite:** $N \in \{128, 256, 512, 1024, 2048, 4096\}$ with dense random values in $[-1, 1]$. At $N = 4096$, a single multiplication performs **137.4 billion FLOPs** and requires **192 MiB** for $A$, $B$, and $C$ alone (exceeding CPU L3 cache by $16\times$).
- **Edge & Numerical Stress Cases:** Non-divisible tile-edge dimensions ($N = 1025$ mixed, $N = 2051$ random) and scaled stress inputs (`small`: $0.01\times$, `large`: $100\times$, `mixed`: $0.01/1/100\times$) at $N = 512$.
- **Correctness Criterion:** Every output element of every parallel run is verified against the sequential baseline using $|c_{\text{par}} - c_{\text{seq}}| \le 0.001 + 0.001 \cdot |c_{\text{seq}}|$, rejecting any `NaN`/`Inf`.

## 4. Execution Plan & Evaluation Metrics
| Phase | Scope & Deliverable |
| :--- | :--- |
| **Phase 1 — CPU Baseline & OpenMP** | Define `include/matmul.hpp`; implement `matmul_sequential` and `matmul_openmp` (`rows`, `collapsed`, `tiled`); validate with unit tests against an independent `double` oracle. |
| **Phase 2 — CUDA GPU Kernels** | Implement `matmul_cuda` (naive + shared-memory tiled) with RAII resource management, non-blocking CUDA streams, and separate H2D / kernel / D2H event timings; verify on RTX 3060. |
| **Phase 3 — Unified Benchmarking** | Build single executable linking all versions with shared seeded inputs, warm-up runs, repeated sampling, automatic per-call correctness verification, and structured CSV output. |
| **Phase 4 — Analysis & Report** | Compute execution time, speedup ($T_{\text{seq}}/T_p$ and $T_1/T_p$), parallel efficiency ($S_p/p$), and throughput (GFLOPS); generate scaling/efficiency charts and deliver the final report. |
