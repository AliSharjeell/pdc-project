---
title: "Dense Matrix Multiplication: A Performance Comparison of OpenMP (CPU) vs CUDA (GPU)"
subtitle: "Parallel & Distributed Computing — Final Project Report & Performance Analysis"
author: "Muhammad Saim (23K-0708) \\quad|\\quad Ali Sharjeel (23K-0904) \\quad|\\quad Mishaal Fahim (23K-0923)"
date: "Course Teacher: Sir Zulfiqar Ali"
geometry: "margin=0.8in"
fontsize: 10pt
toc: true
toc-depth: 2
colorlinks: true
linkcolor: NavyBlue
urlcolor: NavyBlue
header-includes: |
  \usepackage{booktabs}
  \setlength{\parskip}{4pt}
  \makeatletter
  \def\fps@figure{htbp}
  \makeatother
---

\newpage

# 1. Problem Statement and Goal

Dense matrix multiplication computes $C = A \times B$ for two square $N \times N$ single-precision floating-point (`float`) matrices stored in contiguous row-major order (`matrix[row * N + col]`), where:
$$C[i, j] = \sum_{k=0}^{N-1} A[i, k] \cdot B[k, j]$$

Each multiplication performs $2N^3$ floating-point operations (multiply-adds) across $3N^2$ float elements. Doubling $N$ increases arithmetic work by $8\times$ and memory footprint by $4\times$. At $N = 4096$, a single call executes **137.4 billion FLOPs** across **192 MiB** for $A$, $B$, and $C$ alone—$16\times$ larger than the test CPU's 12 MB L3 cache.

Our goal is to implement sequential C++, OpenMP (CPU shared-memory), and CUDA (GPU SIMT) versions behind one shared interface (`include/matmul.hpp`), verify strict element-wise agreement against the sequential baseline across standard, edge, and numerical stress workloads, and quantitatively evaluate execution time, speedup, parallel efficiency, throughput (GFLOPS), and CPU–GPU crossover behavior.

Every number in this report comes directly from `results/final/benchmark.csv` (**510 measured rows, 0 failures, maximum absolute error = 0.0**) and the reproducible analysis output in `report/figures/summary.md`.

# 2. Experimental Setup

| Item | Specification |
| :--- | :--- |
| **Team & Ownership** | Muhammad Saim (23K-0708): CUDA GPU; Ali Sharjeel (23K-0904): Sequential/OpenMP CPU; Mishaal Fahim (23K-0923): Shared tests, unified runner, plots & report |
| **Course & Instructor** | Parallel & Distributed Computing — Sir Zulfiqar Ali |
| **CPU / GPU** | Intel Core i5-10400 (6 physical cores / 12 hardware threads, 2.90 GHz, 12 MB L3) / NVIDIA GeForce RTX 3060 (12 GB GDDR6, `sm_86`) |
| **OS & Toolchains** | Windows 11 Pro (10.0.26200); MSVC 19.44.35207 (`/O3` via `nvcc -O3`, `/openmp:llvm`, `/fp:strict`); CUDA Toolkit 13.0.88 |
| **Shared Inputs** | Deterministic MT19937 generator (`tests/shared/inputs.hpp`), seed `2026`; dense random in $[-1, 1]$ for main scaling |
| **Problem Sizes** | Main scaling: $N \in \{128, 256, 512, 1024, 2048, 4096\}$; tile-edge: $N=1025$ (`mixed`), $N=2051$ (`random`); stress at $N=512$ (`mixed`, `small`, `large`) |
| **Correctness Rule** | Every output element checked vs. sequential: $|c_{\text{par}} - c_{\text{seq}}| \le 0.001 + 0.001 \cdot |c_{\text{seq}}|$, rejecting any `NaN`/`Inf` |
| **Timing Protocol** | 1 untimed warm-up (OpenMP/CUDA and sequential $N \le 1024$); 10 repeats at $N \le 1024$, 5 at $2048/4096$ (sequential: 3 and 1); input generation & verification excluded; standalone CPU timing uses `omp_get_wtime()`, unified runner uses `std::chrono::steady_clock`, and GPU H2D/kernel/D2H stages use `cudaEventElapsedTime` |
| **Configurations** | OpenMP: threads $\{1,2,4,8,12\}$, schedules `{static, dynamic, guided}`, tiles $\{16,32,64\}$ (75 configs at $N \le 1024$, 23 focused above); CUDA: `{naive, tiled}`, blocks $\{8\times8, 16\times16, 32\times32\}$ |

# 3. Parallel Design and Implementation

All implementations share a single contract in `include/matmul.hpp`: non-overlapping row-major `float` buffers of size $N^2$, caller-owned allocation/timing, and full overwrite of $C$ on every call.

## 3.1 Sequential Baseline (`src/cpu/sequential.cpp`)
The baseline uses the textbook `row -> col -> inner` (`i-j-k`) triple loop accumulating into a local `float sum`. Because $B$ is stored in row-major order, iterating `b[inner * width + col]` jumps by $N$ floats (`4N` bytes) on every step. Once a row of $B$ exceeds L1/L2/L3 cache capacity, nearly every load of $B$ misses cache, severely bottlenecking sequential throughput.

## 3.2 OpenMP CPU Parallelization (`src/cpu/openmp.cpp`)
OpenMP distributes work across CPU threads via `#pragma omp parallel for schedule(runtime) num_threads(threads)` after saving, applying, and restoring the runtime schedule with `omp_get_schedule` / `omp_set_schedule`.

| Strategy | Parallel Loop Decomposition | Inner Loop Order | Synchronization & Memory Behavior |
| :--- | :--- | :--- | :--- |
| **`rows`** | `#pragma omp parallel for` over `row` | `row -> inner -> col` (`i-k-j`) | Disjoint output rows per thread (no locks). Streams `B` and `C` contiguously along rows, unlocking hardware prefetching and SIMD vectorization. |
| **`collapsed`** | `#pragma omp parallel for collapse(2)` over `row, col` | `row -> col -> inner` (`i-j-k`) | Disjoint output elements per thread (no locks). Preserves strided column traversal of `B`, causing heavy cache misses at large $N$. |
| **`tiled`** | `#pragma omp parallel for collapse(2)` over output tiles `(tile_row, tile_col)` | `tile_row -> tile_col -> inner_tile -> row -> inner -> col` | Disjoint $T \times T$ output tiles per thread (no locks; inner `inner_start` loop runs sequentially per thread to prevent write races on `C`). Boundary clamping `std::min(tile_size, n - start)` handles non-divisible $N$. |

**Synchronization:** Because every strategy partitions output matrix $C$ into strictly disjoint regions owned by distinct threads, **no mutexes, critical sections, or atomic updates are needed**—only OpenMP's implicit barrier at the end of the `parallel for` region.

## 3.3 CUDA GPU Parallelization (`src/cuda/matmul.cu`)
The CUDA backend offloads multiplication to the RTX 3060 using a 2D grid of $\lceil N / B \rceil \times \lceil N / B \rceil$ blocks of $B \times B$ threads ($B \in \{8, 16, 32\}$):

- **Naive Kernel (`naive_kernel`):** Assigns one GPU thread to each output element `C[row, col]`. Threads along `threadIdx.x` access adjacent columns of `B` and `C` (coalesced global loads/stores), while threads outside `[0, N)` exit early. Every multiply-add fetches directly from global memory/L2 cache.
- **Shared-Memory Tiled Kernel (`tiled_kernel<Tile>`):** Assigns one $B \times B$ output tile to each thread block and allocates two on-chip `__shared__` arrays `tile_a[Tile][Tile]` and `tile_b[Tile][Tile]` (512 B for $8\times8$, 2,048 B for $16\times16$, 8,192 B for $32\times32$). In each phase along $k$, every thread loads one element of $A$ and one element of $B$ (zero-padded when out of bounds), waits at a first `__syncthreads()` barrier so all loads complete, accumulates $B$ multiply-adds from fast shared memory, and waits at a second `__syncthreads()` barrier so no fast warp overwrites shared memory before slower warps finish reading. Out-of-bounds threads still execute both barriers to avoid deadlock; only their final store to `C` is guarded.
- **Numerical Determinism & Timing:** Both kernels use explicit round-to-nearest FP32 operations (`__fmul_rn`, `__fadd_rn`) instead of fused multiply-add (FMA), matching MSVC `/fp:strict` on the CPU. A private non-blocking `cudaStream_t` and four `cudaEvent_t` markers measure H2D copy, kernel, and D2H copy independently, while `std::chrono::steady_clock` captures end-to-end wall time including device allocation and RAII cleanup.

## 3.4 Performance Metrics
Let $T_{\text{seq}}$ denote sequential time, $T_p$ parallel time on $p$ OpenMP threads (or GPU total/kernel time), and $T_1$ single-thread time of the *same* OpenMP strategy:

$$\text{Speedup vs. Sequential: } S_p = \frac{T_{\text{seq}}}{T_p} \qquad\qquad \text{Pure Thread Self-Speedup: } S_{\text{self}}(p) = \frac{T_1}{T_p}$$
$$\text{Baseline-Relative Efficiency: } E_{\text{base}}(p) = \frac{S_p}{p} \qquad\qquad \text{Pure Thread Efficiency: } E_{\text{pure}}(p) = \frac{S_{\text{self}}(p)}{p}$$
$$\text{Throughput (GFLOPS): } \text{GFLOPS} = \frac{2N^3}{T \times 10^9}$$

Reporting both $E_{\text{base}}(p)$ and $E_{\text{pure}}(p)$ separates algorithmic memory-order speedups (`i-k-j` / tiling vs. naive `i-j-k`) from true multi-core thread scaling.

# 4. Experimental Results

## 4.1 Scaling Across Matrix Sizes ($N = 128$ to $4096$)

![Execution time per multiplication vs. matrix size (log-log), best configuration of each version.](figures/fig01-time-vs-n.png){ width=84% }

![Speedup over the sequential baseline vs. matrix size. Best OpenMP reaches 72.9x at N=4096 (81.7x at N=2048); best CUDA reaches 732.8x total and 1,159.5x kernel-only at N=4096.](figures/fig02-speedup-vs-n.png){ width=84% }

![Throughput in GFLOPS (2N^3 / time). Sequential peaks at 2.45 GFLOPS (N=128), drops to 1.28 GFLOPS (N=1024), and plunges to 0.298 GFLOPS (N=2048) and 0.275 GFLOPS (N=4096) once the working set exceeds the 12 MB L3 cache.](figures/fig03-gflops-vs-n.png){ width=82% }

\clearpage

**Table 1.** Best configuration per matrix size (`random` input, seed `2026`). $N = 2051$ is the non-divisible tile-edge workload.

| $N$ | Sequential (ms) | Best OpenMP (ms & Speedup) | Best CUDA Total (ms & Speedup) | Best CUDA Kernel (ms & Speedup) |
| ---: | ---: | :--- | :--- | :--- |
| 128 | 1.711 | `tiled/dyn/12t/t16`: 0.160 (10.7x) | `tiled/b32`: 0.657 (2.6x) | `tiled/b16`: 0.010 (165.4x) |
| 256 | 15.980 | `tiled/dyn/12t/t32`: 1.197 (13.4x) | `tiled/b16`: 1.084 (14.7x) | `tiled/b16`: 0.074 (217.4x) |
| 512 | 204.387 | `tiled/gui/12t/t32`: 9.836 (20.8x) | `naive/b16`: 7.230 (28.3x) | `tiled/b32`: 0.962 (212.4x) |
| 1024 | 1,674.394 | `tiled/dyn/12t/t64`: 78.205 (21.4x) | `tiled/b8`: 18.436 (90.8x) | `tiled/b8`: 4.938 (339.1x) |
| 2048 | 57,605.753 | `tiled/gui/12t/t32`: 704.894 (81.7x) | `tiled/b16`: 80.412 (716.4x) | `tiled/b16`: 21.220 (2,714.7x) |
| 2051* | 47,848.721 | `tiled/dyn/12t/t32`: 745.419 (64.2x) | `naive/b8`: 125.097 (382.5x) | `naive/b16`: 61.158 (782.4x) |
| 4096 | 499,911.907 | `tiled/sta/12t/t64`: 6,853.272 (72.9x) | `tiled/b16`: 682.168 (732.8x) | `tiled/b16`: 431.129 (1,159.5x) |

\clearpage

## 4.2 OpenMP Thread Scaling and Parallel Efficiency

![OpenMP thread scaling at N=4096 (static schedule, tile 32). Left: speedup vs. sequential baseline (includes memory-order gains); Right: pure self-scaling (T_1 / T_p) of each strategy compared to linear ideal scaling.](figures/fig04-thread-scaling.png){ width=94% }

![OpenMP parallel efficiency vs. thread count at N=4096 (static schedule, tile 32). Left: pure thread efficiency (T_1 / T_p) / p relative to the 6-physical-core boundary; Right: baseline-relative efficiency (T_seq / T_p) / p.](figures/fig09-openmp-efficiency.png){ width=94% }

\clearpage

**Table 2.** OpenMP thread-scaling execution time, speedup, efficiency, and throughput at $N = 4096$ (`random`, seed `2026`, `static` schedule; sequential baseline $T_{\text{seq}} = 499.912\text{ s}$, 0.275 GFLOPS).

| Strategy | Threads ($p$) | Mean Time (s) | Speedup vs. Seq ($S_p$) | Self-Speedup ($T_1/T_p$) | Pure Efficiency ($E_{\text{pure}}$) | Baseline Eff. ($E_{\text{base}}$) | GFLOPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rows` | 1 | 43.358 | 11.53x | 1.00x | 1.00 (100.0%) | 11.53 | 3.17 |
| `rows` | 2 | 23.436 | 21.33x | 1.85x | 0.93 (92.5%) | 10.67 | 5.86 |
| `rows` | 4 | 13.592 | 36.78x | 3.19x | 0.80 (79.8%) | 9.20 | 10.11 |
| `rows` | 8 | 10.735 | 46.57x | 4.04x | 0.50 (50.5%) | 5.82 | 12.80 |
| `rows` | 12 | 8.746 | 57.16x | 4.96x | 0.41 (41.3%) | 4.76 | 15.71 |
| `tiled (32)` | 1 | 53.741 | 9.30x | 1.00x | 1.00 (100.0%) | 9.30 | 2.56 |
| `tiled (32)` | 2 | 28.080 | 17.80x | 1.91x | 0.96 (95.7%) | 8.90 | 4.89 |
| `tiled (32)` | 4 | 14.759 | 33.87x | 3.64x | 0.91 (91.0%) | 8.47 | 9.31 |
| `tiled (32)` | 8 | 8.938 | 55.93x | 6.01x | 0.75 (75.2%) | 6.99 | 15.38 |
| `tiled (32)` | 12 | 7.625 | 65.56x | 7.05x | 0.59 (58.7%) | 5.46 | 18.02 |

**Table 3.** OpenMP `tiled` (tile 32, `static` schedule) scaling and pure efficiency across large matrix sizes.

| Threads ($p$) | $N=1024$ Time (ms) | $N=1024$ $S_{\text{self}}$ / $E_{\text{pure}}$ | $N=2048$ Time (ms) | $N=2048$ $S_{\text{self}}$ / $E_{\text{pure}}$ | $N=4096$ Time (ms) | $N=4096$ $S_{\text{self}}$ / $E_{\text{pure}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 555.470 | 1.00x / 100.0% | 4,792.792 | 1.00x / 100.0% | 53,741.475 | 1.00x / 100.0% |
| 2 | 308.506 | 1.80x / 90.0% | 2,601.261 | 1.84x / 92.1% | 28,080.091 | 1.91x / 95.7% |
| 4 | 163.901 | 3.39x / 84.7% | 1,471.922 | 3.26x / 81.4% | 14,758.520 | 3.64x / 91.0% |
| 8 | 104.880 | 5.30x / 66.2% | 936.698 | 5.12x / 64.0% | 8,938.084 | 6.01x / 75.2% |
| 12 | 93.333 | 5.95x / 49.6% | 737.924 | 6.49x / 54.1% | 7,625.150 | 7.05x / 58.7% |

Larger problem sizes improve parallel efficiency at every thread count (at $p=12$, $E_{\text{pure}}$ rises from 49.6% at $N=1024$ to 54.1% at $N=2048$ and 58.7% at $N=4096$) because thread launch and barrier overhead are amortized over $O(N^3)$ work. Furthermore, `tiled` maintains markedly higher pure efficiency than `rows` (58.7% vs. 41.3% at 12 threads, $N=4096$) because cache blocking reduces shared DRAM bandwidth contention across the 6 physical cores.

\clearpage

## 4.3 OpenMP Scheduling Policies and CPU Tile Sizes

![OpenMP schedule comparison at N=4096, 12 threads (linear scale with exact ms values). Schedule choice shifts runtime by at most 14%.](figures/fig05-schedules.png){ width=76% }

![CPU tile-size comparison for the tiled OpenMP strategy (12 threads, static schedule) across matrix sizes.](figures/fig06-cpu-tile-size.png){ width=76% }

\clearpage

## 4.4 CUDA Block Size and GPU Stage Breakdown

![CUDA naive vs. shared-memory tiled performance across 8x8, 16x16, and 32x32 thread blocks at N=4096.](figures/fig07-cuda-blocks.png){ width=94% }

![Breakdown of GPU execution time (H2D copy, kernel, D2H copy, and total wall time including allocation/cleanup) for the best CUDA configuration at each size.](figures/fig08-gpu-stages.png){ width=78% }

\clearpage

**Table 4.** CUDA block-size and stage breakdown at $N = 4096$ (`random`, seed `2026`; $T_{\text{seq}} = 499,911.9\text{ ms}$).

| Strategy | Block | H2D (ms) | Kernel (ms) | D2H (ms) | Total Wall (ms) | Kernel Speedup | Total Speedup | Kernel GFLOPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cuda naive` | $8\times8$ | 150.766 | 1,202.425 | 70.357 | 1,449.737 | 415.8x | 344.8x | 114.3 |
| `cuda naive` | $16\times16$ | 148.718 | 475.741 | 73.194 | 718.953 | 1,050.8x | 695.3x | 288.9 |
| `cuda naive` | $32\times32$ | 189.538 | 606.684 | 55.974 | 894.439 | 824.0x | 558.9x | 226.5 |
| `cuda tiled` | $8\times8$ | 167.395 | 626.112 | 71.201 | 881.622 | 798.4x | 567.0x | 219.5 |
| **`cuda tiled`** | **$16\times16$** | **160.967** | **431.129** | **67.029** | **682.168** | **1,159.5x** | **732.8x** | **318.8** |
| `cuda tiled` | $32\times32$ | 167.848 | 671.728 | 77.926 | 941.038 | 744.2x | 531.2x | 204.6 |

## 4.5 Correctness, Edge-Case, and Numerical Stress Verification

**Table 5.** Summary of automated verification across all benchmark workloads and unit test suites.

| Suite / Workload | Matrix Sizes & Inputs | Configs / Checks | Max Error | Result |
| :--- | :--- | :--- | ---: | :---: |
| Final benchmark (scaling) | $N \in \{128, 256, 512, 1024, 2048, 4096\}$, `random` | 374 rows | `0.0` | **PASS** |
| Final benchmark (tile-edge) | $N=1025$ (`mixed`), $N=2051$ (`random`) | 46 rows | `0.0` | **PASS** |
| Final benchmark (stress) | $N=512$ (`mixed`, `small` $0.01\times$, `large` $100\times$) | 90 rows | `0.0` | **PASS** |
| Shared unit suite | $N \in \{1,2,7,17,33,65\}$, all 7 kinds + `double` oracle | 19,564 checks | within tol | **PASS** |
| CPU unit suite | $N \in \{1,2,17,33,65\}$, all strategies/schedules/tiles | 4,525 + 5 invalid | within tol | **PASS** |
| GPU unit suite | $N \in \{1..257\}$, 9 fixtures + `double` oracle | 1,512 + 11 invalid | within tol | **PASS** |

Because MSVC `/fp:strict` and CUDA `__fmul_rn`/`__fadd_rn` execute identical IEEE-754 single-precision rounding in identical inner-loop order, every one of the 510 benchmark rows achieved an **exact bit-for-bit match (`max_abs_error = 0.0`)** against the sequential reference.

# 5. Discussion — Answering the Five Proposal Questions

1. **How much faster is OpenMP than sequential?**
   At $N=4096$, the best OpenMP configuration (`tiled`, `static`, 12 threads, tile 64) runs in **6.853 s** vs. **499.912 s** sequential—a **72.9x** speedup (and **81.7x** at $N=2048$). Isolating the two contributing effects at $N=4096$: `rows` on a *single* thread already runs in 43.358 s (**11.53x** faster than sequential at $p=1$) solely from `i-k-j` loop reordering (contiguous access to $B$). Scaling `rows` from 1 to 12 threads adds **4.96x** (combined 57.16x), while cache tiling (`tiled` tile 32: **7.05x** self-scaling; tile 64: **6.853 s**) adds the remaining performance by lowering DRAM bandwidth pressure.

2. **Which CPU thread count, schedule, and tile size perform best?**
   **12 threads** always achieves the lowest runtime: at $N=4096$, `tiled (32)` drops from 53.74 s (1t) $\to$ 28.08 s (2t) $\to$ 14.76 s (4t) $\to$ 8.94 s (8t) $\to$ 7.63 s (12t). Twelve threads beat 8 threads by **1.17x**, showing that Intel SMT (Hyper-Threading) still helps beyond the 6 physical cores—though pure efficiency falls from 91.0% (4t) to 75.2% (8t) and 58.7% (12t) due to physical core and memory-bandwidth saturation. **Schedule differences are modest (<15%):** at $N=4096$, `rows` prefers `dynamic` (7.649 s vs. 8.746 s `static`, 8.903 s `guided`) whereas `tiled` prefers `static` (7.625 s vs. 7.815 s `dynamic`, 7.931 s `guided`) because fixed tiles already balance work evenly with minimal scheduling overhead. **Tile size scales with $N$:** tile 16 wins at $N=128$, tile 32 at $N=256$–$2048$, and tile 64 at $N=1024$ (`dynamic`) and $N=4096$ (`6.853 s`, beating tile 32 by 10% and tile 16 by 40%).

3. **Does CUDA still win when CPU$\leftrightarrow$GPU copy times are included?**
   **Yes, decisively at large $N$.** At $N=4096$, the best CUDA configuration (`tiled`, $16\times16$) finishes in **682.2 ms total** compared to **6,853.3 ms** for the best OpenMP—**10.0x faster end to end** (732.8x over sequential). Kernel execution alone takes **431.1 ms** (15.9x faster than OpenMP; 1,159.5x over sequential; 318.8 GFLOPS). Host-to-device and device-to-host transfers account for **33.4%** of wall time (161.0 ms H2D + 67.0 ms D2H), the kernel takes **63.2%**, and allocation/cleanup/synchronization takes **3.4%**. Transfers are meaningful but do not overturn the GPU's order-of-magnitude compute and memory-bandwidth advantage.

4. **At what matrix size $N$ does the GPU become faster overall?**
   Between **$N=128$ and $N=256$**. At $N=128$, OpenMP wins clearly (0.160 ms vs. 0.657 ms GPU total—GPU is 4.1x slower) because per-call `cudaMalloc`, stream/event setup, and PCIe transfers dwarf a 0.010 ms kernel. By $N=256$, CUDA total already pulls ahead (1.084 ms vs. 1.197 ms, ratio 0.91) and widens its lead monotonically: 0.74 at $N=512$, 0.24 at $N=1024$, 0.11 at $N=2048$, and 0.10 at $N=4096$.

5. **Does tiling help CPU and GPU performance, and how does it scale?**
   - **CPU:** Yes, consistently. At 12 threads (`static`), `tiled(32) / rows` runtime ratios are 0.93 ($N=128$), 0.60 ($N=256$), 0.99 ($N=512$), 0.88 ($N=1024$), 0.83 ($N=2048$), 0.83 ($N=2051$), and 0.87 ($N=4096$)—saving 13–17% at heavy sizes (and 21.6% with tile 64 at $N=4096$).
   - **GPU:** Shared-memory tiling substantially accelerates the kernel on aligned heavy sizes (`tiled / naive` at $16\times16$: **0.71** at $N=1024$, **0.45** at $N=2048$, **0.91** at $N=4096$; at $8\times8$ and $N=4096$, tiling cuts kernel time almost in half from 1,202 ms to 626 ms). However, tiling is not universally faster: at the non-divisible size $N=2051$, `tiled` ($16\times16$) is **1.53x slower** than `naive` (93.4 ms vs. 61.2 ms) because $\lceil 2051/16 \rceil = 129$ blocks introduces partially empty edge blocks that still pay both `__syncthreads()` barriers and bounds checks. At $32\times32$ ($N=4096$), higher register/shared-memory usage per block reduces SM occupancy, making $16\times16$ (256 threads/block, 2 KiB shared memory) the optimal sweet spot on RTX 3060.

**Additional Key Findings:**

- **Why `collapsed` lags:** `collapsed` reaches only 4.1–5.5x speedup at $N=512$–$1024$ (vs. 16–21x for `tiled`) because its `i-j-k` inner loop retains strided column access to $B$. It is omitted above $N=1024$ in the final protocol to avoid multi-minute runs.
- **Why baseline-relative efficiency exceeds 1.0:** Because $S_p = T_{\text{seq}}/T_p$ compares `rows`/`tiled` against the cache-unfriendly `i-j-k` baseline, `rows` starts at $E_{\text{base}}(1) = 11.53$ before any multi-threading occurs. Pure thread efficiency $E_{\text{pure}}(p) = (T_1/T_p)/p$ (Figure 5, left) stays strictly bounded by $\le 1.0$ and cleanly shows real scaling.
- **Power-of-two cache conflict misses:** $N=2051$ performs 0.4% *more* FLOPs than $N=2048$ yet runs **17% faster** sequentially (47.85 s vs. 57.61 s; 0.361 vs. 0.298 GFLOPS). Power-of-two row strides alias rows of $A$ and $B$ onto the same CPU cache sets, triggering conflict misses that odd dimensions avoid.

# 6. Limitations

- **Single-machine scope:** Final numbers apply specifically to the desktop Intel i5-10400 + NVIDIA RTX 3060 (12 GB) system running Windows 11 Pro on the High Performance power plan while idle. Earlier development runs on other machines (`docs/person-a/`) are excluded from the comparison.
- **Compiler parity:** CPU-only development builds use GCC (`-fopenmp`), whereas the unified CUDA binary uses MSVC (`/openmp:llvm /fp:strict`). Cross-version comparisons are valid only within the same binary and run.
- **Sample count & sub-millisecond variance:** 5–10 repeats (1–3 for sequential at $N \ge 2048$) yield sample means rather than formal confidence intervals; sub-millisecond runs ($N \le 256$) are sensitive to OS scheduler jitter.
- **Per-call CUDA allocation:** Because `matmul_cuda` follows a stateless host-pointer API, `total_ms` includes `cudaMalloc`, stream/event creation, and `cudaFree` on every call. Persistent pinned buffers would further reduce GPU wall time.
- **Unmeasured ranges:** The exact CPU–GPU crossover lies between $N=128$ and $N=256$ (intermediate sizes were not tested), and the optional stretch size $N=8192$ ($\approx 1.1\text{ TFLOPs}$, 768 MiB for $A/B/C$) was not run.

# 7. Conclusion

Across 510 benchmarked configurations and 25,601+ unit checks covering regular, odd tile-edge, and numerical-stress matrices, all sequential, OpenMP, and CUDA implementations produce identical results (`max_abs_error = 0.0` in the final run). On the Intel i5-10400 + RTX 3060 workstation, OpenMP achieves up to **72.9x** speedup over naive sequential C++ at $N=4096$ (combining an **11.5x** memory-layout gain with **7.05x** multi-thread scaling on 12 threads, 58.7% pure thread efficiency for `tiled`). CUDA overtakes OpenMP between $N=128$ and $N=256$ and reaches **732.8x** total speedup (**1,159.5x** kernel-only; **10.0x** faster than best OpenMP end to end) at $N=4096$ with $16\times16$ shared-memory tiling. In practice, CPU OpenMP is preferable for small matrices ($N < 256$) where GPU transfer and allocation overhead dominate, while CUDA shared-memory tiling is the clear choice for medium-to-large dense workloads ($N \ge 256$).

# 8. Reproduction

Build and run the unified CUDA + OpenMP benchmark and regenerate all figures (PowerShell, repository root):

```powershell
# 1. Build unified CPU + CUDA benchmark executable
.\benchmarks\build-cuda.ps1

# 2. Run the full measurement protocol (writes results\final\benchmark.csv)
.\benchmarks\run-final.ps1 `
    -Label "i5-10400+RTX3060" `
    -Exe build\benchmark-cuda.exe -Cuda

# 3. Regenerate all 9 figures (PNG + PDF) and summary.md
python benchmarks\plot.py `
    --csv results\final\benchmark.csv `
    --machine "i5-10400+RTX3060" `
    --exclude-sizes=2051
```

CPU-only verification (Linux/WSL or Windows with GCC):

```sh
sh build-cpu.sh && ./build/cpu-check
sh benchmarks/build.sh && ./build/shared-check
```

Passing `--exclude-sizes=2051` keeps the tile-edge workload ($N=2051$) out of the log-axis scaling curves where its tick would collide with $N=2048$; its complete measurements remain in `results/final/benchmark.csv` and Table 1.
