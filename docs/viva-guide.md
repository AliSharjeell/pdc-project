---
title: "PDC Viva & Oral Defense Preparation Guide"
subtitle: "Dense Matrix Multiplication: OpenMP (CPU) vs CUDA (GPU) — Simplified Q&A"
author: "Muhammad Saim (23K-0708) \\quad|\\quad Ali Sharjeel (23K-0904) \\quad|\\quad Mishaal Fahim (23K-0923)"
date: "Course: Parallel & Distributed Computing — Sir Zulfiqar Ali"
geometry: "margin=0.72in"
fontsize: 10pt
toc: true
toc-depth: 2
colorlinks: true
linkcolor: NavyBlue
header-includes: |
  \usepackage{booktabs}
  \usepackage{enumitem}
  \setlist[itemize]{itemsep=2pt, topsep=3pt}
  \setlength{\parskip}{4pt}
---

\newpage

# 1. 60-Second Opening Pitch (How to Start Your Viva)

When Sir Zulfiqar Ali asks *"Explain your project in brief"*, say this:

> "Our project compares **sequential C++**, **OpenMP on CPU**, and **CUDA on GPU** for dense $N \times N$ matrix multiplication ($C = A \times B$, which takes $2N^3$ floating-point operations). We put all three behind one shared C++ interface (`include/matmul.hpp`), tested sizes from $N = 128$ up to $N = 4096$ (137.4 billion operations, 192 MiB) plus odd edge sizes ($1025$, $2051$) and stress cases on an **Intel i5-10400 (6 cores / 12 threads)** and **NVIDIA RTX 3060 (12 GB)**. Every single one of our **510 benchmark runs matched the sequential output with 0.0 error**. At $N = 4096$, OpenMP is **72.9x faster** than sequential (6.85 s vs 499.9 s), and CUDA is **732.8x faster end-to-end** (682 ms including memory copies — **10x faster than OpenMP**) and **1,159.5x faster** on the GPU kernel alone (431 ms). We also found the CPU--GPU crossover lies between **$N = 128$ and $N = 256$**."

---

# 2. Easy File-by-File Code Walkthrough

| File | What It Does (Simple Explanation) |
| :--- | :--- |
| `include/matmul.hpp` | Shared header declaring all three functions (`matmul_sequential`, `matmul_openmp`, `matmul_cuda`) and option structs (`CpuOptions`, `CudaOptions`, `GpuTimes`). Uses flat 1D row-major `float` arrays (`row * N + col`). |
| `src/cpu/sequential.cpp` | Plain 3-loop baseline (`row -> col -> inner`). Slow at large $N$ because reading `B[inner * N + col]` jumps across memory by $N$ floats every step, causing constant cache misses. |
| `src/cpu/openmp.cpp` | Three OpenMP CPU versions: (1) `rows` swaps loops to `i-k-j` for smooth row-by-row memory reads; (2) `collapsed` uses `collapse(2)` on `i-j-k` (still strided on `B`); (3) `tiled` breaks `C` into $16/32/64$ squares that fit inside CPU cache. |
| `src/cuda/matmul.cu` | Two GPU kernels: (1) `naive_kernel` (1 GPU thread computes 1 output cell from global memory); (2) `tiled_kernel<Tile>` (loads $B\times B$ tiles of `A` and `B` into fast on-chip `__shared__` memory using two `__syncthreads()` barriers). Also wraps memory/streams/events in RAII structs and times H2D, kernel, D2H, and total wall time. |
| `tests/shared/` & `benchmarks/runner.cpp` | One seeded random generator (`seed = 2026`), one verifier (`|err| <= 0.001 + 0.001*|ref|`), and one unified benchmark program that runs sequential, OpenMP, and CUDA on the exact same inputs and writes `results/final/benchmark.csv`. |
| `benchmarks/plot.py` | Reads `benchmark.csv` and auto-generates all 9 report graphs (time, speedup, GFLOPS, thread scaling, efficiency, schedules, tiles, CUDA blocks, GPU stages) and `summary.md`. |

---

# 3. 20 Viva Questions & Simplified Answers

## Part A: Basics & Sequential Baseline

**Q1. Why is dense matrix multiplication a good PDC project?**  
**Simple Answer:** Multiplying two $N \times N$ matrices takes $2N^3$ operations — doubling $N$ multiplies the work by **$8\times$**. At $N = 4096$, that is **137.4 billion operations** on **192 MiB** of data, which takes **8.3 minutes** sequentially on one CPU core, so parallelism makes a huge, measurable difference. Moreover, every output element $C[i, j]$ is independent, making it clean to parallelize on both CPUs and GPUs.

**Q2. How are matrices stored in memory, and why does that matter?**  
**Simple Answer:** We store each $N \times N$ matrix in a flat 1D row-major array where element `(row, col)` is at index `row * N + col`. Elements in the same row sit right next to each other in RAM/cache, while elements in the same column are `N` floats apart. Reading row-by-row is fast (cache hits); reading column-by-column is slow (cache misses). We cast `N` to `std::size_t` so `row * N` never overflows 32-bit `int`.

**Q3. Why does sequential throughput drop from 2.45 GFLOPS ($N=128$) down to 0.275 GFLOPS ($N=4096$)?**  
**Simple Answer:** Because of the **CPU cache hierarchy**. At $N = 128$, the matrices are only 192 KiB and fit inside the CPU's L2/L3 cache. At $N = 4096$, the matrices need 192 MiB ($16\times$ larger than the i5-10400's 12 MB L3 cache). Because the naive `i-j-k` loop jumps down columns of `B`, almost every read misses cache and waits on slow main RAM.

---

## Part B: OpenMP (CPU Parallelism & Synchronization)

**Q4. How does OpenMP divide the work across CPU threads in your code?**  
**Simple Answer:** We use `#pragma omp parallel for schedule(runtime) num_threads(threads)` in `src/cpu/openmp.cpp`:

- In `rows`, each thread gets complete rows of output `C`.
- In `collapsed`, `collapse(2)` merges the `row` and `col` loops into one big pool of $N^2$ elements distributed across threads.
- In `tiled`, `collapse(2)` distributes `(tile_row, tile_col)` output squares across threads.

**Q5. Why don't you need locks, mutexes, `critical`, or `atomic` in OpenMP?**  
**Simple Answer:** Because **no two threads ever write to the same location in `C`**. Matrices `A` and `B` are only read, and output `C` is split into completely separate rows, elements, or tiles per thread. In `tiled`, the inner loop over `k`-tiles stays sequential inside each thread specifically so two threads cannot race while adding into the same `C` tile. The only synchronization is OpenMP's automatic implicit barrier at the end of the `parallel for`.

**Q6. What is the difference between `static`, `dynamic`, and `guided` schedules in OpenMP?**  
**Simple Answer:**

- **`static`:** Splits loop iterations into equal fixed pieces up front before starting. Lowest overhead, best when every iteration does equal work.
- **`dynamic`:** Keeps a shared work queue; whenever a thread finishes a chunk, it grabs the next one. Great for uneven workloads, slightly more overhead.
- **`guided`:** Like dynamic, but starts with big chunks and shrinks them gradually toward the end.
- **Our result:** Since every row/tile of dense matrix multiplication does the exact same amount of math, schedule choice changed runtime by **less than 14%** (`tiled` slightly preferred `static` at 7.63 s; `rows` slightly preferred `dynamic` at 7.65 s).

**Q7. Why is `collapsed` so much slower than `rows` and `tiled`?**  
**Simple Answer:** Even though `collapsed` uses all 12 threads, its inner loop is still `i-j-k`, so every thread still jumps down columns of `B` with stride $N$ and suffers constant cache misses. It only reached **4--5x** speedup at $N=512$--$1024$, compared to **16--21x** for `rows`/`tiled`. Changing loop order (`i-k-j` in `rows`) alone made 1 thread **11.5x faster** than sequential!

**Q8. Why does OpenMP `tiled` beat `rows` at 8--12 threads, and how do tile sizes work?**  
**Simple Answer:** `rows` reads the entire 64 MiB matrix `B` from RAM for every row, so 8--12 threads fight over the same DRAM bandwidth. `tiled` works on small $T \times T$ squares ($16, 32, 64$) that stay hot inside each core's L1/L2 cache, cutting RAM traffic. That is why at $N=4096$ on 12 threads, `tiled` scales **7.05x** (58.7% efficiency) vs. only **4.96x** (41.3%) for `rows`. Best tile size grows with $N$: tile 16 at $N=128$, tile 32 at $N=256$--$2048$, and tile 64 at $N=4096$ (6.85 s).

**Q9. How does `tiled` handle matrix sizes like $N = 1025$ or $2051$ that don't divide evenly by 32?**  
**Simple Answer:** We compute `tile_count = 1 + (n - 1) / tile_size` (ceiling division) so the last partial strip is included, and clamp each tile's loop bound with `std::min(tile_size, n - start)`. That way edge tiles stop cleanly at `N` without ever going out of bounds.

---

## Part C: CUDA (GPU Parallelism, Shared Memory & Barriers)

**Q10. How are GPU threads organized in CUDA (Grid, Blocks, Threads, Warps)?**  
**Simple Answer:** CUDA runs a **2D Grid** of **Thread Blocks**, and each block contains $B \times B$ threads ($8\times8 = 64$, $16\times16 = 256$, or $32\times32 = 1024$ threads). Inside the GPU hardware, threads execute in groups of **32 called warps**. Each thread computes its global output coordinate via `row = blockIdx.y * blockDim.y + threadIdx.y` and `col = blockIdx.x * blockDim.x + threadIdx.x`.

**Q11. What is the difference between your Naive CUDA kernel and Shared-Memory Tiled CUDA kernel?**  
**Simple Answer:**

- **Naive kernel:** Each thread computes one output cell `C[row, col]` by reading all $N$ values of row `A` and column `B` directly from slow GPU global memory (VRAM).
- **Tiled kernel:** A whole $B \times B$ block cooperates to load one $B \times B$ tile of `A` and one $B \times B$ tile of `B` into ultra-fast on-chip **`__shared__` memory** (SRAM inside the SM). Each loaded value is then reused $B$ times by all threads in the block, cutting global memory traffic by roughly $B\times$.

**Q12. Why does the CUDA tiled kernel need TWO `__syncthreads()` barriers, and why can't out-of-bounds threads `return` early?**  
**Simple Answer:**

- **Barrier 1 (after loading tiles):** Makes sure every thread in the block has finished loading `tile_a` and `tile_b` before any thread starts multiplying them (prevents reading uninitialized garbage).
- **Barrier 2 (after multiplying):** Makes sure every thread has finished reading the current tiles before fast warps loop around and overwrite `tile_a`/`tile_b` with the next tile.
- **No early `return`:** CUDA requires **all** threads in a block to hit `__syncthreads()`, or the block can deadlock. So out-of-bounds edge threads stay in the loop, load `0.0f` (zero padding), hit both barriers, and simply skip the final write to `C`.

**Q13. Why did `16x16` blocks beat both `8x8` and `32x32` at $N = 4096$?**  
**Simple Answer:**

- **`8x8` (64 threads, 512 B shared mem):** Too small — less data reuse per tile and hits max-blocks-per-SM limits before filling the GPU with enough warps (626 ms tiled / 1,202 ms naive).
- **`32x32` (1,024 threads, 8 KiB shared mem):** Hits the hardware max threads per block, limiting how many blocks can share an SM at once and increasing barrier wait time (672 ms tiled).
- **`16x16` (256 threads = 8 warps, 2 KiB shared mem):** The sweet spot on RTX 3060 — high SM occupancy plus strong shared-memory reuse (**431 ms kernel, 318.8 GFLOPS, 1,159.5x speedup**).

**Q14. How did you measure GPU transfer time separately from kernel time, and does CUDA still win including copies?**  
**Simple Answer:** We put H2D copies (`cudaMemcpyAsync`), the kernel launch, and D2H copies onto one private non-blocking `cudaStream_t`, placing four `cudaEvent_t` timestamps around each stage (`cudaEventElapsedTime`), while host `steady_clock` times the full call including `cudaMalloc`/`cudaFree`. At $N = 4096$, copies take **33.4%** (161 ms H2D + 67 ms D2H) and the kernel takes **63.2%** (431 ms), totaling **682 ms** — still **10.0x faster end-to-end** than the best 12-thread OpenMP (6,853 ms).

---

## Part D: Benchmarking, Correctness & Interesting Findings

**Q15. Why is your OpenMP baseline efficiency greater than 1.0 (e.g. 5.46 at 12 threads)? Is that super-linear scaling?**  
**Simple Answer:** **No** — it is NOT magic super-linear thread scaling. Efficiency is `Speedup / threads`. Because `Speedup` compares our cache-friendly `rows`/`tiled` code against the slow, cache-unfriendly `i-j-k` sequential baseline, even **1 thread** of `rows` is already **11.53x faster** than sequential! To show *true* thread scaling, we also computed **Pure Thread Efficiency** `(T_1 / T_p) / p` comparing the same strategy against itself at 1 thread (Figure 5 left): for `tiled (32)` at $N=4096$, pure efficiency goes **100% (1t) $\to$ 95.7% (2t) $\to$ 91.0% (4t) $\to$ 75.2% (8t) $\to$ 58.7% (12t)**.

**Q16. Why does pure efficiency drop after 4--6 threads on the i5-10400?**  
**Simple Answer:** The Intel i5-10400 only has **6 physical CPU cores** (12 hardware threads via Hyper-Threading/SMT). Up to 4 threads, each thread gets its own physical core (91% efficiency). At 8 and 12 threads, pairs of threads share physical cores and all cores compete for the same DRAM memory bandwidth — though 12 threads still beat 8 threads by **1.17x**.

**Q17. At what matrix size does the GPU beat the CPU (the crossover point)?**  
**Simple Answer:** Between **$N = 128$ and $N = 256$**. At $N = 128$, OpenMP wins clearly (**0.160 ms vs 0.657 ms**, CPU is 4.1x faster) because GPU allocation and PCIe copy overhead dwarf a tiny 0.010 ms kernel. By $N = 256$, CUDA total (**1.084 ms**) already overtakes OpenMP (**1.197 ms**), and the GPU pulls further ahead at every larger size (up to **10x faster** at $N = 4096$).

**Q18. Why did sequential $N = 2051$ run 17% FASTER than $N = 2048$ even though $2051$ is bigger — and why was CUDA `tiled` slower at $N = 2051$?**  
**Simple Answer:** Two cool real-hardware effects:

- **CPU (sequential):** $2048 \times 4\text{ bytes} = 8192\text{ bytes}$ is an exact power of two, so consecutive rows of `B` map to the **same CPU cache sets** and constantly evict each other (conflict misses). Odd size `2051` breaks this aliasing and runs 17% faster (47.85 s vs 57.61 s)!
- **GPU (CUDA tiled):** $2051 / 16 = 128.19$ creates mostly empty edge blocks that still pay for bounds checks and both `__syncthreads()` barriers, making tiled 1.53x slower than naive at `2051`.

**Q19. How did you verify correctness, why is `max_abs_error = 0.0`, and which timer did you use?**  
**Simple Answer:**

- **Correctness:** Every single output element is compared against sequential using `|err| <= 0.001 + 0.001*|ref|` (rejecting `NaN`/`Inf`), plus 25,601+ unit checks against an independent `double` oracle. We got **exact `0.0` error** across all 510 rows because we compiled CPU with `/fp:strict` and used explicit `__fmul_rn` + `__fadd_rn` (no FMA contraction) on GPU, so both execute the exact same IEEE-754 rounding in the exact same order.
- **Timers:** Standalone CPU timing (`src/cpu/timing.cpp`) uses **`omp_get_wtime()`** as planned in the proposal; the unified multi-backend runner (`benchmarks/runner.cpp`) uses C++17 **`std::chrono::steady_clock`** so sequential, OpenMP, and CUDA total wall times share one monotonic clock; GPU H2D/kernel/D2H intervals use **`cudaEventElapsedTime`**. One untimed warm-up excludes thread-pool and CUDA context startup costs.

**Q20. If you had more time, how could you make the CUDA version even faster?**  
**Simple Answer:** (1) Reuse persistent GPU buffers and pinned host memory (`cudaMallocHost`) across calls to slash allocation and PCIe copy time; (2) overlap transfers and compute using multiple CUDA streams; (3) allow FMA instructions, compute a $4\times4$ sub-tile per thread in registers, or use NVIDIA Tensor Cores / cuBLAS.

---

# 4. One-Glance Numbers Cheat-Sheet (Memorize These 10!)

| Metric | Value to Remember |
| :--- | :--- |
| Hardware | Intel i5-10400 (6C/12T, 12 MB L3) + NVIDIA RTX 3060 (12 GB) |
| Largest matrix | **$N = 4096$** (137.4 billion FLOPs, 192 MiB for $A/B/C$) |
| Correctness | **510 / 510 benchmark rows PASS (`0.0` error)** + **25,601+ unit checks PASS** |
| $N = 4096$ Sequential | **499.91 s** (~8.3 min, 0.275 GFLOPS) |
| $N = 4096$ Best OpenMP | **6.85 s** (`tiled/static/12t/tile64`) $\to$ **72.9x** speedup (20.05 GFLOPS) |
| $N = 4096$ Pure OpenMP Scaling | `tiled (32)` 1t $\to$ 12t: **7.05x** self-speedup, **58.7%** pure efficiency (91% at 4t) |
| $N = 4096$ Best CUDA Total | **682.2 ms** (`tiled`, $16\times16$) $\to$ **732.8x** vs seq (**10.0x** vs OpenMP) |
| $N = 4096$ Best CUDA Kernel | **431.1 ms** (`tiled`, $16\times16$) $\to$ **1,159.5x** vs seq (**318.8 GFLOPS**) |
| $N = 4096$ GPU Time Breakdown | **63.2%** kernel / **33.4%** transfers (161 ms H2D + 67 ms D2H) / **3.4%** alloc/sync |
| CPU $\leftrightarrow$ GPU Crossover | Between **$N = 128$** (CPU 4.1x faster) and **$N = 256$** (GPU 1.1x faster) |

---

# 5. Fast Live-Demo Commands (Safe During Evaluation)

Never run sequential $N = 4096$ live during viva (it takes ~8 minutes). Use $N = 256$--$1024$ so it finishes in seconds and prints live speedups + `PASS`:

**Linux / WSL (CPU + OpenMP):**
```sh
sh build-cpu.sh && ./build/cpu-check
sh benchmarks/build.sh && ./build/shared-check
./build/benchmark --sizes=256,512 --repeats=3 \
    --cpu=focused --label=viva-demo --csv=results/demo.csv
```

**Windows PowerShell (RTX 3060 — CPU + CUDA):**
```powershell
.\build\cuda-check.exe --quick
.\build\benchmark-cuda.exe --sizes=256,512,1024 --repeats=3 `
    --cpu=focused --cuda --label=viva-demo --csv=results\demo.csv
```
