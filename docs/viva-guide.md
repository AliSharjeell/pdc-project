# Viva & Oral Defense Preparation Guide

Designed specifically for **Rubric Component 4 (3 Marks)**: *"Clearly explains the code logic, parallelization strategy (threads/processes, communication/synchronization), and benchmark results."*

---

## 1. 60-Second Project Pitch

> "We implemented dense square matrix multiplication ($C = A \times B$, $2N^3$ FLOPs) in three ways behind one shared C++ interface (`include/matmul.hpp`): a sequential `i-j-k` baseline, three OpenMP CPU strategies (`rows`, `collapsed`, and cache-blocked `tiled`), and two CUDA GPU kernels (`naive` and shared-memory `tiled`). Using one deterministic seeded input generator (`seed = 2026`) and strict element-wise verification against the sequential output, we benchmarked matrices from $N = 128$ up to $N = 4096$ (137.4 billion FLOPs, 192 MiB) plus edge ($1025$, $2051$) and numerical-stress workloads on an Intel i5-10400 (6C/12T) and NVIDIA RTX 3060 (12 GB). All 510 benchmarked configurations matched sequential output with **0.0 maximum error**. At $N = 4096$, OpenMP reaches **72.9x** speedup (6.85 s vs. 499.9 s), and CUDA reaches **732.8x** total speedup (682 ms including host–device transfers, **10x faster than OpenMP**) and **1,159.5x** on kernel time alone (431 ms). CUDA overtakes OpenMP between $N = 128$ and $N = 256$."

---

## 2. Code Walkthrough (What to Show on Screen)

### A. Shared Interface (`include/matmul.hpp`)
- Contiguous row-major `float` arrays: element `(row, col)` lives at `matrix[row * width + col]`.
- `width` is cast to `std::size_t` to avoid 32-bit signed integer overflow when indexing large matrices.
- Unified signatures: `matmul_sequential`, `matmul_openmp(a, b, c, n, CpuOptions)`, `matmul_cuda(a, b, c, n, CudaOptions)` returning `GpuTimes { host_to_device_ms, kernel_ms, device_to_host_ms, total_ms }`.

### B. Sequential Baseline (`src/cpu/sequential.cpp`)
- Standard triple loop: `for row` $\to$ `for col` $\to$ `for inner`: `sum += a[row*width + inner] * b[inner*width + col]`.
- **Key weakness:** Stepping `inner` jumps across rows of `B` by stride `N` floats (`4N` bytes). At $N = 4096$, stride is 16 KiB per step $\to$ constant L1/L2/L3 cache misses (drops to 0.275 GFLOPS).

### C. OpenMP CPU Implementation (`src/cpu/openmp.cpp`)
- Entry point `matmul_openmp`: validates arguments, saves the previous OpenMP schedule (`omp_get_schedule`), applies `omp_set_schedule(schedule, chunk_size)`, runs the chosen strategy, and restores the previous schedule.
- **`multiply_rows` (`i-k-j`):** `#pragma omp parallel for schedule(runtime) num_threads(threads)` over `row`. Each thread owns complete rows of `C`. Swapping `col` innermost means both `b[inner*width + col]` and `c[row*width + col]` are accessed contiguously (stride-1), enabling hardware prefetching and SIMD.
- **`multiply_elements` (`collapsed`):** `#pragma omp parallel for collapse(2) schedule(runtime) num_threads(threads)` over `(row, col)`. Keeps the `i-j-k` strided `B` traversal, proving experimentally why memory layout matters as much as thread count.
- **`multiply_tiles` (`tiled`):** `#pragma omp parallel for collapse(2)` over `(tile_row, tile_col)` where `tile_count = 1 + (n - 1) / tile_size`. Each thread computes one `tile_size x tile_size` output block across all `inner_start` blocks sequentially, clamping edges with `std::min(tile_size, n - start)` so odd sizes like `1025` and `2051` never read/write out of bounds.

### D. CUDA GPU Implementation (`src/cuda/matmul.cu`)
- **Grid/Block geometry:** `dim3 block(tile, tile)` ($8\times8$, $16\times16$, or $32\times32$) and `dim3 grid(ceil(N/tile), ceil(N/tile))`. Validated against `cudaDeviceProp` limits before launch.
- **`naive_kernel`:** `row = blockIdx.y * blockDim.y + threadIdx.y`, `col = blockIdx.x * blockDim.x + threadIdx.x`. Early return if `row >= width || col >= width`. Loops `k = 0..n-1` reading global memory.
- **`tiled_kernel<Tile>`:**
  - Allocates `__shared__ float tile_a[Tile][Tile]` and `tile_b[Tile][Tile]` (on-chip SRAM per SM: 512 B / 2 KiB / 8 KiB).
  - Loops over tiles `start = 0, Tile, 2*Tile, ...`:
    1. Each thread loads one element of `A` and `B` into shared memory (loading `0.0f` if out of bounds).
    2. **Barrier 1 (`__syncthreads()`):** Ensures the entire tile is loaded before any thread reads it.
    3. Computes `Tile` multiply-adds from shared memory into register `sum`.
    4. **Barrier 2 (`__syncthreads()`):** Ensures all threads finish reading the current tile before the next iteration overwrites `tile_a`/`tile_b`.
  - Only threads with `row < width && col < width` write `c[row * width + col] = sum`.
- **Precision:** Uses `__fadd_rn(sum, __fmul_rn(...))` instead of FMA so FP32 rounding matches CPU `/fp:strict`.
- **Communication & Timing:** Private non-blocking `cudaStream_t`, `cudaMemcpyAsync` for H2D and D2H, 4 `cudaEvent_t` markers (`begin`, `copied_in`, `computed`, `copied_out`), RAII wrappers (`Buffer`, `Stream`, `Event`) so exceptions never leak GPU memory.

---

## 3. High-Yield Viva Q&A (15 Likely Questions)

1. **Q: Why don't your OpenMP functions use locks, mutexes, `critical`, or `atomic`?**
   **A:** Every strategy partitions the output matrix `C` into strictly disjoint elements/rows/tiles per thread, while `A` and `B` are read-only. In `tiled`, the outer `(tile_row, tile_col)` loops are parallelized and the inner `inner_start` accumulation loop runs sequentially inside each thread. Because no two threads ever write the same element of `C`, there are zero data races and zero lock overhead—only OpenMP's implicit barrier at the end of the `parallel for`.

2. **Q: Why does `tiled_kernel` in CUDA need TWO `__syncthreads()` barriers, and why can't out-of-bounds threads return early?**
   **A:** Barrier 1 prevents Read-After-Write hazards (reading shared memory before all threads finish loading the current tile). Barrier 2 prevents Write-After-Read hazards (fast warps starting the next iteration and overwriting shared memory while slow warps are still multiplying the current tile). If out-of-bounds threads returned early, `__syncthreads()` would deadlock because CUDA requires every thread in a block to reach the barrier; instead, edge threads load `0.0f`, participate in both barriers, and skip only the final store to `C`.

3. **Q: Why is OpenMP baseline-relative efficiency greater than 1.0 (e.g., 6.08 at 12 threads, $N=4096$)? Is that super-linear scaling?**
   **A:** No—it is a **memory-access-order effect**, not super-linear thread scaling. Speedup $S_p = T_{\text{seq}} / T_p$ compares `rows`/`tiled` against the cache-unfriendly `i-j-k` sequential baseline. At 1 thread, `rows` is already **11.53x** faster than sequential purely from `i-k-j` stride-1 access to `B`. When we measure **pure thread scaling** $T_1 / T_p$ (Figure 4 right & Figure 5 left), efficiency is strictly $\le 1.0$: for `tiled (32)` at $N=4096$, pure efficiency goes `100% (1t) -> 95.7% (2t) -> 91.0% (4t) -> 75.2% (8t) -> 58.7% (12t)`.

4. **Q: Why does pure efficiency drop sharply between 4, 8, and 12 threads on the i5-10400?**
   **A:** Two hardware limits: (1) the i5-10400 has **6 physical cores** (12 hardware threads via SMT/Hyper-Threading), so going from 4 to 8 and 12 threads crosses the 6-core boundary where pairs of logical threads share execution units and L1/L2 caches; (2) at $N=4096$ (192 MiB $\gg$ 12 MB L3 cache), all cores share one dual-channel DRAM memory controller. Even so, 12 threads still beat 8 threads by 1.17x.

5. **Q: Why does `tiled` scale much better than `rows` at 8–12 threads (7.05x vs. 4.96x self-speedup at $N=4096$)?**
   **A:** `rows` streams the entire 64 MiB matrix `B` from DRAM for each row of `A`, saturating memory bandwidth early (efficiency falls to 41.3% at 12 threads). `tiled` keeps $32\times32$ or $64\times64$ sub-blocks resident in L1/L2 cache per core, cutting DRAM traffic and maintaining 58.7% pure efficiency at 12 threads.

6. **Q: Why is `collapsed` so much slower than `rows` and `tiled`?**
   **A:** Even though `collapse(2)` exposes $N^2$ parallel iterations, its inner loop is still `i-j-k`, walking matrix `B` column-wise with stride $N$. Nearly every access to `B` misses cache, limiting speedup to ~4.1–5.5x vs. 57–73x for `rows`/`tiled`.

7. **Q: Explain `static`, `dynamic`, and `guided` scheduling in OpenMP and what you observed.**
   **A:** `static` divides iterations into equal fixed chunks before the loop (lowest scheduling overhead). `dynamic` hands out small chunks on demand from a shared queue (good for uneven work, higher overhead). `guided` starts with large chunks that shrink exponentially toward the end. Because every row/tile of dense matmul performs identical arithmetic work, all three schedules stay within ~14% of each other at $N=4096$: `tiled` favors `static` (7.63 s), while `rows` slightly favors `dynamic` (7.65 s vs. 8.75 s) due to OS noise/cache smoothing across threads.

8. **Q: Why did `16x16` thread blocks beat both `8x8` and `32x32` on the RTX 3060 at $N=4096$?**
   **A:** `8x8` (64 threads/block, only 2 warps) has too little data reuse in shared memory and hits block-per-SM limits before saturating warps. `32x32` (1,024 threads/block, the hardware maximum, 8 KiB shared memory) limits how many blocks can reside simultaneously on each SM (lower occupancy flexibility and larger barrier synchronization cost). `16x16` (256 threads = 8 warps, 2 KiB shared memory) hits the best balance of shared-memory reuse and warp occupancy (**431 ms kernel, 318.8 GFLOPS**).

9. **Q: Does CUDA still win when PCIe copy times (H2D + D2H) are included?**
   **A:** Yes for $N \ge 256$. At $N=4096$, transfers take 228 ms (161 ms H2D + 67 ms D2H = **33.4%** of total) and the kernel takes 431 ms (**63.2%**), giving **682 ms total**—still **10.0x faster** than the best OpenMP (6,853 ms). Below $N=256$ (at $N=128$), allocation and copy overhead dominate a 0.01 ms kernel, so OpenMP wins (0.160 ms vs. 0.657 ms).

10. **Q: Why was CUDA `tiled` slower than `naive` at $N=2051$?**
    **A:** $2051 / 16 = 128.1875$, so `tiled` launches $129 \times 129$ blocks where edge blocks are mostly idle (`3` active columns/rows out of `16`), yet every thread in those edge blocks still executes bounds checks and both `__syncthreads()` barriers, plus global loads are misaligned across cache lines. On RTX 3060's large L2 cache, `naive` avoids the double-barrier overhead and wins at $N=2051$ (61.2 ms vs. 93.4 ms).

11. **Q: Why did sequential $N=2051$ run 17% FASTER than sequential $N=2048$ even though $N=2051$ does more FLOPs?**
    **A:** **Cache set-associativity conflict misses.** Because $2048 \times 4\text{ bytes} = 8192\text{ bytes}$ is an exact power of two, consecutive rows of `B` accessed along a column map onto the *same* L1/L2 cache sets and repeatedly evict each other. The prime/odd stride `2051` spreads accesses evenly across cache sets, raising sequential throughput from 0.298 to 0.361 GFLOPS.

12. **Q: How did you get `max_abs_error = 0.0` across all 510 rows between CPU and GPU?**
    **A:** Floating-point addition is not associative, and GPU compilers normally contract `a * b + c` into a single FMA instruction (`fmaf`) with one rounding instead of two. We compiled CPU code with `/fp:strict` (disabling contraction) and explicitly used `__fmul_rn` + `__fadd_rn` in both CUDA kernels in the same `k = 0..N-1` accumulation order. Thus both CPU and GPU execute the exact same sequence of IEEE-754 operations.

13. **Q: Why did you do a warm-up run and exclude input generation/verification from timers?**
    **A:** The first OpenMP call incurs thread-pool startup and OS page-fault costs; the first CUDA call incurs GPU context creation and PTX/CUBIN module loading. One untimed warm-up ensures measured repeats reflect steady-state compute performance. Input generation and element-wise verification are $O(N^2)$ host overhead unrelated to the multiplication algorithm.

14. **Q: How is GPU communication measured separately from computation?**
    **A:** We enqueue `cudaMemcpyAsync` (H2D), the kernel launch, and `cudaMemcpyAsync` (D2H) onto one private non-blocking stream and bracket each stage with `cudaEventRecord` + `cudaEventElapsedTime`, while `std::chrono::steady_clock` wraps the full API call (including `cudaMalloc`, stream/event creation, and `cudaFree`) as `total_ms`.

15. **Q: How could CUDA performance be pushed even further in a future version?**
    **A:** (1) Reuse persistent device buffers and pinned host memory (`cudaMallocHost`) across calls to eliminate per-call `cudaMalloc` and speed up PCIe DMA; (2) overlap transfers with compute via multiple streams; (3) enable FMA, register blocking (computing a $4\times4$ sub-tile per thread), vectorized `float4` loads, or Tensor Cores (`WMMA`/cuBLAS).

---

## 4. Headline Numbers Cheat-Sheet

| Metric | Value |
| :--- | :--- |
| Largest tested matrix | $N = 4096$ (137.4 B FLOPs, 192 MiB for $A/B/C$) |
| Total benchmark rows / failures | **510 rows, 0 failures** (`max_abs_error = 0.0`) |
| Automated unit checks | **19,564 shared + 4,525 CPU + 1,512 GPU** (+16 invalid-input checks) |
| $N=4096$ Sequential baseline | **499.91 s** (0.275 GFLOPS) |
| $N=4096$ Best OpenMP (`tiled/static/12t/tile64`) | **6.85 s** (**72.9x** vs. seq, 20.05 GFLOPS) |
| $N=4096$ OpenMP pure scaling (`tiled` tile 32, 1t $\to$ 12t) | **7.05x** self-speedup (**58.7%** pure efficiency) |
| $N=4096$ Best CUDA Total (`tiled`, $16\times16$) | **682.2 ms** (**732.8x** vs. seq, **10.0x** vs. OpenMP) |
| $N=4096$ Best CUDA Kernel (`tiled`, $16\times16$) | **431.1 ms** (**1,159.5x** vs. seq, **318.8 GFLOPS**) |
| $N=4096$ GPU time split | **63.2%** kernel / **33.4%** transfers (161 ms H2D + 67 ms D2H) / **3.4%** alloc+sync |
| CPU $\leftrightarrow$ GPU crossover | Between **$N = 128$** (CPU 4.1x faster) and **$N = 256$** (GPU 1.1x faster) |

---

## 5. Fast Live-Demo Commands (For Evaluation Tomorrow)

Do **not** run sequential $N = 4096$ live during viva (it takes ~8 minutes). Use $N = 512$ or $N = 1024$ (runs in seconds and shows huge speedup + `PASS`!):

**Linux / WSL (CPU + OpenMP):**
```sh
sh build-cpu.sh && ./build/cpu-check
sh benchmarks/build.sh && ./build/shared-check
./build/benchmark --sizes=256,512 --repeats=3 --cpu=focused --label=viva-demo --csv=results/demo.csv
```

**Windows PowerShell (RTX 3060 machine — CPU + CUDA):**
```powershell
.\build\cuda-check.exe --quick
.\build\benchmark-cuda.exe --sizes=256,512,1024 --repeats=3 --cpu=focused --cuda --label=viva-demo --csv=results\demo.csv
```
