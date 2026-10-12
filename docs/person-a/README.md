# Person A — Ali Sharjeel (23K-0904)

## Done

- `sequential.cpp`: plain i-j-k baseline, float inputs and float sums.
- `openmp.cpp`: row-parallel i-k-j, collapsed i-j loops, and cache tiling.
- Static, dynamic and guided schedules; explicit thread count, tile size and chunk size.
- Each thread owns a row, element or output tile. No threads update the same output.
- Tiling handles sizes that are not divisible by the tile size; every call overwrites C.
- `tests/cpu/check.cpp`: 2,715 output checks and 5 invalid-input checks. Independent double reference, identity/all-ones/signed inputs, sizes 1/2/17/33/65, threads 1/2/4/8/12, tiles 8/16/32/128, all strategies/schedules.
- `src/cpu/timing.cpp`: local CPU-only timing tool using `omp_get_wtime()`. It checks each measured batch against sequential output.

## Local measurements

Recorded on 2026-10-12, Windows, Intel Core i7-12700H (14 cores / 20 logical processors), MSYS2 GCC 13.1.0, `-std=c++17 -O3 -fopenmp`; no fast-math.

- [Checks](checks.txt)
- [Sizes 128–1024](local-timings.txt): sequential and three strategies, 4 threads, static schedule, tile 32.
- [Configuration sweep](configuration-sweep.txt): N=256, threads 1/2/4/8/12, all schedules, tiles 16/32/64 for tiled code. Chunk size is 1. Total: 75 OpenMP configurations.

One warm-up and calibration precede 3 measured samples. Calls are batched to exceed the local timer's coarse resolution; reported time is the mean per multiplication. Allocation, input creation and validation are outside the timer. Output initialization inside a multiplication is included. Batches reuse input/output buffers (warm caches).

Speedup = sequential time / OpenMP time. Efficiency = speedup / requested threads. GFLOPS = 2*N^3 / seconds / 1e9. Row/tiled versions also change memory access order, so their speedup includes cache/vectorization benefits; efficiency can exceed 1 and does not measure thread scaling alone. Compare OpenMP at 1 thread with the same strategy at more threads to study scaling.

Example at N=1024 (4 threads, static; tiled uses 32):

| Version | Mean time (ms) |
| --- | ---: |
| Sequential | 3743.000 |
| OpenMP rows | 59.667 |
| OpenMP collapsed | 940.333 |
| OpenMP tiled | 77.333 |

Rows were fastest in this local example. Collapsed i-j-k retains the baseline's strided B access; rows use contiguous i-k-j access. Tiling did not beat rows here, so the final report should use measured results instead of assuming tiling always wins. Timing varies with machine load and warm-cache behavior.

## Handoff

B can link the baseline for GPU output checks. C can call `pdc::matmul_sequential` and `pdc::matmul_openmp` directly; omit `timing.cpp` when building C's own runner because it contains a separate `main`.

C still owns shared seeded inputs, shared correctness, CSV, graphs and the combined runner. Final sizes 2048/4096 and the full CPU/GPU comparison remain for that runner on the agreed i5-10400 + RTX 3060 machine. These local measurements do not establish a CPU/GPU crossover.

**Done:** CPU implementation, checks, configuration experiments and notes. **Next:** integrate B/C versions and rerun on the shared machine. **Blocker:** none for CPU; final comparison needs B/C implementations and the agreed machine.
