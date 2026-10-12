# Person A — Ali Sharjeel (23K-0904)

## Done

- `sequential.cpp`: plain i-j-k baseline, float inputs and float sums.
- `openmp.cpp`: separate `multiply_rows`, `multiply_elements` and `multiply_tiles` functions with descriptive loop names and comments. The public interface is unchanged.
- Static, dynamic and guided schedules; explicit thread count, tile size and chunk size.
- Each thread owns a row, element or output tile. No threads update the same output.
- Tiling handles sizes that are not divisible by the tile size; every call overwrites C.
- `tests/cpu/check.cpp`: 4,525 output checks and 5 invalid-input checks. Independent double reference; identity, all-ones, signed, seeded random and mixed-magnitude inputs (scales 0.125/1/8); sizes 1/2/17/33/65, threads 1/2/4/8/12, tiles 8/16/32/128, all strategies/schedules.
- `src/cpu/timing.cpp`: local CPU-only timing tool using `omp_get_wtime()`. It checks each measured batch against sequential output.

## How to read the CPU code

Start with `sequential.cpp`: `row` picks a row of A, `col` picks a column of B, and `inner` adds their products. `row * width + col` converts a matrix position into a flat-array index.

Then read each function in `openmp.cpp` separately:

| Function | What each thread owns | Loop order |
| --- | --- | --- |
| `multiply_rows` | Complete output rows | row → inner → col (contiguous memory access) |
| `multiply_elements` | Individual output elements | row → col → inner (like the baseline) |
| `multiply_tiles` | A small output square, for all inner blocks | output tiles → inner blocks → row → inner → col |

`parallel for` divides loop iterations between threads. `collapse(2)` distributes two nested loops together. `num_threads` requests the CPU thread count. `schedule(runtime)` uses the schedule chosen by the public entry point: static assigns chunks in advance; dynamic hands out chunks as threads finish; guided uses shrinking chunks. Different threads own different output positions, so no lock is needed.

`matmul_openmp` at the bottom only checks options, selects the schedule and calls the chosen function. The `width` type prevents matrix-address arithmetic from overflowing a normal 32-bit index.

Example for C's runner (include `matmul.hpp`; allocate A/B/C first):

```cpp
pdc::CpuOptions options;
options.threads = 4;
options.strategy = pdc::CpuStrategy::tiled;
options.tile_size = 32;
options.schedule = pdc::CpuSchedule::static_schedule;
pdc::matmul_openmp(a.data(), b.data(), c.data(), n, options);
```

## Local measurements

Recorded on 2026-10-12, Windows, Intel Core i7-12700H (14 cores / 20 logical processors), MSYS2 GCC 13.1.0, `-std=c++17 -O3 -fopenmp`; no fast-math.

- [Checks](checks.txt)
- [Original sizes 128–1024](local-timings.txt) and [original sweep](configuration-sweep.txt): historical development runs using the repeating `pattern` input before the readability refactor.
- New CPU input choices: `random` (default; dense signed values in [-1,1], seed 2026), `mixed` (random values scaled by 0.01/1/100), and `pattern` (original repeating fixture). These are A's local fixtures; C still owns the shared input generator.
- [Heavy random case](large-random-timings.txt): N=2048, 3 measured samples, 4 threads, static scheduling, tile 32. All three OpenMP versions matched the sequential output.
- [Tile-edge / mixed-magnitude case](edge-mixed-timings.txt): N=1025, 3 measured samples, random values scaled by 0.01/1/100. All three versions passed; tile 32 has leftover rows/columns.
- [New random sweep](random-configuration-sweep.txt): N=256, seed 2026, all 75 configurations (3 schedules, threads 1/2/4/8/12, tiled sizes 16/32/64); chunk size 1.

One warm-up and calibration precede 3 measured samples. Calls are batched to exceed the local timer's coarse resolution; reported time is the mean per multiplication. Allocation, input creation and validation are outside the timer. Output initialization inside a multiplication is included. Batches reuse input/output buffers (warm caches).

Speedup = sequential time / OpenMP time. Efficiency = speedup / requested threads. GFLOPS = 2*N^3 / seconds / 1e9. Row/tiled versions also change memory access order, so their speedup includes cache/vectorization benefits; efficiency can exceed 1 and does not measure thread scaling alone. Compare OpenMP at 1 thread with the same strategy at more threads to study scaling.

Historical example at N=1024, before the readability refactor (4 threads, static; tiled uses 32):

| Version | Mean time (ms) |
| --- | ---: |
| Sequential | 3743.000 |
| OpenMP rows | 59.667 |
| OpenMP collapsed | 940.333 |
| OpenMP tiled | 77.333 |

Rows were fastest in this local example. Collapsed i-j-k retains the baseline's strided B access; rows use contiguous i-k-j access. Tiling did not beat rows here, so the final report should use measured results instead of assuming tiling always wins. Timing varies with machine load and warm-cache behavior.

New N=2048 random case, after the readability refactor:

| Version (4 OpenMP threads) | Mean time (ms) |
| --- | ---: |
| Sequential | 68864.333 |
| OpenMP rows | 439.667 |
| OpenMP collapsed | 9024.333 |
| OpenMP tiled (32) | 454.667 |

The naive baseline has costly strided access to B; rows/tiles change the access order. These large speedups should not be described as gains from four threads alone. The timing comparison checks agreement with float sequential output; the separate small correctness suite checks an independent double reference. Neither establishes numerical stability for every possible float input.

Commands to reproduce the new development runs:

```powershell
.\build\cpu-timing.exe 2048 3 --input=random
.\build\cpu-timing.exe 1025 3 --input=mixed
.\build\cpu-timing.exe 256 3 --sweep --input=random
```

## Handoff

B can link the baseline for GPU output checks. C can call `pdc::matmul_sequential` and `pdc::matmul_openmp` directly; omit `timing.cpp` when building C's own runner because it contains a separate `main`.

C still owns shared seeded inputs, shared correctness, CSV, graphs and the combined runner. The final full-size CPU/GPU comparison remains for that runner on the agreed i5-10400 + RTX 3060 machine. These local measurements do not establish a CPU/GPU crossover. 8192 is an optional extension, and odd sizes 1025/2051 test tile edges.

**Done:** CPU implementation, checks, configuration experiments and notes. **Next:** integrate B/C versions and rerun on the shared machine. **Blocker:** none for CPU; final comparison needs B/C implementations and the agreed machine.
