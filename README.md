# Dense Matrix Multiplication — PDC Semester Project

**Goal:** multiply the same two large matrices using sequential C++, OpenMP (CPU) and CUDA (GPU). Check that the answers match, then find which version is faster and why.

## 1. What goes in? What comes out?

**Input:** two square matrices, A and B, each containing `N x N` decimal numbers (`float`). N is the matrix size. Store rows one after another in a flat array: `matrix[row*N + col]`.

**Output:** one matrix, C, also `N x N`, where **C = A × B**. Each output element is a row of A multiplied and summed with a column of B. This is matrix multiplication, not multiplying matching positions.

```text
A = [1 2]     B = [5 6]     C = [19 22]
    [3 4]         [7 8]         [43 50]

C[0,0] = 1*5 + 2*7 = 19
```

Every implementation must produce the same C within a small floating-point tolerance. Each call overwrites C. A and B stay unchanged; all three arrays are separate.

**Experiment output:** timing measurements, a CSV table, graphs and a report explaining the findings. The CPU tool currently prints timings and PASS/FAIL; it does not print a huge matrix or create the final CSV.

## 2. What are we trying to find?

- How much faster is OpenMP than the sequential baseline?
- Which CPU thread count, schedule and tile size work best?
- Does CUDA still win when CPU↔GPU copying time is included?
- At what matrix size does the GPU become faster overall?
- Does tiling improve CPU/GPU performance, and how does performance change as N grows?

**Expected outcome:** correct working versions, measured answers to these questions, graphs of time/speedup/GFLOPS, and a final report. We expect parallelism to help larger problems; we must measure whether it does. More threads or tiling need not always win.

## 3. Use semester-level workloads

Multiplication does roughly `2*N^3` arithmetic operations. Doubling N gives about **8× more work**, even when input values look simple.

| Case | Sizes / values | Purpose |
| --- | --- | --- |
| Quick checks | Small identity, all-ones and signed matrices | Catch mistakes with easy-to-check answers |
| Main comparison | 128, 256, 512, 1024, **2048, 4096**; dense random values in [-1,1] | Measure scaling; 2048/4096 are the main heavy cases |
| Tile-edge check | **1025 or 2051** | Check leftover rows/columns when tiles do not divide N |
| Numerical stress | Random values scaled by 0.01, 1 or 100 | Check different magnitudes and positive/negative cancellation |
| Optional stretch | **8192**, if runtime and memory permit | Extend the study beyond the proposal |

4096 needs about **137 billion operations** and 192 MiB for A/B/C alone. 8192 needs about **1.1 trillion operations** and 768 MiB for A/B/C. Validation buffers and GPU copies need extra memory. Start small, then run heavy cases; the naive sequential version can take minutes or longer.

## 4. Who does what?

| Person | Owns | Deliverable |
| --- | --- | --- |
| **A — Ali Sharjeel** | `src/cpu/`, `tests/cpu/`, `docs/person-a/` | Sequential + OpenMP, CPU tiling, CPU checks/timings and explanation |
| **B** | `src/cuda/`, `docs/person-b/` | Naive + shared-memory CUDA; blocks 8/16/32; GPU checks; copy/kernel/total timings |
| **C** | `benchmarks/`, `tests/shared/`, `results/`, `report/` | Shared seeded inputs/checks, combined runner, CSV, graphs, final report |

**A is implemented:** readable row, collapsed and tiled OpenMP functions, scheduling/thread options, checks and CPU experiments. Read [A's notes](docs/person-a/README.md).

**B is implemented:** naive and shared-memory CUDA, blocks 8/16/32, GPU correctness checks and separate transfer/kernel/total timings. Read [B's build, validation and timing notes](docs/person-b/README.md).

**C starts:** build shared inputs/checks and a runner calling everyone's functions. C's shared benchmarking/report folders remain placeholders.

## 5. Rules for a fair comparison

- Use `include/matmul.hpp`: contiguous row-major `float`, positive N, separate A/B/C buffers of `N*N` elements.
- C chooses and records one seed. Use identical A/B values for every version and check every output element against sequential: `abs(error) <= 0.001 + 0.001*abs(reference)`. Reject NaN/infinity.
- CPU threads: 1/2/4/8/12. CPU schedules: static/dynamic/guided. CPU tiles: 16/32/64. CUDA blocks: 8/16/32.
- Warm up, repeat measurements and report the average. Exclude input generation and correctness checks from multiplication time. Record GPU copying and total time separately from kernel time.
- Speedup = sequential time / version time. GFLOPS = `2*N^3 / seconds / 1e9`. CPU efficiency = speedup / threads.
- Run the final comparison on the **same i5-10400 + RTX 3060 machine** from the proposal. A's current i7 development results are not the final comparison.
- CSV should identify size, input/seed, version, threads/schedule/tile or GPU block, repeats, time(s), correctness, speedup, efficiency where relevant, and GFLOPS. C owns its format and implementation.

## 6. Run A's CPU code

Install GCC/G++ with OpenMP. In Windows PowerShell, from this folder:

```powershell
.\build-cpu.ps1
.\build\cpu-check.exe
.\build\cpu-timing.exe 256 3
.\build\cpu-timing.exe 2048 3 --input=random
.\build\cpu-timing.exe 1025 3 --input=mixed
.\build\cpu-timing.exe 256 3 --sweep
```

Arguments: **N**, **measured samples**, optional **--sweep**, optional **--input=random|mixed|pattern**. Default input is random, seed 2026. Sweep tests all 75 CPU configurations; use it on small sizes first. To run 4096, replace 2048 above with 4096.

Linux/WSL: run `sh build-cpu.sh`, then use `./build/cpu-check` and `./build/cpu-timing` with the same arguments.

Output includes `mean_ms` (lower is better), `speedup` (higher is faster than baseline), `efficiency`, `GFLOPS` (higher is more arithmetic per second), and a final correctness `PASS`. Row/tiled speedup also includes memory-access improvements; compare the same strategy at 1 vs more threads to study thread scaling.

## 7. Work in parallel

1. Clone the private repo. Create your branch: `person-a/cpu`, `person-b/cuda` or `person-c/benchmarks`.
2. Work in your folders, commit small changes, push and open a pull request into `main`. Agree before changing the shared header/build files.
3. Build simple versions first, combine and check correctness, then optimize. Keep updates to **done / next / blocker**.
4. Each person fixes their code and writes their explanation. C assembles the report; everyone reviews the final results together.
