# Person C — shared benchmarking, CSV, graphs, report

## Done

- `tests/shared/inputs.hpp` — ONE seeded generator for all versions (`random`, `mixed`, `small`, `large`,
  `pattern`, `identity`, `ones`). Same formula as A's and B's tools, so seed 2026 reproduces their numbers.
- `tests/shared/verify.hpp` — ONE correctness rule: `|error| <= 0.001 + 0.001*|reference|`, NaN/Inf rejected.
- `tests/shared/check.cpp` — 19,564 checks: generator determinism/structure, verifier accept/reject cases,
  sequential vs an independent double oracle (rounding-error bound), every OpenMP strategy/schedule/thread/tile
  vs sequential (outputs pre-filled with NaN to prove full overwrite).
- `benchmarks/runner.cpp` — all-version runner calling `pdc::matmul_sequential`, `pdc::matmul_openmp`,
  `pdc::matmul_cuda` through `include/matmul.hpp` (header unchanged).
- `benchmarks/plot.py` — 8 figures (PNG + PDF) and `summary.md` (best per N, crossover, tiling ratios, efficiency).
- `report/report.md` — report skeleton with every research question from the root README.

## Measurement protocol (what the runner does)

| Step | Behaviour |
| --- | --- |
| Inputs | Generated once per N, **outside** all timers. Same A/B for every version. Seed + input kind stored in each CSV row. |
| Reference | The sequential output. Every OpenMP/CUDA output is compared element-by-element after **every** measured call (outside the timer). |
| Warm-up | OpenMP/CUDA: 1 untimed call (thread pool, CUDA context). Sequential: 1 warm-up for N <= 1024; none above (a single call already takes seconds-minutes). Stored in `warmup` column. |
| Repeats | `--repeats` measured calls per configuration (mean, std, min, max stored). `--seq-repeats` for the baseline (use 1 at N=4096). |
| Timer | `std::chrono::steady_clock` around exactly one multiplication call. |
| CUDA | `time_s` = B's `total_ms` (alloc + H2D + kernel + D2H + cleanup). `h2d_s`, `kernel_s`, `d2h_s` are B's event intervals; they do not sum to total. |
| Failures | A mismatching configuration is written with `correctness=FAIL`, the run continues, exit code is 2. |

Formulas: speedup = sequential mean / version mean; GFLOPS = `2*N^3 / seconds / 1e9`;
efficiency = speedup / threads (OpenMP only). For CUDA, `speedup` uses total time and `kernel_speedup`
uses kernel time only. Efficiency of rows/tiled can exceed 1 because they also change memory-access order
(A's note) — use the self-scaling panel in `fig04` for pure thread scaling.

## OpenMP configuration sets

- `--cpu=focused` (default, 23 configs): threads 1/2/4/8/12 x {rows, collapsed, tiled(32)} with static;
  dynamic + guided for all three strategies at 12 threads; tile 16 and 64 at 12 threads.
- `--cpu=full` (75 configs): everything in the root README (3 strategies x 3 schedules x 5 thread counts,
  tiled x tiles 16/32/64). Use for N <= 1024 only. `--cpu=none` runs only the sequential baseline (+CUDA).
- `collapsed` (strided access to B) is skipped above `--collapsed-max-n` (default 2048; `run-final.ps1` uses 1024)
  because at 4096 it can take many minutes per call. Raise it if time permits. Chunk size is fixed at 1.

## CSV columns (`results/benchmark.csv`, rows are appended)

`machine,input,seed,n,version,strategy,schedule,threads,tile,block,repeats,warmup,time_s,std_s,min_s,max_s,
h2d_s,kernel_s,d2h_s,speedup,kernel_speedup,efficiency,gflops,kernel_gflops,max_abs_error,correctness`

Empty cells mean "not applicable" (e.g. `block` for CPU rows). `version` is `sequential | openmp | cuda`.
`plot.py` keeps the newest row if the same configuration was measured twice.

## Where results are stored in git

`.gitignore` ignores `results/*.csv|png|pdf`, so scratch output in `results/` is never committed.
The **final** CSV is copied to `results/final/benchmark.csv` (a sub-folder, not matched by that rule), and
report figures go to `report/figures/`. No shared file was changed.

## Limits you must state in the report

- The final comparison is valid only when run on the same i5-10400 + RTX 3060 machine, with the CUDA build,
  idle machine, power plan on High performance, laptops plugged in. Results from other machines are development data.
- CPU-only dev builds use MinGW GCC; the final CUDA build uses MSVC (`/openmp:llvm`). Compare versions only
  within ONE binary/run.
- 3-10 repeats give a mean, not a confidence interval. Small N (<= 256) is noisy at sub-millisecond scale.
- CUDA total includes allocation and context-related overhead per call, as defined by B's API (no persistent buffers).
- Crossover is only known between two tested sizes.
