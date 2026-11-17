# Dense Matrix Multiplication: Sequential vs OpenMP vs CUDA

**Course:** Parallel and Distributed Computing  **Team:** A — Ali Sharjeel (CPU), B (CUDA), C (benchmarks/report)

> Filled by Person B from the final run on the agreed machine. Every number below comes from
> `results/final/benchmark.csv` (510 rows, 0 failures) and `report/figures/summary.md`.

## 1. Problem and goal
Multiply two `N x N` float matrices, C = A x B (about 2N^3 operations), with sequential C++, OpenMP and CUDA,
verify identical results, and find which is fastest and why.

## 2. Experimental setup
| Item | Value |
|:----------------|:----------------------------------------------------------------------------------------------------------|
| CPU / GPU | Intel i5-10400 (6C/12T, 2.90 GHz) / NVIDIA RTX 3060 12 GB — confirmed from `docs/person-b/environment.txt` |
| OS, compilers | Windows 11 Pro 10.0.26200; MSVC 19.44.35207 `/openmp:llvm /fp:strict`; CUDA 13.0.88 `sm_86` |
| Inputs | Dense random in [-1,1], seed 2026 (shared generator `tests/shared/inputs.hpp`) |
| Sizes | 128, 256, 512, 1024, 2048, 4096; edge 1025 (mixed) / 2051 (random); stress mixed/small/large at 512 |
| Correctness | every element: `abs(err) <= 0.001 + 0.001*abs(ref)`, NaN/Inf rejected, vs sequential |
| Timing | 1 warm-up; 10 repeats at N<=1024, 5 at 2048/4096 (sequential 3 and 1); mean reported; generation + checks excluded; GPU total vs kernel separate |
| Configurations | OpenMP threads 1/2/4/8/12, schedules static/dynamic/guided, tiles 16/32/64 (75 configs at N<=1024, 23 focused above); CUDA naive/tiled, blocks 8/16/32 |

## 3. Implementations (summaries by the owners)
- **Sequential / OpenMP (A):** the baseline is the naive `ijk` triple loop. Three OpenMP strategies are provided:
  `rows` parallelises the outer row loop, `collapsed` collapses two loops (strided access to B), and `tiled`
  blocks the computation into square tiles for cache reuse. Thread count, schedule and tile size are selectable,
  and every strategy is checked against the sequential output.
- **CUDA (B):** the naive kernel assigns one output element to one GPU thread. The shared-memory tiled kernel
  assigns a square of C to each block, loads one A and one B tile into shared memory, and reuses them across the
  block behind two barriers. Both use explicit FP32 multiply-then-add (`__fmul_rn`, `__fadd_rn`) rather than FMA,
  so the arithmetic order matches the CPU baseline on cancellation-heavy data. Blocks 8/16/32 are supported.
- **Benchmark runner (C):** one program, one generator, one verifier; see `docs/person-c/README.md`.

## 4. Results
![Time vs N](figures/fig01-time-vs-n.png)
**Figure 1.** Time per multiplication against matrix size (log-log), best configuration of each version.
The sequential curve grows fastest; the CUDA kernel-only curve is almost flat by comparison.

![Speedup vs N](figures/fig02-speedup-vs-n.png)
**Figure 2.** Speedup over the sequential baseline. Best OpenMP reaches 72.9x at N=4096; best CUDA total
reaches 732.8x and the kernel alone 1159.5x.

![GFLOPS](figures/fig03-gflops-vs-n.png)
**Figure 3.** Throughput in GFLOPS (`2N^3 / time`). Sequential peaks at 1.28 GFLOPS (N=1024) and then *falls*
to 0.275 GFLOPS at N=4096 — it becomes memory-bound once the matrices leave cache.

![Thread scaling](figures/fig04-thread-scaling.png)
**Figure 4.** OpenMP thread scaling at N=4096, static schedule, tile 32. Left = speedup over sequential
(includes memory-order gains); right = pure thread scaling of the same strategy.

![Schedules](figures/fig05-schedules.png)  ![Tile size](figures/fig06-cpu-tile-size.png)
**Figures 5-6.** Schedule comparison at maximum threads, and CPU tile size for the tiled strategy.
Schedule choice changes time by under 15%; tile size matters more at large N.

![CUDA blocks](figures/fig07-cuda-blocks.png)  ![GPU stages](figures/fig08-gpu-stages.png)
**Figures 7-8.** CUDA strategy/block size at the largest N, and where GPU time goes: host-to-device copy,
kernel, device-to-host copy, and total wall time including allocation and cleanup.

### Best configuration per size (random input, seed 2026)

| N | Sequential ms | Best OpenMP | Best CUDA total | Best CUDA kernel |
|:----|:--------------|:------------------------------|:------------------------------|:------------------------------|
| 128 | 1.711 | tiled/dynamic/12t/tile16: 0.160 (10.7x) | cuda tiled/block32: 0.657 (2.6x) | cuda tiled/block16: 0.010 (165.4x) |
| 256 | 15.980 | tiled/dynamic/12t/tile32: 1.197 (13.4x) | cuda tiled/block16: 1.084 (14.7x) | cuda tiled/block16: 0.074 (217.4x) |
| 512 | 204.387 | tiled/guided/12t/tile32: 9.836 (20.8x) | cuda naive/block16: 7.230 (28.3x) | cuda tiled/block32: 0.962 (212.4x) |
| 1024 | 1,674.394 | tiled/dynamic/12t/tile64: 78.205 (21.4x) | cuda tiled/block8: 18.436 (90.8x) | cuda tiled/block8: 4.938 (339.1x) |
| 2048 | 57,605.753 | tiled/guided/12t/tile32: 704.894 (81.7x) | cuda tiled/block16: 80.412 (716.4x) | cuda tiled/block16: 21.220 (2714.7x) |
| 2051 | 47,848.721 | tiled/dynamic/12t/tile32: 745.419 (64.2x) | cuda naive/block8: 125.097 (382.5x) | cuda naive/block16: 61.158 (782.4x) |
| 4096 | 499,911.907 | tiled/static/12t/tile64: 6,853.272 (72.9x) | cuda tiled/block16: 682.168 (732.8x) | cuda tiled/block16: 431.129 (1159.5x) |

N=2051 is the tile-edge check, not part of the main scaling series.

## 5. Discussion — the five questions from the proposal

1. **How much faster is OpenMP than sequential?** At N=4096 the best OpenMP configuration (tiled, static,
   12 threads, tile 64) takes 6.85 s against 499.9 s sequential — **72.9x**. At N=2048 it is 0.705 s against
   57.6 s — **81.7x**. That headline number mixes two effects. Isolating them at N=4096: `rows` with a *single*
   thread already takes 43.36 s, i.e. **11.5x faster than sequential at the same thread count**, purely from
   loop reordering (B is walked row-wise instead of column-wise). Going from 1 to 12 threads on `rows` adds
   another **5.0x** (43.36 s to 8.75 s). Combined, `rows` at 12 threads is 57.1x. Tiling contributes the rest.

2. **Best CPU thread count, schedule, tile size?** 12 threads always wins: at N=4096 tiled goes 53.74 s (1t),
   28.08 s (2t), 14.76 s (4t), 8.94 s (8t), 7.63 s (12t). **12 threads beat 8 by 1.17x**, so SMT helps even
   though there are only 6 physical cores — but efficiency falls to 0.58 (7.0x on 12 threads), because the
   kernel is bandwidth-bound. Schedule differences are small: at N=4096 `rows` prefers dynamic (7.649 s vs
   8.746 s static, 8.903 s guided) while `tiled` prefers static (7.625 s). Tile size matters more: tile 64 is
   best at N=4096 (6.853 s), tile 32 at N=2048 (0.705 s), tile 16 at N=128.

3. **Does CUDA still win including copies?** Yes. At N=4096 the best CUDA configuration (tiled, block 16) takes
   **682 ms total** against 6,853 ms for the best OpenMP — **10.0x faster end to end**. The kernel alone is
   431 ms, 15.9x faster than OpenMP. The transfer share is **33.4%** of total (161 ms host-to-device + 67 ms
   device-to-host), with the kernel at 63.2% and 3.4% other overhead. Copies are significant but nowhere near
   enough to erase the GPU's advantage at this size.

4. **At what N does the GPU win overall?** Between **N=128 and N=256**. At N=128 the CPU wins clearly
   (0.160 ms vs 0.657 ms, GPU 4.1x slower) because per-call allocation and copy overhead dominate a 0.01 ms
   kernel. At N=256 the GPU total is already faster (1.084 ms vs 1.197 ms, ratio 0.91) and the gap widens
   monotonically after that (0.74 at 512, 0.24 at 1024, 0.11 at 2048, 0.10 at 4096). Only tested sizes are
   known, so the true crossover is somewhere in between.

5. **Does tiling help? How does it scale with N?** For the CPU, yes, modestly and consistently: tiled(32)/rows
   at 12 threads static is 0.93 (N=128), 0.60 (256), 0.99 (512), 0.88 (1024), 0.83 (2048), 0.83 (2051),
   0.87 (4096). The gain is largest at N=256 and settles around 0.83-0.87 for the heavy sizes. For the GPU the
   kernel-level gain is bigger — tiled/naive at block 16 is 0.45 at N=2048 and 0.71 at N=1024 — but it is not
   universal: at N=2051 the tiled kernel is **1.53x slower** than naive, because 2051/16 = 128.2 blocks leaves
   a mostly-empty tail block that still pays for both barriers. At N=512 the tiled *total* is 1.17x slower than
   naive, since copy and allocation overhead outweigh the kernel saving at that size.

**Correctness.** All 510 measured rows passed, including the tile-edge sizes (1025 mixed, 2051 random) and the
numerical-stress inputs at N=512 (mixed 0.01/1/100, small, large). The shared suite passed 19,564 checks and
the GPU suite 1,512 output checks plus 11 invalid-input checks.

**The collapsed strategy.** It is consistently the weakest CPU option (4.1-5.5x at N=1024-4096 versus 57-73x
for tiled) because it walks B with a stride of N floats, so nearly every access misses cache. It is skipped
above N=1024 in the final protocol for that reason.

**Why efficiency exceeds 1.** Efficiency is speedup/threads, and speedup is measured against the naive
sequential baseline. `rows` and `tiled` also change memory-access order, so they beat the baseline before any
threading happens (11.5x at one thread). Values above 1 therefore reflect memory-order gains, not
super-linear thread scaling; the right-hand panel of Figure 4 shows the pure thread scaling.

**A power-of-two effect.** N=2051 does 0.4% *more* arithmetic than N=2048 yet runs 17% *faster* sequentially
(47.85 s vs 57.61 s, 0.361 vs 0.298 GFLOPS). Power-of-two row lengths make rows of A and B map onto the same
cache sets, causing conflict misses; the odd size avoids this. It is a real measurement, not noise, and it
means N=2048 slightly understates what the hardware can do.

## 6. Limitations
- The comparison is valid only on this machine (i5-10400 + RTX 3060), with the CUDA build, an idle machine,
  the High performance power plan and the laptop plugged in. Results from other machines are development data.
- CPU-only development builds use MinGW GCC; this final CUDA build uses MSVC (`/openmp:llvm`). Versions are
  comparable only within this one binary and run.
- 5-10 repeats give a mean, not a confidence interval. Small N (<=256) is noisy at sub-millisecond scale,
  where a single scheduling hiccup moves the result by tens of percent.
- CUDA total includes allocation and context-related overhead on every call, because the API keeps no
  persistent device buffers. A production implementation would reuse them and report a smaller total.
- The crossover is only known to lie between two tested sizes (128 and 256); no size in between was measured.
- N=8192 was not attempted; it needs about 1.1 trillion operations and 768 MiB for A/B/C alone.

## 7. Conclusion
On the agreed i5-10400 + RTX 3060 machine, all three implementations produce identical results within the
agreed tolerance across every size, edge case and stress input tested. OpenMP beats the sequential baseline by
72.9x at N=4096, but most of that comes from memory-access order rather than threads: the same strategy at one
thread is already 11.5x faster, and 12 threads add 5.0x on top. CUDA wins outright once the problem is large
enough — 10.0x faster than the best OpenMP at N=4096 even with copies included, and 15.9x on kernel time
alone — but it loses below N=256, where per-call allocation and transfer overhead dominate. Tiling helps the
CPU by 13-17% at the heavy sizes and helps the GPU kernel substantially at N=1024-2048, though it can hurt at
awkward sizes such as 2051. The practical answer is therefore size-dependent: use the CPU below N=256, and the
GPU above it.

## 8. Reproduction
```powershell
.\benchmarks\build-cuda.ps1
.\benchmarks\run-final.ps1 -Label "i5-10400+RTX3060" -Exe build\benchmark-cuda.exe -Cuda
python benchmarks\plot.py --csv results\final\benchmark.csv --machine "i5-10400+RTX3060" --exclude-sizes=2051
```

`--exclude-sizes=2051` keeps the tile-edge size out of the scaling figures: it sits 0.2% from N=2048 on a
log axis, so its tick label collides with 2048 and its point distorts the trend. Its measurements are still
in `results/final/benchmark.csv` and in the table above.
