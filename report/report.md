# Dense Matrix Multiplication: Sequential vs OpenMP vs CUDA

**Course:** Parallel and Distributed Computing  **Team:** A — Ali Sharjeel (CPU), B (CUDA), C (benchmarks/report)

> Skeleton by Person C. Replace every `TODO` with measured values from `results/final/benchmark.csv`
> and `report/figures/summary.md` after the final run. Do not keep a sentence the data does not support.

## 1. Problem and goal
Multiply two `N x N` float matrices, C = A x B (about 2N^3 operations), with sequential C++, OpenMP and CUDA,
verify identical results, and find which is fastest and why.

## 2. Experimental setup
| Item | Value |
| --- | --- |
| CPU / GPU | Intel i5-10400 (6C/12T) / NVIDIA RTX 3060 12 GB — TODO confirm from `docs/person-b/environment.txt` |
| OS, compilers | Windows 11; MSVC 19.44 `/openmp:llvm /fp:strict`; CUDA 13.0 `sm_86` — TODO confirm |
| Inputs | Dense random in [-1,1], seed 2026 (shared generator `tests/shared/inputs.hpp`) |
| Sizes | 128, 256, 512, 1024, 2048, 4096; edge 1025 / 2051; stress mixed/small/large at 512 |
| Correctness | every element: `abs(err) <= 0.001 + 0.001*abs(ref)`, NaN/Inf rejected, vs sequential |
| Timing | 1 warm-up, TODO repeats, mean reported; generation + checks excluded; GPU total vs kernel separate |
| Configurations | OpenMP threads 1/2/4/8/12, schedules static/dynamic/guided, tiles 16/32/64; CUDA naive/tiled, blocks 8/16/32 |

## 3. Implementations (summaries by the owners)
- **Sequential / OpenMP (A):** TODO 3-5 sentences from `docs/person-a/README.md` (rows, collapsed, tiled).
- **CUDA (B):** TODO 3-5 sentences from `docs/person-b/README.md` (naive, shared-memory tiled, explicit FP32 mul+add).
- **Benchmark runner (C):** one program, one generator, one verifier; see `docs/person-c/README.md`.

## 4. Results
![Time vs N](figures/fig01-time-vs-n.png)
**Figure 1.** TODO caption: time per multiplication, log-log, best configuration of each version.

![Speedup vs N](figures/fig02-speedup-vs-n.png)
**Figure 2.** TODO caption.

![GFLOPS](figures/fig03-gflops-vs-n.png)
**Figure 3.** TODO caption.

![Thread scaling](figures/fig04-thread-scaling.png)
**Figure 4.** TODO caption: left = vs sequential (includes memory-order gains), right = pure thread scaling.

![Schedules](figures/fig05-schedules.png)  ![Tile size](figures/fig06-cpu-tile-size.png)
**Figures 5-6.** TODO captions.

![CUDA blocks](figures/fig07-cuda-blocks.png)  ![GPU stages](figures/fig08-gpu-stages.png)
**Figures 7-8.** TODO captions.

Paste the tables from `report/figures/summary.md` here.

## 5. Discussion — the five questions from the proposal
1. **How much faster is OpenMP than sequential?** TODO numbers at 2048/4096; separate memory-order gain from thread gain (fig 4).
2. **Best CPU thread count, schedule, tile size?** TODO from fig 4-6; say if 12 threads beat 6 on a 6-core/12-thread CPU.
3. **Does CUDA still win including copies?** TODO total vs kernel speedup at 4096; show the transfer share (fig 8).
4. **At what N does the GPU win overall?** TODO from `summary.md` crossover section (state it as "between X and Y").
5. **Does tiling help? How does it scale with N?** TODO use the tiling-ratio table for CPU and GPU. Report honestly if tiling does not win.

Also discuss: correctness across edge (1025/2051) and stress inputs; collapsed strategy's strided B access; why efficiency > 1 occurs.

## 6. Limitations
TODO (see "Limits you must state" in `docs/person-c/README.md`).

## 7. Conclusion
TODO 4-6 sentences answering the goal with numbers.

## 8. Reproduction
```powershell
.\benchmarks\build-cuda.ps1
.\benchmarks\run-final.ps1 -Label "i5-10400+RTX3060" -Exe build\benchmark-cuda.exe -Cuda
python benchmarks\plot.py --csv results\final\benchmark.csv --machine "i5-10400+RTX3060"
```
