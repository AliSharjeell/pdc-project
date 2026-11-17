# Benchmark summary

Machine: `i5-10400+RTX3060` | input: `random` | seed: 2026 | sizes: 128, 256, 512, 1024, 2048, 4096

## Best configuration per size (time in ms, speedup vs sequential)

| N | Sequential ms | Best OpenMP | Best CUDA total | Best CUDA kernel |
|---|---|---|---|---|
| 128 | 1.711 | tiled/dynamic/12t/tile16: 0.160 (10.7x) | cuda tiled/block32: 0.657 (2.6x) | cuda tiled/block16: 0.010 (165.4x) |
| 256 | 15.980 | tiled/dynamic/12t/tile32: 1.197 (13.4x) | cuda tiled/block16: 1.084 (14.7x) | cuda tiled/block16: 0.074 (217.4x) |
| 512 | 204.387 | tiled/guided/12t/tile32: 9.836 (20.8x) | cuda naive/block16: 7.230 (28.3x) | cuda tiled/block32: 0.962 (212.4x) |
| 1024 | 1,674.394 | tiled/dynamic/12t/tile64: 78.205 (21.4x) | cuda tiled/block8: 18.436 (90.8x) | cuda tiled/block8: 4.938 (339.1x) |
| 2048 | 57,605.753 | tiled/guided/12t/tile32: 704.894 (81.7x) | cuda tiled/block16: 80.412 (716.4x) | cuda tiled/block16: 21.220 (2714.7x) |
| 4096 | 499,911.907 | tiled/static/12t/tile64: 6,853.272 (72.9x) | cuda tiled/block16: 682.168 (732.8x) | cuda tiled/block16: 431.129 (1159.5x) |

## CPU vs GPU crossover

- GPU total (with copies): first faster than best OpenMP at N=256; slower at N=128, so the crossover lies between N=128 and N=256 (only tested sizes are known).
- GPU kernel only: already faster than best OpenMP at the smallest tested N=128; test smaller sizes to find the crossover.

## Does tiling help?

Ratios are tiled time / non-tiled time. Below 1.00 means tiling is faster; above 1.00 means it is slower.

| N | CPU: tiled(32) / rows (max threads, static) | GPU kernel: tiled / naive (block 16) | GPU total: tiled / naive (block 16) |
|---|---|---|---|
| 128 | 0.93 | 0.91 | 0.93 |
| 256 | 0.60 | 0.90 | 0.98 |
| 512 | 0.99 | 0.92 | 1.17 |
| 1024 | 0.88 | 0.71 | 0.92 |
| 2048 | 0.83 | 0.45 | 0.75 |
| 4096 | 0.87 | 0.91 | 0.95 |

## OpenMP efficiency at maximum thread count (static schedule)

| N | Configuration | Speedup vs sequential | Efficiency (speedup/threads) |
|---|---|---|---|
| 128 | rows/static/12t | 6.51 | 0.54 |
| 128 | collapsed/static/12t | 5.13 | 0.43 |
| 128 | tiled/static/12t/tile16 | 8.13 | 0.68 |
| 128 | tiled/static/12t/tile32 | 7.00 | 0.58 |
| 128 | tiled/static/12t/tile64 | 4.53 | 0.38 |
| 256 | rows/static/12t | 5.80 | 0.48 |
| 256 | collapsed/static/12t | 6.99 | 0.58 |
| 256 | tiled/static/12t/tile16 | 9.03 | 0.75 |
| 256 | tiled/static/12t/tile32 | 9.73 | 0.81 |
| 256 | tiled/static/12t/tile64 | 9.23 | 0.77 |
| 512 | rows/static/12t | 15.72 | 1.31 |
| 512 | collapsed/static/12t | 4.20 | 0.35 |
| 512 | tiled/static/12t/tile16 | 13.46 | 1.12 |
| 512 | tiled/static/12t/tile32 | 15.92 | 1.33 |
| 512 | tiled/static/12t/tile64 | 14.34 | 1.20 |
| 1024 | rows/static/12t | 15.71 | 1.31 |
| 1024 | collapsed/static/12t | 4.10 | 0.34 |
| 1024 | tiled/static/12t/tile16 | 15.73 | 1.31 |
| 1024 | tiled/static/12t/tile32 | 17.94 | 1.50 |
| 1024 | tiled/static/12t/tile64 | 19.66 | 1.64 |
| 2048 | rows/static/12t | 64.95 | 5.41 |
| 2048 | tiled/static/12t/tile32 | 78.06 | 6.51 |
| 2048 | tiled/static/12t/tile16 | 57.08 | 4.76 |
| 2048 | tiled/static/12t/tile64 | 78.68 | 6.56 |
| 4096 | rows/static/12t | 57.16 | 4.76 |
| 4096 | tiled/static/12t/tile32 | 65.56 | 5.46 |
| 4096 | tiled/static/12t/tile16 | 43.90 | 3.66 |
| 4096 | tiled/static/12t/tile64 | 72.95 | 6.08 |
