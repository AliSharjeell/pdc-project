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

## OpenMP thread scaling and efficiency at N=4096 (static schedule)

| Strategy | Threads | Mean ms | Speedup vs seq | Self-speedup (T1/Tp) | Pure efficiency | Baseline efficiency | GFLOPS |
|---|---|---|---|---|---|---|---|
| rows | 1 | 43,357.864 | 11.53x | 1.00x | 1.00 (100.0%) | 11.53 | 3.17 |
| rows | 2 | 23,436.397 | 21.33x | 1.85x | 0.93 (92.5%) | 10.67 | 5.86 |
| rows | 4 | 13,591.752 | 36.78x | 3.19x | 0.80 (79.8%) | 9.20 | 10.11 |
| rows | 8 | 10,735.297 | 46.57x | 4.04x | 0.50 (50.5%) | 5.82 | 12.80 |
| rows | 12 | 8,746.273 | 57.16x | 4.96x | 0.41 (41.3%) | 4.76 | 15.71 |
| tiled (tile 32) | 1 | 53,741.475 | 9.30x | 1.00x | 1.00 (100.0%) | 9.30 | 2.56 |
| tiled (tile 32) | 2 | 28,080.091 | 17.80x | 1.91x | 0.96 (95.7%) | 8.90 | 4.89 |
| tiled (tile 32) | 4 | 14,758.520 | 33.87x | 3.64x | 0.91 (91.0%) | 8.47 | 9.31 |
| tiled (tile 32) | 8 | 8,938.084 | 55.93x | 6.01x | 0.75 (75.2%) | 6.99 | 15.38 |
| tiled (tile 32) | 12 | 7,625.150 | 65.56x | 7.05x | 0.59 (58.7%) | 5.46 | 18.02 |

## CUDA block-size and stage breakdown at N=4096

| Strategy | Block | H2D ms | Kernel ms | D2H ms | Total ms | Kernel speedup | Total speedup | Kernel GFLOPS |
|---|---|---|---|---|---|---|---|---|
| cuda naive | 8x8 | 150.766 | 1,202.425 | 70.357 | 1,449.737 | 415.8x | 344.8x | 114.3 |
| cuda naive | 16x16 | 148.718 | 475.741 | 73.194 | 718.953 | 1050.8x | 695.3x | 288.9 |
| cuda naive | 32x32 | 189.538 | 606.684 | 55.974 | 894.439 | 824.0x | 558.9x | 226.5 |
| cuda tiled | 8x8 | 167.395 | 626.112 | 71.201 | 881.622 | 798.4x | 567.0x | 219.5 |
| cuda tiled | 16x16 | 160.967 | 431.129 | 67.029 | 682.168 | 1159.5x | 732.8x | 318.8 |
| cuda tiled | 32x32 | 167.848 | 671.728 | 77.926 | 941.038 | 744.2x | 531.2x | 204.6 |
