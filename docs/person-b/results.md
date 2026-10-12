# GPU measurement results

See the [figure pack and captions](figures/README.md) for report-ready charts
generated from these raw measurements, with PNG/SVG/PDF and CSV exports.

Recorded on 2026-10-12 on the i5-10400 / RTX 3060 12 GiB machine. See
[environment.txt](environment.txt) for compiler, OS, driver and measurement metadata.
All times below are arithmetic means of three measured full calls after one
warm-up per configuration. Raw logs contain every sample, min/max total time,
stage times, GFLOPS and correctness status. Every measured output element passed
the agreed sequential-reference tolerance.

## Main random workloads (seed 2026)

Fixed block 16 comparison; milliseconds. These are GPU development measurements,
not the final repeated CPU/OpenMP/GPU comparison.

| N | Naive kernel | Naive total | Tiled kernel | Tiled total | Raw data |
| ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 0.011 | 0.695 | 0.010 | 0.530 | [log](timings-random-128-seed2026.txt) |
| 256 | 0.125 | 0.990 | 0.126 | 1.113 | [log](timings-random-256-seed2026.txt) |
| 512 | 0.383 | 2.427 | 0.313 | 2.565 | [log](timings-random-512-seed2026.txt) |
| 1024 | 2.686 | 8.465 | 2.114 | 7.959 | [log](timings-random-1024-seed2026.txt) |
| 2048 | 20.501 | 40.248 | 15.674 | 35.264 | [log](timings-random-2048-seed2026.txt) |
| 4096 | 184.994 | 261.717 | 142.875 | 217.222 | [log](timings-random-4096-seed2026.txt) |

## Heavy-case block sweep

| N | Strategy | Block side | H2D ms | Kernel ms | D2H ms | Total ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | naive | 8 | 11.101 | 26.711 | 5.388 | 45.807 |
| 2048 | naive | 16 | 11.103 | 20.501 | 5.393 | 40.248 |
| 2048 | naive | 32 | 11.105 | 23.655 | 5.416 | 43.275 |
| 2048 | tiled | 8 | 11.075 | 25.524 | 5.373 | 45.028 |
| 2048 | tiled | 16 | 11.096 | 15.674 | 5.399 | 35.264 |
| 2048 | tiled | 32 | 11.105 | 19.567 | 5.411 | 39.126 |
| 4096 | naive | 8 | 48.010 | 283.976 | 20.732 | 360.985 |
| 4096 | naive | 16 | 46.521 | 184.994 | 20.723 | 261.717 |
| 4096 | naive | 32 | 45.480 | 198.616 | 21.657 | 274.026 |
| 4096 | tiled | 8 | 49.238 | 232.859 | 22.123 | 312.417 |
| 4096 | tiled | 16 | 45.520 | 142.875 | 20.753 | 217.222 |
| 4096 | tiled | 32 | 49.261 | 162.787 | 20.749 | 241.031 |

Tiled 16 had the lowest mean kernel and total times among the six configurations
at both heavy sizes. At N=4096 its 142.875 ms kernel was about 1.29x faster than
naive 16 (184.994 ms); its complete 217.222 ms call was about 1.20x faster than
naive 16 (261.717 ms). A 32-side tile did not win despite greater tile reuse.
Thread/resource demand and scheduling can offset that reuse; occupancy was not
profiled, so these measurements do not prove a specific hardware bottleneck.

At N=4096 tiled 16 achieved approximately 961.956 kernel GFLOPS and 632.711
GFLOPS including allocation/transfers/cleanup. Its mean H2D/D2H event intervals
were 45.520/20.753 ms. Total also includes API/setup/synchronization costs, so
adding the stage intervals does not reproduce wall time. Small matrices show
proportionally greater overhead and more sample variability.

## Edge and numerical stress runs

| Input | N | Seed | Configurations | Raw data |
| --- | ---: | ---: | --- | --- |
| mixed | 1025 | 2026 | All six passed, 3 samples each | [log](timings-mixed-1025-seed2026.txt) |
| random | 2051 | 2026 | All six passed, 3 samples each | [log](timings-random-2051-seed2026.txt) |
| small | 257 | 0 | All six passed, 3 samples each | [log](timings-small-257-seed0.txt) |
| large | 257 | 4294967295 | All six passed, 3 samples each | [log](timings-large-257-seed4294967295.txt) |

The mixed input scales random values by 0.01/1/100, including both signs;
small/large uniformly scale by 0.01/100. Odd dimensions exercise partial tiles
on both matrix axes. These four validation runs occurred while the 4096
sequential reference was computing. The recorded single CPU reference timings
are validation metadata and must not be used as isolated CPU performance data.

## Validation record

- [GPU checks](checks.txt): 1,512 output checks plus 11 invalid-input checks.
- [CLI checks](cli-checks.txt): 11 malformed-argument rejection checks.
- [Integration smoke check](integration-check.md): sequential, all three OpenMP
  strategies and all six CUDA configurations linked and passed in one MSVC executable.
- [Final Windows build](build.txt): both CUDA development tools compiled successfully.
- Existing CPU suite rebuilt with GCC/OpenMP: 4,525 output checks plus five
  invalid-input checks passed; CPU source files were not changed.
- Ten timing workloads: 180 measured GPU outputs plus 60 warm-ups validated.

The independent double oracle is exercised in the small GPU suite. The large
runs compare every output element to the existing FP32 sequential implementation.
No Compute Sanitizer run is claimed. Linux compilation was not executed on this
Windows machine; the shell build script passed syntax checking.

C still owns the final CSV, graphs, repeated CPU/OpenMP comparison, speedups and
crossover analysis. A single sequential validation call and historical i7 timings
are insufficient to establish those final conclusions.
