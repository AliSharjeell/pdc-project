# Person B figure pack

Six report figures generated directly from Person B's recorded CUDA experiments.
Use these in the GPU implementation/results sections of Person C's report.
PNG exports are 300 dpi; SVG and PDF exports are vector graphics. SVG retains
editable text; PDF embeds the plotting font. Choose PDF for LaTeX and PNG or
SVG for document/slide editors. Keep the captions and measurement scope below
when importing. The source measurements and GPU implementation are unchanged.

## Figure index and ready-to-use captions

### 1. CUDA scaling

[PNG](01-scaling.png) · [SVG](01-scaling.svg) · [PDF](01-scaling.pdf)

![Naive and tiled CUDA mean kernel and complete-call time across matrix sizes, with block size fixed at 16 by 16.](01-scaling.png)

**Caption:** CUDA matrix multiplication time for random square matrices of size
128–4096, with both strategies using 16×16 thread blocks. Each point is the mean
of three measured calls after one warm-up. The left panel shows kernel time;
the right shows complete host-to-host time including allocation, transfers,
synchronization and cleanup. Time axes are logarithmic; sizes advance in
doubling steps. Measurements use the RTX 3060 and seed 2026.

### 2. Block-size comparison

[PNG](02-block-sweep.png) · [SVG](02-block-sweep.svg) · [PDF](02-block-sweep.pdf)

![Kernel and complete-call times for both CUDA strategies at block sides 8, 16 and 32, for N=2048 and N=4096.](02-block-sweep.png)

**Caption:** Effect of CUDA block size on naive and shared-memory tiled matrix
multiplication at N=2048 and N=4096. Bars are three-call mean times; whiskers
span the observed minimum and maximum, rather than confidence intervals.
Kernel and complete-call times are shown separately. Tiled 16×16 has the lowest
mean in both timing scopes at both heavy sizes. Each panel has its own y-axis
range. Random inputs use seed 2026.

### 3. Transfer and kernel intervals

[PNG](03-timing-stages.png) · [SVG](03-timing-stages.svg) · [PDF](03-timing-stages.pdf)

![Stacked H2D, kernel and D2H CUDA-event intervals shown beside separately measured complete-call wall time for tiled 16 by 16.](03-timing-stages.png)

**Caption:** Mean CUDA-event intervals for copying A/B to the GPU, executing
the tiled 16×16 kernel and copying C back, beside the separately measured
complete-call host wall time. N=2048 and N=4096 use three measured calls each.
Event intervals and host wall time have different scopes; their difference is
not presented as a separately measured overhead component. The complete call
also includes resource allocation, API/setup work, synchronization and cleanup.

### 4. Arithmetic throughput

[PNG](04-throughput.png) · [SVG](04-throughput.svg) · [PDF](04-throughput.pdf)

![Nominal GFLOPS for naive and tiled CUDA, using kernel time and complete-call time separately.](04-throughput.png)

**Caption:** Nominal CUDA throughput for naive and tiled 16×16 implementations,
computed as 2N³ divided by the three-call mean duration. Kernel GFLOPS and
complete-call GFLOPS are separate panels. Complete-call throughput includes
allocation, transfers, synchronization and cleanup. This is derived workload
throughput, not a hardware-counter measurement. Random inputs use seed 2026.

### 5. Effect of tiling

[PNG](05-tiling-gain.png) · [SVG](05-tiling-gain.svg) · [PDF](05-tiling-gain.pdf)

![Ratios of naive mean time to tiled mean time at matched block size 16, showing kernel and complete-call ratios relative to parity at one.](05-tiling-gain.png)

**Caption:** GPU-to-GPU time ratios comparing naive and shared-memory tiled
implementations at matched 16×16 blocks. Ratios are naive mean time divided by
tiled mean time, using three measured calls. Values above one favor tiling and
values below one favor naive. Kernel and complete-call ratios are distinct.
These ratios do not measure speedup over the sequential CPU baseline, and the
small-sample results do not establish statistical significance.

### 6. Incomplete-tile workloads

[PNG](06-edge-workloads.png) · [SVG](06-edge-workloads.svg) · [PDF](06-edge-workloads.pdf)

![Complete-call CUDA times for mixed N=1025 and random N=2051, covering both strategies and every block size; every measured output passed.](06-edge-workloads.png)

**Caption:** Complete-call time for matrix dimensions that leave incomplete
tiles: mixed-magnitude N=1025 and random N=2051. Bars show three-call means and
whiskers show observed min–max ranges; all six configurations passed every
output-element check against the sequential reference. Mixed inputs use scales
0.01/1/100 and both workloads use seed 2026. The panels have separate y-axis
ranges and different inputs; they are edge-case validation examples rather than
a controlled comparison of input distributions.

## Source data and provenance

- [measurements.csv](measurements.csv): 60 configuration means across ten
  workloads, including kernel/total GFLOPS and source-log names.
- [samples.csv](samples.csv): all 180 measured GPU samples with repeat indices
  and separate H2D/kernel/D2H/total times.
- [manifest.json](manifest.json): source-log SHA256 hashes, plotting version,
  row counts and exported filenames.
- [Original timing logs and tables](../results.md) and [machine/compiler metadata](../environment.txt).

These CSVs are exports of B's local GPU measurements. Person C can import them
as supporting data; C retains ownership of the final all-version CSV schema.
All ten workloads are retained, including scaled N=257 checks that do not need
a separate performance figure.

All figures use the existing i5-10400 / RTX 3060 measurements, pageable host
buffers, one warm-up per configuration and three measured calls. Curves use
recomputed arithmetic means from the raw samples. Bars start at zero. Whiskers
are observed ranges, not standard errors or confidence intervals. Main plots
hold the random seed at 2026; block 16 is held constant for scaling, throughput
and tiling ratios so the comparison does not select a different winner per size.

Person C should use complete-call GPU time for an end-to-end CPU/GPU comparison.
The recorded single CPU validation calls and historical Person A i7 timings
cannot establish crossover or final CPU/GPU speedup. The four edge/scaled
validation workloads ran while the original 4096 CPU reference was computing;
their CPU reference timings are not isolated CPU benchmarks. No new benchmark
measurements were collected to create this figure pack.

## Regenerate

Python 3.10–3.12 is suitable for the pinned plotting dependencies. From the repo
root, preferably in an existing plotting environment or a virtual environment:

```powershell
python -m pip install -r src/cuda/requirements-figures.txt
python src/cuda/plot-results.py
```

The [plotting script](../../../src/cuda/plot-results.py) also works from another current directory. Optional `--logs` and
`--output` arguments select source and export directories. It rejects failed,
incomplete or duplicate configurations, missing repeats, nonfinite timings and
inconsistent means/min/max/GFLOPS before exporting. No CUDA toolkit or GPU run
is needed for figure regeneration. The six exports can be regenerated with
new shared-machine logs using the same recorded log format and three measured
calls per configuration. Update the machine metadata and captions when changing
the measurement environment.

## Verification

All six chart layouts were visually reviewed. The 18 image exports were checked
for valid PNG/SVG/PDF structure, 300-dpi PNG resolution and one-page PDFs.
CSV row counts and arithmetic were checked against the 60 means and 180 raw
samples, and source hashes match all ten archived logs. Regenerating from a
different working directory produced byte-identical images, CSVs and manifest.
Parser checks rejected failed final results, missing repeats, duplicate samples,
inconsistent means and unsupported repeat counts. These checks concern the
figure pack; the existing CUDA implementation was not changed.
