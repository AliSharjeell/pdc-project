# Person B — CUDA implementation

## Implementation and build

`src/cuda/matmul.cu` implements the existing `pdc::matmul_cuda` declaration without
changing the shared interface. Both strategies accept square blocks 8, 16 and 32.
The implementation uses the current CUDA device and returns only after the
complete output has reached the caller's host buffer.

From the repository root, Windows:

```powershell
.\src\cuda\build.ps1
.\build\cuda-check.exe
.\build\cuda-timing.exe 256 3
.\build\cuda-timing.exe 1025 3 --input=mixed
.\src\cuda\run-experiments.ps1
```

The build requires CUDA Toolkit and x64 Visual Studio C++ Build Tools with a
Windows SDK. `build.ps1` detects nvcc from PATH, CUDA_PATH or the optional local
toolchain and imports MSVC's x64 environment using vswhere. Pass `-Nvcc` to select
another compiler. The default GPU target is `sm_86` (RTX 3060); `-Architecture`
selects another target. This script compiles only the sequential reference and
GPU code, with separate check/timing executables. No OpenMP runtime is needed.

Optional local setup when a toolkit or SDK is missing:

```powershell
.\src\cuda\setup-toolchain.ps1
# Only if MSVC cannot find Windows SDK headers/libraries:
.\src\cuda\setup-windows-sdk.ps1
.\src\cuda\build.ps1
```

These scripts extract NVIDIA CUDA 13.0.2 redistribution archives and Microsoft
Windows SDK 10.0.26100.3916 NuGet packages under ignored `build/`. NVIDIA archive
SHA256 values are verified against its versioned manifest; downloaded packages
and their license files remain available locally. They do not install a driver,
change system PATH or modify the registry. Existing complete installations can
build without either setup script.

Linux/WSL with an installed CUDA Toolkit and compatible host compiler:

```sh
sh src/cuda/build.sh
./build/cuda-check
./build/cuda-timing 1025 3 --input=mixed
```

Override `NVCC` and `CUDA_ARCH` as needed. The Linux build script is provided for
portability; the recorded GPU runs use native Windows, not WSL.

## How the kernels work

The naive kernel assigns one output element to one GPU thread. The thread walks
the corresponding row of A and column of B in increasing inner-index order and
stores the complete sum. Bounds checks protect threads outside the last row or
column. Neighboring x threads compute neighboring columns of C.

The tiled kernel assigns a square of C to each thread block. Each thread loads
one A value and one B value into shared memory. After a block barrier, each
thread reuses those tiles to compute its output's partial sum. A second barrier
prevents threads from loading the next tile while others still read the current
one. Out-of-range input loads become zero. Threads outside C still load and
participate in both barriers; only their final output store is suppressed.

| Block side | Threads/block | Shared memory for two tiles |
| ---: | ---: | ---: |
| 8 | 64 | 512 bytes |
| 16 | 256 | 2,048 bytes |
| 32 | 1,024 | 8,192 bytes |

For complete tiles, shared memory lets values be reused across the block instead
of independently loading every multiply's inputs from global memory. Larger
tiles increase reuse but also increase threads and shared-memory demand per
block. Actual performance depends on scheduling, cache reuse and occupancy;
the block size should be selected from measurements.

Both kernels explicitly use round-to-nearest FP32 multiply followed by FP32 add
(`__fmul_rn`, `__fadd_rn`). This preserves the baseline's arithmetic order and
avoids FMA's different rounding on cancellation-heavy data. There is no tensor
core/TF32 computation or fast-math mode. This is a deliberate numerical choice
for the project's strict agreement requirement, with a possible performance
cost relative to an FMA-enabled implementation. C should compile the CPU
reference without contraction/fast-math as well (`/fp:strict` with MSVC, or
`-ffp-contract=off` with GCC).

Host-side validation rejects null pointers, nonpositive N, invalid strategy and
unsupported block size. Matrix byte counts use checked size_t arithmetic and
launches are checked against the current device's block, grid and shared-memory
limits. The shared contract requires correctly sized, non-overlapping buffers;
buffer lengths and overlap are caller preconditions. CUDA errors throw
`std::runtime_error` with the failed operation and CUDA message. Invalid arguments
throw `std::invalid_argument`. Device buffers, events and streams use RAII so
later failures still release earlier resources. No device reset or persistent
device allocation is performed.

## Timing semantics

One API call performs one multiplication. It has no hidden warm-up, batching or
repetition. Every call allocates three device matrices, copies A/B, launches one
kernel, copies C back, waits for completion and releases its resources.

| Field | Unit | Meaning |
| --- | --- | --- |
| `host_to_device_ms` | ms | CUDA-event interval containing both A and B transfers |
| `kernel_ms` | ms | CUDA-event interval around the single selected kernel |
| `device_to_host_ms` | ms | CUDA-event interval containing the complete C transfer |
| `total_ms` | ms | Host steady-clock duration including device query/initialization, allocation, events/stream setup, transfers, kernel, synchronization and cleanup |

The four events and all operations share a private nonblocking stream, so event
ordering does not rely on the legacy default stream. The final event is
synchronized before output validation or resource release. Launch errors and
asynchronous execution/copy errors are checked.

Stage intervals describe the stream timeline and can include submission stalls;
they are not pure memory-bandwidth measurements. The local runner uses pageable
`std::vector<float>` host buffers, so CUDA may stage transfers internally. Host
staging, API overhead, allocation and cleanup are represented in total wall
time. The three event intervals do not sum to total. A first cold API call may
include context/module initialization; benchmark warm-ups exclude that call from
the reported averages. Other GPU work and Windows WDDM/display scheduling can
affect all measured times.

`cuda-timing [N] [repeats] [--input=...] [--seed=...]` measures all six
configurations. It performs one full API warm-up per configuration, then the
requested number of full calls, prints every sample and the arithmetic mean,
and validates every result outside the multiplication timing. Input generation
and CPU reference computation are outside all GPU times. One sequential call is
timed only as a validation reference; it is not a repeated CPU benchmark or a
claim of CPU/GPU crossover. Kernel/total GFLOPS use `2*N^3 / (milliseconds*1e6)`.
Min/max total times and maximum absolute error accompany the averages.

`run-experiments.ps1` records raw outputs in `docs/person-b/`; sizes, repeats,
input and seed are configurable. Large sequential references, especially 4096,
can take minutes. Optional 8192 is supported if runtime and memory permit.

## Recorded results and completion

The [figure pack](figures/README.md) contains six report figures in PNG/SVG/PDF,
ready-to-use captions, editable CSV exports and a reproducible plotting script.

See [results.md](results.md) for the measured tables, raw-log links and limits
on interpretation, and [environment.txt](environment.txt) for the exact machine
and toolchain. Main random sizes 128/256/512/1024/2048/4096, mixed N=1025,
random N=2051, and scaled N=257 inputs all passed every configuration and sample.
The raw logs retain 180 measured GPU calls and their per-configuration averages.

The full GPU suite passed 1,512 output checks and 11 invalid-input checks;
the timing CLI passed 11 malformed-argument checks. The existing 4,525-check CPU
suite also passed. A Windows integration smoke check linked all implementations
using MSVC's LLVM OpenMP mode.

**Done:** Person B implementation, builds, GPU checks, all required block sizes,
heavy/edge/stress experiments, timing documentation and integration handoff.
**Next:** Person C's shared runner, CSV, graphs and final repeated CPU/GPU study.
**Blocker:** none for Person B.

## Correctness and integration

`cuda-check` runs all six configurations twice on each fixture and size. It
checks every element against sequential with the agreed
`0.001 + 0.001*abs(reference)` tolerance and rejects NaN/infinity. It additionally
checks an independent double oracle using an absolute-product roundoff bound
for scaled cancellation cases. Identity, zero and ones results have exact
checks. It verifies unchanged inputs, overwriting of prefilled/NaN output,
finite nonnegative timings and invalid-input rejection.

Full suite sizes: 1/2/7/8/9/15/16/17/31/32/33/65/128/257. Fixtures: right identity,
left identity, zero, ones, signed pattern, random [-1,1], random scaled by 0.01,
random scaled by 100, and mixed scales 0.01/1/100. All seeded fixtures use 2026.
`--quick` reduces sizes to 1/17/33 while retaining all configurations/fixtures.

For Person C:

```cpp
#include "matmul.hpp"
// Allocate separate N*N host arrays and generate shared inputs beforehand.
pdc::CudaOptions options{16, pdc::CudaStrategy::tiled};
pdc::GpuTimes times = pdc::matmul_cuda(a.data(), b.data(), c.data(), n, options);
// C is now available. Check it outside the multiplication timing.
```

Link `src/cuda/matmul.cu` with C's runner and CPU sources. Exclude B's `check.cpp`
and `timing.cpp` since each defines its own main. Use one compatible host C++
compiler/ABI for all objects. On Windows, nvcc uses MSVC; do not link MinGW C++
objects into that executable. Person A uses OpenMP scheduling APIs and collapse
clauses that MSVC's default `/openmp` mode does not support. On this MSVC 2022
installation, use `/openmp:llvm` and make its `libomp140.x86_64.dll` available on
PATH. Linux GCC uses `-fopenmp`.

[The Windows integration smoke check](integration-check.md) documents the exact
source/command used to verify all implementations in one executable.

C retains ownership of shared seeded fixtures, CSV, all-version measurements,
plots and the final report. Use warmed repeated sequential/OpenMP/GPU runs on
the same machine before drawing end-to-end speedup or crossover conclusions.

## Reference material

- [Repository review and scope](repository-review.md)
- [NVIDIA CUDA 13.0 Windows installation guide](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-microsoft-windows/index.html)
- [NVIDIA CUDA C++ programming guide](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html)
- [Versioned CUDA redistribution manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.0.2.json)
- [Microsoft Windows SDK C++ NuGet package](https://www.nuget.org/packages/Microsoft.Windows.SDK.CPP/10.0.26100.3916)
