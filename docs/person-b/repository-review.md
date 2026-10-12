# Repository review and Person B scope

Reviewed the source, build scripts, shared interface, README agreements and all
Person A notes/timing logs from main at `41d6ab9` before implementing CUDA.
There is no separate proposal, dependency manifest, CI configuration or assignment
PDF in this revision. The root README defines the workload and role agreement.

| Path | Role and state at review |
| --- | --- |
| `README.md` | Project goal, roles, numerical tolerance, experiment sizes and ownership |
| `include/matmul.hpp` | Shared CPU/GPU signatures and options; CUDA interface already reserved |
| `src/cpu/sequential.cpp` | Sequential float i-j-k reference with pointer/dimension validation |
| `src/cpu/openmp.cpp` | Row, collapsed and CPU-tiled algorithms; runtime schedule restored after calls |
| `tests/cpu/check.cpp` | Independent double oracle, 4,525 output checks, five invalid-input checks |
| `src/cpu/timing.cpp` | CPU-only calibrated measurements; seed 2026; pattern/random/mixed inputs |
| `build-cpu.ps1`, `build-cpu.sh` | GCC/OpenMP builds for CPU tools |
| `docs/person-a/` | CPU explanation, historical pattern timings, random sweep, 2048 and mixed 1025 logs |
| `src/cuda/`, `docs/person-b/` | Person B placeholders to implement |
| `benchmarks/`, `tests/shared/`, `results/`, `report/`, `docs/person-c/` | Person C's shared benchmark/report work; still placeholders |
| `.gitignore` | Excludes build outputs and generated final result files |

Person B must deliver naive/shared-memory CUDA, all three block sizes, GPU checks,
separate transfer/kernel/total timings and documentation. The shared header already
contains everything needed. B's implementation/build artifacts stay in
`src/cuda/` and `docs/person-b/`; the root README now links the completed CUDA
work. The shared header's CUDA placeholder comment is updated; its declarations,
CPU sources and root build scripts are unchanged.

Important integration constraints:

- Positive N; three separate, non-overlapping host arrays of N*N floats; every
  call overwrites C and leaves A/B unchanged. The caller owns allocation and
  input generation. The implementation does not validate caller buffer lengths
  or overlap: these are the shared interface's preconditions.
- Validate all output elements with `abs(error) <= 0.001 + 0.001*abs(reference)`;
  reject nonfinite values. The float sequential result is the agreement target.
- CUDA configurations are naive/tiled crossed with square blocks 8/16/32. Main
  workloads are 128/256/512/1024/2048/4096; odd sizes test incomplete tiles.
- A's existing logs use an i7-12700H. They cannot establish crossover against
  this i5-10400/RTX 3060 machine. B's local runner records one CPU reference call
  for validation; it is not C's repeated, all-version performance comparison.
- GPU total includes allocation/copies/kernel. Comparing only kernel time to a
  complete CPU call would answer a different question from end-to-end speedup.
- C must use a consistent host C++ compiler/ABI when linking the implementations.
  The Windows GPU build uses MSVC; existing GCC CPU binaries are separate tools.

The existing CPU suite was rebuilt and passed on this machine during B's work.
The final CSV, plots, CPU thread/schedule sweep and final report remain Person C's
deliverables, with this implementation ready for direct linking.
