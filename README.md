# Dense Matrix Multiplication — PDC

Compare sequential C++, OpenMP CPU, and CUDA GPU multiplication.

| Person | Owns | Work |
| --- | --- | --- |
| A — Ali Sharjeel | `src/cpu/`, `tests/cpu/`, `docs/person-a/` | Sequential + OpenMP, CPU correctness and timings |
| B | `src/cuda/`, `docs/person-b/` | Naive CUDA, shared-memory tiling, block sizes 8/16/32, GPU correctness and timings |
| C | `benchmarks/`, `tests/shared/`, `results/`, `report/` | Shared inputs/checks, all-version runner, CSV, graphs, final report |

## Common agreement

- Square `N x N` matrices, contiguous row-major `float`: element `(i,j)` is `data[i*N+j]`.
- Compute `C = A * B`; overwrite C, never accumulate old output.
- Three separate buffers, each with `N*N` elements. Inputs are read-only.
- Function interface is in `include/matmul.hpp`. CUDA takes host pointers; B owns device allocation and copies.
- C chooses one fixed random seed and uses identical inputs for all versions. Compare every output element with `abs(error) <= 0.001 + 0.001*abs(reference)`; reject non-finite values.
- Final sizes: 128, 256, 512, 1024, 2048, 4096. Threads: 1, 2, 4, 8, 12. Run the final comparison on the same machine.

## Work together

1. Clone this repo. Each member creates a branch: `git switch -c person-a/cpu` (B: `person-b/cuda`, C: `person-c/benchmarks`).
2. Work in your own folders. Commit small changes, push your branch, open a pull request into `main`.
3. Agree before changing `include/matmul.hpp` or root build files. Pull latest `main` before starting new work.
4. Start with working versions, combine and verify, then optimize. Update the group with **done / next / blocker**.
5. Each person fixes their code and adds their explanation to their docs folder. C assembles the report; all three review it.

## Current status

Setup in progress. B and C folders are placeholders for their owners.
