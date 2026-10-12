# Pre-merge verification

Rechecked on 2026-10-12 on the documented i5-10400 / RTX 3060 machine.

- Reviewed CUDA indexing, incomplete tiles, both shared-memory barriers,
  FP32 arithmetic order, argument/device-limit validation, resource lifetimes,
  exception cleanup and timing boundaries. No blocking implementation findings.
- Rebuilt both CUDA tools with the documented Windows script and reran the full
  suite: **1,512 GPU output checks + 11 invalid-input checks passed**.
- Rebuilt the existing GCC/OpenMP CPU tools and reran their full suite:
  **4,525 CPU output checks + five invalid-input checks passed**.
- Reran all 11 malformed timing CLI cases; each returned the expected error.
- Reran mixed N=1025 with all six CUDA configurations and three measured samples
  each; every output element matched the sequential reference.
- Recompiled and reran the documented MSVC integration smoke check using
  `/openmp:llvm`: sequential, all three OpenMP strategies and all six CUDA
  configurations passed together in one executable.
- Audited all ten original timing logs, including N=2048/4096: all six distinct
  configurations and 18 measured samples per workload were present and passed.
  Recomputed mean stage/total times, min/max totals and GFLOPS from raw samples;
  values agreed within printed rounding precision. These heavy performance
  experiments were audited rather than rerun during this verification.
- Checked PowerShell script parsing, shell build-script syntax, documentation
  links and Git whitespace checks.
- Corrected the obsolete CUDA placeholder comment and removed local-only
  publication status from the notes. Shared function signatures and CPU code
  remain unchanged.

Validation was performed locally on real GPU hardware. The repository has no
configured GitHub Actions workflow. Linux execution and Compute Sanitizer are
not part of this validation. Person C's combined performance study remains
separate from the completed Person B deliverable.
