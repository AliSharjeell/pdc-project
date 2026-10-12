# Person B — CUDA

Your implementation goes here. Start with `matmul_cuda` from `include/matmul.hpp`.
Build naive first; then shared-memory tiling. Test blocks 8, 16, 32.
Check against the CPU baseline. Record H2D, kernel, D2H, and total time separately.
Document your build command and findings in `docs/person-b/`.
