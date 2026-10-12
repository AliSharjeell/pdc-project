# Windows integration smoke check

This development check confirms that the existing sequential/OpenMP sources
and the new CUDA function can coexist in one MSVC executable. It does not
replace C's shared benchmark runner. The output is in [integration-check.txt](integration-check.txt).

Save the following as `build/integration-check.cpp` (build/ is ignored):

```cpp
#include "matmul.hpp"
#include "../src/cuda/fixtures.hpp"
#include <iostream>
int main() {
    try {
        const int n = 33;
        std::vector<float> a(n*n), b(n*n), ref(n*n), c(n*n);
        gpu_test::fill(a, b, n, "mixed", 2026);
        pdc::matmul_sequential(a.data(), b.data(), ref.data(), n);
        for (auto strategy : {pdc::CpuStrategy::rows, pdc::CpuStrategy::collapsed, pdc::CpuStrategy::tiled}) {
            pdc::CpuOptions options;
            options.strategy = strategy; options.threads = 4;
            pdc::matmul_openmp(a.data(), b.data(), c.data(), n, options);
            gpu_test::verify(c, ref, "OpenMP integration");
        }
        for (auto strategy : {pdc::CudaStrategy::naive, pdc::CudaStrategy::tiled})
            for (int block : {8,16,32}) {
                pdc::matmul_cuda(a.data(), b.data(), c.data(), n, {block,strategy});
                gpu_test::verify(c, ref, "CUDA integration");
            }
        std::cout << "PASS: single MSVC executable links sequential, all three OpenMP strategies and all six CUDA configurations; mixed N=33\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
```

In an x64 MSVC developer shell with nvcc and Windows SDK available, from the
repository root (one command):

```powershell
nvcc -std=c++17 -O3 -arch=sm_86 -Iinclude -Xcompiler /W4,/openmp:llvm,/fp:strict src/cuda/matmul.cu src/cpu/sequential.cpp src/cpu/openmp.cpp build/integration-check.cpp -o build/integration-check.exe
.\build\integration-check.exe
```

MSVC's LLVM OpenMP runtime (`libomp140.x86_64.dll`) must be discoverable on PATH
when running this executable. The local test used the DLL bundled with the
installed Visual Studio Build Tools. The regular B-only build needs no OpenMP
DLL. `/openmp` alone fails for A's `omp_sched_t`/runtime scheduling APIs and ignores
collapse; `/openmp:llvm` compiled these sources and passed this integration check.
