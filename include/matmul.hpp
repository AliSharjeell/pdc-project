#pragma once

// Shared contract: contiguous, square, row-major float matrices.
// n > 0; A, B and C must be non-null, non-overlapping buffers of n*n floats.
// Each call overwrites C. Allocation, initialization and timing are caller-owned.
namespace pdc {
enum class CpuStrategy { rows, collapsed, tiled };
enum class CpuSchedule { static_schedule, dynamic, guided };
struct CpuOptions {
    int threads = 1;
    int tile_size = 32;
    int chunk_size = 1;
    CpuStrategy strategy = CpuStrategy::rows;
    CpuSchedule schedule = CpuSchedule::static_schedule;
};

void matmul_sequential(const float* a, const float* b, float* c, int n);
void matmul_openmp(const float* a, const float* b, float* c, int n,
                   const CpuOptions& options = {});

// Interface reservation for Person B; there is no CUDA implementation yet.
enum class CudaStrategy { naive, tiled };
struct CudaOptions {
    int block_size = 16;
    CudaStrategy strategy = CudaStrategy::naive;
};
struct GpuTimes {
    double host_to_device_ms = 0;
    double kernel_ms = 0;
    double device_to_host_ms = 0;
    double total_ms = 0;
};
// Host pointers; B measures allocation/copies/kernel in total_ms and documents
// repeat/warm-up behavior. Returns after C is available on the host.
GpuTimes matmul_cuda(const float* a, const float* b, float* c, int n,
                     const CudaOptions& options = {});
} // namespace pdc
