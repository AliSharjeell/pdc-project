#include "matmul.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace pdc {
namespace {
void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

// Own resources even when a later CUDA call throws. Explicit release on the
// successful path also reports cleanup errors; destructors never throw.
struct Buffer {
    float* data = nullptr;
    ~Buffer() { if (data) cudaFree(data); }
    void allocate(std::size_t bytes) { check(cudaMalloc(&data, bytes), "cudaMalloc"); }
    void release() { check(cudaFree(data), "cudaFree"); data = nullptr; }
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create stream"); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
    void release() { check(cudaStreamDestroy(value), "destroy stream"); value = nullptr; }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};
struct Event {
    cudaEvent_t value = nullptr;
    Event() { check(cudaEventCreate(&value), "create event"); }
    ~Event() { if (value) cudaEventDestroy(value); }
    void record(cudaStream_t stream) { check(cudaEventRecord(value, stream), "record event"); }
    void release() { check(cudaEventDestroy(value), "destroy event"); value = nullptr; }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};
double elapsed(const Event& start, const Event& end) {
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start.value, end.value), "elapsed event time");
    return ms;
}

__global__ void naive_kernel(const float* a, const float* b, float* c, int n) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto width = static_cast<std::size_t>(n);
    if (row >= width || col >= width) return;
    float sum = 0;
    for (int k = 0; k < n; ++k)
        // Preserve the baseline's separate FP32 multiply and add. FMA changes
        // rounding and can break the agreed tolerance on cancellation cases.
        sum = __fadd_rn(sum, __fmul_rn(a[row * width + k], b[k * width + col]));
    c[row * width + col] = sum;
}

template<int Tile>
__global__ void tiled_kernel(const float* a, const float* b, float* c, int n) {
    __shared__ float tile_a[Tile][Tile];
    __shared__ float tile_b[Tile][Tile];
    const int x = threadIdx.x, y = threadIdx.y;
    const std::size_t row = static_cast<std::size_t>(blockIdx.y) * Tile + y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * Tile + x;
    const auto width = static_cast<std::size_t>(n);
    float sum = 0;
    for (std::size_t start = 0; start < width; start += Tile) {
        tile_a[y][x] = row < width && start + x < width ? a[row * width + start + x] : 0;
        tile_b[y][x] = start + y < width && col < width ? b[(start + y) * width + col] : 0;
        // Edge threads must participate in BOTH barriers, including threads
        // whose output is outside C. Zero padding handles incomplete tiles.
        __syncthreads();
        for (int k = 0; k < Tile; ++k)
            sum = __fadd_rn(sum, __fmul_rn(tile_a[y][k], tile_b[k][x]));
        __syncthreads(); // No thread overwrites a tile still being read.
    }
    if (row < width && col < width) c[row * width + col] = sum;
}
} // namespace

GpuTimes matmul_cuda(const float* a, const float* b, float* c, int n,
                     const CudaOptions& options) {
    if (n <= 0 || !a || !b || !c)
        throw std::invalid_argument("positive n and non-null host pointers required");
    if (options.block_size != 8 && options.block_size != 16 && options.block_size != 32)
        throw std::invalid_argument("CUDA block size must be 8, 16 or 32");
    if (options.strategy != CudaStrategy::naive && options.strategy != CudaStrategy::tiled)
        throw std::invalid_argument("unknown CUDA strategy");
    const auto width = static_cast<std::size_t>(n);
    if (width > std::numeric_limits<std::size_t>::max() / sizeof(float) / width)
        throw std::invalid_argument("matrix byte count overflows size_t");
    const std::size_t bytes = width * width * sizeof(float);
    const auto start = std::chrono::steady_clock::now();
    int device = 0;
    check(cudaGetDevice(&device), "get current device");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "get device properties");
    const int tile = options.block_size;
    const unsigned grid_width = 1u + static_cast<unsigned>(n - 1) / tile;
    if (tile * tile > properties.maxThreadsPerBlock || tile > properties.maxThreadsDim[0] ||
        tile > properties.maxThreadsDim[1] || grid_width > static_cast<unsigned>(properties.maxGridSize[0]) ||
        grid_width > static_cast<unsigned>(properties.maxGridSize[1]) ||
        (options.strategy == CudaStrategy::tiled &&
         2 * tile * tile * sizeof(float) > properties.sharedMemPerBlock))
        throw std::invalid_argument("launch dimensions exceed current device limits");

    Buffer da, db, dc;
    da.allocate(bytes); db.allocate(bytes); dc.allocate(bytes);
    Stream stream;
    Event begin, copied_in, computed, copied_out;
    begin.record(stream.value);
    check(cudaMemcpyAsync(da.data, a, bytes, cudaMemcpyHostToDevice, stream.value), "copy A H2D");
    check(cudaMemcpyAsync(db.data, b, bytes, cudaMemcpyHostToDevice, stream.value), "copy B H2D");
    copied_in.record(stream.value);
    const dim3 block(tile, tile), grid(grid_width, grid_width);
    if (options.strategy == CudaStrategy::naive)
        naive_kernel<<<grid, block, 0, stream.value>>>(da.data, db.data, dc.data, n);
    else {
        switch (tile) {
        case 8: tiled_kernel<8><<<grid, block, 0, stream.value>>>(da.data, db.data, dc.data, n); break;
        case 16: tiled_kernel<16><<<grid, block, 0, stream.value>>>(da.data, db.data, dc.data, n); break;
        case 32: tiled_kernel<32><<<grid, block, 0, stream.value>>>(da.data, db.data, dc.data, n); break;
        }
    }
    check(cudaGetLastError(), "matrix kernel launch");
    computed.record(stream.value);
    check(cudaMemcpyAsync(c, dc.data, bytes, cudaMemcpyDeviceToHost, stream.value), "copy C D2H");
    copied_out.record(stream.value);
    check(cudaEventSynchronize(copied_out.value), "wait for result");
    GpuTimes result;
    result.host_to_device_ms = elapsed(begin, copied_in);
    result.kernel_ms = elapsed(copied_in, computed);
    result.device_to_host_ms = elapsed(computed, copied_out);
    begin.release(); copied_in.release(); computed.release(); copied_out.release();
    stream.release();
    da.release(); db.release(); dc.release();
    result.total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    return result;
}
} // namespace pdc
