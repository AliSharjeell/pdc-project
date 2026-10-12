#include "matmul.hpp"
#include "fixtures.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    try {
        if (argc > 5) throw std::invalid_argument("usage: cuda-timing [N] [repeats] [--input=random|mixed|pattern|small|large] [--seed=2026]");
        auto positive = [](const char* text) {
            std::size_t used = 0;
            const std::string input(text);
            const int value = std::stoi(input, &used);
            if (used != input.size() || value <= 0) throw std::invalid_argument("N and repeats must be positive integers");
            return value;
        };
        const int n = argc > 1 ? positive(argv[1]) : 128;
        const int repeats = argc > 2 ? positive(argv[2]) : 3;
        std::string input = "random";
        unsigned seed = 2026;
        for (int i = 3; i < argc; ++i) {
            const std::string option(argv[i]);
            if (option.rfind("--input=", 0) == 0) input = option.substr(8);
            else if (option.rfind("--seed=", 0) == 0) {
                const auto value = option.substr(7);
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::invalid_argument("seed must be an unsigned integer");
                const auto parsed = std::stoull(value);
                if (parsed > std::numeric_limits<unsigned>::max()) throw std::invalid_argument("seed exceeds unsigned range");
                seed = static_cast<unsigned>(parsed);
            } else throw std::invalid_argument("unknown option: " + option);
        }
        if (input != "random" && input != "mixed" && input != "pattern" && input != "small" && input != "large")
            throw std::invalid_argument("unknown input kind: " + input);
        int device = 0, driver = 0, runtime = 0;
        cudaDeviceProp properties{};
        auto check = [](cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        };
        check(cudaGetDevice(&device)); check(cudaGetDeviceProperties(&properties, device));
        check(cudaDriverGetVersion(&driver)); check(cudaRuntimeGetVersion(&runtime));
        std::cout << "GPU development timings; N=" << n << "; repeats=" << repeats
                  << "; input=" << input << "; seed=" << seed << '\n'
                  << "device=" << properties.name << "; compute=" << properties.major << '.' << properties.minor
                  << "; driver_api=" << driver << "; runtime=" << runtime
                  << "; memory_MiB=" << properties.totalGlobalMem / (1024*1024) << '\n'
                  << "One full-call warm-up per configuration; every measured result checked outside timings.\n"
                  << "Stage times: CUDA events. Total: host wall time including allocation, transfers, synchronization and cleanup.\n";
        const auto count = gpu_test::count(n);
        std::vector<float> a(count), b(count), reference(count), output(count);
        gpu_test::fill(a, b, n, input, seed);
        // Warm the CPU code on a small matrix; avoid an extra O(N^3) full-size
        // baseline just for warm-up. Record exactly one full reference call.
        float wa = 2, wb = 3, wc = 0;
        pdc::matmul_sequential(&wa, &wb, &wc, 1);
        const auto start = std::chrono::steady_clock::now();
        pdc::matmul_sequential(a.data(), b.data(), reference.data(), n);
        const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        std::cout << std::fixed << std::setprecision(6)
                  << "sequential_reference_ms=" << cpu_ms << " samples=1 (validation reference only)\n";
        for (auto strategy : {pdc::CudaStrategy::naive, pdc::CudaStrategy::tiled})
            for (int block : {8, 16, 32}) {
                const pdc::CudaOptions options{block, strategy};
                pdc::matmul_cuda(a.data(), b.data(), output.data(), n, options);
                gpu_test::verify(output, reference, "warm-up");
                pdc::GpuTimes mean;
                double max_error = 0, min_total = std::numeric_limits<double>::max(), max_total = 0;
                for (int r = 0; r < repeats; ++r) {
                    const auto time = pdc::matmul_cuda(a.data(), b.data(), output.data(), n, options);
                    for (double value : {time.host_to_device_ms, time.kernel_ms, time.device_to_host_ms, time.total_ms})
                        if (!std::isfinite(value) || value < 0) throw std::runtime_error("invalid CUDA timing");
                    if (time.kernel_ms <= 0 || time.total_ms <= 0) throw std::runtime_error("timer could not resolve call");
                    mean.host_to_device_ms += time.host_to_device_ms / repeats;
                    mean.kernel_ms += time.kernel_ms / repeats;
                    mean.device_to_host_ms += time.device_to_host_ms / repeats;
                    mean.total_ms += time.total_ms / repeats;
                    min_total = std::min(min_total, time.total_ms); max_total = std::max(max_total, time.total_ms);
                    max_error = std::max(max_error, gpu_test::verify(output, reference, "measured sample " + std::to_string(r)));
                    std::cout << "sample strategy=" << (strategy == pdc::CudaStrategy::naive ? "naive" : "tiled")
                              << " block=" << block << " repeat=" << r+1
                              << " h2d_ms=" << time.host_to_device_ms << " kernel_ms=" << time.kernel_ms
                              << " d2h_ms=" << time.device_to_host_ms << " total_ms=" << time.total_ms << " PASS\n";
                }
                const double operations = 2.0 * n * n * n;
                std::cout << "mean strategy=" << (strategy == pdc::CudaStrategy::naive ? "naive" : "tiled")
                          << " block=" << block << " h2d_ms=" << mean.host_to_device_ms
                          << " kernel_ms=" << mean.kernel_ms << " d2h_ms=" << mean.device_to_host_ms
                          << " total_ms=" << mean.total_ms << " min_total_ms=" << min_total << " max_total_ms=" << max_total
                          << " kernel_GFLOPS=" << operations / (mean.kernel_ms * 1e6)
                          << " total_GFLOPS=" << operations / (mean.total_ms * 1e6)
                          << " max_abs_error=" << max_error << " PASS\n";
            }
        std::cout << "PASS: all six CUDA configurations matched sequential on every measured sample.\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n'; return 1;
    }
}
