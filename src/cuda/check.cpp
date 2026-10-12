#include "matmul.hpp"
#include "fixtures.hpp"
#include <algorithm>
#include <iostream>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void check_times(const pdc::GpuTimes& t) {
    for (double value : {t.host_to_device_ms, t.kernel_ms, t.device_to_host_ms, t.total_ms})
        require(std::isfinite(value) && value >= 0, "invalid timing value");
    require(t.total_ms > 0, "total time must be positive");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool quick = argc == 2 && std::string(argv[1]) == "--quick";
        if (argc > 1 && !quick) throw std::invalid_argument("usage: cuda-check [--quick]");
        int negative_checks = 0;
        float a_scalar = 2, b_scalar = 3, c_scalar = 0;
        for (int which = 0; which < 11; ++which) {
            bool rejected = false;
            auto options = pdc::CudaOptions{};
            if (which >= 5 && which <= 8) options.block_size = which == 5 ? 0 : which == 6 ? -8 : which == 7 ? 7 : 64;
            if (which == 9) options.strategy = static_cast<pdc::CudaStrategy>(99);
            const int n = which == 0 ? 0 : which == 1 ? -1 : which == 10 ? std::numeric_limits<int>::max() : 1;
            try {
                pdc::matmul_cuda(which == 2 ? nullptr : &a_scalar,
                                 which == 3 ? nullptr : &b_scalar,
                                 which == 4 ? nullptr : &c_scalar, n, options);
            } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid argument was accepted");
            ++negative_checks;
        }
        int checks = 0;
        const std::vector<int> sizes = quick ? std::vector<int>{1, 17, 33} :
            std::vector<int>{1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 128, 257};
        for (int n : sizes) {
            const auto count = gpu_test::count(n);
            std::vector<float> a(count), b(count), reference(count), actual(count);
            for (const std::string fixture : {"identity", "left-identity", "zero", "ones", "pattern", "random", "small", "large", "mixed"}) {
                gpu_test::fill(a, b, n, fixture, 2026);
                const auto original_a = a, original_b = b;
                pdc::matmul_sequential(a.data(), b.data(), reference.data(), n);
                // Independent double oracle with an absolute-product error
                // bound: cancellation in scaled inputs invalidates a purely
                // relative double comparison. CPU agreement is checked below
                // with the project's unchanged 0.001 + 0.001*abs(ref) rule.
                std::vector<double> oracle(count), bound(count);
                const double u = std::numeric_limits<float>::epsilon();
                const double gamma = (2.0 * n * u) / (1 - 2.0 * n * u);
                for (int row = 0; row < n; ++row)
                    for (int col = 0; col < n; ++col) {
                        double sum = 0, absolute_products = 0;
                        for (int k = 0; k < n; ++k) {
                            const double product = static_cast<double>(a[static_cast<std::size_t>(row)*n+k]) * b[static_cast<std::size_t>(k)*n+col];
                            sum += product; absolute_products += std::abs(product);
                        }
                        const auto i = static_cast<std::size_t>(row)*n+col;
                        oracle[i] = sum; bound[i] = 1e-6 + gamma * absolute_products;
                    }
                for (auto strategy : {pdc::CudaStrategy::naive, pdc::CudaStrategy::tiled})
                    for (int block : {8, 16, 32}) {
                        // Two calls prove overwrite behavior and resource reuse.
                        for (int repeat = 0; repeat < 2; ++repeat) {
                            std::fill(actual.begin(), actual.end(), repeat ? 123.0f : std::numeric_limits<float>::quiet_NaN());
                            check_times(pdc::matmul_cuda(a.data(), b.data(), actual.data(), n, {block, strategy}));
                            gpu_test::verify(actual, reference, fixture + " N=" + std::to_string(n) + " block=" + std::to_string(block));
                            for (std::size_t i = 0; i < count; ++i) {
                                require(std::abs(actual[i] - oracle[i]) <= bound[i], "independent double bound failed");
                                if (fixture == "ones") require(actual[i] == static_cast<float>(n), "ones result failed");
                                if (fixture == "zero") require(actual[i] == 0, "zero result failed");
                                if (fixture == "identity") require(actual[i] == a[i], "right identity failed");
                                if (fixture == "left-identity") require(actual[i] == b[i], "left identity failed");
                            }
                            require(a == original_a && b == original_b, "input matrix was modified");
                            ++checks;
                        }
                    }
            }
            std::cout << "PASS N=" << n << '\n';
        }
        std::cout << "PASS: " << checks << " GPU output checks + " << negative_checks
                  << " invalid-input checks; all six configurations, repeated calls, independent double oracle\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n'; return 1;
    }
}
