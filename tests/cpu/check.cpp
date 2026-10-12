#include "matmul.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <vector>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    try {
        int checks = 0;
        for (int n : {1, 2, 17, 33, 65}) {
            const auto count = static_cast<std::size_t>(n) * n;
            std::vector<float> a(count), b(count), expected(count), actual(count);
            std::mt19937 random(2026);
            for (int fixture = 0; fixture < 5; ++fixture) {
                for (std::size_t i = 0; i < count; ++i) {
                    a[i] = fixture == 2 ? 1.0f : static_cast<float>(static_cast<int>(i % 11) - 5) / 7;
                    b[i] = fixture == 0 ? (i / n == i % n ? 1.0f : 0.0f) :
                           fixture == 2 ? 1.0f : static_cast<float>(static_cast<int>(i % 7) - 3) / 5;
                    if (fixture >= 3) {
                        a[i] = static_cast<float>(random() >> 8) / 16777215.0f * 2.0f - 1.0f;
                        b[i] = static_cast<float>(random() >> 8) / 16777215.0f * 2.0f - 1.0f;
                        if (fixture == 4) {
                            const float scales[] = {0.125f, 1.0f, 8.0f};
                            a[i] *= scales[i % 3];
                            b[i] *= scales[(i / n) % 3];
                        }
                    }
                }
                // Independent double-precision oracle, identity and all-ones fixtures.
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j) {
                        double sum = 0;
                        for (int k = 0; k < n; ++k)
                            sum += static_cast<double>(a[static_cast<std::size_t>(i)*n+k]) *
                                   b[static_cast<std::size_t>(k)*n+j];
                        expected[static_cast<std::size_t>(i)*n+j] = static_cast<float>(sum);
                    }
                auto verify = [&] {
                    for (std::size_t i = 0; i < count; ++i)
                        require(std::isfinite(actual[i]) &&
                                std::abs(actual[i]-expected[i]) <= 0.001f + 0.001f*std::abs(expected[i]),
                                "CPU output failed independent reference check");
                    ++checks;
                };
                std::fill(actual.begin(), actual.end(), std::numeric_limits<float>::quiet_NaN());
                pdc::matmul_sequential(a.data(), b.data(), actual.data(), n);
                verify();
                for (auto strategy : {pdc::CpuStrategy::rows, pdc::CpuStrategy::collapsed, pdc::CpuStrategy::tiled})
                    for (auto schedule : {pdc::CpuSchedule::static_schedule, pdc::CpuSchedule::dynamic, pdc::CpuSchedule::guided})
                        for (int threads : {1, 2, 4, 8, 12})
                            for (int tile : {8, 16, 32, 128}) {
                                pdc::CpuOptions options{threads, tile, 1, strategy, schedule};
                                std::fill(actual.begin(), actual.end(), 99.0f);
                                omp_set_schedule(omp_sched_guided, 3);
                                pdc::matmul_openmp(a.data(), b.data(), actual.data(), n, options);
                                omp_sched_t restored;
                                int chunk;
                                omp_get_schedule(&restored, &chunk);
                                require(restored == omp_sched_guided && chunk == 3, "schedule was not restored");
                                verify();
                            }
            }
        }
        float a = 2, b = 3, c = 0;
        for (int which = 0; which < 5; ++which) {
            bool rejected = false;
            try {
                pdc::CpuOptions options;
                if (which == 0) pdc::matmul_sequential(&a, &b, &c, 0);
                else {
                    if (which == 1) options.threads = 0;
                    if (which == 2) options.tile_size = 0;
                    if (which == 3) options.chunk_size = 0;
                    pdc::matmul_openmp(which == 4 ? nullptr : &a, &b, &c, 1, options);
                }
            } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid argument was not rejected");
        }
        std::cout << "PASS: " << checks << " CPU output checks + 5 invalid-input checks\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
