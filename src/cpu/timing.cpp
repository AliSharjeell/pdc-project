#include "matmul.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// A's local CPU experiment only. C owns shared inputs and the all-version runner.
int main(int argc, char** argv) {
    try {
        if (argc > 5) throw std::invalid_argument("usage: cpu-timing [N] [repeats] [--sweep] [--input=pattern|random|mixed]");
        auto positive = [](const char* text) {
            std::size_t used;
            const std::string input(text);
            const int value = std::stoi(input, &used);
            if (used != input.size() || value <= 0) throw std::invalid_argument("N and repeats must be positive integers");
            return value;
        };
        const int n = argc > 1 ? positive(argv[1]) : 128;
        const int repeats = argc > 2 ? positive(argv[2]) : 3;
        bool sweep = false;
        std::string input_kind = "random";
        for (int argument = 3; argument < argc; ++argument) {
            const std::string option(argv[argument]);
            if (option == "--sweep") sweep = true;
            else if (option == "--input=pattern") input_kind = "pattern";
            else if (option == "--input=random") input_kind = "random";
            else if (option == "--input=mixed") input_kind = "mixed";
            else throw std::invalid_argument("unknown option: " + option);
        }
        // Guard count multiplication before allocating.
        const auto size = static_cast<std::size_t>(n);
        if (size > std::vector<float>().max_size() / size)
            throw std::invalid_argument("matrix size is too large");
        const auto count = size * size;
        std::vector<float> a(count), b(count), reference(count), output(count);
        // Fixed seed makes A's local experiments reproducible. C owns the
        // final shared generator, and may choose its own documented seed.
        const unsigned seed = 2026;
        std::mt19937 random(seed);
        auto random_value = [&] {
            // Use the top 24 bits to produce a float in [-1, 1].
            return static_cast<float>(random() >> 8) / 16777215.0f * 2.0f - 1.0f;
        };
        for (std::size_t i = 0; i < count; ++i) {
            if (input_kind == "pattern") {
                a[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 7;
                b[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 5;
            } else {
                a[i] = random_value();
                b[i] = random_value();
                if (input_kind == "mixed") {
                    const float scales[] = {0.01f, 1.0f, 100.0f};
                    a[i] *= scales[i % 3];
                    b[i] *= scales[(i / size) % 3];
                }
            }
        }
        omp_set_dynamic(0);
        std::cout << "CPU development timings; N=" << n << "; repeats=" << repeats
                  << "; processors=" << omp_get_num_procs()
                  << "; input=" << input_kind << "; seed="
                  << (input_kind == "pattern" ? "n/a" : std::to_string(seed)) << '\n';
        std::cout << "Warm-up + calibration; samples batch calls for >=50 ms to avoid coarse timer resolution.\n";
        auto measure = [&](auto multiply, std::vector<float>& target) {
            multiply();
            int batch = 1;
            while (true) {
                const double start = omp_get_wtime();
                for (int call = 0; call < batch; ++call) multiply();
                if (omp_get_wtime() - start >= 0.05) break;
                if (batch > 1000000) throw std::runtime_error("timer could not resolve CPU calls");
                batch *= 2;
            }
            double total = 0;
            for (int r = 0; r < repeats; ++r) {
                const double start = omp_get_wtime();
                for (int call = 0; call < batch; ++call) multiply();
                total += omp_get_wtime() - start;
                // Validate outside timer on EVERY measured batch.
                if (&target != &reference)
                    for (std::size_t i = 0; i < count; ++i)
                        if (!std::isfinite(target[i]) || std::abs(target[i] - reference[i]) >
                            0.001f + 0.001f * std::abs(reference[i]))
                            throw std::runtime_error("CPU timing output failed correctness check");
            }
            return total / repeats / batch;
        };
        const double baseline = measure([&] {
            pdc::matmul_sequential(a.data(), b.data(), reference.data(), n);
        }, reference);
        std::cout << std::fixed << std::setprecision(3);
        auto print = [&](const std::string& label, double seconds, int threads) {
            const double speedup = baseline / seconds;
            std::cout << label << " mean_ms=" << seconds * 1000
                      << " speedup=" << speedup << " efficiency=" << speedup / threads
                      << " GFLOPS=" << 2.0 * n * n * n / seconds / 1e9 << '\n';
        };
        print("sequential", baseline, 1);
        for (auto strategy : {pdc::CpuStrategy::rows, pdc::CpuStrategy::collapsed, pdc::CpuStrategy::tiled})
            for (auto schedule : {pdc::CpuSchedule::static_schedule, pdc::CpuSchedule::dynamic, pdc::CpuSchedule::guided})
                for (int threads : {1, 2, 4, 8, 12})
                    for (int tile : {16, 32, 64}) {
                        if (!sweep && (schedule != pdc::CpuSchedule::static_schedule || threads != 4 || tile != 32)) continue;
                        if (strategy != pdc::CpuStrategy::tiled && tile != 32) continue;
                        const char* strategy_name = strategy == pdc::CpuStrategy::rows ? "rows" :
                            strategy == pdc::CpuStrategy::collapsed ? "collapsed" : "tiled";
                        const char* schedule_name = schedule == pdc::CpuSchedule::static_schedule ? "static" :
                            schedule == pdc::CpuSchedule::dynamic ? "dynamic" : "guided";
                        const pdc::CpuOptions options{threads, tile, 1, strategy, schedule};
                        const double seconds = measure([&] {
                            pdc::matmul_openmp(a.data(), b.data(), output.data(), n, options);
                        }, output);
                        print(std::string(strategy_name) + " schedule=" + schedule_name +
                              " threads=" + std::to_string(threads) + " tile=" +
                              (strategy == pdc::CpuStrategy::tiled ? std::to_string(tile) : "n/a"), seconds, threads);
                    }
        std::cout << "PASS: all timed OpenMP outputs matched sequential.\n";
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
