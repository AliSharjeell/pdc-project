#pragma once
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Person B's local fixtures only. C owns the final shared generator and CSV.
namespace gpu_test {
inline std::size_t count(int n) {
    if (n <= 0) throw std::invalid_argument("N must be positive");
    const auto width = static_cast<std::size_t>(n);
    if (width > std::vector<float>().max_size() / width)
        throw std::invalid_argument("matrix count exceeds vector capacity");
    return width * width;
}
inline void fill(std::vector<float>& a, std::vector<float>& b, int n,
                 const std::string& kind, unsigned seed) {
    std::mt19937 rng(seed);
    auto random = [&] { return static_cast<float>(rng() >> 8) / 16777215.0f * 2.0f - 1.0f; };
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = random(); b[i] = random();
        if (kind == "identity") b[i] = i / n == i % n ? 1.0f : 0.0f;
        else if (kind == "left-identity") a[i] = i / n == i % n ? 1.0f : 0.0f;
        else if (kind == "zero") a[i] = 0;
        else if (kind == "ones") a[i] = b[i] = 1;
        else if (kind == "pattern") {
            a[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 7;
            b[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 5;
        } else if (kind == "mixed") {
            const float scales[] = {0.01f, 1.0f, 100.0f};
            a[i] *= scales[i % 3]; b[i] *= scales[(i / n) % 3];
        } else if (kind == "small") { a[i] *= 0.01f; b[i] *= 0.01f; }
        else if (kind == "large") { a[i] *= 100; b[i] *= 100; }
        else if (kind != "random") throw std::invalid_argument("unknown fixture: " + kind);
    }
}
inline double verify(const std::vector<float>& actual, const std::vector<float>& expected,
                     const std::string& context) {
    double maximum = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
            error > 0.001 + 0.001 * std::abs(static_cast<double>(expected[i])))
            throw std::runtime_error(context + " mismatch at index " + std::to_string(i) +
                ": expected=" + std::to_string(expected[i]) + " actual=" + std::to_string(actual[i]));
        if (error > maximum) maximum = error;
    }
    return maximum;
}
} // namespace gpu_test
