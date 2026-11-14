#pragma once
// Person C: ONE shared input generator for every version (sequential, OpenMP, CUDA).
// Uses the same mt19937 + "top 24 bits -> [-1,1]" formula as Person A's and Person B's
// local tools, so seed 2026 gives the same numbers as their earlier runs.
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace pdc_shared {

inline const std::vector<std::string>& input_kinds() {
    static const std::vector<std::string> kinds{
        "random", "mixed", "small", "large", "pattern", "identity", "ones"};
    return kinds;
}

inline bool is_known_kind(const std::string& kind) {
    for (const auto& known : input_kinds())
        if (known == kind) return true;
    return false;
}

// n*n with overflow protection.
inline std::size_t element_count(int n) {
    if (n <= 0) throw std::invalid_argument("N must be positive");
    const auto width = static_cast<std::size_t>(n);
    if (width > std::vector<float>().max_size() / width)
        throw std::invalid_argument("matrix size is too large");
    return width * width;
}

// Fill A and B (both already sized n*n).
//   random   : dense values in [-1, 1]
//   mixed    : random, A scaled by 0.01/1/100 along columns, B along rows (cancellation stress)
//   small    : random * 0.01          large : random * 100
//   pattern  : repeating small signed fixture (ignores seed)
//   identity : A random, B = identity (so C must equal A)
//   ones     : all ones (every C element must equal n)
inline void generate_inputs(std::vector<float>& a, std::vector<float>& b, int n,
                            const std::string& kind, unsigned seed) {
    if (!is_known_kind(kind)) throw std::invalid_argument("unknown input kind: " + kind);
    const std::size_t count = element_count(n);
    if (a.size() != count || b.size() != count)
        throw std::invalid_argument("A and B must already hold n*n elements");
    const auto width = static_cast<std::size_t>(n);
    std::mt19937 rng(seed);
    auto random_value = [&rng] {
        return static_cast<float>(rng() >> 8) / 16777215.0f * 2.0f - 1.0f;
    };
    for (std::size_t i = 0; i < count; ++i) {
        a[i] = random_value();   // order matters: A then B for every element
        b[i] = random_value();
        if (kind == "mixed") {
            const float scales[] = {0.01f, 1.0f, 100.0f};
            a[i] *= scales[i % 3];
            b[i] *= scales[(i / width) % 3];
        } else if (kind == "small") {
            a[i] *= 0.01f; b[i] *= 0.01f;
        } else if (kind == "large") {
            a[i] *= 100.0f; b[i] *= 100.0f;
        } else if (kind == "pattern") {
            a[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 7;
            b[i] = static_cast<float>(static_cast<int>(i % 7) - 3) / 5;
        } else if (kind == "identity") {
            b[i] = (i / width == i % width) ? 1.0f : 0.0f;
        } else if (kind == "ones") {
            a[i] = 1.0f; b[i] = 1.0f;
        }
    }
}

} // namespace pdc_shared
