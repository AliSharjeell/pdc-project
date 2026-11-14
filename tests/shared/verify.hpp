#pragma once
// Person C: ONE shared correctness rule for every version.
// Agreed rule: |actual - reference| <= 0.001 + 0.001*|reference|, NaN/Inf rejected.
#include <cmath>
#include <cstddef>

namespace pdc_shared {

struct Comparison {
    bool ok = true;
    double max_abs_error = 0.0;        // largest |actual - reference| seen (finite values only)
    std::size_t first_bad = static_cast<std::size_t>(-1);
    float bad_expected = 0.0f, bad_actual = 0.0f;
};

inline bool within_tolerance(double actual, double expected) {
    if (!std::isfinite(actual) || !std::isfinite(expected)) return false;
    return std::abs(actual - expected) <= 0.001 + 0.001 * std::abs(expected);
}

inline Comparison compare(const float* actual, const float* expected, std::size_t count) {
    Comparison result;
    for (std::size_t i = 0; i < count; ++i) {
        const double error = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        if (std::isfinite(error) && error > result.max_abs_error) result.max_abs_error = error;
        if (result.ok && !within_tolerance(actual[i], expected[i])) {
            result.ok = false;
            result.first_bad = i;
            result.bad_expected = expected[i];
            result.bad_actual = actual[i];
        }
    }
    return result;
}

} // namespace pdc_shared
