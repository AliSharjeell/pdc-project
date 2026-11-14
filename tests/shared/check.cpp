// Person C: shared validation suite (CPU-only; no GPU needed).
// Checks the shared generator, the shared verifier, the sequential baseline against an
// independent double-precision oracle, and every OpenMP version against sequential.
#include "matmul.hpp"
#include "inputs.hpp"
#include "verify.hpp"
#include <cmath>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int checks = 0;
static void require(bool condition, const std::string& message) {
    ++checks;
    if (!condition) throw std::runtime_error("FAILED: " + message);
}

static void test_generator() {
    using namespace pdc_shared;
    const int n = 33;
    const auto count = element_count(n);
    std::vector<float> a1(count), b1(count), a2(count), b2(count), a3(count), b3(count);
    generate_inputs(a1, b1, n, "random", 2026);
    generate_inputs(a2, b2, n, "random", 2026);
    generate_inputs(a3, b3, n, "random", 2027);
    require(a1 == a2 && b1 == b2, "same seed gives identical inputs");
    require(a1 != a3 && b1 != b3, "different seed gives different inputs");

    // Same formula as Person A/B: first two mt19937(2026) outputs become A[0] then B[0].
    std::mt19937 rng(2026);
    const float first = static_cast<float>(rng() >> 8) / 16777215.0f * 2.0f - 1.0f;
    const float second = static_cast<float>(rng() >> 8) / 16777215.0f * 2.0f - 1.0f;
    require(a1[0] == first && b1[0] == second, "matches Person A/B generator formula");

    for (std::size_t i = 0; i < count; ++i)
        require(std::abs(a1[i]) <= 1.0f && std::abs(b1[i]) <= 1.0f, "random stays in [-1,1]");

    std::vector<float> a(count), b(count);
    generate_inputs(a, b, n, "identity", 2026);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c)
            require(b[r * n + c] == (r == c ? 1.0f : 0.0f), "identity B");
    generate_inputs(a, b, n, "ones", 2026);
    for (std::size_t i = 0; i < count; ++i) require(a[i] == 1.0f && b[i] == 1.0f, "ones");
    generate_inputs(a, b, n, "small", 2026);
    for (std::size_t i = 0; i < count; ++i) require(std::abs(a[i]) <= 0.01f, "small scale");
    generate_inputs(a, b, n, "large", 2026);
    bool saw_large = false;
    for (std::size_t i = 0; i < count; ++i) {
        require(std::abs(a[i]) <= 100.0f, "large scale");
        saw_large = saw_large || std::abs(a[i]) > 10.0f;
    }
    require(saw_large, "large input really contains large values");
    generate_inputs(a, b, n, "mixed", 2026);
    bool tiny = false, huge = false;
    for (std::size_t i = 0; i < count; ++i) {
        tiny = tiny || std::abs(a[i]) < 0.01f;
        huge = huge || std::abs(a[i]) > 10.0f;
    }
    require(tiny && huge, "mixed contains both tiny and huge magnitudes");

    bool rejected = false;
    try { generate_inputs(a, b, n, "bogus", 1); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "unknown input kind rejected");
    rejected = false;
    try { element_count(0); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "N=0 rejected");
    std::vector<float> wrong(3);
    rejected = false;
    try { generate_inputs(wrong, wrong, n, "random", 1); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "wrong buffer size rejected");
}

static void test_verifier() {
    using namespace pdc_shared;
    const float ref[] = {0.0f, 1.0f, -5.0f, 1000.0f};
    float same[] = {0.0f, 1.0f, -5.0f, 1000.0f};
    require(compare(same, ref, 4).ok, "identical arrays accepted");

    float near_ok[] = {0.0009f, 1.0f + 0.0019f, -5.0f - 0.005f, 1000.0f + 1.0f};
    require(compare(near_ok, ref, 4).ok, "errors inside tolerance accepted (tolerance scales with magnitude)");

    float too_far[] = {0.0f, 1.0f, -5.0f, 1000.0f + 1.5f};   // limit is 0.001+1.0 = 1.001
    const auto bad = compare(too_far, ref, 4);
    require(!bad.ok && bad.first_bad == 3, "error outside tolerance rejected, index reported");

    float small_bad[] = {0.002f, 1.0f, -5.0f, 1000.0f};      // limit at 0 is 0.001
    require(!compare(small_bad, ref, 4).ok, "error near zero uses the absolute part");

    float nan_out[] = {0.0f, std::nanf(""), -5.0f, 1000.0f};
    require(!compare(nan_out, ref, 4).ok, "NaN output rejected");
    float inf_out[] = {0.0f, 1.0f, INFINITY, 1000.0f};
    require(!compare(inf_out, ref, 4).ok, "Inf output rejected");
    float nan_ref[] = {0.0f, std::nanf(""), -5.0f, 1000.0f};
    require(!compare(same, nan_ref, 4).ok, "NaN reference rejected");
    require(compare(near_ok, ref, 4).max_abs_error > 0.9, "max error is reported");
}

// Independent double-precision oracle with a standard rounding-error bound.
static void test_sequential_vs_oracle() {
    using namespace pdc_shared;
    const double unit_roundoff = 5.960464477539063e-8;   // 2^-24
    for (int n : {1, 2, 7, 17, 33}) {
        for (const auto& kind : input_kinds()) {
            const auto count = element_count(n);
            std::vector<float> a(count), b(count), c(count, -123.0f);
            generate_inputs(a, b, n, kind, 2026);
            pdc::matmul_sequential(a.data(), b.data(), c.data(), n);
            for (int r = 0; r < n; ++r)
                for (int col = 0; col < n; ++col) {
                    double exact = 0, magnitude = 0;
                    for (int k = 0; k < n; ++k) {
                        const double product = static_cast<double>(a[r * n + k]) * b[k * n + col];
                        exact += product; magnitude += std::abs(product);
                    }
                    const double bound = 2.0 * n * unit_roundoff * magnitude + 1e-30;
                    require(std::isfinite(c[r * n + col]) &&
                            std::abs(c[r * n + col] - exact) <= bound,
                            "sequential matches double oracle (" + kind + ", n=" + std::to_string(n) + ")");
                }
            if (kind == "identity")
                for (std::size_t i = 0; i < count; ++i) require(c[i] == a[i], "A x I == A exactly");
            if (kind == "ones")
                for (std::size_t i = 0; i < count; ++i) require(c[i] == static_cast<float>(n), "ones x ones == n");
        }
    }
}

static void test_openmp_vs_sequential() {
    using namespace pdc_shared;
    omp_set_dynamic(0);
    for (int n : {1, 2, 17, 33, 65}) {
        for (const auto& kind : {std::string("random"), std::string("mixed"), std::string("large")}) {
            const auto count = element_count(n);
            std::vector<float> a(count), b(count), ref(count), out(count);
            generate_inputs(a, b, n, kind, 2026);
            pdc::matmul_sequential(a.data(), b.data(), ref.data(), n);
            for (auto strategy : {pdc::CpuStrategy::rows, pdc::CpuStrategy::collapsed, pdc::CpuStrategy::tiled})
                for (auto schedule : {pdc::CpuSchedule::static_schedule, pdc::CpuSchedule::dynamic, pdc::CpuSchedule::guided})
                    for (int threads : {1, 4, 12})
                        for (int tile : {16, 32, 64}) {
                            pdc::CpuOptions options;
                            options.threads = threads; options.tile_size = tile;
                            options.strategy = strategy; options.schedule = schedule;
                            std::fill(out.begin(), out.end(), std::nanf(""));   // must be fully overwritten
                            pdc::matmul_openmp(a.data(), b.data(), out.data(), n, options);
                            const auto result = compare(out.data(), ref.data(), count);
                            require(result.ok, "OpenMP matches sequential (" + kind + ", n=" + std::to_string(n) +
                                    ", threads=" + std::to_string(threads) + ", tile=" + std::to_string(tile) + ")");
                        }
        }
    }
}

int main() {
    try {
        test_generator();
        test_verifier();
        test_sequential_vs_oracle();
        test_openmp_vs_sequential();
        std::cout << "PASS: " << checks << " shared checks (generator, verifier, sequential oracle, OpenMP vs sequential)\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
