#include "matmul.hpp"
#include <cstddef>
#include <stdexcept>

namespace pdc {
void matmul_sequential(const float* a, const float* b, float* c, int n) {
    if (n <= 0 || !a || !b || !c)
        throw std::invalid_argument("positive n and valid matrix pointers required");
    const auto size = static_cast<std::size_t>(n);
    // Deliberately simple i-j-k baseline. Sum in float for the agreed format.
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0;
            for (int k = 0; k < n; ++k)
                sum += a[i * size + k] * b[k * size + j];
            c[i * size + j] = sum;
        }
}
} // namespace pdc
