#include "matmul.hpp"
#include <cstddef>
#include <stdexcept>

namespace pdc {
void matmul_sequential(const float* a, const float* b, float* c, int n) {
    if (n <= 0 || !a || !b || !c)
        throw std::invalid_argument("positive n and valid matrix pointers required");
    const auto width = static_cast<std::size_t>(n);
    // Each output = one row of A dotted with one column of B.
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int inner = 0; inner < n; ++inner) {
                sum += a[row * width + inner] * b[inner * width + col];
            }
            c[row * width + col] = sum;
        }
    }
}
} // namespace pdc
