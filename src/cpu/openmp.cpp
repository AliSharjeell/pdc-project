#include "matmul.hpp"
#include <algorithm>
#include <cstddef>
#include <omp.h>
#include <stdexcept>

namespace pdc {
void matmul_openmp(const float* a, const float* b, float* c, int n,
                   const CpuOptions& options) {
    if (n <= 0 || !a || !b || !c || options.threads <= 0 ||
        options.tile_size <= 0 || options.chunk_size <= 0)
        throw std::invalid_argument("positive dimensions/options and valid pointers required");
    omp_sched_t schedule;
    switch (options.schedule) {
    case CpuSchedule::static_schedule: schedule = omp_sched_static; break;
    case CpuSchedule::dynamic: schedule = omp_sched_dynamic; break;
    case CpuSchedule::guided: schedule = omp_sched_guided; break;
    default: throw std::invalid_argument("unknown CPU schedule");
    }
    if (options.strategy != CpuStrategy::rows &&
        options.strategy != CpuStrategy::collapsed &&
        options.strategy != CpuStrategy::tiled)
        throw std::invalid_argument("unknown CPU strategy");
    omp_sched_t old_schedule;
    int old_chunk;
    omp_get_schedule(&old_schedule, &old_chunk);
    omp_set_schedule(schedule, options.chunk_size);
    const auto size = static_cast<std::size_t>(n);
    const int threads = options.threads;
    if (options.strategy == CpuStrategy::rows) {
        // i-k-j visits B and C contiguously; each thread owns whole rows.
        #pragma omp parallel for schedule(runtime) num_threads(threads)
        for (int i = 0; i < n; ++i) {
            float* row = c + i * size;
            std::fill(row, row + n, 0.0f);
            for (int k = 0; k < n; ++k)
                for (int j = 0; j < n; ++j)
                    row[j] += a[i * size + k] * b[k * size + j];
        }
    } else if (options.strategy == CpuStrategy::collapsed) {
        // One independent output element per iteration; no shared sums.
        #pragma omp parallel for collapse(2) schedule(runtime) num_threads(threads)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                float sum = 0;
                for (int k = 0; k < n; ++k)
                    sum += a[i * size + k] * b[k * size + j];
                c[i * size + j] = sum;
            }
    } else {
        const int tile = options.tile_size;
        const int tiles = 1 + (n - 1) / tile;
        // A thread owns one output tile over ALL k tiles (avoids races).
        #pragma omp parallel for collapse(2) schedule(runtime) num_threads(threads)
        for (int ti = 0; ti < tiles; ++ti)
            for (int tj = 0; tj < tiles; ++tj) {
                const int ib = ti * tile, jb = tj * tile;
                const int ie = ib + std::min(tile, n - ib);
                const int je = jb + std::min(tile, n - jb);
                for (int i = ib; i < ie; ++i)
                    std::fill(c + i * size + jb, c + i * size + je, 0.0f);
                for (int kb = 0; kb < n;) {
                    const int ke = kb + std::min(tile, n - kb);
                    for (int i = ib; i < ie; ++i)
                        for (int k = kb; k < ke; ++k)
                            for (int j = jb; j < je; ++j)
                                c[i * size + j] += a[i * size + k] * b[k * size + j];
                    kb = ke;
                }
            }
    }
    omp_set_schedule(old_schedule, old_chunk);
}
} // namespace pdc
