#include "matmul.hpp"
#include <algorithm>
#include <cstddef>
#include <omp.h>
#include <stdexcept>

namespace pdc {
namespace {

// Version 1: give each thread complete rows of C.
void multiply_rows(const float* a, const float* b, float* c, int n, int threads) {
    const auto width = static_cast<std::size_t>(n);

    #pragma omp parallel for schedule(runtime) num_threads(threads)
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            c[row * width + col] = 0.0f;
        }
        // Read B along a row so adjacent values are next to each other in memory.
        for (int inner = 0; inner < n; ++inner) {
            const float value = a[row * width + inner];
            for (int col = 0; col < n; ++col) {
                c[row * width + col] += value * b[inner * width + col];
            }
        }
    }
}

// Version 2: give each thread separate output elements.
void multiply_elements(const float* a, const float* b, float* c, int n, int threads) {
    const auto width = static_cast<std::size_t>(n);

    // collapse(2) combines row and column loops into one pool of work.
    #pragma omp parallel for collapse(2) schedule(runtime) num_threads(threads)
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

// Version 3: split C into small squares (tiles) that fit better in CPU cache.
void multiply_tiles(const float* a, const float* b, float* c, int n,
                    int threads, int tile_size) {
    const auto width = static_cast<std::size_t>(n);
    const int tile_count = 1 + (n - 1) / tile_size;

    #pragma omp parallel for collapse(2) schedule(runtime) num_threads(threads)
    for (int tile_row = 0; tile_row < tile_count; ++tile_row) {
        for (int tile_col = 0; tile_col < tile_count; ++tile_col) {
            const int row_start = tile_row * tile_size;
            const int col_start = tile_col * tile_size;
            // Last tiles may be smaller: never go past N.
            const int row_end = row_start + std::min(tile_size, n - row_start);
            const int col_end = col_start + std::min(tile_size, n - col_start);

            for (int row = row_start; row < row_end; ++row) {
                for (int col = col_start; col < col_end; ++col) {
                    c[row * width + col] = 0.0f;
                }
            }

            // One thread adds ALL inner tiles into its own output tile.
            // Parallelizing this inner loop would let threads race on C.
            for (int inner_start = 0; inner_start < n;) {
                const int inner_end = inner_start + std::min(tile_size, n - inner_start);
                for (int row = row_start; row < row_end; ++row) {
                    for (int inner = inner_start; inner < inner_end; ++inner) {
                        const float value = a[row * width + inner];
                        for (int col = col_start; col < col_end; ++col) {
                            c[row * width + col] += value * b[inner * width + col];
                        }
                    }
                }
                inner_start = inner_end;
            }
        }
    }
}

omp_sched_t get_schedule(CpuSchedule schedule) {
    switch (schedule) {
    case CpuSchedule::static_schedule: return omp_sched_static;
    case CpuSchedule::dynamic: return omp_sched_dynamic;
    case CpuSchedule::guided: return omp_sched_guided;
    }
    throw std::invalid_argument("unknown CPU schedule");
}
} // namespace

// Public entry point: check options, select a schedule, then choose one version.
void matmul_openmp(const float* a, const float* b, float* c, int n,
                   const CpuOptions& options) {
    if (n <= 0 || !a || !b || !c || options.threads <= 0 ||
        options.tile_size <= 0 || options.chunk_size <= 0) {
        throw std::invalid_argument("positive dimensions/options and valid pointers required");
    }
    if (options.strategy != CpuStrategy::rows &&
        options.strategy != CpuStrategy::collapsed &&
        options.strategy != CpuStrategy::tiled) {
        throw std::invalid_argument("unknown CPU strategy");
    }
    const omp_sched_t schedule = get_schedule(options.schedule);
    omp_sched_t previous_schedule;
    int previous_chunk;
    omp_get_schedule(&previous_schedule, &previous_chunk);
    // schedule(runtime) in the loops uses this setting.
    omp_set_schedule(schedule, options.chunk_size);

    switch (options.strategy) {
    case CpuStrategy::rows:
        multiply_rows(a, b, c, n, options.threads);
        break;
    case CpuStrategy::collapsed:
        multiply_elements(a, b, c, n, options.threads);
        break;
    case CpuStrategy::tiled:
        multiply_tiles(a, b, c, n, options.threads, options.tile_size);
        break;
    }
    omp_set_schedule(previous_schedule, previous_chunk);
}
} // namespace pdc
