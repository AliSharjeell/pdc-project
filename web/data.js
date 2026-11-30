// Auto-generated from results/final/benchmark.csv via web/build-data.py
window.BENCHMARK_DATA = {
  "meta": {
    "total_rows": 510,
    "passed_rows": 510,
    "max_abs_error": 0.0,
    "sizes_main": [
      128,
      256,
      512,
      1024,
      2048,
      4096
    ],
    "sizes_all": [
      128,
      256,
      512,
      1024,
      2048,
      2051,
      4096
    ],
    "hardware": "Intel Core i5-10400 (6C/12T) + NVIDIA RTX 3060 (12 GB)",
    "seed": 2026
  },
  "per_size": {
    "128": {
      "n": 128,
      "flops": 4194304,
      "memory_mib": 0.19,
      "seq_ms": 1.711,
      "seq_gflops": 2.451,
      "omp_ms": 0.16,
      "omp_speedup": 10.7,
      "omp_gflops": 26.28,
      "omp_label": "tiled / dynamic / 12t / tile 16",
      "cuda_total_ms": 0.657,
      "cuda_total_speedup": 2.6,
      "cuda_total_gflops": 6.39,
      "cuda_total_label": "tiled / 32x32",
      "cuda_h2d_ms": 0.082,
      "cuda_stage_kernel_ms": 0.011,
      "cuda_d2h_ms": 0.098,
      "cuda_kernel_ms": 0.01,
      "cuda_kernel_speedup": 165.4,
      "cuda_kernel_gflops": 405.54,
      "cuda_kernel_label": "tiled / 16x16"
    },
    "256": {
      "n": 256,
      "flops": 33554432,
      "memory_mib": 0.75,
      "seq_ms": 15.98,
      "seq_gflops": 2.1,
      "omp_ms": 1.197,
      "omp_speedup": 13.4,
      "omp_gflops": 28.04,
      "omp_label": "tiled / dynamic / 12t / tile 32",
      "cuda_total_ms": 1.084,
      "cuda_total_speedup": 14.7,
      "cuda_total_gflops": 30.96,
      "cuda_total_label": "tiled / 16x16",
      "cuda_h2d_ms": 0.38,
      "cuda_stage_kernel_ms": 0.074,
      "cuda_d2h_ms": 0.232,
      "cuda_kernel_ms": 0.074,
      "cuda_kernel_speedup": 217.4,
      "cuda_kernel_gflops": 456.5,
      "cuda_kernel_label": "tiled / 16x16"
    },
    "512": {
      "n": 512,
      "flops": 268435456,
      "memory_mib": 3.0,
      "seq_ms": 204.387,
      "seq_gflops": 1.313,
      "omp_ms": 9.836,
      "omp_speedup": 20.8,
      "omp_gflops": 27.29,
      "omp_label": "tiled / guided / 12t / tile 32",
      "cuda_total_ms": 7.23,
      "cuda_total_speedup": 28.3,
      "cuda_total_gflops": 37.13,
      "cuda_total_label": "naive / 16x16",
      "cuda_h2d_ms": 1.933,
      "cuda_stage_kernel_ms": 1.255,
      "cuda_d2h_ms": 1.03,
      "cuda_kernel_ms": 0.962,
      "cuda_kernel_speedup": 212.4,
      "cuda_kernel_gflops": 279.01,
      "cuda_kernel_label": "tiled / 32x32"
    },
    "1024": {
      "n": 1024,
      "flops": 2147483648,
      "memory_mib": 12.0,
      "seq_ms": 1674.394,
      "seq_gflops": 1.283,
      "omp_ms": 78.205,
      "omp_speedup": 21.4,
      "omp_gflops": 27.46,
      "omp_label": "tiled / dynamic / 12t / tile 64",
      "cuda_total_ms": 18.436,
      "cuda_total_speedup": 90.8,
      "cuda_total_gflops": 116.49,
      "cuda_total_label": "tiled / 8x8",
      "cuda_h2d_ms": 6.564,
      "cuda_stage_kernel_ms": 4.938,
      "cuda_d2h_ms": 3.118,
      "cuda_kernel_ms": 4.938,
      "cuda_kernel_speedup": 339.1,
      "cuda_kernel_gflops": 434.92,
      "cuda_kernel_label": "tiled / 8x8"
    },
    "2048": {
      "n": 2048,
      "flops": 17179869184,
      "memory_mib": 48.0,
      "seq_ms": 57605.753,
      "seq_gflops": 0.298,
      "omp_ms": 704.894,
      "omp_speedup": 81.7,
      "omp_gflops": 24.37,
      "omp_label": "tiled / guided / 12t / tile 32",
      "cuda_total_ms": 80.412,
      "cuda_total_speedup": 716.4,
      "cuda_total_gflops": 213.65,
      "cuda_total_label": "tiled / 16x16",
      "cuda_h2d_ms": 30.98,
      "cuda_stage_kernel_ms": 21.22,
      "cuda_d2h_ms": 11.312,
      "cuda_kernel_ms": 21.22,
      "cuda_kernel_speedup": 2714.7,
      "cuda_kernel_gflops": 809.6,
      "cuda_kernel_label": "tiled / 16x16"
    },
    "2051": {
      "n": 2051,
      "flops": 17255477302,
      "memory_mib": 48.14,
      "seq_ms": 47848.721,
      "seq_gflops": 0.361,
      "omp_ms": 745.419,
      "omp_speedup": 64.2,
      "omp_gflops": 23.15,
      "omp_label": "tiled / dynamic / 12t / tile 32",
      "cuda_total_ms": 125.097,
      "cuda_total_speedup": 382.5,
      "cuda_total_gflops": 137.94,
      "cuda_total_label": "naive / 8x8",
      "cuda_h2d_ms": 35.28,
      "cuda_stage_kernel_ms": 61.635,
      "cuda_d2h_ms": 18.12,
      "cuda_kernel_ms": 61.158,
      "cuda_kernel_speedup": 782.4,
      "cuda_kernel_gflops": 282.14,
      "cuda_kernel_label": "naive / 16x16"
    },
    "4096": {
      "n": 4096,
      "flops": 137438953472,
      "memory_mib": 192.0,
      "seq_ms": 499911.907,
      "seq_gflops": 0.275,
      "omp_ms": 6853.272,
      "omp_speedup": 72.9,
      "omp_gflops": 20.05,
      "omp_label": "tiled / static / 12t / tile 64",
      "cuda_total_ms": 682.168,
      "cuda_total_speedup": 732.8,
      "cuda_total_gflops": 201.47,
      "cuda_total_label": "tiled / 16x16",
      "cuda_h2d_ms": 160.967,
      "cuda_stage_kernel_ms": 431.129,
      "cuda_d2h_ms": 67.029,
      "cuda_kernel_ms": 431.129,
      "cuda_kernel_speedup": 1159.5,
      "cuda_kernel_gflops": 318.79,
      "cuda_kernel_label": "tiled / 16x16"
    }
  },
  "thread_scaling": {
    "1024": {
      "rows": [
        {
          "threads": 1,
          "ms": 619.658,
          "speedup_seq": 2.7,
          "self_speedup": 1.0,
          "pure_eff": 1.0,
          "base_eff": 2.7,
          "gflops": 3.47
        },
        {
          "threads": 2,
          "ms": 297.24,
          "speedup_seq": 5.63,
          "self_speedup": 2.08,
          "pure_eff": 1.042,
          "base_eff": 2.82,
          "gflops": 7.22
        },
        {
          "threads": 4,
          "ms": 148.468,
          "speedup_seq": 11.28,
          "self_speedup": 4.17,
          "pure_eff": 1.043,
          "base_eff": 2.82,
          "gflops": 14.46
        },
        {
          "threads": 8,
          "ms": 118.754,
          "speedup_seq": 14.1,
          "self_speedup": 5.22,
          "pure_eff": 0.652,
          "base_eff": 1.76,
          "gflops": 18.08
        },
        {
          "threads": 12,
          "ms": 106.555,
          "speedup_seq": 15.71,
          "self_speedup": 5.82,
          "pure_eff": 0.485,
          "base_eff": 1.31,
          "gflops": 20.15
        }
      ],
      "tiled": [
        {
          "threads": 1,
          "ms": 555.47,
          "speedup_seq": 3.01,
          "self_speedup": 1.0,
          "pure_eff": 1.0,
          "base_eff": 3.01,
          "gflops": 3.87
        },
        {
          "threads": 2,
          "ms": 308.506,
          "speedup_seq": 5.43,
          "self_speedup": 1.8,
          "pure_eff": 0.9,
          "base_eff": 2.71,
          "gflops": 6.96
        },
        {
          "threads": 4,
          "ms": 163.901,
          "speedup_seq": 10.22,
          "self_speedup": 3.39,
          "pure_eff": 0.847,
          "base_eff": 2.55,
          "gflops": 13.1
        },
        {
          "threads": 8,
          "ms": 104.88,
          "speedup_seq": 15.96,
          "self_speedup": 5.3,
          "pure_eff": 0.662,
          "base_eff": 2.0,
          "gflops": 20.48
        },
        {
          "threads": 12,
          "ms": 93.333,
          "speedup_seq": 17.94,
          "self_speedup": 5.95,
          "pure_eff": 0.496,
          "base_eff": 1.5,
          "gflops": 23.01
        }
      ]
    },
    "2048": {
      "rows": [
        {
          "threads": 1,
          "ms": 5261.464,
          "speedup_seq": 10.95,
          "self_speedup": 1.0,
          "pure_eff": 1.0,
          "base_eff": 10.95,
          "gflops": 3.27
        },
        {
          "threads": 2,
          "ms": 2992.496,
          "speedup_seq": 19.25,
          "self_speedup": 1.76,
          "pure_eff": 0.879,
          "base_eff": 9.63,
          "gflops": 5.74
        },
        {
          "threads": 4,
          "ms": 1808.71,
          "speedup_seq": 31.85,
          "self_speedup": 2.91,
          "pure_eff": 0.727,
          "base_eff": 7.96,
          "gflops": 9.5
        },
        {
          "threads": 8,
          "ms": 1055.695,
          "speedup_seq": 54.57,
          "self_speedup": 4.98,
          "pure_eff": 0.623,
          "base_eff": 6.82,
          "gflops": 16.27
        },
        {
          "threads": 12,
          "ms": 886.958,
          "speedup_seq": 64.95,
          "self_speedup": 5.93,
          "pure_eff": 0.494,
          "base_eff": 5.41,
          "gflops": 19.37
        }
      ],
      "tiled": [
        {
          "threads": 1,
          "ms": 4792.792,
          "speedup_seq": 12.02,
          "self_speedup": 1.0,
          "pure_eff": 1.0,
          "base_eff": 12.02,
          "gflops": 3.58
        },
        {
          "threads": 2,
          "ms": 2601.261,
          "speedup_seq": 22.15,
          "self_speedup": 1.84,
          "pure_eff": 0.921,
          "base_eff": 11.07,
          "gflops": 6.6
        },
        {
          "threads": 4,
          "ms": 1471.922,
          "speedup_seq": 39.14,
          "self_speedup": 3.26,
          "pure_eff": 0.814,
          "base_eff": 9.78,
          "gflops": 11.67
        },
        {
          "threads": 8,
          "ms": 936.698,
          "speedup_seq": 61.5,
          "self_speedup": 5.12,
          "pure_eff": 0.64,
          "base_eff": 7.69,
          "gflops": 18.34
        },
        {
          "threads": 12,
          "ms": 737.924,
          "speedup_seq": 78.06,
          "self_speedup": 6.49,
          "pure_eff": 0.541,
          "base_eff": 6.51,
          "gflops": 23.28
        }
      ]
    },
    "4096": {
      "rows": [
        {
          "threads": 1,
          "ms": 43357.864,
          "speedup_seq": 11.53,
          "self_speedup": 1.0,
          "pure_eff": 1.0,
          "base_eff": 11.53,
          "gflops": 3.17
        },
        {
          "threads": 2,
          "ms": 23436.397,
          "speedup_seq": 21.33,
          "self_speedup": 1.85,
          "pure_eff": 0.925,
          "base_eff": 10.67,
          "gflops": 5.86
        },
        {
          "threads": 4,
          "ms": 13591.752,
          "speedup_seq": 36.78,
          "self_speedup": 3.19,
          "pure_eff": 0.798,
          "base_eff": 9.2,
          "gflops": 10.11
        },
        {
          "threads": 8,
          "ms": 10735.297,
          "speedup_seq": 46.57,
          "self_speedup": 4.04,
          "pure_eff": 0.505,
          "base_eff": 5.82,
          "gflops": 12.8
        },
        {
          "threads": 12,
          "ms": 8746.273,
          "speedup_seq": 57.16,
          "self_speedup": 4.96,
          "pure_eff": 0.413,
          "base_eff": 4.76,
          "gflops": 15.71
        }
      ],
      "tiled": [
        {
          "threads": 1,
          "ms": 53741.475,
          "speedup_seq": 9.3,
          "self_speedup": 1.0,
          "pure_eff": 1.0,
          "base_eff": 9.3,
          "gflops": 2.56
        },
        {
          "threads": 2,
          "ms": 28080.091,
          "speedup_seq": 17.8,
          "self_speedup": 1.91,
          "pure_eff": 0.957,
          "base_eff": 8.9,
          "gflops": 4.89
        },
        {
          "threads": 4,
          "ms": 14758.52,
          "speedup_seq": 33.87,
          "self_speedup": 3.64,
          "pure_eff": 0.91,
          "base_eff": 8.47,
          "gflops": 9.31
        },
        {
          "threads": 8,
          "ms": 8938.084,
          "speedup_seq": 55.93,
          "self_speedup": 6.01,
          "pure_eff": 0.752,
          "base_eff": 6.99,
          "gflops": 15.38
        },
        {
          "threads": 12,
          "ms": 7625.15,
          "speedup_seq": 65.56,
          "self_speedup": 7.05,
          "pure_eff": 0.587,
          "base_eff": 5.46,
          "gflops": 18.02
        }
      ]
    }
  },
  "cuda_blocks_4096": [
    {
      "strategy": "naive",
      "block": 8,
      "h2d_ms": 150.77,
      "kernel_ms": 1202.43,
      "d2h_ms": 70.36,
      "total_ms": 1449.74,
      "kernel_speedup": 415.8,
      "total_speedup": 344.8,
      "kernel_gflops": 114.3
    },
    {
      "strategy": "naive",
      "block": 16,
      "h2d_ms": 148.72,
      "kernel_ms": 475.74,
      "d2h_ms": 73.19,
      "total_ms": 718.95,
      "kernel_speedup": 1050.8,
      "total_speedup": 695.3,
      "kernel_gflops": 288.9
    },
    {
      "strategy": "naive",
      "block": 32,
      "h2d_ms": 189.54,
      "kernel_ms": 606.68,
      "d2h_ms": 55.97,
      "total_ms": 894.44,
      "kernel_speedup": 824.0,
      "total_speedup": 558.9,
      "kernel_gflops": 226.5
    },
    {
      "strategy": "tiled",
      "block": 8,
      "h2d_ms": 167.39,
      "kernel_ms": 626.11,
      "d2h_ms": 71.2,
      "total_ms": 881.62,
      "kernel_speedup": 798.4,
      "total_speedup": 567.0,
      "kernel_gflops": 219.5
    },
    {
      "strategy": "tiled",
      "block": 16,
      "h2d_ms": 160.97,
      "kernel_ms": 431.13,
      "d2h_ms": 67.03,
      "total_ms": 682.17,
      "kernel_speedup": 1159.5,
      "total_speedup": 732.8,
      "kernel_gflops": 318.8
    },
    {
      "strategy": "tiled",
      "block": 32,
      "h2d_ms": 167.85,
      "kernel_ms": 671.73,
      "d2h_ms": 77.93,
      "total_ms": 941.04,
      "kernel_speedup": 744.2,
      "total_speedup": 531.2,
      "kernel_gflops": 204.6
    }
  ],
  "omp_schedules_4096": [
    {
      "strategy": "rows",
      "schedule": "static",
      "ms": 8746.3,
      "gflops": 15.71
    },
    {
      "strategy": "rows",
      "schedule": "dynamic",
      "ms": 7649.4,
      "gflops": 17.97
    },
    {
      "strategy": "rows",
      "schedule": "guided",
      "ms": 8902.8,
      "gflops": 15.44
    },
    {
      "strategy": "tiled",
      "schedule": "static",
      "ms": 7625.1,
      "gflops": 18.02
    },
    {
      "strategy": "tiled",
      "schedule": "dynamic",
      "ms": 7815.4,
      "gflops": 17.59
    },
    {
      "strategy": "tiled",
      "schedule": "guided",
      "ms": 7931.1,
      "gflops": 17.33
    }
  ],
  "omp_tiles_4096": [
    {
      "tile": 16,
      "ms": 11387.2,
      "speedup": 43.9,
      "gflops": 12.07
    },
    {
      "tile": 32,
      "ms": 7625.1,
      "speedup": 65.6,
      "gflops": 18.02
    },
    {
      "tile": 64,
      "ms": 6853.3,
      "speedup": 72.9,
      "gflops": 20.05
    }
  ]
};
