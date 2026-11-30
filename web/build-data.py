"""Generate web/data.js directly from results/final/benchmark.csv so every figure on
the showcase site matches the verified benchmark run with zero manual transcription."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "final" / "benchmark.csv"
OUT = ROOT / "web" / "data.js"


def main():
    df = pd.read_csv(CSV)
    passed = df[df.correctness == "PASS"].copy()
    rnd = passed[(passed.input == "random") & (passed.seed == 2026)]

    sizes_main = [128, 256, 512, 1024, 2048, 4096]
    sizes_all = [128, 256, 512, 1024, 2048, 2051, 4096]

    def fmt_omp_label(r):
        t = f"tile {int(r.tile)}" if pd.notna(r.tile) else ""
        return f"{r.strategy} / {r.schedule} / {int(r.threads)}t" + (f" / {t}" if t else "")

    def fmt_cuda_label(r):
        return f"{r.strategy} / {int(r.block)}x{int(r.block)}"

    # 1. Best per size (for Hero, Race, Scaling Chart, GPU Stage Breakdown)
    per_size = {}
    for n in sizes_all:
        sub = rnd[rnd.n == n]
        seq = sub[sub.version == "sequential"].iloc[0]
        omp_best = sub[sub.version == "openmp"].sort_values("time_s").iloc[0]
        cuda_total_best = sub[sub.version == "cuda"].sort_values("time_s").iloc[0]
        cuda_kernel_best = sub[sub.version == "cuda"].sort_values("kernel_s").iloc[0]
        per_size[str(n)] = {
            "n": n,
            "flops": 2 * (n ** 3),
            "memory_mib": round(3 * n * n * 4 / (1024 * 1024), 2),
            "seq_ms": round(float(seq.time_s) * 1000, 3),
            "seq_gflops": round(float(seq.gflops), 3),
            "omp_ms": round(float(omp_best.time_s) * 1000, 3),
            "omp_speedup": round(float(omp_best.speedup), 1),
            "omp_gflops": round(float(omp_best.gflops), 2),
            "omp_label": fmt_omp_label(omp_best),
            "cuda_total_ms": round(float(cuda_total_best.time_s) * 1000, 3),
            "cuda_total_speedup": round(float(cuda_total_best.speedup), 1),
            "cuda_total_gflops": round(float(cuda_total_best.gflops), 2),
            "cuda_total_label": fmt_cuda_label(cuda_total_best),
            "cuda_h2d_ms": round(float(cuda_total_best.h2d_s) * 1000, 3),
            "cuda_stage_kernel_ms": round(float(cuda_total_best.kernel_s) * 1000, 3),
            "cuda_d2h_ms": round(float(cuda_total_best.d2h_s) * 1000, 3),
            "cuda_kernel_ms": round(float(cuda_kernel_best.kernel_s) * 1000, 3),
            "cuda_kernel_speedup": round(float(cuda_kernel_best.kernel_speedup), 1),
            "cuda_kernel_gflops": round(float(cuda_kernel_best.kernel_gflops), 2),
            "cuda_kernel_label": fmt_cuda_label(cuda_kernel_best),
        }

    # 2. OpenMP thread scaling & efficiency for N=1024, 2048, 4096 (static, rows & tiled tile=32)
    thread_scaling = {}
    for n in [1024, 2048, 4096]:
        sub = rnd[(rnd.n == n) & (rnd.version == "openmp") & (rnd.schedule == "static") &
                  (rnd.tile.isna() | (rnd.tile == 32)) & (rnd.strategy.isin(["rows", "tiled"]))]
        entry = {}
        for st in ["rows", "tiled"]:
            g = sub[sub.strategy == st].sort_values("threads")
            t1 = float(g[g.threads == 1].time_s.iloc[0])
            entry[st] = []
            for r in g.itertuples():
                self_sp = t1 / float(r.time_s)
                pure_eff = self_sp / int(r.threads)
                entry[st].append({
                    "threads": int(r.threads),
                    "ms": round(float(r.time_s) * 1000, 3),
                    "speedup_seq": round(float(r.speedup), 2),
                    "self_speedup": round(self_sp, 2),
                    "pure_eff": round(pure_eff, 3),
                    "base_eff": round(float(r.efficiency), 2),
                    "gflops": round(float(r.gflops), 2),
                })
        thread_scaling[str(n)] = entry

    # 3. CUDA block sweep at N=4096
    cuda_blocks_4096 = []
    sub_g = rnd[(rnd.n == 4096) & (rnd.version == "cuda")].sort_values(["strategy", "block"])
    for r in sub_g.itertuples():
        cuda_blocks_4096.append({
            "strategy": r.strategy,
            "block": int(r.block),
            "h2d_ms": round(float(r.h2d_s) * 1000, 2),
            "kernel_ms": round(float(r.kernel_s) * 1000, 2),
            "d2h_ms": round(float(r.d2h_s) * 1000, 2),
            "total_ms": round(float(r.time_s) * 1000, 2),
            "kernel_speedup": round(float(r.kernel_speedup), 1),
            "total_speedup": round(float(r.speedup), 1),
            "kernel_gflops": round(float(r.kernel_gflops), 1),
        })

    # 4. OpenMP schedules & tile sizes at N=4096, 12 threads
    omp_schedules_4096 = []
    sub_sc = rnd[(rnd.n == 4096) & (rnd.version == "openmp") & (rnd.threads == 12) &
                 (rnd.tile.isna() | (rnd.tile == 32))]
    for st in ["rows", "tiled"]:
        for sc in ["static", "dynamic", "guided"]:
            row = sub_sc[(sub_sc.strategy == st) & (sub_sc.schedule == sc)].iloc[0]
            omp_schedules_4096.append({
                "strategy": st,
                "schedule": sc,
                "ms": round(float(row.time_s) * 1000, 1),
                "gflops": round(float(row.gflops), 2),
            })

    omp_tiles_4096 = []
    sub_tl = rnd[(rnd.n == 4096) & (rnd.version == "openmp") & (rnd.strategy == "tiled") &
                 (rnd.schedule == "static") & (rnd.threads == 12)].sort_values("tile")
    for r in sub_tl.itertuples():
        omp_tiles_4096.append({
            "tile": int(r.tile),
            "ms": round(float(r.time_s) * 1000, 1),
            "speedup": round(float(r.speedup), 1),
            "gflops": round(float(r.gflops), 2),
        })

    payload = {
        "meta": {
            "total_rows": int(len(df)),
            "passed_rows": int((df.correctness == "PASS").sum()),
            "max_abs_error": float(df.max_abs_error.max()),
            "sizes_main": sizes_main,
            "sizes_all": sizes_all,
            "hardware": "Intel Core i5-10400 (6C/12T) + NVIDIA RTX 3060 (12 GB)",
            "seed": 2026,
        },
        "per_size": per_size,
        "thread_scaling": thread_scaling,
        "cuda_blocks_4096": cuda_blocks_4096,
        "omp_schedules_4096": omp_schedules_4096,
        "omp_tiles_4096": omp_tiles_4096,
    }

    OUT.write_text(
        "// Auto-generated from results/final/benchmark.csv via web/build-data.py\n"
        "window.BENCHMARK_DATA = " + json.dumps(payload, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
