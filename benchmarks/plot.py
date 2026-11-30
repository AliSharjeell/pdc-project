"""Person C: turn results/benchmark.csv into report figures and a summary table.

    python benchmarks/plot.py                       # reads results/benchmark.csv
    python benchmarks/plot.py --csv results/final/benchmark.csv --out report/figures

Only rows whose correctness is PASS are plotted. If a CSV holds several machines,
pass --machine. Figures that need CUDA rows are skipped automatically on CPU-only data.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

KEY = ["machine", "input", "seed", "n", "version", "strategy", "schedule", "threads", "tile", "block"]
COLORS = {"sequential": "#000000", "openmp": "#0072B2", "cuda": "#D55E00", "cuda_kernel": "#CC79A7",
          "rows": "#0072B2", "collapsed": "#009E73", "tiled": "#D55E00", "naive": "#0072B2",
          "static": "#0072B2", "dynamic": "#E69F00", "guided": "#009E73"}


def label(row):
    if row.version == "sequential":
        return "sequential"
    if row.version == "openmp":
        text = f"{row.strategy}/{row.schedule}/{int(row.threads)}t"
        return text + (f"/tile{int(row.tile)}" if pd.notna(row.tile) else "")
    return f"cuda {row.strategy}/block{int(row.block)}"


def load(args):
    df = pd.read_csv(args.csv)
    df = df.drop_duplicates(subset=KEY, keep="last")           # re-runs: newest row wins
    df = df[(df.input == args.input) & (df.seed == args.seed)]
    if args.exclude_sizes:
        drop = {int(s) for s in args.exclude_sizes.split(",") if s.strip()}
        df = df[~df.n.isin(drop)]
    machines = sorted(df.machine.unique())
    if args.machine:
        df = df[df.machine == args.machine]
    elif len(machines) > 1:
        sys.exit(f"CSV contains several machines {machines}; choose one with --machine")
    if df.empty:
        sys.exit("No rows match the chosen --input/--seed/--machine")
    failed = df[df.correctness != "PASS"]
    if not failed.empty:
        print(f"WARNING: {len(failed)} FAIL rows ignored (fix them before trusting any conclusion)")
    return df[df.correctness == "PASS"].copy()


def best(df, mask, column="time_s"):
    """Fastest row per N among rows selected by mask."""
    sub = df[mask]
    if sub.empty:
        return sub
    return sub.loc[sub.groupby("n")[column].idxmin()].sort_values("n")


def size_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlabel("Matrix size N (N x N)")
    ax.grid(True, which="both", alpha=0.3)


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", out / f"{name}.png")


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def fmt_ms(seconds):
    return f"{seconds * 1000:,.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/benchmark.csv")
    p.add_argument("--out", default="report/figures")
    p.add_argument("--input", default="random")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--machine", default="")
    p.add_argument("--exclude-sizes", default="",
                   help="comma-separated N values to leave out of the figures, e.g. edge sizes such as 2051")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load(args)
    sizes = sorted(df.n.unique())
    seq = df[df.version == "sequential"].set_index("n")
    cpu = df[df.version == "openmp"]
    gpu = df[df.version == "cuda"]
    best_cpu = best(df, df.version == "openmp")
    best_gpu_total = best(df, df.version == "cuda")
    best_gpu_kernel = best(df, df.version == "cuda", "kernel_s") if not gpu.empty else gpu

    # ---- 1. time vs N -------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(seq.index, seq.time_s, "o-", color=COLORS["sequential"], label="Sequential")
    if not best_cpu.empty:
        ax.plot(best_cpu.n, best_cpu.time_s, "s-", color=COLORS["openmp"], label="Best OpenMP")
    if not best_gpu_total.empty:
        ax.plot(best_gpu_total.n, best_gpu_total.time_s, "^-", color=COLORS["cuda"], label="Best CUDA (total incl. copies)")
        ax.plot(best_gpu_kernel.n, best_gpu_kernel.kernel_s, "v--", color=COLORS["cuda_kernel"], label="Best CUDA (kernel only)")
    ax.set_yscale("log"); ax.set_ylabel("Time per multiplication (s)")
    size_axis(ax, sizes); ax.legend(); ax.set_title("Execution time vs matrix size")
    save(fig, out, "fig01-time-vs-n")

    # ---- 2. speedup vs N ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(1.0, color="gray", lw=1, ls=":")
    if not best_cpu.empty:
        ax.plot(best_cpu.n, best_cpu.speedup, "s-", color=COLORS["openmp"], label="Best OpenMP")
    if not best_gpu_total.empty:
        ax.plot(best_gpu_total.n, best_gpu_total.speedup, "^-", color=COLORS["cuda"], label="Best CUDA (total)")
        ax.plot(best_gpu_kernel.n, best_gpu_kernel.kernel_speedup, "v--", color=COLORS["cuda_kernel"], label="Best CUDA (kernel only)")
    ax.set_yscale("log"); ax.set_ylabel("Speedup over sequential (x)")
    size_axis(ax, sizes); ax.legend(); ax.set_title("Speedup vs matrix size")
    save(fig, out, "fig02-speedup-vs-n")

    # ---- 3. GFLOPS vs N -------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(seq.index, seq.gflops, "o-", color=COLORS["sequential"], label="Sequential")
    if not best_cpu.empty:
        ax.plot(best_cpu.n, best_cpu.gflops, "s-", color=COLORS["openmp"], label="Best OpenMP")
    if not best_gpu_total.empty:
        ax.plot(best_gpu_total.n, best_gpu_total.gflops, "^-", color=COLORS["cuda"], label="Best CUDA (total)")
        ax.plot(best_gpu_kernel.n, best_gpu_kernel.kernel_gflops, "v--", color=COLORS["cuda_kernel"], label="Best CUDA (kernel only)")
    ax.set_yscale("log"); ax.set_ylabel("GFLOPS  (2N^3 / time)")
    size_axis(ax, sizes); ax.legend(); ax.set_title("Throughput vs matrix size")
    save(fig, out, "fig03-gflops-vs-n")

    # ---- 4. thread scaling (static, tile 32) at largest N that has it ---------------------
    scaling = cpu[(cpu.schedule == "static") & (cpu.tile.isna() | (cpu.tile == 32))]
    if not scaling.empty:
        n_big = scaling.n.max()
        s = scaling[scaling.n == n_big]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for strategy, g in s.groupby("strategy"):
            g = g.sort_values("threads")
            axes[0].plot(g.threads, g.speedup, "o-", color=COLORS[strategy], label=strategy)
            one = g[g.threads == 1].time_s
            if not one.empty:
                axes[1].plot(g.threads, one.iloc[0] / g.time_s, "o-", color=COLORS[strategy], label=strategy)
        threads = sorted(s.threads.unique())
        axes[1].plot(threads, threads, "k:", label="ideal")
        axes[0].set_ylabel("Speedup over SEQUENTIAL baseline (x)")
        axes[1].set_ylabel("Self-scaling: time(1 thread) / time(t threads)")
        axes[0].set_title("vs sequential (includes memory-access gains)")
        axes[1].set_title("pure thread scaling of the same strategy")
        for ax in axes:
            ax.set_xlabel("OpenMP threads"); ax.set_xticks(threads); ax.grid(True, alpha=0.3); ax.legend()
        fig.suptitle(f"OpenMP thread scaling, N={int(n_big)}, static schedule, tile 32")
        save(fig, out, "fig04-thread-scaling")

    # ---- 5. schedules at max threads ------------------------------------------------------
    sched = cpu[(cpu.tile.isna() | (cpu.tile == 32))]
    if not sched.empty:
        t_max = int(sched.threads.max())
        s = sched[sched.threads == t_max]
        counts = s.groupby("n").schedule.nunique()
        usable = counts[counts >= 3].index
        if len(usable):
            n_big = usable.max()
            s = s[s.n == n_big]
            fig, ax = plt.subplots(figsize=(7, 4.3))
            strategies = [x for x in ("rows", "collapsed", "tiled") if x in set(s.strategy)]
            width = 0.25
            for i, sc in enumerate(("static", "dynamic", "guided")):
                vals = [s[(s.strategy == st) & (s.schedule == sc)].time_s.mean() * 1000 for st in strategies]
                xs_bar = [j + (i - 1) * width for j in range(len(strategies))]
                bars = ax.bar(xs_bar, vals, width, color=COLORS[sc], label=sc)
                for bar, val in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,.0f}",
                            ha="center", va="bottom", fontsize=8)
            ax.set_xticks(range(len(strategies))); ax.set_xticklabels(strategies)
            ax.set_ylim(0, s.time_s.max() * 1000 * 1.28)
            ax.set_ylabel("Time per multiplication (ms)")
            ax.legend(title="schedule", loc="upper center", ncol=3, frameon=True)
            ax.set_title(f"OpenMP schedules, N={int(n_big)}, {t_max} threads"); ax.grid(True, axis="y", alpha=0.3)
            save(fig, out, "fig05-schedules")

    # ---- 9. OpenMP efficiency vs thread count (static, tile 32) at largest N --------------
    if not scaling.empty:
        n_big = scaling.n.max()
        s = scaling[scaling.n == n_big]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        threads = sorted(s.threads.unique())
        base_by_st = {}
        for strategy, g in s.groupby("strategy"):
            g = g.sort_values("threads")
            base_by_st[strategy] = dict(zip(g.threads, g.efficiency))
        for strategy, g in s.groupby("strategy"):
            g = g.sort_values("threads")
            one = g[g.threads == 1].time_s
            if not one.empty:
                pure_eff = (one.iloc[0] / g.time_s) / g.threads
                axes[0].plot(g.threads, pure_eff, "o-", color=COLORS[strategy], label=strategy)
                for th, ef in zip(g.threads, pure_eff):
                    offset = 8 if strategy == "tiled" else -14
                    axes[0].annotate(f"{ef:.2f}", (th, ef), textcoords="offset points",
                                     xytext=(0, offset), ha="center", fontsize=8, color=COLORS[strategy])
            axes[1].plot(g.threads, g.efficiency, "o-", color=COLORS[strategy], label=strategy)
            other = "tiled" if strategy == "rows" else "rows"
            for th, ef in zip(g.threads, g.efficiency):
                other_ef = base_by_st.get(other, {}).get(th, ef)
                offset = 8 if ef >= other_ef else -14
                axes[1].annotate(f"{ef:.2f}", (th, ef), textcoords="offset points",
                                 xytext=(0, offset), ha="center", fontsize=8, color=COLORS[strategy])
        axes[0].axhline(1.0, color="black", lw=1, ls=":", label="ideal (1.0)")
        axes[0].axvline(6, color="gray", lw=1, ls="--", alpha=0.6, label="6 physical cores")
        axes[0].set_ylim(0, 1.18)
        axes[0].set_ylabel("Pure thread efficiency: (T_1 / T_p) / p")
        axes[0].set_title("Pure thread efficiency (same strategy)")
        axes[1].axhline(1.0, color="gray", lw=1, ls=":", label="1.0 reference")
        axes[1].axvline(6, color="gray", lw=1, ls="--", alpha=0.6, label="6 physical cores")
        axes[1].set_ylim(0, max(s.efficiency.max() * 1.18, 1.2))
        axes[1].set_ylabel("Baseline efficiency: (T_seq / T_p) / p")
        axes[1].set_title("Baseline-relative efficiency (incl. memory-order gains)")
        for ax in axes:
            ax.set_xlabel("OpenMP threads"); ax.set_xticks(threads); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
        fig.suptitle(f"OpenMP parallel efficiency vs thread count, N={int(n_big)}, static schedule, tile 32")
        save(fig, out, "fig09-openmp-efficiency")

    # ---- 6. tile size ---------------------------------------------------------------------
    tiled = cpu[(cpu.strategy == "tiled") & (cpu.schedule == "static")]
    if not tiled.empty:
        t_max = int(tiled.threads.max())
        s = tiled[tiled.threads == t_max]
        if s.tile.nunique() > 1:
            fig, ax = plt.subplots(figsize=(7, 4.3))
            for tile, g in s.groupby("tile"):
                g = g.sort_values("n")
                ax.plot(g.n, g.time_s * 1000, "o-", label=f"tile {int(tile)}")
            ax.set_yscale("log"); ax.set_ylabel("Time per multiplication (ms)")
            size_axis(ax, sorted(s.n.unique())); ax.legend()
            ax.set_title(f"CPU tile size, tiled strategy, {t_max} threads, static")
            save(fig, out, "fig06-cpu-tile-size")

    # ---- 7. CUDA block size / strategy (largest N) -----------------------------------------
    if not gpu.empty:
        n_big = gpu.n.max()
        s = gpu[gpu.n == n_big]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for ax, column, title in ((axes[0], "kernel_s", "kernel only"), (axes[1], "time_s", "total incl. alloc + copies")):
            for i, strategy in enumerate(("naive", "tiled")):
                g = s[s.strategy == strategy].sort_values("block")
                ax.bar([j + (i - 0.5) * 0.35 for j in range(len(g))], g[column] * 1000, 0.35,
                       color=COLORS[strategy], label=strategy, tick_label=None)
            blocks = sorted(s.block.unique())
            ax.set_xticks(range(len(blocks))); ax.set_xticklabels([f"{int(b)}x{int(b)}" for b in blocks])
            ax.set_xlabel("Thread block"); ax.set_ylabel("Time (ms)"); ax.set_title(title)
            ax.grid(True, axis="y", alpha=0.3); ax.legend()
        fig.suptitle(f"CUDA strategy and block size, N={int(n_big)}")
        save(fig, out, "fig07-cuda-blocks")

        # ---- 8. GPU stage breakdown -------------------------------------------------------
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        b = best_gpu_total
        xs = range(len(b))
        ax.bar(xs, b.h2d_s * 1000, label="host -> device copy", color="#56B4E9")
        ax.bar(xs, b.kernel_s * 1000, bottom=b.h2d_s * 1000, label="kernel", color="#D55E00")
        ax.bar(xs, b.d2h_s * 1000, bottom=(b.h2d_s + b.kernel_s) * 1000, label="device -> host copy", color="#009E73")
        ax.plot(xs, b.time_s * 1000, "k_", ms=22, mew=2, label="total wall time (incl. alloc/cleanup)")
        ax.set_xticks(list(xs)); ax.set_xticklabels([f"{int(n)}\n{label(r)}" for n, r in zip(b.n, b.itertuples())], fontsize=7)
        ax.set_yscale("log"); ax.set_ylabel("Time (ms)"); ax.legend(fontsize=8)
        ax.set_title("Where GPU time goes (best CUDA configuration per N)"); ax.grid(True, axis="y", alpha=0.3)
        save(fig, out, "fig08-gpu-stages")

    # ---- summary.md -------------------------------------------------------------------------
    lines = [f"# Benchmark summary\n",
             f"Machine: `{df.machine.iloc[0]}` | input: `{args.input}` | seed: {args.seed} | sizes: {', '.join(str(int(s)) for s in sizes)}\n"]
    rows = []
    for n in sizes:
        r = [int(n), fmt_ms(seq.loc[n].time_s)]
        c = best_cpu[best_cpu.n == n]
        r += [f"{label(c.iloc[0])}: {fmt_ms(c.iloc[0].time_s)} ({c.iloc[0].speedup:.1f}x)"] if not c.empty else ["-"]
        g = best_gpu_total[best_gpu_total.n == n]
        r += [f"{label(g.iloc[0])}: {fmt_ms(g.iloc[0].time_s)} ({g.iloc[0].speedup:.1f}x)"] if not g.empty else ["-"]
        k = best_gpu_kernel[best_gpu_kernel.n == n] if not gpu.empty else gpu
        r += [f"{label(k.iloc[0])}: {fmt_ms(k.iloc[0].kernel_s)} ({k.iloc[0].kernel_speedup:.1f}x)"] if not k.empty else ["-"]
        rows.append(r)
    lines += ["## Best configuration per size (time in ms, speedup vs sequential)\n",
              md_table(["N", "Sequential ms", "Best OpenMP", "Best CUDA total", "Best CUDA kernel"], rows), ""]

    if not best_gpu_total.empty and not best_cpu.empty:
        lines.append("## CPU vs GPU crossover\n")
        merged = best_cpu.set_index("n")[["time_s"]].join(best_gpu_total.set_index("n")[["time_s", "kernel_s"]], rsuffix="_gpu", how="inner")
        for name, column in (("total (with copies)", "time_s_gpu"), ("kernel only", "kernel_s")):
            wins = merged[merged[column] < merged["time_s"]]
            if wins.empty:
                lines.append(f"- GPU {name}: never faster than best OpenMP in the tested sizes.")
            else:
                first = int(wins.index.min())
                prev = [int(s) for s in merged.index if s < first]
                if prev:
                    lines.append(f"- GPU {name}: first faster than best OpenMP at N={first}; slower at N={prev[-1]}, "
                                 f"so the crossover lies between N={prev[-1]} and N={first} (only tested sizes are known).")
                else:
                    lines.append(f"- GPU {name}: already faster than best OpenMP at the smallest tested N={first}; "
                                 "test smaller sizes to find the crossover.")
                still = bool((merged.loc[merged.index >= first, column] < merged.loc[merged.index >= first, "time_s"]).all())
                if not still:
                    lines.append("  - Note: the GPU does not stay faster at every larger tested size; inspect the table above.")
        lines.append("")

    lines.append("## Does tiling help?\n")
    trows = []
    for n in sizes:
        row = [int(n)]
        a = cpu[(cpu.n == n) & (cpu.schedule == "static") & (cpu.threads == cpu.threads.max()) & (cpu.strategy == "rows")]
        t = cpu[(cpu.n == n) & (cpu.schedule == "static") & (cpu.threads == cpu.threads.max()) & (cpu.strategy == "tiled") & (cpu.tile == 32)]
        row.append(f"{t.iloc[0].time_s / a.iloc[0].time_s:.2f}" if len(a) and len(t) else "-")
        gn = gpu[(gpu.n == n) & (gpu.strategy == "naive") & (gpu.block == 16)] if not gpu.empty else gpu
        gt = gpu[(gpu.n == n) & (gpu.strategy == "tiled") & (gpu.block == 16)] if not gpu.empty else gpu
        row.append(f"{gt.iloc[0].kernel_s / gn.iloc[0].kernel_s:.2f}" if len(gn) and len(gt) else "-")
        row.append(f"{gt.iloc[0].time_s / gn.iloc[0].time_s:.2f}" if len(gn) and len(gt) else "-")
        trows.append(row)
    lines += ["Ratios are tiled time / non-tiled time. Below 1.00 means tiling is faster; above 1.00 means it is slower.\n",
              md_table(["N", "CPU: tiled(32) / rows (max threads, static)", "GPU kernel: tiled / naive (block 16)", "GPU total: tiled / naive (block 16)"], trows), ""]

    lines.append("## OpenMP efficiency at maximum thread count (static schedule)\n")
    erows = []
    for n in sizes:
        s = cpu[(cpu.n == n) & (cpu.schedule == "static") & (cpu.threads == cpu.threads.max())]
        for r in s.itertuples():
            erows.append([int(n), label(r), f"{r.speedup:.2f}", f"{r.efficiency:.2f}"])
    if erows:
        lines += [md_table(["N", "Configuration", "Speedup vs sequential", "Efficiency (speedup/threads)"], erows), ""]

    if not scaling.empty:
        n_big = int(scaling.n.max())
        s = scaling[scaling.n == n_big]
        tscale_rows = []
        for strategy in ("rows", "tiled"):
            g = s[s.strategy == strategy].sort_values("threads")
            if g.empty:
                continue
            one = g[g.threads == 1].time_s
            t1 = one.iloc[0] if not one.empty else None
            for r in g.itertuples():
                self_sp = (t1 / r.time_s) if t1 else float("nan")
                pure_eff = (self_sp / r.threads) if t1 else float("nan")
                tscale_rows.append([
                    f"{strategy}" + (f" (tile {int(r.tile)})" if pd.notna(r.tile) else ""),
                    int(r.threads), fmt_ms(r.time_s), f"{r.speedup:.2f}x",
                    f"{self_sp:.2f}x", f"{pure_eff:.2f} ({pure_eff * 100:.1f}%)",
                    f"{r.efficiency:.2f}", f"{r.gflops:.2f}"
                ])
        if tscale_rows:
            lines += [f"## OpenMP thread scaling and efficiency at N={n_big} (static schedule)\n",
                      md_table(["Strategy", "Threads", "Mean ms", "Speedup vs seq",
                                "Self-speedup (T1/Tp)", "Pure efficiency", "Baseline efficiency", "GFLOPS"],
                               tscale_rows), ""]

    if not gpu.empty:
        n_big = int(gpu.n.max())
        s = gpu[gpu.n == n_big].sort_values(["strategy", "block"])
        grows = []
        for r in s.itertuples():
            grows.append([
                f"cuda {r.strategy}", f"{int(r.block)}x{int(r.block)}",
                fmt_ms(r.h2d_s), fmt_ms(r.kernel_s), fmt_ms(r.d2h_s), fmt_ms(r.time_s),
                f"{r.kernel_speedup:.1f}x", f"{r.speedup:.1f}x", f"{r.kernel_gflops:.1f}"
            ])
        lines += [f"## CUDA block-size and stage breakdown at N={n_big}\n",
                  md_table(["Strategy", "Block", "H2D ms", "Kernel ms", "D2H ms", "Total ms",
                            "Kernel speedup", "Total speedup", "Kernel GFLOPS"], grows), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out / "summary.md")


if __name__ == "__main__":
    main()
