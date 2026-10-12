"""Validate Person B's recorded measurements and export report figures/data.

Run from any directory: python src/cuda/plot-results.py
No GPU runs or CPU baseline speedup estimates are performed by this script.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
SIZES = (128, 256, 512, 1024, 2048, 4096)
STRATEGIES = ("naive", "tiled")
COLORS = {"naive": "#0072B2", "tiled": "#D55E00"}
TIMES = ("h2d_ms", "kernel_ms", "d2h_ms", "total_ms")
CONFIGURATIONS = {(strategy, block) for strategy in STRATEGIES for block in (8, 16, 32)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_logs(directory):
    records, sources = {}, []
    for path in sorted(directory.glob("timings-*.txt")):
        text = path.read_text(encoding="utf-8-sig")
        header = re.search(r"^GPU development timings; N=(\d+); repeats=(\d+); input=(\w+); seed=(\d+)$", text, re.M)
        require(header is not None, f"{path.name}: missing workload header")
        n, repeats, kind, seed = header.groups()
        n, repeats, seed = int(n), int(repeats), int(seed)
        require(n > 0 and repeats > 0, f"{path.name}: invalid workload dimensions")
        require(repeats == 3, f"{path.name}: these figures require three measured calls per configuration")
        require(text.rstrip().endswith("PASS: all six CUDA configurations matched sequential on every measured sample."),
                f"{path.name}: incomplete or failed experiment")
        samples, means = {}, {}
        for line in text.splitlines():
            if not line.startswith(("sample ", "mean ")):
                continue
            require(line.endswith(" PASS"), f"{path.name}: failed measurement")
            fields = dict(re.findall(r"(\w+)=([^ ]+)", line))
            key = fields["strategy"], int(fields["block"])
            require(key in CONFIGURATIONS, f"{path.name}: unexpected configuration {key}")
            values = {name: float(fields[name]) for name in TIMES}
            require(all(math.isfinite(v) and v > 0 for v in values.values()), f"{path.name}: invalid timing")
            if line.startswith("sample "):
                index = int(fields["repeat"])
                group = samples.setdefault(key, {})
                require(index not in group, f"{path.name}: duplicate sample {key}/{index}")
                group[index] = values
            else:
                require(key not in means, f"{path.name}: duplicate mean {key}")
                means[key] = fields
        require(set(samples) == set(means) == CONFIGURATIONS, f"{path.name}: missing configurations")
        for (strategy, block), group in sorted(samples.items()):
            require(set(group) == set(range(1, repeats + 1)), f"{path.name}: incomplete repeats")
            raw = [group[index] for index in range(1, repeats + 1)]
            mean = {field: statistics.mean(row[field] for row in raw) for field in TIMES}
            reported = means[(strategy, block)]
            for field in TIMES:
                require(abs(mean[field] - float(reported[field])) <= 2e-6, f"{path.name}: inconsistent {field} mean")
            for name, value in (("min_total_ms", min(row["total_ms"] for row in raw)),
                                ("max_total_ms", max(row["total_ms"] for row in raw))):
                require(abs(value - float(reported[name])) <= 2e-6, f"{path.name}: inconsistent {name}")
            for scope in ("kernel", "total"):
                gflops = 2 * n**3 / (mean[f"{scope}_ms"] * 1e6)
                require(math.isclose(gflops, float(reported[f"{scope}_GFLOPS"]), rel_tol=1e-4),
                        f"{path.name}: inconsistent {scope} GFLOPS")
                mean[f"{scope}_gflops"] = gflops
            error = float(reported["max_abs_error"])
            require(math.isfinite(error) and error >= 0, f"{path.name}: invalid error")
            key = kind, n, seed, strategy, block
            require(key not in records, f"Duplicate workload/configuration: {key}")
            records[key] = dict(input=kind, n=n, seed=seed, strategy=strategy, block=block,
                                repeats=repeats, source=path.name, samples=raw, mean=mean,
                                max_abs_error=error)
        sources.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    require(bool(records), "No timing logs found")
    for n in SIZES:
        for strategy, block in CONFIGURATIONS:
            require(("random", n, 2026, strategy, block) in records, f"Missing main workload N={n}")
    return records, sources


def record(records, n, strategy="tiled", block=16, kind="random"):
    return records[(kind, n, 2026, strategy, block)]


def polish(ax, ylabel, xlabel="Matrix size N"):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#DDE2E7", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def finish(fig, name, output, note, top=0.94):
    fig.text(0.01, 0.012, note, ha="left", va="bottom", fontsize=8, color="#4B5563")
    fig.tight_layout(rect=(0, 0.07, 1, top))
    for extension in ("png", "svg", "pdf"):
        metadata = {"Date": None} if extension == "svg" else (
            {"CreationDate": None, "ModDate": None} if extension == "pdf" else {})
        fig.savefig(output / f"{name}.{extension}", dpi=300, facecolor="white", metadata=metadata)
    plt.close(fig)


def scaling(records, output, throughput=False):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    for ax, scope in zip(axes, ("kernel", "total")):
        for strategy, marker in zip(STRATEGIES, ("o", "s")):
            rows = [record(records, n, strategy) for n in SIZES]
            field = f"{scope}_gflops" if throughput else f"{scope}_ms"
            ax.plot(range(len(SIZES)), [row["mean"][field] for row in rows],
                    color=COLORS[strategy], marker=marker, linewidth=1.8, label=strategy.title())
        ax.set_xticks(range(len(SIZES)), SIZES)
        if not throughput:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        else:
            ax.set_ylim(bottom=0)
        ax.set_title("Kernel only" if scope == "kernel" else "Complete host-to-host call")
        polish(ax, "GFLOPS" if throughput else "Mean time (ms, logarithmic scale)")
        ax.legend(frameon=False)
    title = "CUDA arithmetic throughput" if throughput else "CUDA multiplication time as matrices grow"
    fig.suptitle(title + " · block 16×16", fontsize=15, fontweight="bold")
    finish(fig, "04-throughput" if throughput else "01-scaling", output,
           "RTX 3060 · random [−1, 1] · seed 2026 · 3 measured calls after warm-up · "
           + ("GFLOPS = 2N³ / mean time" if throughput else "Each point is a mean; total includes allocation and transfers"))


def bars(ax, records, n, field, kind="random"):
    for offset, strategy in zip((-0.18, 0.18), STRATEGIES):
        rows = [record(records, n, strategy, block, kind) for block in (8, 16, 32)]
        positions = [i + offset for i in range(3)]
        values = [row["mean"][field] for row in rows]
        ranges = [[value - min(s[field] for s in row["samples"]) for value, row in zip(values, rows)],
                  [max(s[field] for s in row["samples"]) - value for value, row in zip(values, rows)]]
        ax.bar(positions, values, width=0.32, color=COLORS[strategy], label=strategy.title(),
               yerr=ranges, capsize=3, error_kw={"linewidth": 1}, zorder=3)
    ax.set_xticks(range(3), ("8×8", "16×16", "32×32"))
    ax.set_ylim(bottom=0)
    polish(ax, "Mean time (ms)", "Threads per square block")


def block_sweep(records, output):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    for col, n in enumerate((2048, 4096)):
        for row, field in enumerate(("kernel_ms", "total_ms")):
            ax = axes[row, col]
            bars(ax, records, n, field)
            ax.set_title(f"N={n} · {'kernel' if row == 0 else 'complete call'}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle("CUDA block-size comparison", fontsize=15, fontweight="bold")
    finish(fig, "02-block-sweep", output,
           "RTX 3060 · random [−1, 1] · seed 2026 · bars: mean of 3 calls · whiskers: observed minimum–maximum, not confidence intervals", top=0.88)


def timing_stages(records, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
    for ax, n in zip(axes, (2048, 4096)):
        mean = record(records, n)["mean"]
        bottom = 0
        for field, color, label in (("h2d_ms", "#56B4E9", "A+B → GPU"),
                                    ("kernel_ms", "#D55E00", "Kernel"),
                                    ("d2h_ms", "#009E73", "C → host")):
            value = mean[field]
            ax.bar(0, value, bottom=bottom, width=0.58, color=color, label=label, zorder=3)
            ax.text(0, bottom + value / 2, f"{value:.1f}", ha="center", va="center", fontsize=9)
            bottom += value
        ax.bar(1, mean["total_ms"], width=0.58, color="#596579", label="Host wall time", zorder=3)
        ax.text(1, mean["total_ms"], f"{mean['total_ms']:.1f} ms", ha="center", va="bottom", fontsize=10)
        ax.set_xticks((0, 1), ("CUDA event intervals", "Complete call"))
        ax.set_title(f"N={n} · tiled 16×16")
        ax.set_ylim(0, mean["total_ms"] * 1.17)
        polish(ax, "Mean time (ms)", "")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=4, frameon=False)
    fig.suptitle("Transfer and kernel intervals versus complete-call time", fontsize=14, fontweight="bold")
    finish(fig, "03-timing-stages", output,
           "Means of 3 calls · event and host clocks measure different scopes; no host-overhead component is inferred from their difference")


def tiling_gain(records, output):
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for field, color, marker, label in (("kernel_ms", COLORS["naive"], "o", "Kernel time ratio"),
                                        ("total_ms", COLORS["tiled"], "s", "Complete-call time ratio")):
        ratios = [record(records, n, "naive")["mean"][field] / record(records, n)["mean"][field] for n in SIZES]
        ax.plot(range(len(SIZES)), ratios, marker=marker, color=color, linewidth=1.8, label=label)
    ax.axhline(1, color="#596579", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(SIZES)), SIZES)
    ax.set_ylim(bottom=0)
    ax.set_title("Effect of shared-memory tiling · matched 16×16 blocks", fontsize=14, fontweight="bold")
    polish(ax, "Naive mean time / tiled mean time (×)")
    ax.legend(frameon=False, loc="lower right")
    finish(fig, "05-tiling-gain", output,
           "Values above 1 favor tiling; below 1 favor naive · GPU-to-GPU comparison · random seed 2026 · ratios of 3-call means")


def edge_workloads(records, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8))
    for ax, n, kind in zip(axes, (1025, 2051), ("mixed", "random")):
        bars(ax, records, n, "total_ms", kind)
        ax.set_title(f"N={n} · {kind} input · all outputs PASS")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=False)
    fig.suptitle("CUDA complete-call time on incomplete tiles", fontsize=14, fontweight="bold")
    finish(fig, "06-edge-workloads", output,
           "Seed 2026 · 3-call means with observed min–max whiskers · mixed scales: 0.01/1/100 · panels use separate y-axis ranges", top=0.86)


def export_data(records, sources, output):
    base = ["input", "n", "seed", "strategy", "block", "repeats", "source"]
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=base + [*TIMES, "kernel_gflops", "total_gflops", "max_abs_error", "correctness"])
        writer.writeheader()
        for row in records.values():
            writer.writerow({**{k: row[k] for k in base}, **row["mean"], "max_abs_error": row["max_abs_error"], "correctness": "PASS"})
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=base + ["repeat", *TIMES, "correctness"])
        writer.writeheader()
        for row in records.values():
            for index, sample in enumerate(row["samples"], 1):
                writer.writerow({**{k: row[k] for k in base}, "repeat": index, **sample, "correctness": "PASS"})
    manifest = dict(matplotlib_version=matplotlib.__version__, main_sizes=SIZES,
                    mean_rows=len(records), measured_samples=sum(len(row["samples"]) for row in records.values()),
                    source_logs=sources, formats=["png (300 dpi)", "svg", "pdf"],
                    artifacts=sorted(p.name for p in output.iterdir() if p.suffix in (".png", ".svg", ".pdf")),
                    scope="Person B GPU development measurements; no CPU/GPU crossover claim")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "docs/person-b")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/person-b/figures")
    args = parser.parse_args()
    records, sources = read_logs(args.logs)
    for kind, n in (("mixed", 1025), ("random", 2051)):
        for strategy, block in CONFIGURATIONS:
            require((kind, n, 2026, strategy, block) in records, f"Missing edge workload N={n}")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlepad": 12, "axes.labelpad": 8, "axes.edgecolor": "#64748B",
                         "svg.fonttype": "none", "svg.hashsalt": "pdc-person-b", "pdf.fonttype": 42})
    scaling(records, args.output)
    block_sweep(records, args.output)
    timing_stages(records, args.output)
    scaling(records, args.output, throughput=True)
    tiling_gain(records, args.output)
    edge_workloads(records, args.output)
    export_data(records, sources, args.output)
    print(f"Validated {len(sources)} source logs and {len(records)} configuration means; exported 6 figures (PNG/SVG/PDF) and source CSVs to {args.output}")


if __name__ == "__main__":
    main()
