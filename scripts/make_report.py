"""Summarize measurements from run_benchmarks.sh."""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
VERSIONS = ("naive", "reordered", "blocked", "blocked_omp")


def read_csv(name):
    metadata, lines = [], []
    with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                metadata.append(line[1:].strip())
            else:
                lines.append(line)
    return metadata, list(csv.DictReader(lines))


def ratio(top, bottom):
    return top / bottom if bottom else None


def display(value, suffix=""):
    return "—" if value is None else f"{value:.2f}{suffix}"


def plot(rates, scaling):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable. Skipping PNG plots.")
        return

    fig, ax = plt.subplots()
    for version in VERSIONS:
        points = [(n, rate) for (v, n), rate in sorted(rates.items()) if v == version]
        if points:
            ax.plot(*zip(*points), marker="o", label=version)
    ax.set(xlabel="Matrix size N", ylabel="GFLOP/s (one thread)")
    ax.legend()
    fig.savefig(RESULTS / "gflops_vs_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if scaling:
        fig, ax = plt.subplots()
        for n in sorted({point[0] for point in scaling}):
            points = [(t, speedup) for size, t, speedup in scaling if size == n]
            ax.plot(*zip(*points), marker="o", label=f"N={n}")
        ax.set(xlabel="OpenMP threads", ylabel="Speedup vs one OpenMP thread")
        ax.set_xticks(sorted({point[1] for point in scaling}))
        ax.legend()
        fig.savefig(RESULTS / "speedup_vs_threads.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def main():
    try:
        metadata, rows = read_csv("results.csv")
    except FileNotFoundError:
        raise SystemExit("No results/results.csv. Run make bench first.") from None

    elapsed = {(r["version"], int(r["size"]), int(r["threads"])):
               float(r["median_time_s"]) for r in rows}
    rates = {(r["version"], int(r["size"])): float(r["gflops"])
             for r in rows if int(r["threads"]) == 1}
    sizes = sorted({key[1] for key in elapsed})
    tiles = sorted({int(r["tile"]) for r in rows})
    lines = ["# Benchmark results", "", "## System", ""]
    lines += [f"- {item}" for item in metadata]
    lines += [f"- Requested tile sizes: {', '.join(map(str, tiles))}", "",
              "Rerun on your own machine before quoting these results.", "",
              "## Speedup vs naive (one thread)", "",
              "Ratios use median time. A dash indicates an unavailable comparison.", "",
              "| N | naive | reordered | blocked | blocked_omp |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    comparisons = {}
    for n in sizes:
        base = elapsed.get(("naive", n, 1), 0)
        values = [ratio(base, elapsed.get((v, n, 1), 0)) if base else None
                  for v in VERSIONS]
        comparisons[n] = values[2]
        lines.append(f"| {n} | " + " | ".join(display(v, "×") for v in values) + " |")

    lines += ["", "## OpenMP thread scaling", "",
              "| N | Threads | Speedup vs OpenMP at one thread | Parallel efficiency |",
              "| ---: | ---: | ---: | ---: |"]
    scaling = []
    for (version, n, threads), seconds in sorted(elapsed.items()):
        if version != "blocked_omp":
            continue
        base = elapsed.get((version, n, 1), 0)
        speedup = ratio(base, seconds) if base else None
        if speedup is not None:
            scaling.append((n, threads, speedup))
        efficiency = None if speedup is None else 100 * speedup / threads
        lines.append(f"| {n} | {threads} | {display(speedup, '×')} | {display(efficiency, '%')} |")

    cache_reduction = "Cache-miss reduction: unavailable"
    if (RESULTS / "perf_stat.csv").exists():
        _, perf = read_csv("perf_stat.csv")
        lines += ["", "## perf stat (entire process, one thread)", "",
                  "| Version | N | Cache references | Cache misses | Miss rate | Instructions | Cycles | IPC |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        misses = {}
        for row in perf:
            version, n = row["version"], int(row["size"])
            refs, count, instructions, cycles = (
                int(row[key]) for key in ("cache_references", "cache_misses", "instructions", "cycles"))
            misses[version] = count
            lines.append(f"| {version} | {n} | {refs:,} | {count:,} | "
                         f"{display(ratio(100 * count, refs), '%')} | "
                         f"{instructions:,} | {cycles:,} | {display(ratio(instructions, cycles))} |")
        if misses.get("naive") and "blocked" in misses:
            reduction = 100 * (1 - misses["blocked"] / misses["naive"])
            cache_reduction = f"Cache-miss reduction: {reduction:.2f}% (blocked vs naive, N={perf[0]['size']})"
    else:
        lines += ["", "Cache counters unavailable for this run. See docs/PROFILING.md."]

    comparable = [n for n, speedup in comparisons.items() if speedup is not None]
    blocked_result = "Blocked speedup: unavailable"
    if comparable:
        n = 1024 if 1024 in comparable else max(comparable)
        blocked_result = f"Blocked speedup: {comparisons[n]:.2f}× vs naive at N={n}"
    parallel = [point for point in scaling if point[1] > 1]
    omp_result = "Best OpenMP speedup: unavailable without valid multi-thread timings"
    if parallel:
        n, threads, speedup = max(parallel, key=lambda point: point[2])
        omp_result = f"Best OpenMP speedup: {speedup:.2f}× at N={n}, {threads} threads vs one"
    numbers = [blocked_result, cache_reduction, omp_result]
    lines += ["", "## Resume numbers", "", *(f"- {line}" for line in numbers)]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(rates, scaling)
    print("Wrote results/RESULTS.md\n\nResume numbers")
    print(*numbers, sep="\n")


if __name__ == "__main__":
    main()
