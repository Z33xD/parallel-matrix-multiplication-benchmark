# Cache-Aware and Parallel Matrix Multiplication Benchmark

Four C11 kernels multiply dense, square, double-precision matrices. Each uses the
same cubic algorithm. Changing the loop order and tile size changes which data
the CPU can reuse from cache. OpenMP then lets several threads compute separate
groups of output rows. The benchmark isolates those choices and measures their
effect on runtime.

On Linux or WSL, use GCC with OpenMP, GNU Make, Bash, and Python 3. On macOS,
install an OpenMP-capable GNU GCC and pass its versioned executable as `CC`
(e.g. `make CC=gcc-15` if that is your installed version). The Markdown report
uses only Python's standard library. Matplotlib and Linux perf are optional.

```sh
make all
make test
make run
make bench
python3 scripts/make_report.py
```

`make run` runs all four kernels and verifies the optimized results.
`make bench` runs the sweep and builds the report. To shorten the run or try
another tile:

```sh
SIZES="256 512" THREADS="1 2 4" TILE=32 REPS=3 make bench
```

The sweep defaults to 256, 512, 1024, and 2048 with 1, 2, 4, and 8 threads
subject to the available CPU count and OpenMP thread limit. It skips naive for
sizes 2048 and above to keep the timing sweep short. OpenMP always gets a
one-thread baseline. The optional perf pass uses N=1024 if measured, or the
largest requested size otherwise. That pass includes all four versions.

| Flag | Meaning | Default |
| --- | --- | --- |
| `--size N` | Rows and columns of each matrix | 256 |
| `--version V` | naive, reordered, blocked, blocked_omp, or all | all |
| `--threads T` | Requested OpenMP team size | 1 |
| `--tile B` | Tile edge for blocked kernels, clamped to N internally | 64 |
| `--reps R` | Timed repetitions after one warm-up | 5 |
| `--csv` | CSV rows preceded by system information comments | off |
| `--verify` | Check optimized outputs against naive before timing | off |
| `--help` | Show usage | |

```sh
./build/matmul --size 100 --version all --tile 64 --threads 2 --reps 3 --verify
./build/matmul --size 1024 --version blocked_omp --threads 4 --csv
```

Input generation, allocation, verification, and warm-up are outside the timed
region. Output initialization needed by each kernel is inside it. The minimum
shows the fastest repetition. The median represents typical runtime within
the run and drives the GFLOP/s calculation (2 × N³ / seconds / 10⁹) and all
speedups. The first table compares one-thread versions to naive. The scaling
table compares OpenMP with its own one-thread baseline at the same size.
Parallel efficiency is that speedup divided by the requested thread count.
A missing baseline or zero-duration median leaves a comparison blank or marked
unavailable. Increase N if measurements approach timer resolution.

Generated CSVs, Markdown, and optional plots live in `results/`. Rerun the
benchmark on your own machine before using any measured numbers.

| Path | Contents |
| --- | --- |
| `src/`, `include/` | Four kernels, matrix helpers, CLI and timing harness |
| `tests/` | Small correctness cases across sizes, tiles, and thread counts |
| `scripts/` | Sweep, optional perf collection, and report generation |
| `docs/` | [Design](docs/DESIGN.md), [profiling](docs/PROFILING.md), and [limitations](docs/LIMITATIONS.md) |
| `docs/private/` | Interview and resume prep files tracked in this repository |
| `results/` | Local generated measurements, kept out of Git |

## Results

Run `make bench` to generate results; see results/RESULTS.md.

In the full default sweep on Ubuntu under WSL (Intel Core Ultra 5 125H,
18 available logical CPUs, GCC 13.3.0), at N=1024 the reordered and blocked
kernels were 7.76× and 5.99× faster than naive, respectively, at one thread.
The best OpenMP scaling was 5.69× at N=1024 with eight threads versus one
OpenMP thread. These are median-based results from this machine. Rerun the
sweep on your own machine for numbers you can quote. Hardware cache counters
were unavailable for this run.

If perf is missing or restricted, use the gprof workflow described in
[Profiling](docs/PROFILING.md) to see where CPU time goes. gprof does not provide
hardware cache counts.
