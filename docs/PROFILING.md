# Profiling

## Linux perf

Build normally and run each version with one thread and identical input and
repetition counts. The sweep runs the same comparison automatically when perf
is available.

```sh
make all
for version in naive reordered blocked blocked_omp; do
    perf stat -e cache-references,cache-misses,instructions,cycles -- \
        ./build/matmul --size 1024 --version "$version" --threads 1 --tile 64 --reps 5
done
```

The counters span the whole process, including setup and warm-up. Omit
`--verify` so the optimized runs do not also count a naive multiplication.
Cache miss rate is misses divided by references for those hardware events.
The generic events are mapped by the CPU/kernel and cannot identify individual
source lines or guarantee a specific cache level. IPC is retired instructions
divided by cycles. Stalls can reduce IPC, but instruction mix and CPU frequency
also change the relationship between IPC and elapsed time.

Expect strided B access to make naive cache reuse harder. Reordering and
blocking can help, but fewer misses or higher IPC are hypotheses to test on
the target CPU. Compare elapsed time, total misses, miss rate, and instruction
count together. If events are multiplexed, perf may scale counts. Inspect the
percent-running values in the direct command when precision matters.

In WSL or a container, the host may restrict perf or withhold hardware
counters. Permission errors, unsupported counters, or missing perf cause the
sweep to skip the perf report while retaining the benchmark CSV. Use a Linux
host with working PMU access for cache counts.

## gprof fallback

Build a separate instrumented binary and use one thread for attribution. Run
from the repository root because gprof writes `gmon.out` to the working directory.

```sh
mkdir -p build
gcc -Iinclude -std=c11 -O2 -Wall -Wextra -fopenmp -pg \
    -o build/matmul_gprof src/main.c src/matmul.c src/matrix.c -lm
./build/matmul_gprof --size 1024 --version blocked --threads 1 --tile 64 --reps 5
gprof build/matmul_gprof gmon.out > results/gprof_blocked.txt
```

Read the flat profile for sampled time by function and the call graph for
caller context. Repeat with `--version naive` and a different report path if
you want a comparison. Short runs can collect too few samples. Instrumentation
changes performance, compiler inlining changes function attribution, and
gprof cannot replace hardware event measurements. Use the normal build for
timing numbers.
