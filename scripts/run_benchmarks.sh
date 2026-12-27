#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/run_benchmarks.sh [--help]"
    echo 'Environment: SIZES="256 512 1024 2048" THREADS="1 2 4 8" TILE=64 REPS=5'
}

if [[ $# -gt 0 ]]; then
    usage
    [[ $# -eq 1 && $1 == --help ]] && exit 0
    exit 2
fi

cd "$(dirname "$0")/.."
bin=./build/matmul
[[ -x $bin ]] || bin=./build/matmul.exe
if [[ ! -x $bin ]]; then
    echo 'Build the benchmark with make all first.' >&2
    exit 1
fi

read -r -a sizes <<< "${SIZES-256 512 1024 2048}"
read -r -a requested <<< "${THREADS-1 2 4 8}"
tile=${TILE-64}
reps=${REPS-5}
if (( ${#sizes[@]} == 0 || ${#requested[@]} == 0 )); then
    usage >&2
    exit 2
fi
for value in "${sizes[@]}" "${requested[@]}" "$tile" "$reps"; do
    if [[ ! $value =~ ^[1-9][0-9]{0,8}$ ]]; then
        echo "Expected a positive integer of up to nine digits, got '$value'." >&2
        exit 2
    fi
done

cores=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
for limit in "$cores" "${OMP_THREAD_LIMIT:-$cores}"; do
    if [[ $limit =~ ^[1-9][0-9]{0,8}$ ]] && (( limit < cores )); then
        cores=$limit
    fi
done
threads=(1)
for t in "${requested[@]}"; do
    if (( t > cores )); then
        echo "Skipping $t threads (limit: $cores available)."
    elif [[ " ${threads[*]} " != *" $t "* ]]; then
        threads+=("$t")
    fi
done
echo "Available thread limit: $cores. Benchmarking: ${threads[*]}."

mkdir -p results
work=$(mktemp -d results/.bench.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
serial=(naive reordered blocked)
versions=("${serial[@]}" blocked_omp)
largest=0
profile_size=0

record() {
    "$bin" --size "$1" --version "$2" --threads "$3" --tile "$tile" --reps "$reps" --csv > "$work/run"
    if [[ ! -e $work/results.csv ]]; then
        cp "$work/run" "$work/results.csv"
    else
        awk '!/^#/ && !/^version,/' "$work/run" >> "$work/results.csv"
    fi
}

for n in "${sizes[@]}"; do
    if (( n > largest )); then largest=$n; fi
    if (( n == 1024 )); then profile_size=$n; fi
    echo "Benchmarking N=$n"
    for version in "${serial[@]}"; do
        # At 2048 and above, cubic work and the strided B reads make naive costly.
        if [[ $version == naive ]] && (( n >= 2048 )); then
            echo "Skipping naive at N=$n."
            continue
        fi
        record "$n" "$version" 1
    done
    for t in "${threads[@]}"; do
        record "$n" blocked_omp "$t"
    done
done
mv "$work/results.csv" results/results.csv
rm -f results/perf_stat.csv

if ! command -v perf >/dev/null; then
    echo 'perf unavailable. See docs/PROFILING.md for the gprof fallback.'
    exit 0
fi

profile_size=${profile_size:-0}
if (( profile_size == 0 )); then profile_size=$largest; fi
echo "Profiling each version at N=$profile_size with one thread."
echo 'version,size,threads,tile,cache_references,cache_misses,instructions,cycles' > "$work/perf_stat.csv"
for version in "${versions[@]}"; do
    if ! LC_ALL=C perf stat -x ';' --no-big-num \
        -e cache-references,cache-misses,instructions,cycles -o "$work/perf" \
        -- "$bin" --size "$profile_size" --version "$version" --threads 1 \
        --tile "$tile" --reps "$reps" > /dev/null; then
        cat "$work/perf" >&2 2>/dev/null || true
        echo 'perf failed or is restricted. See docs/PROFILING.md for the gprof fallback.'
        exit 0
    fi
    if ! awk -F ';' -v version="$version" -v n="$profile_size" -v tile="$tile" '
        $1 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ { counts[$3] = $1 + 0 }
        END {
            if (!("cache-references" in counts && "cache-misses" in counts &&
                  "instructions" in counts && "cycles" in counts)) exit 1
            printf "%s,%s,1,%s,%.0f,%.0f,%.0f,%.0f\n", version, n, tile,
                   counts["cache-references"], counts["cache-misses"],
                   counts["instructions"], counts["cycles"]
        }' "$work/perf" >> "$work/perf_stat.csv"; then
        echo 'perf counters unavailable. See docs/PROFILING.md for the gprof fallback.'
        exit 0
    fi
done
mv "$work/perf_stat.csv" results/perf_stat.csv
