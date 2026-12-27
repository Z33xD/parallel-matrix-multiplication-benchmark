#ifdef __MINGW32__
#define __USE_MINGW_ANSI_STDIO 1
#endif

#include "matmul.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct {
    const char *name;
    kernel_fn run;
} kernels[] = {
    {"naive", naive}, {"reordered", reordered},
    {"blocked", blocked}, {"blocked_omp", blocked_omp}
};

#define KERNEL_COUNT (sizeof(kernels) / sizeof(kernels[0]))

static void usage(FILE *out, const char *program)
{
    fprintf(out, "Usage: %s [--size N] [--version naive|reordered|blocked|blocked_omp|all]\n"
                 "       [--threads T] [--tile B] [--reps R] [--csv] [--verify]\n"
                 "Defaults: size 256, version all, threads 1, tile 64, reps 5.\n", program);
}

static size_t positive_size(const char *value)
{
    char *end;
    if (*value < '0' || *value > '9')
        return 0;
    errno = 0;
    uintmax_t number = strtoumax(value, &end, 10);
    return errno || *end || number > SIZE_MAX ? 0 : (size_t)number;
}

static void print_system(void)
{
    char model[256] = "unavailable", line[512];
    FILE *cpu = fopen("/proc/cpuinfo", "r");
    if (cpu) {
        while (fgets(line, sizeof(line), cpu)) {
            char *value = strchr(line, ':');
            if (value && strncmp(line, "model name", 10) == 0) {
                value += 1 + strspn(value + 1, " \t");
                value[strcspn(value, "\r\n")] = '\0';
                snprintf(model, sizeof(model), "%.255s", value);
                break;
            }
        }
        fclose(cpu);
    }
#ifdef _WIN32
    const char *platform = "Windows";
#elif defined(__APPLE__)
    const char *platform = "macOS";
#elif defined(__linux__)
    const char *platform = "Linux";
#else
    const char *platform = "unknown";
#endif
    printf("# System: %s\n# CPU: %s\n# Available logical CPUs: %d\n"
           "# Compiler: %s\n", platform, model, omp_get_num_procs(), __VERSION__);
}

static int compare_times(const void *a, const void *b)
{
    double left = *(const double *)a, right = *(const double *)b;
    return (left > right) - (left < right);
}

int main(int argc, char **argv)
{
    size_t n = 256, tile = 64, reps = 5, threads = 1, selected = KERNEL_COUNT;
    int csv = 0, verify = 0, status = EXIT_FAILURE;
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0) {
            usage(stdout, argv[0]);
            return EXIT_SUCCESS;
        }
        if (strcmp(arg, "--csv") == 0) {
            csv = 1;
            continue;
        }
        if (strcmp(arg, "--verify") == 0) {
            verify = 1;
            continue;
        }
        if (++i == argc)
            goto invalid;
        if (strcmp(arg, "--version") == 0) {
            selected = 0;
            while (selected < KERNEL_COUNT && strcmp(argv[i], kernels[selected].name))
                ++selected;
            if (selected == KERNEL_COUNT && strcmp(argv[i], "all"))
                goto invalid;
            continue;
        }
        size_t value = positive_size(argv[i]);
        if (!value)
            goto invalid;
        if (strcmp(arg, "--size") == 0)
            n = value;
        else if (strcmp(arg, "--tile") == 0)
            tile = value;
        else if (strcmp(arg, "--reps") == 0 && value <= SIZE_MAX / sizeof(double))
            reps = value;
        else if (strcmp(arg, "--threads") == 0 && value <= INT_MAX &&
                 value <= (size_t)omp_get_thread_limit())
            threads = value;
        else
            goto invalid;
    }

    double *a = matrix_alloc(n), *b = matrix_alloc(n), *c = matrix_alloc(n);
    double *ref = verify && selected != 0 ? matrix_alloc(n) : NULL;
    double *times = malloc(reps * sizeof(*times));
    if (!a || !b || !c || !times || (verify && selected != 0 && !ref)) {
        fputs("Could not allocate benchmark buffers for the requested size or repetitions\n",
              stderr);
        goto done;
    }
    matrix_fill(a, n, 1);
    matrix_fill(b, n, 2);
    if (ref)
        naive(a, b, ref, n, tile);
    omp_set_dynamic(0);
    omp_set_num_threads((int)threads);
    print_system();
    if (csv)
        puts("version,size,threads,tile,min_time_s,median_time_s,gflops");

    for (size_t k = 0; k < KERNEL_COUNT; ++k) {
        if (selected != KERNEL_COUNT && k != selected)
            continue;
        kernel_fn run = kernels[k].run;
        run(a, b, c, n, tile);
        if (ref && k != 0 && !matrix_matches(c, ref, n)) {
            fprintf(stderr, "%s: verification failed at N=%zu\n", kernels[k].name, n);
            goto done;
        }
        for (size_t r = 0; r < reps; ++r) {
            double start = omp_get_wtime();
            run(a, b, c, n, tile);
            times[r] = omp_get_wtime() - start;
        }
        qsort(times, reps, sizeof(*times), compare_times);
        double median = (times[(reps - 1) / 2] + times[reps / 2]) / 2;
        double gflops = median > 0 ? 2.0 * n * n * n / (median * 1e9) : 0;
        size_t workers = k == KERNEL_COUNT - 1 ? threads : 1;
        if (csv)
            printf("%s,%zu,%zu,%zu,%.9g,%.9g,%.9g\n",
                   kernels[k].name, n, workers, tile, times[0], median, gflops);
        else
            printf("%-11s N=%zu threads=%zu tile=%zu min=%.6g s median=%.6g s "
                   "%.3f GFLOP/s%s\n", kernels[k].name, n, workers, tile, times[0],
                   median, gflops, ref && k != 0 ? " (verified)" : "");
    }
    status = EXIT_SUCCESS;

done:
    free(times);
    matrix_free(ref);
    matrix_free(c);
    matrix_free(b);
    matrix_free(a);
    return status;

invalid:
    fputs("Invalid benchmark argument\n", stderr);
    usage(stderr, argv[0]);
    return EXIT_FAILURE;
}
