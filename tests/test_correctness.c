#ifdef __MINGW32__
#define __USE_MINGW_ANSI_STDIO 1
#endif

#include "matmul.h"

#include <omp.h>
#include <stdio.h>

static int check(size_t n, size_t tile)
{
    double *a = matrix_alloc(n), *b = matrix_alloc(n);
    double *c = matrix_alloc(n), *ref = matrix_alloc(n);
    int ok = 0;
    if (!a || !b || !c || !ref) {
        fputs("Test allocation failed\n", stderr);
        goto done;
    }

    matrix_fill(a, n, 1);
    matrix_fill(b, n, 2);
    naive(a, b, ref, n, tile);
    kernel_fn kernels[] = {reordered, blocked, blocked_omp};
    const char *names[] = {"reordered", "blocked", "blocked_omp"};
    for (size_t i = 0; i < sizeof(kernels) / sizeof(kernels[0]); ++i) {
        matrix_fill(c, n, 3);
        kernels[i](a, b, c, n, tile);
        if (!matrix_matches(c, ref, n)) {
            fprintf(stderr, "%s failed at N=%zu, tile=%zu\n", names[i], n, tile);
            goto done;
        }
    }
    ok = 1;

done:
    matrix_free(ref);
    matrix_free(c);
    matrix_free(b);
    matrix_free(a);
    return ok;
}

int main(void)
{
    omp_set_dynamic(0);
    for (int threads = 1; threads <= 4; threads *= 2) {
        omp_set_num_threads(threads);
        if (!check(1, 64) || !check(8, 1) || !check(100, 64) || !check(129, 32))
            return 1;
    }
    puts("Correctness checks passed");
    return 0;
}
