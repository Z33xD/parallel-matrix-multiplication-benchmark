#define _POSIX_C_SOURCE 200112L

#include "matmul.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#endif

double *matrix_alloc(size_t n)
{
    if (n == 0 || n > SIZE_MAX / sizeof(double) / n)
        return NULL;
    size_t bytes = n * n * sizeof(double);
#ifdef _WIN32
    return _aligned_malloc(bytes, 64);
#else
    void *matrix;
    return posix_memalign(&matrix, 64, bytes) == 0 ? matrix : NULL;
#endif
}

void matrix_free(double *matrix)
{
#ifdef _WIN32
    _aligned_free(matrix);
#else
    free(matrix);
#endif
}

void matrix_fill(double *matrix, size_t n, unsigned seed)
{
    uint32_t state = seed;
    for (size_t i = 0; i < n * n; ++i) {
        state = UINT32_C(1664525) * state + UINT32_C(1013904223);
        matrix[i] = (state >> 8) / 8388608.0 - 1.0;
    }
}

int matrix_matches(const double *actual, const double *reference, size_t n)
{
    for (size_t i = 0; i < n * n; ++i) {
        double scale = fmax(1.0, fabs(reference[i]));
        if (!isfinite(actual[i]) || !isfinite(reference[i]) ||
            fabs(actual[i] - reference[i]) > 1e-10 * scale)
            return 0;
    }
    return 1;
}
