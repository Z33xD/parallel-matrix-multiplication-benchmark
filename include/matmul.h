#ifndef MATMUL_H
#define MATMUL_H

#include <stddef.h>

static inline size_t index_at(size_t row, size_t col, size_t n)
{
    return row * n + col;
}

/* A, B and C are separate n-by-n arrays. Every kernel overwrites C. */
typedef void (*kernel_fn)(const double *, const double *, double *, size_t, size_t);

void naive(const double *a, const double *b, double *c, size_t n, size_t tile);
void reordered(const double *a, const double *b, double *c, size_t n, size_t tile);
void blocked(const double *a, const double *b, double *c, size_t n, size_t tile);
void blocked_omp(const double *a, const double *b, double *c, size_t n, size_t tile);

double *matrix_alloc(size_t n);
void matrix_free(double *matrix);
void matrix_fill(double *matrix, size_t n, unsigned seed);
int matrix_matches(const double *actual, const double *reference, size_t n);

#endif
