#include "matmul.h"

#include <string.h>

void naive(const double *a, const double *b, double *c, size_t n, size_t tile)
{
    (void)tile;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            /* Down a column of B, successive reads are n doubles apart. */
            for (size_t k = 0; k < n; ++k)
                sum += a[index_at(i, k, n)] * b[index_at(k, j, n)];
            c[index_at(i, j, n)] = sum;
        }
}

void reordered(const double *a, const double *b, double *c, size_t n, size_t tile)
{
    (void)tile;
    memset(c, 0, n * n * sizeof(*c));
    for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < n; ++k) {
            double aik = a[index_at(i, k, n)];
            /* Reuse one A value while streaming through rows of B and C. */
            for (size_t j = 0; j < n; ++j)
                c[index_at(i, j, n)] += aik * b[index_at(k, j, n)];
        }
}

static size_t block_end(size_t start, size_t n, size_t tile)
{
    return start + (tile < n - start ? tile : n - start);
}

static void block_rows(const double *a, const double *b, double *c,
                       size_t n, size_t tile, size_t ii)
{
    size_t i_end = block_end(ii, n, tile);
    memset(c + ii * n, 0, (i_end - ii) * n * sizeof(*c));
    /* Retain a C tile while accumulating successive A and B tiles. */
    for (size_t jj = 0; jj < n; jj += tile)
        for (size_t kk = 0; kk < n; kk += tile) {
            size_t j_end = block_end(jj, n, tile);
            size_t k_end = block_end(kk, n, tile);
            for (size_t i = ii; i < i_end; ++i)
                for (size_t k = kk; k < k_end; ++k) {
                    double aik = a[index_at(i, k, n)];
                    for (size_t j = jj; j < j_end; ++j)
                        c[index_at(i, j, n)] += aik * b[index_at(k, j, n)];
                }
        }
}

void blocked(const double *a, const double *b, double *c, size_t n, size_t tile)
{
    if (tile > n)
        tile = n;
    for (size_t ii = 0; ii < n; ii += tile)
        block_rows(a, b, c, n, tile, ii);
}

void blocked_omp(const double *a, const double *b, double *c, size_t n, size_t tile)
{
    if (tile > n)
        tile = n;
    /* Similar work per band favors static scheduling. Contiguous bands
       confine potential false sharing to the boundaries between workers. */
    #pragma omp parallel for schedule(static)
    for (size_t ii = 0; ii < n; ii += tile)
        block_rows(a, b, c, n, tile, ii);
}
