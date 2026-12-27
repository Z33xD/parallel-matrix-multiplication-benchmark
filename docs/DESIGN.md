# Design

The benchmark stores each matrix as one 64-byte-aligned array of doubles.
Element `(i, j)` is at offset `i*N + j`. The base alignment supports predictable
cache line placement, although successive rows are only aligned when the row
stride preserves that alignment.

```text
row-major storage:
[a00 a01 a02 ...] [a10 a11 a12 ...] [a20 a21 a22 ...]
  next column: +1 double       next row: +N doubles
```

## naive (i-j-k)

One dot product computes each C element. A moves along a row and B moves down
a column. Each B step jumps N doubles (8N bytes). With large matrices, the
next access often lands on another cache line or page. The later dot products
can use nearby values from those same lines, but many may have been evicted by
then. Power-of-two strides can also concentrate accesses in a subset of cache
sets.

```text
A[i, :]:  ----->             B[:, j]:  B[0,j]
                                         |
                                       B[1,j]
                                         |
                                       B[2,j]
```

## reordered (i-k-j)

Load A[i,k] once and use it across a row of B and C. Neighboring doubles share
cache lines, and the regular access makes prefetching easier. At large N, the
kernel still streams through much of B again for each output row.

```text
one scalar A[i,k]  ×  B[k,0]  B[k,1]  B[k,2]  ...  -->
                   +  C[i,0]  C[i,1]  C[i,2]  ...  -->
```

## blocked

An output tile at (ii, jj) accumulates products of the A tile at (ii, kk) and
the B tile at (kk, jj) for every kk. Inside each tile the loops remain i-k-j.
Blocking makes reuse happen sooner, so the A, B, and C working sets can stay in
cache longer. Partial tiles stop at N.

```text
 A[ii, kk]   ×   B[kk, jj]   +=   C[ii, jj]
 [ tile  ]       [ tile  ]        [ tile  ]   stays fixed across kk
```

A first estimate is `3 × B² × 8 <= cache_bytes`, or
`B <= floor(sqrt(cache_bytes / 24))`. For a 32 KiB L1 data cache the bound is
36, and B=32 uses 24 KiB. B=64 uses 96 KiB and is a starting point for a cache
such as a 256 KiB private L2. This estimate ignores associativity, row strides,
other resident data, and sharing in the cache hierarchy. Measure multiple
tiles on the target CPU. Blocking can cost time when the reordered working
set already fits well or the bounds and loop overhead dominate.

## blocked_omp

A static parallel loop assigns whole bands of C rows to threads. Each owner
initializes its rows and performs every kk update to its tiles. A and B are
read-only and no two threads write the same element. The implicit barrier
ensures all output is ready when the call returns.

```text
C rows 0 ... B-1       owner 0
C rows B ... 2B-1      owner 1
C rows 2B ... 3B-1     another band  (illustrative assignment)
```

Full bands have comparable work, so static scheduling avoids the handoffs of
a dynamic queue. It gives each worker contiguous bands and reduces the number
of boundaries where writers could touch distinct elements of the same cache
line. Such false sharing can still occur at an unaligned boundary. A large
tile or small N leaves only ceil(N/B) bands to distribute, which may leave
threads idle. The last band can also be shorter than the others.

## Correctness and timing

Inputs come from the same fixed, distinct PRNG seeds on each run. Each
optimized result must satisfy `abs(actual - reference) <= 1e-10 * max(1,
abs(reference))` per element, with finite values required. This is relative
for larger magnitudes and provides an absolute tolerance near zero, where
cancellation can make pure relative error misleading. The kernels here visit k
in increasing order, but floating-point evaluation and compiler decisions
can change rounding. Comparing bits would require a stronger guarantee than
numerical agreement.

Each kernel overwrites its output. Timing includes clearing output where the
kernel accumulates, as well as OpenMP team and scheduling overhead where
applicable. Min and median use the measured repetitions after a single warm-up.
