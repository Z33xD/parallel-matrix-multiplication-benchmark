# Limitations

- The kernels accept only dense square double-precision matrices.
- The project has no hand-written SIMD intrinsics. GCC may still vectorize eligible loops.
- There is no BLAS baseline, so the report compares the four educational implementations.
- Tile size, problem size, cache hierarchy, memory bandwidth, OS scheduling, and affinity affect results.
- CPU turbo, thermal throttling, and background work can shift timings between runs.
- OpenMP has at most one task per band of output rows. Small inputs or large tiles may expose too little parallel work.
- This is a learning benchmark. It has no production BLAS API, architecture-specific tuning, or runtime tuning.

## Future work

- Implement AVX2 intrinsics with an appropriate scalar tail.
- Compare against OpenBLAS with controlled thread counts.
- Distribute matrix blocks with MPI and measure communication overhead.
- Add a tiled CUDA kernel and measure transfers separately from GPU compute.
