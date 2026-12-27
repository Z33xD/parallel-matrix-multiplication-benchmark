# Resume bullet templates

**Only use numbers you measured yourself, and be able to explain every one.**
Run `make bench` on your own machine. Copy values from the named lines of the
terminal's “Resume numbers” block. Leave out a bullet if its measurement is
unavailable. A reduction claim requires a positive reduction.

- **Implemented** cache-blocked double-precision matrix multiplication in C11 → achieved [blocked speedup]× over naive at N=[blocked matrix size]. Fill both placeholders from “Blocked speedup.”
- **Profiled** row-major matrix kernels with Linux perf hardware events → measured [cache-miss reduction]% fewer cache misses for blocked versus naive at N=[profile matrix size]. Fill both placeholders from “Cache-miss reduction.”
- **Parallelized** output row bands with OpenMP static scheduling → achieved [OpenMP speedup]× over the one-thread OpenMP baseline at N=[scaling matrix size] with [thread count] threads. Fill all three placeholders from “Best OpenMP speedup.”
