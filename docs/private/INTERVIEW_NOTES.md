# Interview notes

1. **What did you benchmark?** Four square double-precision matrix multiplication kernels with the same O(N³) arithmetic. I compared median runtime while changing data access and CPU parallelism.
2. **How are the matrices laid out?** A 64-byte-aligned allocation stores each matrix in row-major order. Element (i,j) is at iN+j, so adjacent columns are adjacent in memory.
3. **Why is i-j-k expensive for B?** The inner loop walks B down a column, taking strides of 8N bytes. That can waste fetched cache line bytes and increase cache and TLB pressure.
4. **Why does i-k-j help?** It reuses one A value while streaming across adjacent elements of both B and C.
5. **What is blocking?** It computes using groups of rows and columns so recently used A, B, and C values are likely to remain cached across nearby operations.
6. **How did you pick the tile?** Three B-by-B double tiles need approximately 24B² bytes. A 64 tile needs 96 KiB, so it is a starting point for L2. I can compare 32, 64, and other sizes on the same machine.
7. **What happens when N is not divisible by the tile?** The end of each interval is clipped to N. Tests include N=100 and tile 64, along with N=1 and a tile of 1.
8. **Why are there no OpenMP data races?** A and B are read-only. Each worker owns whole output row bands and performs every k update for its own elements.
9. **Why static scheduling?** Most bands have similar work, so static assignment keeps overhead low. A partial final band can still cause imbalance.
10. **What is false sharing?** Different threads write different values on the same cache line, causing coherence traffic. Whole row bands limit possible sharing to unaligned boundaries between workers.
11. **Why might scaling fall short of linear?** Team overhead, bandwidth, cache contention, CPU frequency, and limited row bands all matter. Amdahl’s law bounds ideal speedup by 1/(s + (1−s)/T) for serial fraction s. Compare the measured one-thread baseline and efficiency before attributing a shortfall to any single cause.
12. **How do you verify results?** I compare to naive with fixed input seeds and a per-element tolerance that is relative for large values and absolute near zero. That allows rounding differences without accepting non-finite results.
13. **What does perf cache-misses tell you?** It counts a generic hardware miss event for the entire process. I report the event's count and miss rate, and avoid assigning it to a specific cache level without CPU-specific evidence.
14. **Why median and GFLOP/s?** The median is less sensitive to one unusually slow run. Dividing the conventional 2N³ operation count by elapsed time shows throughput across sizes.
15. **How would you add SIMD?** Broadcast one A value and load adjacent B and C doubles in AVX2 vectors along j. Use unaligned loads where row starts are unaligned, handle the scalar tail, and verify the result with the same tolerance.

## How to talk about this project in 60 seconds

“I wanted to measure what happens when the arithmetic stays the same and the
memory access changes. I wrote four C kernels for square matrix multiplication.
The baseline reads B down columns. The reordered loop streams through rows,
then blocking keeps smaller working sets active. OpenMP assigns each worker
its own output rows, so the updates need no locks. I checked each optimized
kernel against a deterministic reference and measured repeated runs. My report
separates single-thread gains from thread scaling. I can explain the measurements
from my machine, which tile I used, and what limited the speedup.”
