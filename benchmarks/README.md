# benchmarks

Timing scripts for the exact arithmetic and the region oracle. Run them with `make bench`,
`make bench-regions` and `make bench-search`. Each run writes a JSON record to `runs/benchmarks/` (gitignored). The record
contains the commit (marked `-dirty` when the working tree has uncommitted changes), the machine,
the configuration and the timings. Numbers quoted anywhere in the docs must come from such a
record on a clean commit.

| Script | Measures |
|---|---|
| `bench_restriction.py` | The exact subspace restriction of an MNIST-shaped first layer (width 200, 784 inputs) for P ∈ {2, 8, 25}: FLINT-backed `QMatrix` against a pure-`Fraction` product, checking that both give identical results |
| `bench_regions.py` | Exact region counts (R1, R2, R4, R5, R6) on [-1, 1]^2 for MLPs trained on two moons and two circles, widths {4, 8, 16, 32} and depths {1, 2, 3}: LP solves and time per network. Networks over the time limit are recorded as tractability limits. Weights are saved next to the record, so every count can be recomputed |
| `bench_search.py` | The exact maximum on a box: visiting every region against branch and bound, for banknote classifiers of width 8 to 128, checking that both give the same rational; then ACAS Xu network 1_1 with property 3 on its full box. Every certificate is confirmed by the standalone checker, which is timed too |
