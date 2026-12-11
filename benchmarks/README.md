# benchmarks

Timing scripts for the exact arithmetic. Run them with `make bench`. Each run writes a JSON
record to `runs/benchmarks/` (gitignored). The record contains the commit (marked `-dirty` when
the working tree has uncommitted changes), the machine, the configuration and the timings.
Numbers quoted anywhere in the docs must come from such a record on a clean commit.

| Script | Measures |
|---|---|
| `bench_restriction.py` | The exact subspace restriction of an MNIST-shaped first layer (width 200, 784 inputs) for P ∈ {2, 8, 25}: FLINT-backed `QMatrix` against a pure-`Fraction` product, checking that both give identical results |
