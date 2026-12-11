# adapters/canonicalpoly

Runs canonicalpoly (Masden, arXiv 2207.07696; GPL-3.0) on a conformance suite (decision 006).
This folder is GPL-3.0-or-later; see `LICENSE-NOTICE`. It talks to Mangrove only through files.

- Pinned to commit `4127d6e0a203092fd47f6056c87d904816f1175a`. The source tarball is checked by
  SHA-256, and the environment by `explicit-linux-aarch64.txt` (`make lock-canonicalpoly`).
- `get_full_complex` expects a model whose forward pass returns every layer's pre-activation;
  `run.py` provides one for any depth.
- The model is float32 (reported as mode `float32`), because canonicalpoly builds its sign tensors in float32. Every suite
  weight is exactly a float32, and the adapter refuses a network that is not.
- Output: every vertex with its sign sequence, output neuron included. canonicalpoly finds a
  vertex once for every region around it. It means to deduplicate by sign sequence, but its
  dictionary key is a tuple of tensors, which hash by identity, so nothing is merged. The
  adapter deduplicates on the sign sequence as integers, which is what that code intends.

canonicalpoly assumes generic ("supertransversal") weights. On the hand-worked degenerate cases
it stops with a singular linear system, which the report classes as a genericity finding.

## Two defects, and the fixed variant

The harness found two defects in `polyhedra/cx.py` at the pinned commit. Both were diagnosed
with exact certificates on `random-n3-d2-w4-s2` (3 inputs, layers 4, 4, 1), where the published
code reports 46 vertices against 43, misses 6 and adds 9. Each also appears in float64, so
neither is round-off.

1. **Face-dimension bound** (`find_intersections`). Within a region whose image has collapsed,
   a face cut out by `in_dim - k` earlier bent hyperplanes is kept only if its image has
   dimension at least `in_dim - k`. The face has dimension `k`, and `k` new hyperplanes meet it
   in isolated points when its image has dimension at least `k`. The two bounds agree when
   `in_dim = 2k`, which covers every case in two dimensions. In three, real vertices are
   dropped: all 6 missing ones lie on the decision boundary, in regions that were visited, on
   faces that were listed, and their systems were never solved.
2. **No rank test.** A system of `in_dim` equations with rank below `in_dim` has no unique
   solution. Here that happens where a single first-layer neuron is active, so every
   second-layer neuron is a multiple of one linear function and their zero sets are parallel.
   `torch.linalg.solve` still returns a point, near `1e17`, and it was kept. All 9 extra
   vertices are of this kind: an exact LP certifies that no point carries their sign sequence,
   and the exact rank of their equations is 2.

`fixes.py` changes the bound to `k` and drops solutions of rank-deficient systems. It applies
only with `make conform-canonicalpoly-fixed`, which builds a separate image and writes
`canonicalpoly-fixed.json`. The report lists both variants. On the case above the fixed variant
finds exactly the 43 vertices of the oracle, with matching sign sequences.
