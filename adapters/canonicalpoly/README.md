# adapters/canonicalpoly

Runs canonicalpoly (Masden, arXiv 2207.07696; GPL-3.0) on a conformance suite (decision 006).
This folder is GPL-3.0-or-later; see `LICENSE-NOTICE`. It talks to Mangrove only through files.

- Pinned to commit `4127d6e0a203092fd47f6056c87d904816f1175a`. The source tarball is checked by
  SHA-256, and the environment by `explicit-linux-aarch64.txt` (`make lock-canonicalpoly`).
- `get_full_complex` expects a model whose forward pass returns every layer's pre-activation;
  `run.py` provides one for any depth.
- The model is float32, because canonicalpoly builds its sign tensors in float32. Every suite
  weight is exactly a float32, and the adapter refuses a network that is not.
- Output: every vertex with its sign sequence, output neuron included. canonicalpoly finds a
  vertex once for every region around it. It means to deduplicate by sign sequence, but its
  dictionary key is a tuple of tensors, which hash by identity, so nothing is merged. The
  adapter deduplicates on the sign sequence as integers, which is what that code intends.

canonicalpoly assumes generic ("supertransversal") weights. On the hand-worked degenerate cases
it stops with a singular linear system, which the report classes as a genericity finding.
