# adapters

One folder per external tool in the conformance harness. Each builds its own
container image, pinned by base-image digest, an environment lock and the tool's commit. The
image reads a suite from `/suite` (read-only) and writes results to `/out`, with no network,
a read-only root, no capabilities and the same CPU and memory caps as the core container.

| Folder | Tool and commit | Compared with |
|---|---|---|
| `tropicalnn/` | TropicalNN.jl `784f199` (MIT), exact and floating-point modes | Definition 4 pieces on `R^n`, with their affine maps |
| `splinecam/` | SplineCam `8b1bea1` (MIT) | Activation regions (Definition 2) on the case's 2D slice |
| `canonicalpoly/` | canonicalpoly `4127d6e` (GPL-3.0; this folder is GPL-3.0-or-later, see its notice) | Vertices of the canonical polyhedral complex and their sign sequences; also run with two fixes (`make conform-canonicalpoly-fixed`) |
| `polypart/` | polypart 0.2.0 (MIT), exact | Activation regions of the one-hidden-layer cases on the box `[-h, h]^n`; a second exact counter for the oracle rather than a tool under test |
| `parx/` | parx 0.1.3 (MIT), float64 HiGHS | Activation regions on `R^n` at any depth, matched one to one through exact patterns at its Chebyshev centres |
| `abcrown/` | α,β-CROWN `f017550` (BSD-3-Clause), CPU, branch and bound | Not the region harness: sits the verifier exam of `docs/study/verifiers.md`, graded in exact arithmetic |
| `marabou/` | Marabou 2.0.0 from its PyPI wheel (BSD-3-Clause), CPU | Also sits the verifier exam; x86-64 only, so emulated on Apple silicon |

`oscar/` is not a tool under test: it recomputes Mangrove's dual subdivisions with Polymake, in the
TropicalNN.jl image (`make tropical`, then `make check-polymake`).

Run `make suite`, then `make conform-<tool>` for each tool, then `make conform-report`. Each
adapter folder's README records how the tool is called and every shim applied to it.
