# 006: Conformance harness (P3)

Status: accepted (2026-12-11)
Date: 2026-12-11
Depends on: 002, 003, 005

## Context

P3 is done when at least three external tools run through adapters on a seeded suite of networks,
and every disagreement with the exact oracle is classified (plan, section 6). Decision 003, 3.8 fixed
the three tools that must ship: TropicalNN.jl, SplineCam and canonicalpoly. Each was read at a pinned
commit before writing this record.

| Tool | Commit read | What it computes | Domain | Arithmetic | Environment it needs |
|---|---|---|---|---|---|
| TropicalNN.jl | `784f199` (2026-08-27) | Linear regions of the network's tropical rational map: cells with the same affine map, joined when they share a facet (`_group_cells`, `_facet_connected_components`). **This is Definition 4,** not 5 as the survey first read it | All of `R^n` | Two modes: `OscarMode()` exact rational (Polymake), `HiGHSMode(tol)` floating point, where a region counts only if its Chebyshev inradius exceeds `tol` | Julia 1.12, Oscar 1.x, HiGHS, GLPK |
| SplineCam | `8b1bea1` (2025-02-12) | Activation regions (Definition 2) of the network restricted to a 2D polygon, as vertex cycles | 2D slices | float64 | Python with `graph-tool` (conda-forge), PyTorch; the compute path calls `.cuda()` unconditionally |
| canonicalpoly | `4127d6e` (2024-03-21) | Vertices of the canonical polyhedral complex with their sign sequences | All of `R^n` | float32 tensors, with signs derived combinatorially; assumes generic ("supertransversal") weights | Python, PyTorch, NumPy; GPL-3.0 |

Two requirements follow from the table. First, the tools need incompatible environments, and none
of them can share Mangrove's (old PyTorch pins, conda-only `graph-tool`, a Julia stack, GPL code).
Second, each tool counts something slightly different, so the harness has to compare like with
like before calling a difference a disagreement.

## Options

| # | Option | Comparable practice |
|---|---|---|
| a | One container image per tool, a file-based JSON contract, orchestrated from the host | VNN-COMP: each tool supplies install and run scripts and reads networks and specifications in fixed exchange formats (ONNX, VNN-LIB), so one pipeline runs every tool (Brix et al. 2023) |
| b | One image holding every tool in separate conda or Julia environments, invoked from Mangrove | Common in single-lab benchmark repositories |
| c | Import each tool into Mangrove's own process | Not possible: incompatible PyTorch versions, and the GPL would reach Mangrove's code |
| d | Compare against numbers published in each tool's paper | What most prior work does (survey, section 2); networks are not shared, so it checks nothing |
| e | Re-implement each tool's algorithm inside Mangrove | Tests the re-implementation, not the tool |

## Comparison

| Criterion | a | b | c | d | e |
|---|---|---|---|---|---|
| Runs the real tool at a pinned commit | Yes | Yes | No | No | No |
| Environments isolated from each other | Yes | Partly (shared OS, shared failures) | No | n/a | n/a |
| GPL code kept out of Mangrove's process and package | Yes | Yes | No | n/a | n/a |
| Same hardening as the core container (no network at run time, read-only, no capabilities) | Yes | Yes | Yes | n/a | n/a |
| Adding a fourth tool (AffineLens, parx) | One new image and adapter | Rebuild the shared image | n/a | n/a | n/a |
| Build cost | Highest (three images) | High (one large image) | n/a | None | High, and it misses the point |

## Choice

**a: one image per tool, a JSON file contract, and a host-side `make conform` that runs them in
order.**

### Contract

1. Mangrove writes a **suite**: one directory per case, holding `network.json` (format
   `mangrove.network` v1, exact `"p/q"` weights; decision 004) and `case.json` (the domain and the
   tool settings).
2. Each tool's container mounts the suite read-only and an output directory read-write. It runs
   with no network, then writes `result.json` per case: what the tool returned (counts, regions
   or vertices), its version and commit, the wall time, and an error field.
3. Mangrove reads the results and computes the matching exact quantity. It classifies each
   difference and writes one report.

Float weights are passed to the float tools as the exact dyadic values written in
`network.json`, which convert to float64 without rounding. No tool therefore sees different weights
from the oracle.

### What is compared, tool by tool

| Tool | Tool output | Exact counterpart in Mangrove |
|---|---|---|
| TropicalNN.jl, `OscarMode` | Number of regions and each region's affine map on `R^n` | R4 on `Domain.whole_space(n)`, and the multiset of affine maps per region |
| TropicalNN.jl, `HiGHSMode` | The same, in floating point | The same; the exact Chebyshev inradius of any missed or extra region is reported |
| SplineCam | Activation regions on a 2D square slice through the input space | R2 of the network restricted to the slice (`restrict`, decision 004) on the same square, with regions matched through interior points |
| canonicalpoly | Vertices of the complex with sign sequences | Vertices of the closures of all full-dimensional activation regions on `R^n`, computed exactly with `cdd.gmp`, with their sign sequences |

The vertex enumeration and the exact inradius are small additions to `mangrove.regions` and
`mangrove.polyhedra`. The inradius uses the ℓ∞ ball, so it stays rational: the largest `ρ` with
`⟨a, x⟩ + c ≥ ρ ‖a‖₁` on every row.

### Suite

The suite is seeded and versioned; every case lists which tools apply to it.

- **Hand-worked:** Stargalla et al.'s Figure 1 function, the two-cones network, three concurrent
  lines, duplicated and positively rescaled neurons, a dead neuron. These are degenerate on
  purpose: they test the genericity assumptions the tools state.
- **Random initialisation:** PyTorch's default initialisation, input dimension 2 (all tools) and 3
  (TropicalNN.jl and canonicalpoly; SplineCam on 2D slices), widths {4, 8, 16} and depths
  {1, 2, 3}, 3 seeds.
- **Trained:** the moons and circles networks of `bench_regions.py`, loaded from their saved
  weights.

### Classifying disagreements

Every difference gets exactly one class, decided by a check rather than by hand where possible:

| Class | Meaning | How it is decided |
|---|---|---|
| D. Definition | The tool counts another definition or domain than the one compared | The tool's number equals the oracle's count under another definition or domain |
| G. Genericity | The tool assumes general position and the case violates it | The case is degenerate by construction, or an exact rank check finds a degeneracy |
| N. Numerical | Floating-point decisions: a thin region is missed or a spurious sliver appears | The regions involved have an exact inradius below the tool's tolerance, or below 10⁻⁶ when none is stated |
| F. Failure | Crash, timeout or memory limit | Exit status, the error field, or the job limits |
| U. Unexplained | None of the above | Investigated case by case; a confirmed tool bug is reported upstream, and a confirmed Mangrove bug is fixed and gets a regression test |

### Pinning and licences

- Upstream code is fetched at image build time at the commit above and never vendored. Run time
  has no network.
- canonicalpoly's adapter imports GPL-3.0 code, so the adapter folder carries its own GPL-3.0
  licence notice. It talks to Mangrove only through files. Mangrove's own licence, still to be
  chosen, is unaffected either way.
- SplineCam's hard-coded `.cuda()` calls are redirected to the CPU by a shim in the adapter. The
  shim is written down next to the adapter, and SplineCam's source is not edited.

## Consequences

- New folders: `adapters/<tool>/` (Dockerfile stage or file, run script, README) and
  `src/mangrove/conformance/` (suite writer, result reader, comparison and classification).
- New make targets: `make suite`, `make conform-<tool>`, `make conform` (all tools, then the report).
- The prior-art survey is corrected: TropicalNN.jl counts Definition 4 and has an exact mode.
- Building the Julia image is the largest build in the project. If the Oscar build fails on
  arm64, it falls back to an amd64 image under emulation, and the report records which was used.
- If one of the three tools cannot run, P3 is not done. AffineLens is the replacement (decision
  003, 3.8).

## Sources

- Brix, Müller, Bak, Johnson, Liu: First Three Years of the International Verification of Neural
  Networks Competition (VNN-COMP). STTT 25 (2023) 329–339. https://arxiv.org/abs/2301.05815
- TropicalNN.jl at `784f19944beb90df4f85384e7ccfdb688200251e`: `src/linear_regions.jl`,
  `src/linear_regions_layerwise.jl`, `src/polyhedra.jl`.
- SplineCam at `8b1bea1067ed4161b058f60bf7a820cc2091bbc3`: `README.md`, `requirements.txt`,
  `splinecam/compute.py`, `splinecam/wrappers.py`.
- canonicalpoly at `4127d6e0a203092fd47f6056c87d904816f1175a`: `README.md`, `polyhedra/cx.py`,
  `LICENSE.md`.
