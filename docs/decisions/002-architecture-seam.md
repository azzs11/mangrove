# 002: Where exact computation runs: Python, Julia, or both

Status: accepted (2026-12-11); amended by 008, which computes the tropical objects in Python and
keeps Polymake as a check
Date: 2026-12-11
Depends on: 000 (contribution), 001 (container)

## Context

Mangrove needs four kinds of computation:

1. **Model side:** train networks, read weights, rationalise them. This is PyTorch and therefore Python.
2. **Exact polyhedral layer:** activation regions on a bounded box, LP feasibility, redundancy
   removal, adjacency, merging into linear regions, all in exact rational arithmetic. This is the
   oracle from decision 000, so it must be correct before it is fast.
3. **Tropical objects:** tropical polynomials of the network, Newton polytopes, regular (dual)
   subdivisions, tropical hypersurfaces.
4. **Adapters** to external tools: TropicalNN.jl (Julia, OSCAR), SplineCam and AffineLens (Python),
   canonicalpoly (Python plus Sage, GPL-3.0), SyReNN (C++ server), and others.

The oracle's value comes from being **independent** of the tools it checks. If its core shared a
backend with one of them (for example OSCAR/Polymake with TropicalNN.jl), a bug in that backend
would show up as agreement, not disagreement.

### Library facts (checked 2026-12-11)

| Library | Version | Relevant facts |
|---|---|---|
| pycddlib | 3.0.2 (Jan 2025) | `cdd.gmp` gives exact rational arithmetic throughout: `linprog_solve`, `matrix_canonicalize`, `redundant_rows`, `matrix_adjacency`, double description. Wheels only for Windows; on Linux it builds from source against `libcdd-dev` and `libgmp-dev`. The 2.x to 3.x API change is backwards incompatible |
| polypart | 0.2.0 (Dec 2025), MIT | Partitions one polytope by a fixed hyperplane arrangement in exact rationals on top of pycddlib. Pins `gmpy2==2.2.2a1` (an alpha) and pulls in `ipykernel`, `matplotlib` and `psutil` at runtime |
| gmpy2 | 2.3.2 (Oct 2026) | Fast GMP rationals for Python |
| python-flint | 0.9.0 (Jul 2026) | FLINT bindings, including exact rational matrices |
| juliacall / PythonCall.jl | 0.9.37 (Oct 2026) | Runs Julia inside the Python process |
| Oscar.jl | 1.9.0 (Dec 2026) | Includes Polymake; tropical geometry; exact rational polyhedra and LP |
| Polymake.jl | 0.13.15 (Nov 2026) | Julia interface to Polymake |
| TropicalNN.jl | 0.1.2 | Needs Julia 1.12 and Oscar 1.x; solves LPs in floating point (HiGHS, GLPK) |

### What comparable work did

- TropicalNN.jl: everything in Julia on OSCAR.
- SplineCam, AffineLens, Berzins: everything in Python or PyTorch, floating point.
- Masden (canonicalpoly): Python and PyTorch for geometry, Sage run separately for topology.
- polypart: Python on `pycddlib` with GMP, exact.
- Joyce and Verschelde: Python notebooks.

## Options

| # | Option | Polyhedral oracle | Tropical objects | Julia reached by |
|---|---|---|---|---|
| A | All Python | `cdd.gmp`, own region recursion | Python: Newton polytope as a convex hull, dual subdivision as the lower hull of a lifted point set (both with `cdd.gmp`) | Not at all (TropicalNN.jl adapter runs as a separate program) |
| B | Plan default: Python core, Julia in-process | `cdd.gmp` | Polymake through `juliacall` in the same process | `juliacall` |
| C | Python core, Julia out of process | `cdd.gmp` | Polymake through a small Julia command-line program; exact rationals exchanged as `"p/q"` strings in JSON | Subprocess, using the same contract as every other adapter |
| D | Julia core | Polymake or OSCAR | OSCAR | Python only trains and exports weights |
| E | SageMath core | Sage polyhedra | Sage, or Polymake through Sage | Sage's own interfaces |

## Comparison

| Criterion | A | B | C | D | E |
|---|---|---|---|---|---|
| Oracle independent of TropicalNN.jl's backend | Yes | Yes for counts | Yes for counts | **No** (shares OSCAR/Polymake) | Yes |
| Second exact engine available for self-checks | No (only brute force) | Yes (Polymake) | Yes (Polymake) | No | Partly |
| Tropical objects from a mature CAS | No (own code) | Yes | Yes | Yes | Yes |
| Failure isolation (a crash or blow-up in one engine) | n/a | Poor: two runtimes in one process | Good: separate processes, each with its own timeout and memory cap | n/a | Poor |
| One adapter contract for all external tools | No | No | **Yes**: Polymake is just another adapter | No | No |
| Fits ML readers and contributors | Best | Good | Good | Weak | Weak (Sage is heavy to install) |
| Extra complexity | Lowest | Medium | Medium (serialisation) | Medium | High |
| Container size | Small | Large | Large | Large | Very large |

## Recommendation

**Option C: a Python core, with Polymake reached out of process.**

- **Oracle in Python, `cdd.gmp` directly.** Region enumeration is a short recursion: split each
  region by the next layer's hyperplanes, test full-dimensionality with an exact LP, canonicalise.
  Owning this code keeps the oracle small, readable and independent. polypart is **not** a
  dependency because of its alpha `gmpy2` pin and notebook-level runtime dependencies. For
  one-layer networks it is used as a second exact counter in the test suite, installed in its own
  environment.
- **Rationals:** Python `fractions.Fraction` at the interfaces (what `cdd.gmp` accepts), with
  `gmpy2.mpq` for inner loops if profiling shows a need. Weights become rationals exactly once, at
  load time. Every result records the rationalisation rule used.
- **Polymake as an out-of-process engine.** A small Julia program in the container reads a network
  (rational weights as strings), computes Newton polytopes, dual subdivisions and tropical
  hypersurfaces, and independently recomputes region counts for small cases. It speaks the same
  JSON contract as every external tool, so the test suite can treat "Mangrove versus Polymake"
  exactly like "Mangrove versus SplineCam".
- **Every engine and adapter runs with a timeout and a memory cap.** This is also how the
  tractability boundary is measured and reported.
- **`juliacall` stays available** for interactive exploration only, not in the pipeline.

Why not B: in-process Julia gains speed only when calls are fine-grained, and Mangrove's calls are
coarse (one network in, one set of objects out). Out of process costs little and keeps failures,
timeouts and memory blow-ups contained. Why not D: it would make the oracle share a backend with
TropicalNN.jl, one of the tools it is meant to check.

## Consequences

- The container image needs `libcdd-dev` and `libgmp-dev` (pycddlib builds from source) and
  Julia 1.12 with Oscar. Two Julia environments are kept apart: Mangrove's Polymake program, and the
  TropicalNN.jl adapter with its own pinned Oscar version.
- A versioned exchange format is needed (network, domain, definition, results). Rationals are
  always strings `"p/q"` and never JSON floats. This becomes the first P1 deliverable after the
  rationaliser.
- Tests: brute-force activation-pattern enumeration (tiny networks), polypart (one layer), Polymake
  (small networks) and hand-worked examples. Property tests with Hypothesis check invariants such
  as: counts do not change under neuron permutation or positive rescaling, and the definitions
  always satisfy R6 ≤ R5 ≤ R4 ≤ R3 ≤ R2 ≤ R1 (Stargalla et al., Thm 3.6).
- Exact arithmetic is slow. Network sizes are chosen so that P2 runs finish on the 6 GB container
  cap, and any floating-point fast path is labelled as non-reference.

## Sources

- pycddlib documentation: https://pycddlib.readthedocs.io/en/latest/ (cdd, cdd.gmp, changelog)
- polypart: https://pypi.org/project/polypart/ and https://github.com/CIAMOD/polypart
- juliacall: https://pypi.org/project/juliacall/
- Oscar.jl: https://github.com/oscar-system/Oscar.jl
- Polymake.jl: https://github.com/oscar-system/Polymake.jl
- TropicalNN.jl: https://github.com/Paul-Lez/TropicalNN.jl
- Stargalla, Hertrich, Reichman: https://arxiv.org/abs/2505.16716
