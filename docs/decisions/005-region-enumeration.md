# 005: Exact region enumeration (P2)

Status: accepted (2026-12-11)
Date: 2026-12-11
Depends on: 002, 003

## Context

P2 builds the oracle: for an `ExactMLP` and a domain, count the regions under Stargalla et al.'s
Definitions 1, 2, 4, 5 and 6, and report bounds for Definition 3 (decision 003, section 3.4).
The domains are the box `[-1, 1]^n`, all of `R^n`, and the P-dimensional ℓ1 ball used in the
local regime.

Requirements:

- **Exact**, with no genericity assumption. Trained networks can be degenerate: dead neurons,
  duplicated or parallel hyperplanes, several hyperplanes through one point. A reference must give
  the right answer there too, which is exactly where floating-point tools are most likely to
  disagree.
- **Definition 1 includes lower-dimensional activation regions.** With the convention "active
  means pre-activation > 0", a pattern can be realised only on a lower-dimensional set. Stargalla
  et al.'s Figure 1 network has R1 = 7 but R2 = 5.
- **Definitions 4 to 6 need each full-dimensional region's affine map compared exactly,** plus
  adjacency between closures.
- Small networks and low dimension (decision 003), with a job timeout and memory cap.

## Options for enumerating activation regions

| # | Method | Used by | Notes |
|---|---|---|---|
| a | Brute force over all 2^N activation patterns, one feasibility LP each | Textbook baseline | Exponential in the number of neurons N; only for tiny networks |
| b | Layer-by-layer splitting: within each region, the next layer's pre-activations are affine, so split by one neuron's hyperplane at a time, keeping non-empty pieces | Raghu et al. 2017, Serra et al. (as a bound), Wang 2022, polypart (one layer), Balestriero and LeCun 2024 | LPs proportional to (regions × neurons); the region tree is explicit |
| c | Graph search over facet-adjacent regions, starting from one region | AffineLens, reverse search (Avis and Fukuda) | Needs exact facet detection per region; reaches only full-dimensional regions, so Def. 1 needs extra work |
| d | Mixed-integer programming with solution enumeration | Serra et al. 2018 | Needs an exact MILP solver; enumeration by repeated solves; no good exact option in Python |
| e | Tropical: monomials of F and G, then the polyhedral subdivision | Lezeau et al. (TropicalNN.jl) | Exponential monomial blow-up; the tool already exists and is one of the conformance targets |

## Comparison

| Criterion | a | b | c | d | e |
|---|---|---|---|---|---|
| Exact with `cdd.gmp` | Yes | Yes | Yes | No good exact solver | Yes |
| Handles degenerate networks without assumptions | Yes | Yes (strict and non-strict inequalities kept as such) | Needs care at non-simple vertices | Yes | Yes |
| Lower-dimensional regions (Def. 1) | Yes | Yes, as part of the same split | No | Partly | No |
| Cost on small networks | Exponential in N | Proportional to the output | Proportional to the output, larger constant | High | Exponential in N |
| Independence from conformance targets | n/a | Different code from AffineLens and Wang | Same family as AffineLens | Same as Serra | **Same as TropicalNN.jl** |
| Simplicity, so it can be trusted | Highest | High | Medium | Medium | Low |

## Choice

**b, layer-by-layer exact splitting, as the oracle. a and an independent 1D method serve as test
references only.**

How it works:

- A region is a list of affine inequalities in the input, each marked **strict** (`g > 0`, active)
  or **non-strict** (`g ≤ 0`, inactive), plus the domain's own constraints.
- Non-emptiness is decided exactly with one LP: maximise a margin `s ≤ 1` subject to
  `g ≥ s` for the strict rows and the non-strict rows as they are. The region is non-empty if the
  LP is feasible and `s > 0` (or there are no strict rows). It is **full-dimensional** when the
  same LP with every row treated as strict has `s > 0`.
- Each LP returns a witness point. The sign of the next neuron at that point says which side is
  already known to be non-empty, so only the other side costs an LP.
- Every neuron that splits a full-dimensional region into two full-dimensional parts is recorded.
  This is the exact counterpart of the hyperplane-cut estimator E1 (decision 003, section 3.6, (i)).

Definitions from the enumerated regions:

| Def. | From the regions |
|---|---|
| 1 | All non-empty regions |
| 2 | Full-dimensional regions |
| 6 | Distinct exact affine maps among full-dimensional regions |
| 4 | Connected components of the graph on full-dimensional regions with the same map, with an edge when the closures meet in dimension n − 1 (dimension computed exactly from the implicit equalities found by `cdd.gmp`) |
| 5 | As for 4, with an edge when the closures meet at all |
| 3 | Reported as the interval [R4, R2] |

Domains:

- The box and `R^n` are plain inequality lists.
- The ℓ1 ball `Σ|t_p| ≤ r` has 2^P facets, which is far too many for P = 25. It is used in its
  lifted form instead: auxiliary variables `u_p ≥ ±t_p` with `Σ u_p ≤ r`, which is 2P + 1
  constraints. Feasibility and full-dimensionality are unchanged by the lift, because the ball is
  the projection of the lifted set and strict margins pass through the projection.

The tropical monomial count (T) moves to P3, where it is compared with TropicalNN.jl under that
tool's own definition.

## Consequences

- New modules: `mangrove.polyhedra` (exact LP and dimension helpers on `cdd.gmp`) and
  `mangrove.regions` (enumeration and definitions).
- Tests independent of the oracle's own code path:
  - Brute force over patterns, for tiny networks.
  - A separate exact 1D algorithm that sorts breakpoints with `Fraction`, using no LP.
  - Zaslavsky's count `Σ_{i≤n} C(N, i)` for one hidden layer in general position on `R^n`, with
    general position verified exactly by matrix ranks in FLINT.
  - Hand-worked networks: Stargalla et al.'s Figure 1 function (R1 = 7, R2 = 5, R4 = R5 = R6 = 3)
    and a "two cones meeting at a vertex" network that separates Def. 4 from Def. 5.
  - Degenerate networks: duplicated and parallel neurons, neurons with zero weights, three lines
    through one point.
  - Invariances: permuting neurons, and positively rescaling a neuron while dividing the next layer's
    weights accordingly, change no count.
  - The chain R6 ≤ R5 ≤ R4 ≤ R2 ≤ R1 holds on every network.
  - Restriction consistency: regions counted in a subspace equal those of the restricted network.
- Every run reports the number of LPs solved and the time taken, so the tractability limit can be
  measured.
