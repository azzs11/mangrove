# 008: Tropical objects: what to compute and with which engine

Status: accepted (2026-12-12)
Date: 2026-12-12
Depends on: 002, 004, 005. Amends 002: Polymake checks the tropical objects instead of computing them.

## Context

P5 adds the tropical side of a trained network `N = F − G`: the monomial count T of decision 003, the
Newton polytopes of `F` and `G`, their dual subdivisions, and the decision boundary seen as part
of a tropical hypersurface.

Two things have changed since decision 002 gave these objects to Polymake:

- **The expansion is the obstacle, not the geometry.** `mangrove.tropical.tropicalize` multiplies
  out monomials layer by layer and passes a budget of 100,000 on small trained networks. Any engine
  that starts from that list inherits the problem.
- **`cdd.gmp` already does what is needed.** A dual subdivision is the upper hull of lifted points,
  one exact double-description call. Polymake can use cdd itself for convex hulls.

## Options

| # | Where the monomials come from | Subdivision | Second opinion |
|---|---|---|---|
| a | Layer-by-layer expansion, then remove redundant monomials at the end | `cdd.gmp` | Polymake |
| b | Expansion, removing redundant monomials after every operation | `cdd.gmp` | Polymake |
| c | **Read off the activation regions** | `cdd.gmp` | Polymake and (a) on tiny networks |
| d | As in 002: a Julia program does everything | Polymake | None independent |
| e | Keep the list from TropicalNN.jl's own monomial elimination | Polymake | Shares code with a tool under test |

## What comparable work did

- Zhang, Naitzat and Lim (2018) prove the form `F − G` and bound its size; they compute no large
  example.
- TropicalNN.jl (Lezeau et al., 2024) expands the polynomials and has routines to eliminate
  redundant monomials. This is options a and b.
- Brandenburg, Grillo and Hertrich (2025) study all decompositions of a piecewise linear function
  that are compatible with a fixed polyhedral complex, and which of them are minimal. The
  decomposition here is the one ReLU arithmetic gives, not a minimal one.
- I found no published account of option c (two searches on 2026-12-12, not a full survey), so it is
  described as "not found", not as new.

## Why option c is correct

Let `H_j`, `K_j` be as in `mangrove.tropical`, with pre-activation `H_j − K_j`. On an activation
region every sign is fixed, so `F_j = max(H_j, K_j)` is `H_j` or `K_j` throughout, and `G_j = K_j`.
By induction every `F_j` and `G_j` is affine on each activation region.

A monomial of `F` is irredundant when it is the unique maximum on some open set. That open set
meets a full-dimensional activation region in an open set, where `F` is this monomial. Conversely,
the affine map of `F` on a full-dimensional region attains the maximum on an open set. So the
irredundant monomials are exactly the distinct affine maps of `F` on the regions the oracle already
lists. There are at most R2 of them.

A by-product: `F` and `G` are convex, so the cells on which both are affine are convex. `N` is affine on
each cell and each cell is a union of activation regions, hence `R3 ≤ cells ≤ R2`. This can
replace R2 as the upper bound for Definition 3, for which no finite algorithm is known.

## Comparison

| Criterion | a | b | c | d | e |
|---|---|---|---|---|---|
| Intermediate size | Exponential | Products of reduced lists | At most R2 | Exponential | Exponential |
| Exact | Yes | Yes | Yes | Yes | Yes |
| Works on a bounded domain too | No | No | Yes | No | No |
| New code to trust | Little | Little | A short recursion, checked against a | Julia program | Little |
| Independent check available | Yes | Yes | Yes | No | No |

## Choice

**Option c, with `cdd.gmp` for the subdivision. Polymake recomputes every subdivision as a check.**

- `mangrove.dual` holds the irredundant form, the subdivision, the tropical curve of a polynomial
  in two variables, and the decision boundary as the mixed edges of the curve of `max(F, G)`.
- The check runs in the TropicalNN.jl image, whose manifest already pins Oscar, so no further
  multi-gigabyte image is needed (`adapters/oscar`).
- TropicalNN.jl's monomial count is not compared: it describes the list left by that tool's own
  elimination, which depends on its settings. Equality with the pruned expansion on tiny networks
  tests the same thing directly.

## Validation

| Claim | Check |
|---|---|
| Irredundant form is right | Equal, monomial by monomial, to the pruned full expansion on tiny and degenerate networks |
| Subdivision is right | The monomials tying at each dual point are exactly the cell; hypersurface vertices match those from solving every triple of monomials; cell areas add up to the polygon's area; Euler's formula |
| Subdivision, second engine | Polymake's regular subdivision, cell by cell, on trained networks |
| Decision boundary is right | Same exact length as the boundary in the region figures, which never uses `F` or `G` |
| `R4 ≤ cells ≤ R2` | Random networks |

## Consequences

- The `juliacall` seam of 002 is not needed, and nothing in the package depends on Julia.
- T is cheap wherever the regions can be enumerated. The Julia container is only for checks.
- Hypersurfaces are drawn for two inputs. Newton polytopes and subdivisions work in any dimension
  that double description can handle.

## Sources

- Zhang, Naitzat, Lim, *Tropical Geometry of Deep Neural Networks*, https://arxiv.org/abs/1805.07091
- Lezeau, Walker, Cao, Bhatia, Monod, https://arxiv.org/abs/2405.20174
- Brandenburg, Grillo, Hertrich, *Decomposition Polyhedra of Piecewise Linear Functions*,
  https://arxiv.org/abs/2410.04907
- Maclagan, Sturmfels, *Introduction to Tropical Geometry*, AMS 2015, section 3.1
- Oscar tropical hypersurfaces: https://docs.oscar-system.org/stable/TropicalGeometry/hypersurface/
