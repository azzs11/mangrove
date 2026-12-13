# Mangrove: project plan

Mangrove computes the exact linear-region and tropical structure of trained ReLU networks, and uses
it as ground truth to check the tools and measures the field already relies on.

This plan is the living roadmap. Choices behind it are recorded in [`decisions/`](decisions/), and
the literature it rests on is summarised in [`research/prior-art.md`](research/prior-art.md).

## 1. Problem

A ReLU network computes a continuous piecewise-linear function. The pieces ("linear regions") are
the standard way to talk about how expressive a network is and how it changes during training.
Three things make the published numbers hard to trust:

- **Several definitions.** At least six non-equivalent definitions of "linear region" are in use
  (Stargalla, Hertrich, Reichman, NeurIPS 2025), and papers rarely say which one they count.
- **Many exact tools, never cross-checked.** SplineCam, TropicalNN.jl, AffineLens, edge
  subdivision, MILP counting and others each enumerate regions in their own way, mostly in
  floating point. None reports agreement with an independent tool.
- **Approximate measures behind influential claims.** Training-dynamics results such as the
  region-migration phase before grokking rest on estimators whose error has not been measured.

## 2. Contribution

Mangrove is an exact reference with four parts. The scope is set by decision record 000.

1. **Exact oracle.** Region counts for a trained network on a bounded input box under each
   computable definition, in exact rational arithmetic throughout. The tropical layer (monomial
   count, Newton polytope, dual subdivision) is one definition family among them.
2. **Conformance.** One adapter interface runs existing exact tools on the same seeded networks.
   Every disagreement is classified as definitional, numerical, domain handling, or a bug.
3. **Definition sensitivity.** How far the definitions separate on trained networks, across width,
   depth and training time, and whether conclusions change with the definition.
4. **Estimator audit.** Error of the approximate measures used in practice, measured against the
   oracle over training, plus an exact re-test of one published claim at small scale.

## 3. Mathematics

- Tropical (max-plus) semiring; tropical polynomials and rational functions.
- A ReLU network is a tropical rational map: a difference of two tropical polynomials
  (Zhang, Naitzat, Lim 2018).
- Newton polytopes, zonotopes and Minkowski sums; polyhedral subdivisions and fans.
- Linear regions correspond to cells of a polyhedral subdivision dual to a Newton polytope.
- The decision boundary lies inside a tropical hypersurface.
- Exact counting is #P-hard, and approximation is hard for two or more hidden layers. This forces
  the scope: small networks, low input dimension, bounded domains. Where computation stops being
  tractable is itself reported.

## 4. Scope

Two regimes, both exact (decision record 003):

- **Global:** every region of a network on a bounded box, input dimension 2 to 6. Used for
  conformance and definition sensitivity.
- **Local:** regions inside small P-dimensional neighbourhoods of data points in real
  high-dimensional networks (full MNIST). Restricted to a P-dimensional affine subspace, a ReLU
  network is again a ReLU network with P inputs, so exact local counts stay tractable at any input
  dimension. Used for the estimator audit and the re-test, in the setting where the original
  claims were made.

In: fully connected ReLU MLPs with any output width. Datasets: two moons, two circles, UCI
Banknote authentication, MNIST (full and PCA-projected).

Out for v1: convolutional and attention models, skip connections, leaky ReLU and maxout.

## 5. Architecture

Python owns the model, the exact polyhedral layer, the tropical objects and the analysis (PyTorch,
exact rationals with python-flint, `pycddlib` ≥ 3 with GMP). Nothing in the package depends on Julia:
Polymake recomputes the dual subdivisions as an independent check (decision records 002 and 008).
Everything runs in a hardened Linux container (decision record 001).

## 6. Phases

| Phase | Goal | Done when |
|---|---|---|
| P0 | Setup and decisions | Container builds, CI green, records 000 to 003 decided |
| P1 | PyTorch to exact representation | Weights converted to exact rationals; exact restriction to P-dimensional subspaces; versioned exchange format; a one-hidden-layer network reproduces the known zonotope characterisation on hand-checked examples |
| P2 | Exact oracle | Counts under each chosen definition match brute-force activation-pattern enumeration on tiny networks |
| P3 | Conformance | At least three external tools run through adapters on a seeded network suite; disagreements classified |
| P4 | Definition sensitivity and estimator audit | Protocol committed before any run; sweep over width, depth and training time; estimator error curves; the local-complexity phase claim re-tested in its original MNIST setting |
| P5 | Tropical objects and figures | Newton polytope, dual subdivision and 2D region and boundary plots for trained networks |
| P6 | Package, document, release | An interactive site a newcomer can follow (decision 010); installable; every figure and number reproducible from a tagged commit; optional short paper (JOSS or arXiv) |
| P7 | Extensions | Section 11, one at a time, each with its own survey, record and check |

## 7. Success criteria

- **Correct:** oracle counts match brute force on tiny networks for every definition.
- **Comparable:** at least three exact tools run on the same suite with every disagreement explained.
- **A result:** definition sensitivity and estimator error measured on really trained networks.
- **Reproducible:** every number traces to a script, a config and a tagged commit.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Polyhedral blow-up (#P-hard) | Small networks and low dimensions; report the tractability boundary |
| Exact arithmetic is slow | Keep networks small; profile early; floating point only for clearly marked, non-reference paths |
| External tools hard to install or run | Each adapter in the container; drop an adapter rather than block on it |
| A definition (convex regions) has no known finite algorithm | Report bounds instead of an exact count |
| Subtle theory, wrong implementation | Brute-force cross-checks and property-based tests for every exact path |
| Similar work appears | Conformance and audit results stay distinct from any single new tool |

## 9. Drop order

1. Estimators beyond two.
2. Adapters beyond three tools.
3. 3D visualisation.

Never dropped: the exact oracle, at least two definitions, conformance on at least three tools,
and one re-tested published claim.

## 10. Reading list

- Maclagan and Sturmfels, *Introduction to Tropical Geometry*.
- Joswig, *Essentials of Tropical Combinatorics*.
- Zhang, Naitzat, Lim, Tropical Geometry of Deep Neural Networks (2018).
- Alfarra et al., On the Decision Boundaries of Neural Networks: A Tropical Geometry Perspective.
- Brandenburg, Loho, Montúfar, The Real Tropical Geometry of Neural Networks.
- Stargalla, Hertrich, Reichman, The Computational Complexity of Counting Linear Regions in ReLU
  Neural Networks.
- Further sources: [`research/prior-art.md`](research/prior-art.md).

## 11. Extensions

After the release, in this order. [Decision 010](decisions/010-interactive-site-and-extensions.md) gives the closest
work found and the ideas that were dropped.

1. **Certified counts** ([decision 011](decisions/011-certified-counts.md)). Write a region count together with a certificate: an interior point of every
   region, and proof that none is missing. Done when a checker of about a hundred lines, sharing no code with
   Mangrove, accepts correct files and rejects tampered ones.
2. **Geometry of quantisation.** Measure exactly how regions, phantom edges and the decision boundary change as
   weights go from float32 to a few bits. Done when a protocol fixed in advance has been run on the study's
   networks, including the exact area where the two networks disagree in two dimensions.
3. **Topology of the boundary.** Count components and holes of the decision boundary exactly over training, and
   compare them with those of the data. Done when the counts match hand-worked cases and the study's two-input
   networks have been measured.
