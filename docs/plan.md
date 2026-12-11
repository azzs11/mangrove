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

In: fully connected ReLU MLPs; input dimension 2 to a small single-digit number; bounded input box;
datasets make_moons and make_circles plus one small real tabular dataset (cited).

Out: convolutional and attention models, maxout (unless time allows), large input dimension.

Decision record 003 fixes the definitions, domain, estimators and the published claim to re-test.

## 5. Architecture

Python owns the model, the exact polyhedral layer and the analysis (PyTorch, exact rationals via
`fractions`/`gmpy2`, `pycddlib` ≥ 3 with GMP). Julia owns only the genuinely tropical objects
(Polymake via `juliacall`). Everything runs in a hardened Linux container (decision record 001).
Where the Python–Julia seam sits is decision record 002.

## 6. Phases

| Phase | Goal | Done when |
|---|---|---|
| P0 | Setup and decisions | Container builds, CI green, records 000 to 003 decided |
| P1 | PyTorch to exact representation | Weights rationalised; a one-hidden-layer network reproduces the known zonotope characterisation on hand-checked examples |
| P2 | Exact oracle | Counts under each chosen definition match brute-force activation-pattern enumeration on tiny networks |
| P3 | Conformance | At least three external tools run through adapters on a seeded network suite; disagreements classified |
| P4 | Definition sensitivity and estimator audit | Sweep over width, depth and training time; estimator error curves; one published claim re-tested |
| P5 | Tropical objects and figures | Newton polytope, dual subdivision and 2D region and boundary plots for trained networks |
| P6 | Package, document, release | Installable; every figure and number reproducible from a tagged commit; optional short paper (JOSS or arXiv) |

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
