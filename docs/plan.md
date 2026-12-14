# Mangrove: project plan

Mangrove computes the exact linear-region and tropical structure of trained ReLU networks, and uses
it as ground truth to check the tools and measures the field already relies on.

This plan is the living roadmap. Progress is tracked here, and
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

Mangrove is an exact reference with four parts.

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

Two regimes, both exact:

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
Polymake recomputes the dual subdivisions as an independent check.
Everything runs in a hardened Linux container.

## 6. Phases

| Phase | Goal | Done when |
|---|---|---|
| P0 | Setup and scope | Container builds, CI green, architecture and scope fixed |
| P1 | PyTorch to exact representation | Weights converted to exact rationals; exact restriction to P-dimensional subspaces; versioned exchange format; a one-hidden-layer network reproduces the known zonotope characterisation on hand-checked examples |
| P2 | Exact oracle | Counts under each chosen definition match brute-force activation-pattern enumeration on tiny networks |
| P3 | Conformance | At least three external tools run through adapters on a seeded network suite; disagreements classified |
| P4 | Definition sensitivity and estimator audit | Protocol committed before any run; sweep over width, depth and training time; estimator error curves; the local-complexity phase claim re-tested in its original MNIST setting |
| P5 | Tropical objects and figures | Newton polytope, dual subdivision and 2D region and boundary plots for trained networks |
| P6 | Package, document, release | An interactive site a newcomer can follow; installable; every figure and number reproducible from a tagged commit; optional short paper (JOSS or arXiv) |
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

Papers that count regions during training look at checkpoints, as if filming a football match with one photograph every
ten minutes. The weights move in between, and nobody in the work found so far says what the regions do meanwhile. That
question can be answered exactly, and most of the extensions follow from it.

| | Extension | The new part | Done when |
|---|---|---|---|
| E0 | **Certificates** (built) | A region count, or the largest output on a box, that a separate short program can confirm. Large boxes are searched, not enumerated: on ACAS Xu network 1_1, property 3 on its full box takes about two minutes to prove and 91 seconds to check, `make bench-search` at `de4604d` | The checkers accept correct files and reject tampered ones |
| E1 | **Films** ([play one](lab/films.md); done: on 72 straight motions between checkpoints of 12 trained networks, 317 events, the enumerator agrees in every interval, `make films` at `30a2b7e`) | Every birth and death of a region while the weights move in a straight line, with proof that none is missed | Films agree with the enumerator between all events, on random and trained networks, and play in the lab |
| E2 | **What checkpoints miss** ([protocol](study/checkpoints.md)) | The share of region changes that a study sampling every *k* steps cannot see | A protocol fixed in advance has been run on the study's two-input networks |
| E3 | **Anatomy of rounding** ([protocol](study/rounding.md)) | Rounding the weights is also a straight motion, so the damage can be listed event by event, with the exact area where the two networks disagree | Areas match hand-worked cases and a second method, and a protocol fixed in advance has been run |
| E4 | **Hard exams for verifiers** ([protocol](study/verifiers.md), [results](study/verifiers-results.md); the authors are still to be told) | Questions whose exact answer is known and whose margin can be set as small as we like, on trained networks | Two verifiers have sat the exam, and every wrong answer has an exact certificate and has been reported to its authors |
| E5 | **A coastline's biography** | Islands and lakes of the decision boundary appearing, merging and closing, as events on a film | Counts match hand-worked cases and Euler's formula at every event |
| E6 | **A checker that is itself proved** | The theorem behind E0, and its checker, verified in Lean 4 | Lean accepts the theorem and the checker agrees with E0's on every test file |

**Order and stop rules.** E1 comes first because E2, E3 and E5 are built on it. E2 stops if fewer than one change in a
hundred is invisible at the checkpoint spacing papers use; that is then the result. E4 stops after two tools. E6 is the
most expensive and the first to be dropped.

**How films work.** On a fixed activation pattern every fold is a line whose coefficients are polynomials in time. The
structure can change only when three lines of one region meet, which is a root of a determinant. Roots are isolated
exactly, so "nothing happened in between" is a theorem and not an impression. The argument is in
[`mangrove.kinetics`](api/kinetics.md). It needs two inputs; networks with more are studied on planes through their input space.

**How each one is tested.**

- *A second opinion.* Nothing is checked only by the code that produced it: the enumerator checks films, a sampling
  bound checks areas, the standalone checker checks certificates.
- *Changes that should change nothing.* Run a film backwards, reorder the neurons, or double one neuron and halve what
  reads it. The events must be the same.
- *Sabotage.* Break the code on purpose, one line at a time, and require a test to notice.

**Closest work found.** Films: polyhedral complexes and arrangements at fixed weights (Grigsby and Lindsey), chambers
of parameter space for shallow networks (arXiv 2210.00176), partitions drawn at checkpoints (arXiv 2310.12977). Rounding:
equivalence of two networks (arXiv 2112.06582) and exact integration over regions (arXiv 2611.34085). Verifiers: a soundness
benchmark (arXiv 2412.03154) and floating-point attacks (arXiv 2003.03021, 2506.01054); ours would add exact answers on both
sides of the threshold. Proofs: rational certificates (arXiv 2512.24339) and TorchLean (arXiv 2602.22631), neither about
complete region counts. This rests on a few searches and abstracts. Each extension starts with a proper survey.
