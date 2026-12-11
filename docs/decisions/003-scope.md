# 003: Scope: networks, domain, definitions, estimators, tools and the claim to re-test

Status: accepted (2026-12-11)
Date: 2026-12-11
Depends on: 000, 002

This record fixes what the oracle counts and what the study measures. Each sub-decision lists its
options and the choice. Widths, radii and seed counts below are design choices, not results.

## 3.0 The observation that shapes this record

Exact counting is intractable in high input dimension, so earlier exact studies stayed at
2 to 5 input dimensions, while the claims worth testing were made on MNIST-scale inputs.

The approximate measures do not look at the whole input space, though. Humayun et al.'s local
complexity looks at a cross-polytope spanned by P random directions around each data point.
Restricted to the P-dimensional affine subspace `x0 + A·t` (with A of size n × P), a ReLU network
is again a ReLU network, with first-layer weights `W1·A` and bias `W1·x0 + b1`. Its regions inside
that subspace are exactly the original network's regions intersected with the subspace. So the
**exact** region structure of a 784-input network inside the estimator's own neighbourhood is a
P-dimensional problem, and the neighbourhood is tiny, so it holds few regions.

This splits the study into two regimes, each exact:

- **Global:** whole bounded domain, low input dimension (n ≤ 6), used for conformance and
  definition sensitivity.
- **Local:** P-dimensional neighbourhoods of real high-dimensional networks, used for the
  estimator audit and the re-test, in the same setting the original claims were made.

## 3.1 How weights become rationals

| Option | Meaning | Trade-off |
|---|---|---|
| a. Exact binary value | Every float32 is a dyadic rational `m / 2^k`; convert with `Fraction(float(w))`, no rounding | Regions are those of the stored model. Larger denominators, slower arithmetic |
| b. `limit_denominator(N)` | Nearest rational with a bounded denominator | Faster, but a different network; near-degenerate regions may change |
| c. Decimal grid | Like b | Like b, with an arbitrary grid |

**Choice: a.** It is the only option under which "exact" refers to the trained model itself
(verified by `tests/test_environment.py`: the conversion is value-exact, and only the sign of
zero is dropped, which defines the same real number). Option b exists only as a labelled
non-reference speed mode, and the study reports whether it ever changes a count. Subspace
projections (3.0) are computed in exact arithmetic from the exact weights, and the projection
directions are themselves rationals drawn from a seeded generator.

## 3.2 Network class

| Option | Scope |
|---|---|
| a. Fully connected ReLU MLPs, scalar output | Tropical decision boundary defined for a binary logit |
| b. Fully connected ReLU MLPs, any output width | Regions are where the whole vector map is affine |
| c. Plus leaky ReLU and maxout | First in the plan's drop order |
| d. Plus skip connections | Matches Joyce and Verschelde, AffineLens |

**Choice: b**, with a as the default for decision-boundary figures. With k > 1 outputs, regions
of the vector map are the common refinement over outputs, at no extra cost to the oracle. c and d
are out of scope for v1.

## 3.3 Domains

| Option | Domain |
|---|---|
| a. Box [-1, 1]^n with inputs min–max scaled from the training set | Same domain for every tool; matches AffineLens and Qi et al. |
| b. Data bounding box | Tighter, but differs per dataset |
| c. Whole space R^n | TropicalNN.jl's setting; unbounded regions |
| d. 2D slices through data points | SplineCam's setting and the original check of the grokking estimator |
| e. P-dimensional cross-polytope or ball around a data point (3.0) | The estimators' own neighbourhoods |

**Choice:** **a** is the reference for global counts. Scaling is fit on training data, and test
points outside the box are reported, not clipped. **c** is used only to compare with TropicalNN.jl
on its own terms. **d** is supported because SplineCam needs it. **e** is the reference for the
local regime.

Global regime: input dimension n ∈ {2, 3, 4}, extended to 5 and 6 where it stays tractable.
Local regime: any input dimension, neighbourhood dimension P ∈ {2, 4, 8}, and up to 25 (the
original setting) where it stays tractable. Whatever exceeds the job timeout or the 6 GB cap is
recorded as a tractability limit, never dropped silently.

## 3.4 Definitions computed

Following Stargalla, Hertrich, Reichman (arXiv 2505.16716). Every definition is restricted to the
domain in use.

| Def. | Name | Computed how | v1 |
|---|---|---|---|
| 1 | Activation regions (all patterns, any dimension) | Patterns with a non-empty region, via exact LP feasibility | Global |
| 2 | Proper activation regions (full-dimensional) | Def. 1 plus an exact strictly-interior-point LP | Global and local |
| 3 | Convex regions | No known finite algorithm; report the bounds R4 ≤ R3 ≤ R2 | Bounds only |
| 4 | Open connected regions | Connected components of proper regions with equal affine maps, adjacent through a common facet | Global |
| 5 | Closed connected regions | As Def. 4, but adjacency through any common face, however small | Global |
| 6 | Affine regions | Proper regions grouped by affine map, no connectedness | Global |
| T | Tropical monomial count (Lezeau et al.) | Non-redundant monomials of the tropical rational representation | Global, small networks only (monomials grow fast) |

The chain R6 ≤ R5 ≤ R4 ≤ R3 ≤ R2 ≤ R1 (their Thm 3.6) is a property test on every computed network.
Their Figure 1 example (R6 = R5 = R4 = 3, R3 = 4, R2 = 5, R1 = 7) is a unit test, together with the
two-cones example from Lezeau et al. (Fig. 2), which separates Defs. 4 and 5. Which definition each
external tool actually counts is determined empirically in P3 (the survey's reading is a
hypothesis, not a fact).

## 3.5 Datasets

| Dataset | Use |
|---|---|
| Two moons, two circles (scikit-learn generators, seeded) | Global regime; readable figures |
| Banknote authentication (UCI, 4 real features, binary) | Global regime on real data |
| MNIST, full 784 dimensions | Local regime and the re-test (3.7), in the original setting |
| MNIST projected to its top n principal components, n ≤ 6 | Bridges the regimes: the same data globally and locally |

Each dataset is downloaded by a script that checks a checksum and records the citation.
No data is committed.

## 3.6 Approximate measures to audit

| # | Measure | Source | Exact counterpart |
|---|---|---|---|
| E1 | Hyperplane-cut local complexity: neurons whose sign differs across the 2P vertices, summed over layers | Humayun et al. 2023, 2024 | In the **same** P-dimensional cross-polytope: (i) the exact number of neurons whose zero set meets the neighbourhood (the quantity E1 approximates) and (ii) the exact number of regions meeting it |
| E2 | Uniform sampling of activation patterns | Common baseline; Balestriero and LeCun | Exact count on the same domain |
| E3 | Exact counts on random 2D slices or 1D probes, averaged | Hanin and Rolnick; Qi et al. | Exact full-dimensional count |
| E4 | Bias-perturbation local complexity | Patel and Montúfar 2025 | Exact region density in small balls |

**Choice: E1 and E2 must ship, E3 and E4 if time allows.** For E1, (i) separates the estimator's
approximation error from the separate question of whether hyperplane counts track region counts
at all, which (ii) answers.

Error metrics: signed relative error per point; rank correlation across checkpoints; and **sign
agreement of changes between consecutive checkpoints**. The last decides whether a reported
"descent" or "ascent" is real.

## 3.7 Published claim to re-test

| Option | Claim | Feasibility |
|---|---|---|
| a. Local complexity runs through three phases (descent, ascent, a second "migration" descent) as regions move off the data towards the decision boundary (Humayun et al., ICML 2024) | Influential; rests entirely on E1 | Feasible **in the original setting** thanks to 3.0 |
| b. Expressivity saturation (Qi et al. 2026) | Already exact | Little new |
| c. Residual networks realise more regions | Few seeds | Needs skip connections; out of scope |

**Choice: a, in the original setting.** A 4-layer ReLU MLP of width 200 trained on 1,000 MNIST
samples with Adam and weight decay 0.01 (as reported in the paper), with E1 and exact local counts
in the same neighbourhoods (P and r as in the paper wherever tractable, otherwise the largest
tractable P with the same r), at the same checkpoints. Any deviation from the paper's settings is
listed next to the results. If the original setting cannot be reproduced, for example if the
phases do not appear even under E1, that is itself reported.

## 3.8 External tools for conformance

Licences and activity checked on 2026-12-11 from the repositories.

| Tool | Licence | Why | Risk |
|---|---|---|---|
| TropicalNN.jl | MIT | Same mathematics, different backend (floating-point LP) | Julia 1.12 and Oscar 1.x pin |
| SplineCam | MIT | Most used, exact on 2D slices; also covers the local regime | 2D only; last push Feb 2025 |
| canonicalpoly (Masden) | GPL-3.0 | Full polyhedral complex; independent method | Run as a separate program only, never vendored; last push 2024 |
| AffineLens (`torchays`) | MIT | Newest; claims high-dimensional enumeration | Research code, no packaging |
| parx | MIT | Packaged, tested, maintained (pushed Oct 2026) | Method not yet read |
| SyReNN | MIT | 1D/2D, floating point | Bazel and Python 3.7 build |
| Edge subdivision (Berzins) | **None** | Fast GPU method | No licence means no permission to use or redistribute; excluded unless the author adds one |

**Choice:** TropicalNN.jl, SplineCam and canonicalpoly must ship (three tools, three methods).
AffineLens and parx are next. SyReNN is last. Berzins is out unless licensed.

## 3.9 Experimental protocol

- **Global sweep:** widths {4, 8, 16, 32}, depths {1, 2, 3}, 5 seeds, checkpoints at log-spaced
  steps.
- **Local study:** the 3.7 setting with 5 seeds; points are training, test and uniformly random
  points, as in the original.
- **Determinism:** CPU only, seeded everything, `torch.use_deterministic_algorithms(True)`.
  Weights are saved at each checkpoint, so every count can be recomputed later.
- **Pre-registration:** before any P4 run, the hypotheses, metrics and analysis plan are committed
  to `docs/study/protocol.md`. Results cite that commit, and deviations are listed. This keeps the
  re-test honest whichever way it comes out.
- **Uncertainty:** every summary statistic is reported with a bootstrap confidence interval over
  seeds and points.

## Consequences

- P1 delivers the exact representation, the projection to P-dimensional subspaces (3.0), and the
  exchange format from decision 002.
- P2 implements Defs. 1, 2, 4, 5 and 6, the Def. 3 bounds and T, on the box, and Def. 2 on local
  neighbourhoods.
- P3 builds the TropicalNN.jl, SplineCam and canonicalpoly adapters first.
- P4 writes the protocol, then runs E1 and E2 and the 3.7 re-test.
- The plan's scope section is updated to the two regimes.

## Sources

- Stargalla, Hertrich, Reichman: https://arxiv.org/abs/2505.16716
- Humayun, Balestriero, Baraniuk: https://arxiv.org/abs/2310.12977, https://arxiv.org/abs/2402.15555
- Patel and Montúfar: https://arxiv.org/abs/2412.18283
- Balestriero and LeCun: https://arxiv.org/abs/2401.11188
- Hanin and Rolnick: https://openreview.net/pdf?id=H1lyEVHeLB
- Qi et al.: https://arxiv.org/abs/2606.21687
- Lezeau et al.: https://arxiv.org/abs/2405.20174
- Banknote authentication data set: https://archive.ics.uci.edu/dataset/267/banknote+authentication
- MNIST: LeCun, Cortes, Burges, http://yann.lecun.com/exdb/mnist/
