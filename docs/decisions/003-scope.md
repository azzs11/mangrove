# 003: Scope: networks, domain, definitions, estimators, tools and the claim to re-test

Status: proposed
Date: 2026-12-11
Depends on: 000, 002

This record fixes what the oracle counts and what the study measures. Each sub-decision lists its
options and a recommendation. Numbers such as widths are design choices, not results.

## 3.1 How weights become rationals

| Option | Meaning | Trade-off |
|---|---|---|
| a. Exact binary value | Every float32 weight is a dyadic rational `m / 2^k`; convert it with no rounding (`Fraction(float(w))`) | Regions are those of the network PyTorch actually stores. Denominators up to 2^149, so arithmetic is slower |
| b. `limit_denominator(N)` | Nearest rational with a bounded denominator | Faster, but it is a different network, and regions near-degenerate in float can change |
| c. Round to a decimal grid | Same as b on a decimal grid | Same problem as b; arbitrary grid |

**Recommendation: a.** It is the only choice under which "exact" means exact for the trained model.
Option b is offered as a labelled, non-reference speed mode, and the study reports whether it
changes any count.

## 3.2 Network class

| Option | Scope |
|---|---|
| a. Fully connected ReLU MLPs, scalar output | Simplest; the tropical decision boundary is defined for a binary logit |
| b. Fully connected ReLU MLPs, any output width | Regions are where the whole vector map is affine |
| c. Plus leaky ReLU and maxout | Wider class; maxout is first in the plan's drop order |
| d. Plus skip connections | Matches Joyce and Verschelde, AffineLens |

**Recommendation: b, with a as the default for figures.** Output width k > 1 costs nothing in the
oracle, and the region of a vector map is the common refinement over outputs. c and d are out of
scope for v1.

## 3.3 Input domain

| Option | Domain |
|---|---|
| a. Fixed box [-1, 1]^n after standardising inputs | Same domain for every tool; matches AffineLens and Qi et al. |
| b. Data bounding box | Tighter around data, but different per dataset |
| c. Whole space R^n (unbounded regions) | Matches TropicalNN.jl's definition; unbounded polyhedra complicate comparison |
| d. 2D slices through data points | What SplineCam and the grokking study use |

**Recommendation: a as the reference.** Inputs are standardised so the data lies inside the box.
**c** is computed for small networks to compare with TropicalNN.jl on its own terms. **d** is
supported because SplineCam can only run there, and because the re-tested claim (3.7) was made on
slices.

Input dimension n ∈ {2, 3, 4} for the full sweep, and up to 6 where it stays tractable. Where
computation stops being tractable under the 6 GB cap is recorded per configuration.

## 3.4 Definitions computed

Following Stargalla, Hertrich, Reichman (arXiv 2505.16716). Every definition is restricted to the
domain from 3.3.

| Def. | Name | Computed how | In v1 |
|---|---|---|---|
| 1 | Activation regions (all patterns, any dimension) | Enumerate patterns with non-empty regions using exact LP feasibility | Yes |
| 2 | Proper activation regions (full-dimensional) | Def. 1 plus an exact interior-point (Chebyshev-ball) LP | Yes |
| 3 | Convex regions (minimum compatible complex) | No known finite algorithm. Report the bounds R4 ≤ R3 ≤ R2 | Bounds only |
| 4 | Open connected regions | Merge proper regions that share the same affine map and meet in a facet ((n-1)-dimensional intersection) | Yes |
| 5 | Closed connected regions | Merge proper regions that share the same affine map and whose closures meet in any dimension | Yes |
| 6 | Affine regions (no connectedness) | Group proper regions by affine map | Yes |
| T | Tropical monomial count (Lezeau et al.) | Monomials of the tropical rational representation after removing redundant ones | Yes, for comparison with TropicalNN.jl |

The ordering R6 ≤ R5 ≤ R4 ≤ R3 ≤ R2 ≤ R1 (Thm 3.6) becomes a property test on every computed
network. The exact meaning of Defs. 4 and 5 in a bounded box is pinned down in the P2 docs, with
Stargalla et al.'s Figure 1 example reproduced as a unit test.

## 3.5 Datasets

| Option | Dataset | Note |
|---|---|---|
| a. Two moons, two circles (scikit-learn) | 2D, synthetic | Readable figures |
| b. Banknote authentication (UCI, Lohweg 2012) | 4 real features, binary | Real, small, cited; exact counting feasible |
| c. MNIST projected to its top n principal components | n ∈ {2, …, 6} | Lets the grokking re-test (3.7) stay close to the original MNIST setting |
| d. Random labels at several sample sizes | Synthetic | Reproduces the Qi et al. setting |

**Recommendation: a, b and c.** d is optional. Every dataset is downloaded by a script with its
citation and checksum; no data is committed.

## 3.6 Approximate measures to audit

| # | Measure | Source | Exact counterpart used for the error |
|---|---|---|---|
| E1 | Local complexity by hyperplane cuts in a cross-polytope of radius r, dimension P | Humayun et al. 2023, 2024 | Exact number of regions meeting the same cross-polytope (the same neighbourhood, unlike the original 2D-slice check) |
| E2 | Uniform sampling of activation patterns | Common baseline; Balestriero and LeCun | Exact count on the same box |
| E3 | Exact counts on random 2D slices or 1D probes, averaged | Hanin and Rolnick; Qi et al. | Exact full-dimensional count |
| E4 | Local complexity by bias perturbation | Patel and Montúfar 2025 | Exact local region density, estimated from exact counts in small balls |

**Recommendation: E1 and E2 must ship, E3 and E4 if time allows** (the drop order in
[`plan.md`](../plan.md)). Error metrics: relative error, rank correlation across checkpoints, and
whether the sign of each change between checkpoints is right. The last one is what decides whether
a reported "phase" is real.

## 3.7 Published claim to re-test

| Option | Claim | Feasibility at small scale |
|---|---|---|
| a. Three local-complexity phases with region migration before delayed generalisation (Humayun et al., ICML 2024) | Influential; rests on E1 | Needs a low-dimensional setting with delayed generalisation (large initialisation scale on PCA-MNIST); plausible but not guaranteed |
| b. Expressivity saturation: fewer realised regions as label complexity rises (Qi et al. 2026) | Already uses exact counts | Easy, but it checks an exact result with an exact method, so little new |
| c. Residual networks realise more regions (AffineLens; Joyce and Verschelde) | Single configurations, few seeds | Needs skip connections, out of scope per 3.2 |

**Recommendation: a.** If delayed generalisation cannot be induced in low dimension within the
P4 budget, fall back to re-testing only its measurable part: the three-phase shape of local
complexity during ordinary training, which does not need grokking. The fallback is reported as such.

## 3.8 External tools for conformance

Licences and activity checked on 2026-12-11 from the repositories.

| Tool | Licence | Why | Risk |
|---|---|---|---|
| TropicalNN.jl | MIT | Same mathematics, different backend (floating-point LP) | Julia 1.12 and Oscar 1.x pin |
| SplineCam | MIT | Most used, exact on 2D slices | 2D only; last push Feb 2025 |
| canonicalpoly (Masden) | GPL-3.0 | Full polyhedral complex; independent method | Run as a separate program only, never vendored; last push 2024 |
| AffineLens (`torchays`) | MIT | Newest; claims high-dimensional enumeration | Research code, no packaging |
| parx | MIT | Packaged, tested, maintained (pushed Oct 2026) | Method not yet read |
| SyReNN | MIT | 1D/2D, floating point | Bazel and Python 3.7 build |
| Edge subdivision (Berzins) | **None** | Fast GPU method | No licence means no permission to use or redistribute; excluded unless the author adds one |

**Recommendation:** TropicalNN.jl, SplineCam and canonicalpoly must ship (three tools, three
different methods). AffineLens and parx are next. SyReNN is last. Berzins is out unless licensed.

## 3.9 Sweep

Widths {4, 8, 16, 32}, depths {1, 2, 3}, 5 seeds, checkpoints at log-spaced steps. Each job has a
timeout and the 6 GB memory cap; configurations that exceed them are recorded, not dropped silently.

## Consequences

- P2 implements Defs. 1, 2, 4, 5 and 6 and the Def. 3 bounds, all on the box domain, plus T.
- P3 builds three adapters first: TropicalNN.jl, SplineCam and canonicalpoly.
- P4 runs E1 and E2 over the sweep and the re-test from 3.7.
- Dataset downloads, checksums and citations go into `data/README.md` and a download script.

## Sources

- Stargalla, Hertrich, Reichman: https://arxiv.org/abs/2505.16716
- Humayun, Balestriero, Baraniuk: https://arxiv.org/abs/2310.12977, https://arxiv.org/abs/2402.15555
- Patel and Montúfar: https://arxiv.org/abs/2412.18283
- Balestriero and LeCun: https://arxiv.org/abs/2401.11188
- Qi et al.: https://arxiv.org/abs/2606.21687
- Lezeau et al.: https://arxiv.org/abs/2405.20174
- Banknote authentication data set: https://archive.ics.uci.edu/dataset/267/banknote+authentication
