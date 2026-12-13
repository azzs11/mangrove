# Prior art: exact and approximate linear-region analysis of ReLU networks

Survey date: 2026-12-11. Purpose: decide what Mangrove can contribute that is not already done.

How each source was read is stated in the coverage table at the end. "Full text" means the paper
text itself was read. "Partial" means part was read closely and the rest only skimmed.
Claims from skimmed parts are marked (s) and must be rechecked before they are quoted
anywhere public.

## 1. Definitions: which "number of linear regions"?

**Stargalla, Hertrich, Reichman**, "The Computational Complexity of Counting Linear Regions in ReLU
Neural Networks" (NeurIPS 2025; extended arXiv 2505.16716 v4, Oct 2026). Theory only, no experiments.

- They give six non-equivalent definitions: (1) activation region, (2) proper (full-dimensional)
  activation region, (3) convex region (minimum over compatible polyhedral complexes),
  (4) open connected region, (5) closed connected region, (6) affine region (no connectedness).
- Theorem 3.6 proves R6 ≤ R5 ≤ R4 ≤ R3 ≤ R2 ≤ R1, and each inequality can be strict (s).
  Their Figure 1 gives one small function with R6 = R5 = R4 = 3, R3 = 4, R2 = 5, R1 = 7.
- Hardness: exact counting is #P-hard for all six, already with one hidden layer. With two or more
  hidden layers, even deciding small counts is NP-hard, and approximation within exponential factors
  is NP-hard (s). They prove W[1]-hardness when parameterised by input dimension, for two or more
  hidden layers (Defs. 3 to 6).
- Positive results: polynomial space for Defs. 1, 2 and 6. Fixed-parameter tractable in the number
  of neurons for Defs. 1 and 2. A corrected version of Wang's algorithm works for Def. 4. For Def. 3
  it is "not clear" whether any finite algorithm exists.
- They point out errors in earlier work (s): Wang's algorithm counts open, not closed, connected
  regions; a lemma in Chen et al. fails for closed connected regions; a lemma in Zanotti is false
  as stated.
- Open problems they list include algorithms for networks trained by gradient descent, "as there
  is evidence that such networks have fewer regions".

**Wang**, "Estimation and Comparison of Linear Regions for ReLU Networks" (IJCAI 2022). Full text.

- Exact algorithm that builds activation regions and groups connected ones with the same affine
  map into linear regions. It reports both counts and their ratio on random networks
  (input dimension 7, 10 neurons, 5000 draws), plus a two-spiral training experiment that reports
  linear regions only.
- Observation: "the more similar the numbers of neurons in the layers are, the smaller the
  difference between the number of linear regions and that of activation regions".
- Lists the relationship between linear-region and activation-region counts as further research.
- Per Stargalla et al., this algorithm counts Def. 4 (open connected), not Def. 5 as intended.

**Hanin and Rolnick**, "Deep ReLU Networks Have Surprisingly Few Activation Patterns" (NeurIPS 2019).
Abstract only. They argue that, generically, activation and linear region counts are very similar.

**Gap.** Nobody has measured how far the definitions separate on trained networks, during training.
Wang measured two definitions on random networks only, and Stargalla et al. are theory only.
Training is exactly when weights stop being generic (dead neurons, weight decay, collapsing
features), which is when the generic argument of Hanin and Rolnick may stop applying.

## 2. Exact enumeration tools

| Tool or paper | Definition counted | Arithmetic | Scale shown | Cross-checked against another tool? |
|---|---|---|---|---|
| TropicalNN.jl, Lezeau et al. (arXiv 2405.20174 v3, Sep 2026; MIT, Julia 1.12, Oscar 1.0) | Cells with the same affine map, joined across shared facets: Def. 4 (read in the code at `784f199`; first read here as close to Def. 5) | Two modes: `OscarMode()` exact rational through Polymake, and `HiGHSMode(tol)` in floating point (read in the code at `784f199`) | Width 60, one hidden layer: about 1,800 regions, tens of seconds; MNIST two layers of width 8: >10^4 regions, about 10^3 s (s) | No region-count cross-check. Only its Hoffman-constant method is checked against brute force |
| SplineCam, Humayun et al. (CVPR 2023; MIT) | Activation regions on a 2D slice | Floating point | 2D slices of large networks | Not found |
| AffineLens, Wei, Qi et al. (arXiv 2605.06218 v3, May 2026, under review) | Activation-pattern cells (Eq. 15/16), although the text describes "maximal connected" regions; may also split on output sign | Not stated; NumPy/SciPy LP, floating point implied | Up to about 2.1 million regions (5D, width 64); CIFAR/MNIST only as 2D projections | **No.** Future work asks for "standardized metrics on a shared A0" |
| Berzins, edge subdivision (arXiv 2306.07212) | Activation-region polyhedral complex | Floating point, GPU; **assumes generic networks** | Millions of cells in seconds; impractical for D > 8 | Runtime only versus SplineCam (on average 20 times faster); no count check |
| Drammis et al., parallel enumeration (arXiv 2403.00860, MIT) | Activation regions | Gurobi LP (s), floating point | Claims over 10^8 cells (s) | No |
| Balestriero and LeCun (arXiv 2401.11188) | Activation regions (recursive arrangement enumeration) | Not stated; LP feasibility checks; degenerate weights excluded | Input dimension 2, 4, 8; up to about 3.9·10^5 regions for one random layer | Only against sampling (see section 3); no code link in the paper |
| Wang (IJCAI 2022) | Activation regions and Def. 4 | Not stated | Fewer than 20 neurons is "barely" feasible | No |
| Serra, Tjandraatmadja, Ramalingam (ICML 2018) | Activation regions, by MILP | MILP solver | 22 hidden neurons on MNIST: about 10^7 regions, tens of hours | It is the baseline others cite |
| Joyce and Verschelde (arXiv 2509.15441; notebooks, MIT) | One region per sign vector (activation-region style), found by a tree search built on Zhang–Naitzat–Lim tropical recurrences; supports skip connections | Not stated; worked example in exact fractions | Up to 6 hidden layers of 5 or 6 neurons; 2D input for figures | **No.** Calls itself "the first experiment that captures all distinct linear regions"; validation is the training loss only |
| Masden, canonical polyhedral complex (arXiv 2207.07696; canonicalpoly, **GPL-3.0**) | Full face poset of the canonical polyhedral complex, not only top cells | PyTorch floating point, but signs derived combinatorially for stability; assumes generic ("supertransversal") weights | Input dimension 2 to 4, widths up to about 15 | No |
| SyReNN (Sotoudeh, Thakur; MIT) | Linear partition of 1D segments and 2D polygons | Floating point; the README warns of small vertex errors and that results are not reproducible across machines | 1D and 2D restrictions only | No; build needs Bazel 4 and Python 3.7, run as a C++ gRPC server |
| parx 0.1.3 (Mylius-Kroken; MIT) | Full-dimensional activation regions on `R^n`, any depth, found by a depth-first search across facets | Float64 HiGHS LPs; a region is kept if its Chebyshev radius exceeds 1e-8 | Not stated | No; now one of the tools in the conformance harness |

**Gap.** Eleven of these tools or methods have been read. None cross-checks its region counts
against an independent tool. Every one either uses floating-point arithmetic or assumes generic
weights, and several do both. Not one runs a fully exact-arithmetic pipeline. So there is no shared reference, and no evidence either way on
whether the tools agree on trained networks, where near-degenerate configurations are plausible.

## 3. Approximate measures and how they were validated

| Measure | Used by | Validation against exact counts |
|---|---|---|
| Local complexity by hyperplane cuts on a 25-dimensional cross-polytope around each sample | Humayun, Balestriero, Baraniuk: "Training Dynamics of Deep Network Linear Regions" (arXiv 2310.12977) and "Deep Networks Always Grok" (ICML 2024, arXiv 2402.15555) | **Qualitative only.** One MNIST MLP (depth 3, width 200), 500 samples. SplineCam counts on 2D planes against the estimator on 25-dimensional neighbourhoods; outcome reported as "a similar trend with a clear double descent". No error metric. The authors name neighbourhood deformation through layers as a limitation. CNN, ResNet and transformer results have no exact check |
| Probabilistic or bound-based count estimate | Serra and Ramalingam (arXiv 1810.03370) | Compared with exact MILP counts on small networks (abstract only) |
| Exact counts along 1D line probes, averaged over random probes | Qi, Wei, Yu, Lecha, "Expressivity Saturation" (arXiv 2606.21687, Jun 2026) | Probes are exact, but whether a probe average tracks full-dimensional counts is not tested. The authors say the 1D results "do not directly imply the higher-dimensional empirical observations" |
| Uniform sampling of activation patterns | Common baseline | Balestriero and LeCun (Table 1, one random layer, fixed time budget): sampling found 94 to 100% of regions at input dimension 2, 73 to 94% at 4, and 34 to 75% at 8. Random weights only, not trained networks; one row of the extracted table looks non-monotone and needs checking against the PDF |
| Local complexity, bias-perturbation estimator | Patel and Montúfar (ICML 2025) | Visual comparison with SplineCam only (their Fig. 1). Number of perturbation samples not stated. They note the link to total variation "seems to break down at lower initialization scales" |
| Monomial count of a tropical expression | Lezeau et al. | Equals region count only for non-redundant signomials. For rational maps it is an upper bound (s) |

**Partial precedent.** Balestriero and LeCun quantify how many regions uniform sampling misses,
but only for random single-layer networks.

**Gap.** The best-known dynamic claim in this area is that regions "migrate" away from data before
grokking, in three phases. It rests on an estimator validated only by eye, on one network, by
comparing two different neighbourhood types. Nobody has quantified this estimator's error, or the
probe estimator's, or whether the error changes over training. If the error does change, a reported
phase could come from the estimator rather than the network.

## 4. Empirical studies of regions during training (for context)

- Humayun et al. (above): three phases (descent, ascent, migrating descent). BatchNorm removes the
  second descent; weight decay delays or removes it.
- Qi et al. 2026: realised region counts fall as label complexity rises ("expressivity saturation");
  exact enumeration on [-1,1]^2 and [-1,1]^3, 5 seeds (s).
- Wang 2022: on two-spirals, counts change only slightly during training.
- AffineLens: residual networks realise more regions (single configuration, no seeds reported).
- "Complexity of Linear Regions in Self-supervised Deep ReLU Networks" (arXiv 2604.24393, 2026):
  number, area and shape of SplineCam regions on 2D planes near the data, over training, on MNIST and
  FashionMNIST (abstract only).
- "Region Seeding via Pre-Activation Regularization" (arXiv 2605.06300, 2026): a regulariser that
  raises the number of realised regions, counted by exact enumeration on toy data (abstract only).

Region counts over training alone (Mangrove's original study idea) is already well covered.

## 5. What this means for Mangrove

The literature has many exact enumerators, a complete theory of definitions, and influential claims
built on approximate measures. What it does not have:

1. **A reference implementation in exact arithmetic** that counts several definitions (at least
   Defs. 1, 2, 4, 5 and 6, plus bounds for Def. 3, which has no known finite algorithm), so that
   other tools have something to be checked against.
2. **Differential testing of the existing exact tools on the same networks.** AffineLens's own
   future-work list asks for shared standardised metrics.
3. **An empirical measure of how far the definitions separate on trained networks.** Wang measured
   two definitions on random networks only; Stargalla et al. ask for results on trained networks.
4. **A quantitative audit of the approximate measures behind published training-dynamics claims**,
   with an exact re-test of one claim (the three-phase local-complexity curve) at small scale.

Each of these is supported by a cited gap above and depends on a trustworthy exact core. Before
anything is claimed publicly, the parts marked (s) must be reread closely.

Practical notes for adapters: canonicalpoly is GPL-3.0, so it can only be called as a separate
program, never vendored into Mangrove's own code. SyReNN needs Bazel and Python 3.7, so it is the
first adapter to drop if it will not build. It was dropped on 2026-12-13: the last commit is from
September 2021, the server's image installs Bazel 1.1 from an x86-only installer on Ubuntu 18.04,
and the Python client cannot run without that server. Its 2D partitions overlap SplineCam's. Berzins's code (relu_edge_subdivision) has no licence, so it cannot be used
unless the author adds one. AffineLens's code (`torchays`) and parx are MIT.

**Update, 2026-12-13.** Four further searches found no exact cross-check of the enumeration tools and no
measurement of the local-complexity estimator's error. The appendix of 2402.15555 was read again: its
comparison with SplineCam uses 500 training samples at 20 checkpoints and radius 0.001, and plots both
curves without an error. One new library overlaps with the tropical side:
[tropix](https://github.com/amdrwn/tropix) (MIT, created July 2026) computes Newton polytopes, regular
subdivisions and tropical curves of a given polynomial with NumPy and SciPy. Its README lists a ReLU
network interface as planned.

## Coverage

| Source | How read |
|---|---|
| Stargalla et al. 2505.16716 v4 | Partial: intro, Sec. 2, 3 (start), 6, 7 directly; Sec. 3.1 to 5 skimmed |
| Wang, IJCAI 2022 | Full text (PDF) |
| Lezeau et al. 2405.20174 v3, TropicalNN.jl README and Project.toml | Partial: Sec. 1 to 3.2 directly; Sec. 3.3 to 6 skimmed; last part unread |
| AffineLens 2605.06218 v3 | Full text |
| Humayun et al. 2402.15555 | Partial: up to Sec. 3.1 directly |
| Humayun et al. 2310.12977 | Partial: up to Sec. 4.4 directly |
| Qi et al. 2606.21687 | Partial: start and end directly; middle skimmed |
| Drammis et al. 2403.00860 | Partial: first 40% directly |
| Berzins 2306.07212 | Partial: first 60% directly |
| Balestriero and LeCun 2401.11188 | Full text |
| Patel and Montúfar 2412.18283 v3 | Partial: Sec. 1 to 7 and Appendices B and C closely; Appendix A.1 to A.8 not read |
| Joyce and Verschelde 2509.15441 | Partial: most closely; end of Sec. 6.2 to Sec. 7.1 skimmed |
| Masden 2207.07696 | Partial: body closely; Appendices A (end) and B skimmed |
| SyReNN | README in full; papers not read |
| Hanin and Rolnick 2019; Serra and Ramalingam 1810.03370 | Abstracts and search snippets only |
| parx | Source of 0.1.3 read: `exact_python` finder, LP helpers, package initialisation |

## Sources

- https://arxiv.org/abs/2505.16716
- https://www.ijcai.org/proceedings/2022/492
- https://arxiv.org/abs/2405.20174 and https://github.com/Paul-Lez/TropicalNN.jl
- https://arxiv.org/abs/2605.06218
- https://arxiv.org/abs/2302.12828 and https://github.com/AhmedImtiazPrio/splinecam
- https://arxiv.org/abs/2306.07212 and https://github.com/arturs-berzins/relu_edge_subdivision
- https://arxiv.org/abs/2403.00860
- https://arxiv.org/abs/2401.11188
- https://arxiv.org/abs/1711.02114
- https://arxiv.org/abs/1810.03370
- https://arxiv.org/abs/2310.12977
- https://arxiv.org/abs/2402.15555
- https://arxiv.org/abs/2412.18283
- https://arxiv.org/abs/2606.21687
- https://arxiv.org/abs/2509.15441
- https://arxiv.org/abs/2207.07696 and https://github.com/mmasden/canonicalpoly
- https://github.com/johnnyvjoyce/tropical-geometry-linear-regions
- https://github.com/95616ARG/SyReNN
- https://openreview.net/pdf?id=H1lyEVHeLB (Hanin and Rolnick 2019)
