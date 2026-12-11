# 000: What Mangrove contributes

Status: accepted (2026-12-11)
Date: 2026-12-11

## Context

The evidence for this record, with citations and notes on how each source was read, is in
[`docs/research/prior-art.md`](../research/prior-art.md).

Mangrove started from the premise that no usable software takes a trained PyTorch ReLU network to
its exact linear-region or tropical structure. A prior-art check on 2026-12-11 shows that premise no
longer holds. Several exact tools exist, and the planned empirical study (region counts over training) has
also been done several times.

### Exact tools that already exist

| Tool | What it computes | Backend | Status (checked 2026-12-11) |
|---|---|---|---|
| TropicalNN.jl (Lezeau, Walker, Cao, Bhatia, Monod; arXiv 2405.20174) | ReLU MLP to tropical Puiseux rational map; exact linear-region count; monomial count; Hoffman constants | Julia, OSCAR | MIT, last push 2026-08 |
| SplineCam (Humayun, Balestriero, Balakrishnan, Baraniuk; CVPR 2023, arXiv 2302.12828) | Exact region partition and decision boundary on 2D input slices | Python, PyTorch | MIT, last push 2025-02 |
| AffineLens (Qi, Wei et al.; arXiv 2605.06218, under review) | Enumeration of activation-pattern cells, including conv, batch norm and residual layers | Python, floating-point LP (SciPy) | No code link in the paper; repo yui-wy/AffineLens, last push 2026-11, licence unchecked |
| Edge subdivision (Berzins, arXiv 2306.07212), parallel enumeration (Drammis et al., arXiv 2403.00860), Balestriero and LeCun (arXiv 2401.11188), Wang (IJCAI 2022), canonical polyhedral complex (Masden, arXiv 2207.07696) | Activation regions or the full polyhedral complex; Wang also merges into linear regions | Floating point; several assume generic weights | Research code; canonicalpoly is GPL-3.0 |
| Joyce and Verschelde (arXiv 2509.15441) | Exact region boundaries for networks with skip connections | Research code | Last push 2024-12 |
| parx | Activation patterns plus half-space representations | Python | MIT, last push 2026-10 |
| SyReNN (Sotoudeh, Thakur) | Exact regions on 1D and 2D input domains | Python, C++ | MIT, last push 2023-03 |
| Serra, Tjandraatmadja, Ramalingam (ICML 2018, arXiv 1711.02114) | Exact count by mixed-integer linear programming | MILP | Paper method |

### Empirical studies that already exist

- Region counts and training dynamics: Hanin and Rolnick ("Complexity of Linear Regions in Deep
  Networks", arXiv 1901.09021); "Training Dynamics of Deep Network Linear Regions" (arXiv 2310.12977);
  Humayun, Balestriero, Baraniuk, "Deep Networks Always Grok and Here is Why" (ICML 2024,
  arXiv 2402.15555).
- Region usage against task complexity: Qi et al., "Expressivity Saturation" (arXiv 2606.21687, 2026).
- Region counts and implicit bias: arXiv 2505.11370 (2025).
- Theory of local complexity: arXiv 2412.18283.

So the first study idea ("how tropical complexity evolves over training") would repeat known work, and
"the first usable bridge" is not available as a claim.

### What is still open

1. **Most published claims rest on approximate measures, and nobody has measured how wrong those
   measures are.** The grokking work uses a "local complexity" estimator (a count of hyperplane
   cuts near the data). Its authors check that estimator against exact SplineCam counts on 2D slices
   only. Serra et al. (arXiv 1810.03370) estimate counts probabilistically. Hanin and Rolnick count
   along lines and on 2D planes. Stargalla et al. (arXiv 2505.16716) prove that approximating the
   count is hard in general (no FPRAS unless NP = RP). That makes it an open empirical question how
   much the estimators used in practice are biased, and whether that bias changes during training.
   If the bias changes, it can create or hide a "phase" in a published curve.
2. **"Number of linear regions" has several non-equivalent definitions.** Stargalla et al. list six.
   Examples are activation regions versus regions of the function after merging neighbouring pieces
   with the same affine map, convex versus connected pieces, and the tropical monomial count of
   Lezeau et al. Each paper picks one. As far as this search found, no study shows whether trends
   reported under one definition survive under another.
3. **There are many exact tools but no shared check that they agree.** They differ in their region
   definitions, arithmetic (floating-point LP versus exact rational), domain handling (bounded box,
   2D slice, whole space) and supported layers. Nobody has run them on the same networks and
   reported where and why they disagree.

Results of reading the sources more closely (see `docs/research/prior-art.md`):

- Gap 1 holds. The grokking estimator was validated only by eye, on one MNIST MLP, against
  SplineCam counts taken on 2D planes, while the estimator itself uses 25-dimensional
  neighbourhoods. No error metric is reported. Patel and Montúfar's estimator is also compared
  with exact regions by eye only. The nearest precedent, Balestriero and LeCun, measures how many
  regions uniform sampling misses, but only on random single-layer networks.
- Gap 2 holds, with one partial precedent. Wang (IJCAI 2022) reported activation-region and
  linear-region counts side by side, but only on random networks. Stargalla et al. are theory only
  and list trained networks as an open direction.
- Gap 3 holds, and is wider than it first looked. Of the eleven exact tools and methods read, none
  cross-checks its region counts against another tool. Every one either uses floating-point
  arithmetic or assumes generic weights, so no fully exact-arithmetic reference exists. AffineLens's
  own future work asks for "standardized metrics on a shared A0".
- Several sources were only partly read. Their skimmed claims are marked in the survey and must be
  rechecked before going public.

## Options

| # | Angle | One-line pitch |
|---|---|---|
| A | Original scope: a bridge tool plus a training-dynamics study | "PyTorch to exact tropical structure, then watch it during training" |
| B | Estimator audit | "Use exact counts as ground truth to measure how wrong the approximate measures are, then re-test published claims at a scale where exact counting is possible" |
| C | Definition sensitivity | "Compute every common definition on the same networks and show when conclusions flip" |
| D | Cross-tool conformance suite | "Run every exact tool on the same seeded networks through one adapter interface, and report disagreements and their causes" |
| E | Tropical-only objects over training | "Track Newton-polytope vertices, zonotope generator cancellation and the tropical decision hypersurface during training" |

## Comparison

| Criterion | A | B | C | D | E |
|---|---|---|---|---|---|
| Novel against the prior art above | Low | High | Medium to high | High | Medium |
| Useful to other researchers | Low (tools exist) | High (tells them whether to trust their curves) | High | High (finds bugs, unifies tools) | Medium (niche) |
| Advanced maths on show | High | Medium to high | High (exact definitions, polyhedral merging) | Medium | High |
| Needs an exact, trusted core | Yes | Yes (the oracle) | Yes | Yes (as reference) | Yes |
| Feasible part-time in about 9 months on small networks | Yes | Yes | Yes | Yes, with effort spread over adapters | Yes |
| Risk of being scooped | Already scooped | Medium | Medium | Low to medium | Medium |
| Fits a short paper (JOSS, TMLR, workshop) | Weak | Strong | Strong | Strong for JOSS | Medium |

## Recommendation

Combine **B, C and D** into one contribution, with the tropical maths as the exact core. Working
title: **Mangrove: exact ground truth for neural-network region complexity.**

1. **Exact oracle (the core).** Python computes regions of a trained ReLU network on a bounded
   input box, under several named definitions (Stargalla et al.'s Defs. 1, 2, 4, 5 and 6, plus
   bounds for Def. 3). Arithmetic is exact rational end to end, including the LP and polytope steps,
   so this would be the only implementation in the table above with no floating-point step. The tropical layer
   (monomial count, Newton polytope, dual subdivision) is one definition family among them.
   This replaces "yet another exact tool" with "the reference the other tools are checked against".
2. **Conformance (D).** One adapter interface, with adapters for TropicalNN.jl, SplineCam, AffineLens,
   parx, SyReNN and an MILP counter. One command runs all of them on a seeded set of networks.
   Every disagreement is classified as definitional, numerical (floating-point), domain handling,
   or a real bug, and bugs get reported upstream.
3. **Definition sensitivity (C).** Every definition is computed on the same networks across a
   width, depth and training-time sweep. Report where rankings and trends agree and where they flip.
4. **Estimator audit (B).** Error curves for the approximate measures people actually use (local
   complexity or hyperplane cuts, line-probe counts, sampled activation patterns, the Serra
   estimator) against the exact oracle, across training. Then re-run at least one published
   qualitative claim (the region-migration "phase" before grokking is the lead candidate) at a
   small scale where exact counts are possible, and report whether it holds.

Why this is a step beyond what exists: the existing tools each answer "how many regions does this
network have?" in their own way. Mangrove would answer "can you trust that number, which number
do you mean, and does your conclusion depend on it?" Those questions only an exact,
multi-definition oracle can answer. It also gives every existing tool and estimator a common test
bed instead of competing with them.

The drop order changes to: estimator coverage beyond two estimators, then adapters beyond three
tools, then 3D visualisation. **Never drop:** the exact oracle, at least two definitions, the
conformance run on at least three tools, and one re-tested published claim.

## Consequences

- The empirical question in [`plan.md`](../plan.md) is replaced by B, C and D. The original
  training-time study survives as the sweep that B and C run over.
- Scope grows mainly in adapters, since each external tool brings its own environment. This is a
  strong reason for the containerised setup in decision record 001.
- Decision record 002 (scope) must choose the definitions, the bounded domain, and which estimators
  and published claim to test.
- The headline result can be negative ("the estimator is fine"). It is still publishable and still
  useful, because it is the first measurement.

## Open checks (before any claim reaches the README)

- Done on 2026-12-11: twelve sources read (two in full, the rest partly). None does B, C or D.
  Details and reading coverage are in `docs/research/prior-art.md`.
- Still to do: reread the skimmed sections marked (s) in the survey; read the SyReNN papers and parx.
- Confirm the licences of every tool before writing adapters (seen so far: MIT for TropicalNN.jl,
  SplineCam, parx, SyReNN and the Joyce–Verschelde notebooks; GPL-3.0 for canonicalpoly, so call it as
  a separate program and never vendor it; MIT for AffineLens; no licence for Berzins's code, so it is
  excluded unless that changes).
- Recheck the project name. On PyPI, `mangrove` and `polytropos` are taken; `zonobound` and
  `mangrove-tropical` were free on 2026-12-11.

## Sources

- TropicalNN.jl: https://github.com/Paul-Lez/TropicalNN.jl, paper https://arxiv.org/abs/2405.20174
- SplineCam: https://github.com/AhmedImtiazPrio/splinecam, https://arxiv.org/abs/2302.12828
- AffineLens: https://arxiv.org/abs/2605.06218, https://github.com/yui-wy/AffineLens
- Joyce and Verschelde: https://arxiv.org/abs/2509.15441
- parx: https://github.com/Johanmkr/parx
- SyReNN: https://github.com/95616ARG/SyReNN
- Serra et al. 2018 (exact, MILP): https://arxiv.org/abs/1711.02114
- Serra and Ramalingam (approximate counting): https://arxiv.org/abs/1810.03370
- Hanin and Rolnick: https://arxiv.org/abs/1901.09021
- Training dynamics of linear regions: https://arxiv.org/abs/2310.12977
- Deep Networks Always Grok: https://arxiv.org/abs/2402.15555
- Local complexity theory: https://arxiv.org/abs/2412.18283
- Expressivity Saturation: https://arxiv.org/abs/2606.21687
- Region counts and implicit bias: https://arxiv.org/abs/2505.11370
- Counting complexity, six definitions: https://arxiv.org/abs/2505.16716
- Zhang, Naitzat, Lim: https://arxiv.org/abs/1805.07091
- Brandenburg, Loho, Montúfar: https://arxiv.org/abs/2403.11871
