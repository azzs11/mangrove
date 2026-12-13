# Anatomy of rounding: survey and protocol

Fixed before any run. Extension E3 of the [plan](../plan.md#11-extensions). Changes after the first
run are listed under *Deviations*, with the reason.

## Question

Rounding a network's weights to `b` bits changes its answers somewhere. Where, and how much? For
a network with two inputs both can be answered exactly: the regions that appear and vanish while
the weights move from their trained values to the rounded ones, and the exact area of the set of
inputs on which the two networks classify differently.

## What is known

Read as abstracts and summaries on 2026-12-13 unless marked otherwise.

- **Checking two networks against each other.** ReluDiff (Paulsen et al., arXiv 2001.03662) and
  NeuroDiff (arXiv 2009.09943) bound the difference of two networks with the same architecture,
  with quantisation as a main use. QEBVerif (Zhang, Song, Sun; arXiv 2212.02781) decides whether
  the quantisation error stays below a bound on an input region, soundly and completely, by
  reachability and MILP. Teuber et al. (arXiv 2112.06582) show that ε-equivalence is coNP-complete
  and enumerate paths of both networks together. All of these answer yes or no, or give a bound,
  for one region of inputs. None measures how large the set of disagreement is.
- **Flips.** Dutta et al. (NeurIPS 2024, arXiv 2407.09141) show that compressed language models
  keep their accuracy within 1% while many individual answers change, and propose the share of
  changed answers ("flips") as a metric. Flips are counted on a test set, so they are a sample of
  the disagreement set under the data distribution.
- **Exact geometry.** ExactLine (Sotoudeh and Thakur, arXiv 1908.06214) finds decision boundaries
  exactly on line segments. Baharlouei et al. (arXiv 2611.34085) integrate one-hidden-layer
  networks exactly by clipping the domain along the neurons' hyperplanes. Neither compares two
  networks.
- **How networks are rounded.** Uniform symmetric quantisation with round-to-nearest and one scale
  per output channel is the usual baseline of post-training quantisation (Nagel et al., *A White
  Paper on Neural Network Quantization*, arXiv 2106.08295; Jacob et al., arXiv 1712.05877). Biases
  are kept at 32-bit precision there.

**Gap.** No work found measures the exact size of the disagreement set of a network and its
rounded copy, or lists the region changes along the way. Three searches found none; that is
weak evidence of absence, not proof.

## Why it can be answered exactly

**Rounding is a motion.** The rounded weights `Q(θ)` differ from `θ` by a fixed vector, so the
straight path `(1 − t) θ + t Q(θ)` is a film like any other, and
[`mangrove.kinetics`](../api/kinetics.md) lists every region change on it with a proof that none
is missed.

**Disagreement is a union of polygons.** Put both networks side by side as one network with both
sets of hidden neurons, block-diagonal deeper layers and two outputs. Its activation regions are
the common refinement of the two networks' regions, and on each of them both outputs `f` and
`f_Q` are affine. Inside such a region `{f > 0, f_Q ≤ 0}` and `{f ≤ 0, f_Q > 0}` are convex
polygons, and their areas follow exactly from the shoelace formula. Rounded weights are rationals
(an integer times a float32 scale, which is a rational), so the area is an exact rational number.

## Networks and rounding

The global study's two-input networks after 3,000 steps: two moons and two circles, widths 2, 4,
8, 16 and 32, depths 1 to 3, seeds 0 to 4 (150 networks). The domain is `[-1, 1]^2`, the box the
training inputs span, with area 4.

Weights are rounded per output channel, symmetrically, to nearest: with `s = max_j |w_ij| /
(2^{b−1} − 1)` for row `i`, each `w_ij` becomes `s · round(w_ij / s)`, ties to even, and `s` is
rounded to float32 first. Biases are kept. `b` = 8, 6, 4, 3 and 2.

## Measures

For each network and `b`:

- `A`: the exact area of disagreement in `[-1, 1]^2`, and `a = A / 4`, its share of the box;
- `F`: flips, the share of the network's test points (the study's split) classified differently;
- the region changes along the rounding motion (births plus deaths), and the region counts of
  both networks (Definition 2).

## Analysis

The unit of resampling is the network; intervals are 95% percentile intervals from a cluster
bootstrap with 2,000 resamples.

| | Hypothesis | Decided by |
|---|---|---|
| R1 | More bits, less disagreement | For each step 2→3, 3→4, 4→6, 6→8, the mean of `a` falls (interval of the paired difference below 0) |
| R2 | Disagreement halves with each bit | On networks with `a > 0` at every `b` from 3 to 8, the least-squares slope of the mean of `log₂ a` over networks against `b` has an interval that contains −1 |
| R3 | Test sets misjudge the damage | The interval of mean `F` / mean `a` at `b` = 4 excludes 1 (two-sided: data may sit nearer or further from where rounding acts) |
| R4 | Rounding moves regions even when answers survive | At `b` = 8, more than half of the networks with `A = 0` have at least one region change along the motion (interval of the share above 1/2) |

## Limits and censoring

As in the global study: 20,000 regions for either network or the side-by-side one, and 15 minutes
per enumeration or film. A degenerate motion or a limit censors that network at that `b`; censored
pairs are listed with the reason, and their share is reported.

## Checks that run with it

- **Hand-worked areas.** One neuron, `f = x₁ − c`, rounded to `x₁ − c'`: the disagreement is a strip
  of area `2 |c − c'|`. A tilted line and its rounded copy that cross inside the box: two
  triangles with areas worked out by hand.
- **A second method.** For every network at `b` = 4, 10⁵ uniform random rational points are
  classified by both networks in exact arithmetic. The exact share `a` must lie within the 99.9%
  Clopper–Pearson interval of the sampled share. With 150 networks, about 0.15 misses are expected
  by chance; more than 2 counts as a failure.
- **Changes that should change nothing.** Swapping the two networks leaves `A` unchanged;
  reordering hidden neurons leaves `A` and the region changes unchanged; `Q(θ) = θ` gives `A = 0`
  and no event.
- The side-by-side network has at least as many regions as either network alone.

## Deviations

None yet.
