# Study results

Every number here comes from `make study-report` on the runs of commit `f016939`, which holds the
[protocol](protocol.md) as it was before any run. The questions, settings and decision rules are
defined there; this page only reads the outcome.

## Verdicts

| # | Hypothesis | Supported | Evidence |
|---|---|---|---|
| H1 | At the published radius the estimator is accurate | yes | the largest upper end of the interval for U is 0.0000 |
| H2 | Its undercount grows with the radius | no | U at r = 1 is above U at r = 0.05, with disjoint intervals, at 3 of the 4 checkpoints, not all 4 |
| H3 | The undercount changes during training | yes | U at step 0 minus U at step 32, on the held-out half of the points: 0.003 [0.001, 0.006] |
| H4 | The phases are real | yes | descent, ascent and second descent are all present for C and for R |
| H5 | Counting output units matters | yes | the verdicts of E1 and E1⁺ differ on random points at r = 0.005 |
| H6 | The phases do not depend on the radius | yes | E1 on training points shows all three phases at r = 0.005, 0.05 and 0.5 |
| H7 | Cuts track regions | no | C and R move in the same direction in 35 of 39 steps (90%, below the 95% asked for); Kendall's τ_b 0.975 |
| H8 | R2 and R4 rarely differ, and mostly on narrow networks | yes | width at least 8: 26 of 1,049 checkpoints (2.5%); width at most 4: 359 of 840 (42.7%) |
| H9 | Where R2 ≠ R4, a layer is dead | yes | 409 of 409 merged pieces have a hidden layer with no active neuron in every region |
| H10 | The choice of definition does not change a trend | yes | R2 and R4 move in the same direction in 1,168 of 1,207 steps (96.8%) |
| H11 | Sampling misses more regions in higher dimension | yes | median share found with 10⁴ samples at width 16: 0.851, 0.570, 0.292 for n = 2, 3, 4 |

## What it says

**The estimator is exact where it was used.** At the published radius the hyperplane-cut count E1
equals the exact cut count C on every point and checkpoint of setting A, and E1 ≤ C is a theorem on
hidden layers. The undercount appears only at larger radii, and stays small: at most 0.007 at
r = 1 in two dimensions. It is not monotone in the radius at every checkpoint, so H2 fails.

**The three phases survive exact counting, on training points.** Descent, ascent and second
descent are present for E1, E1⁺, C and R on training points. On test points the ascent is
undecided for every measure, and on random points only the descent is clear. The phases are
therefore a statement about the neighbourhoods of the training data, not about the input space as
a whole.

![Exact regions near training, test and random points during training](figures/local-regions-light.svg#only-light)
![Exact regions near training, test and random points during training](figures/local-regions-dark.svg#only-dark)

**Cuts and regions mostly move together, but not closely enough for H7.** The curves of C and R
agree in direction in 35 of 39 steps. Their ranks agree almost perfectly (τ_b = 0.975), so the
disagreements are small steps near the turning points.

**Definitions differ on narrow networks, and the reason is always a dead layer.** R2 and R4 differ
in 42.7% of checkpoints of width at most 4 and in 2.5% of those of width at least 8. Every one of
the 409 pieces that merges several regions has, in each of its regions, a hidden layer with no
active neuron: the network is constant there, so neighbouring regions compute the same map. This
is the dead-plateau mechanism described in [phantom edges](../concepts/phantom-edges.md). R4 ≠ R6
in 12 of 1,889 checkpoints and R4 ≠ R5 in none; the chain R6 ≤ R5 ≤ R4 ≤ R2 never fails.

**Sampling misses regions fast as the dimension grows.** With 10⁵ uniform samples, the median
share of regions found at width 16 falls from 0.95 (n = 2) to 0.78 (n = 3) to 0.51 (n = 4).

![Share of regions found by uniform sampling](figures/sampling-light.svg#only-light)
![Share of regions found by uniform sampling](figures/sampling-dark.svg#only-dark)

## Local study

The MNIST networks reach training accuracy 1.000 and test accuracy 0.885 to 0.904 over the five
seeds. No count in settings A and B was stopped.

## Global study

270 networks, 1,890 checkpoints. One count, at n = 4 and width 16, went beyond the region limit and
is left out where its value would be needed.

## Deviations

None in the analysis. The runs were interrupted twice (the machine restarted, and later the
container service stopped) and resumed; resuming skips finished jobs, and every job is
deterministic, so an interrupted run gives the same files as an uninterrupted one.
