# Study protocol

Written before any study run, so that the analysis cannot be fitted to the results. Every result
names the commit that contains this file. Anything done differently is listed in the
[results](results.md) under "Deviations". Scope: [decision 003](../decisions/003-scope.md).

## Questions

1. **Estimator audit.** How far is the hyperplane-cut local complexity of Humayun, Balestriero and
   Baraniuk ([2402.15555](https://arxiv.org/abs/2402.15555)) from the quantity it approximates,
   and does the error change during training?
2. **Re-test.** Do the three phases reported for it (descent, ascent, second descent) hold for the
   exact quantities, in the original MNIST setting?
3. **Definition sensitivity.** On trained networks, when do the definitions of "linear region"
   give different counts, and do they ever give different conclusions?
4. **Sampling.** How many regions does uniform sampling of activation patterns miss?

## Quantities

In the cross-polytope `V = conv{x ± r d_p : p ≤ P}` around a point `x`, with one random orthonormal
frame `d` shared by all points (as in the authors' code):

| Symbol | Meaning | Arithmetic |
|---|---|---|
| E1 | Hidden neurons whose pre-activation differs in sign between vertices of `V` | float64, as published |
| E1⁺ | E1 plus the same count on the 10 output units. This is what the authors' code plots | float64 |
| C | Hidden neurons active on one full-dimensional part of `V` and inactive on another: the quantity E1 approximates | exact |
| R | Activation regions (Definition 2) meeting the interior of `V` | exact |

On hidden layers E1 ≤ C always, with equality on the first layer. The proof is in
`mangrove.study.local_complexity`. The audit therefore measures a one-sided error, the
**undercount** `U = 1 - ΣE1 / ΣC`, with sums over points, and U = 0 where nothing is cut.

On a box `[-1, 1]^n`: R2, R4, R5, R6 (exact, decision 003, 3.4) and E2, the number of distinct
patterns among `N` uniform points.

## Local study (questions 1 and 2)

**Network and training.** Four linear layers (three hidden) of width 200, ReLU, 784 inputs in
`[0, 1]`, 1,000 MNIST training images, batch size 200, weight decay 0.01, 10⁵ steps: from the
paper. The paper does not give the loss, learning rate, input scaling or random-point
distribution. These come from the authors' code at `74d36ce`: mean squared error on one-hot targets,
AdamW, learning rate 10⁻³, float64, pixels divided by 255, uniform random points in
`[0, 1]^784`. The paper says Adam and the code says AdamW; the code is followed. The code's default
activation is GeLU and its default radii are 0.05 to 5; the paper's ReLU and 0.005 are followed.

**Seeds** 0 to 4. A seed fixes the training images, initialisation, batch order, frame and points.
**Checkpoints:** step 0, then 8 per decade from 1 to 10⁵.

| Setting | P | r | Points per seed | Checkpoints | Measures |
|---|---|---|---|---|---|
| A, as published | 25 | 0.005 | 200 training, 200 test, 200 random | all | E1, E1⁺, C, R |
| B, wide plane | 2 | 0.5 | 40 training | all | E1, E1⁺, C, R |
| C, error map | 2, 8, 25 | 2: 0.05, 0.1, 0.2, 0.5, 1; 8: 0.05, 0.1; 25: 0.05 | 40 training | 0, 10³, 10⁴, 10⁵ | E1, C, R |
| D, radius check | 25 | 0.005, 0.05, 0.5 | 1,000 training, 1,000 test, 1,000 random | all | E1, E1⁺ |

## Global study (questions 3 and 4)

Two moons and two circles (n = 2), the top three principal components of 1,000 MNIST images with
the parity of the digit as label (n = 3, components fitted on those images), and banknote
authentication (n = 4). Inputs scaled so the training split spans `[-1, 1]^n`. Widths 2, 4, 8, 16, and
32 for n = 2; depths 1, 2, 3 (hidden layers); seeds 0 to 4; full-batch Adam, learning rate 10⁻²,
3,000 steps; checkpoints 0, 10, 30, 100, 300, 1,000, 3,000. E2 uses `N` = 10², 10³, 10⁴, 10⁵.

## Limits and censoring

An enumeration stops at 4,096 regions (local) or 20,000 (global). These limits count regions, not
seconds, so they do not depend on the machine. A 15-minute limit per count exists as a safety net,
and any count it stops is reported separately.

Stopped counts belong to the most complex networks and points, so leaving them out would bias a mean
downwards. A mean of C or R is therefore reported only where at most 5% of its counts were stopped,
together with that share. Otherwise the cell is reported as "beyond the limit".

## Analysis

Intervals are 95% percentile bootstrap intervals with 2,000 resamples, resampling seeds first and
points within seeds second. With five seeds such intervals tend to be too narrow, so a verdict
whose interval ends close to 0 is weak evidence.

**Phases.** Turning points picked from a noisy curve look like turning points even when there are
none. Points are therefore split by index parity. On the even half, averaged over seeds,
`t_a` is the step of the minimum over steps 1 to 3,162 and `t_b` the step of the maximum from `t_a`
on. On the odd half, the three contrasts `m(0) - m(t_a)`, `m(t_b) - m(t_a)` and `m(t_b) - m(10⁵)`
are estimated. A phase is **present** if its interval lies above 0, and **reversed** or
**undecided** if it lies below or contains 0. This is done separately for each measure and point
set. Both halves come from the same five networks, so the split removes the selection effect of the
points but not that of the seeds.

**H11 and stopped counts.** The median is taken over the finished counts. The stopped ones have the
most regions, where sampling finds the smallest share, so leaving them out works against H11. Their
number is reported.

| # | Hypothesis | Supported if |
|---|---|---|
| H1 | At the published radius the estimator is accurate | Setting A: U over training points is below 1% at every checkpoint (upper end of the interval) |
| H2 | Its undercount grows with the radius | Setting C, P = 2: U at r = 1 exceeds U at r = 0.05 at each of the four checkpoints (intervals disjoint) |
| H3 | The undercount changes during training | Setting B: with the checkpoints of smallest and largest U picked on the even half of the points, the difference of their U on the odd half has an interval above 0 |
| H4 | The phases are real | Setting A, training points: all three phases are present for C and for R |
| H5 | Counting output units matters | Setting D: some phase verdict differs between E1 and E1⁺ |
| H6 | The phases do not depend on the radius | Setting D: the three verdicts for E1 on training points are the same at all three radii |
| H7 | Cuts track regions | Setting A: the seed-averaged curves of C and R change in the same direction in at least 95% of steps between checkpoints |
| H8 | R2 and R4 rarely differ, and differ mostly on narrow networks | R2 ≠ R4 in under 10% of networks with smallest width at least 8, and in a larger share of those with width at most 4 |
| H9 | Where R2 ≠ R4, a layer is dead | Every Definition 4 piece made of several regions has, in each of them, a hidden layer with no active neuron |
| H10 | The choice of definition does not change a trend | R2 and R4 change in the same direction in at least 95% of steps between checkpoints |
| H11 | Sampling misses more regions in higher dimension | The median of E2/R2 at N = 10⁴ falls from n = 2 to 3 to 4, at width 16 |

A hypothesis that is not supported is reported as such. No further tests are added to this table
after the runs; anything else in the results is labelled exploratory.

## What was known beforehand

Pilot runs with seed 100, used for nothing else, set the sizes and limits above. They were seen before this
protocol was written, so they are part of what it was based on:

- With 200 training points at r = 0.005 and P = 25, E1 averaged 0.49 at step 0, 0.29 at step 100,
  0.54 at step 1,000, 0.22 at step 5,000 and 0.08 at step 20,000. H4 was written knowing this.
- The output units contributed about as much as a hidden layer at steps 1,000 and 5,000. H5 was
  written knowing this.
- On the few points counted exactly, E1 = C everywhere at r ≤ 0.1. The only undercounts seen were at
  P = 2 (13 against 14 at r = 0.2, 28 against 30 at r = 0.5).
- At P = 25 and r ≥ 0.2 most counts passed the time limit.
- In 36 pilot networks on banknote and MNIST components, R2 and R4 differed in three.
- The region figures of three narrow networks suggested H8 and H9
  ([phantom edges](../concepts/phantom-edges.md)).

These numbers come from uncommitted pilot scripts. They are here for disclosure and are not results.
