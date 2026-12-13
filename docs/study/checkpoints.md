# What checkpoints miss: protocol

Fixed before any run. Extension E2 of the [plan](../plan.md#11-extensions). Changes after the first
run are listed under *Deviations* at the end, with the reason.

## Question

Studies of linear regions during training count regions at checkpoints and compare the counts.
Between two checkpoints regions can appear and vanish again, or one can replace another while
the count stays the same. What share of the region changes along a training run does a study
sampling at the usual checkpoints never see?

## Why it can be answered exactly

An optimiser step replaces the weights `θ_s` by `θ_{s+1}`. The training path is taken to be the
polygonal line through the iterates, one straight segment per step; it is the only path the
optimiser defines without a further model. On a straight segment the regions change only at
isolated moments, and [`mangrove.kinetics`](../api/kinetics.md) finds all of them, with a proof
that none is missed. Filming every step therefore lists every change along the path.

**Definitions.** Regions are activation regions with interior (Definition 2) in the square
`[-1, 1]^2`, which the training inputs span. A *change* is one region born or one region dying
at an event; the total `C` sums them over all events of all steps. For checkpoints
`c_0 < c_1 < … < c_m`, the *visible* changes are `V = Σ_i |R(c_i) △ R(c_{i+1})|`, where `R(c)` is
the set of activation patterns at step `c` and `△` the symmetric difference. A pattern in the
difference was born or died between the two checkpoints, so `V ≤ C`. The **invisible share** is
`I = 1 − V / C`. A *transient* region is born and dies between two consecutive checkpoints.

## Networks

The study's two-input networks, trained exactly as there (seed, data, initialisation, full-batch
Adam, learning rate `10⁻²`, float32, 3,000 steps): two moons and two circles, depths 1 and 2,
seeds 0 to 4. Widths 2, 4 and 8. Width 16 is included only if a pilot (seed 100, both data sets,
depth 2) films its full run in under 2 hours; the pilot is not part of the results.

## Checkpoint schedules

| Schedule | Steps | Source |
|---|---|---|
| S1, primary | 0, then 8 per decade from 1 to 3,000 | The spacing of the grokking study replicated in the [protocol](protocol.md) |
| S2 | 0, 10, 30, 100, 300, 1,000, 3,000 | This study's global checkpoints |
| U10, U100, U1000 | Every 10, 100, 1,000 steps | Uniform spacing |

## Measures and analysis

Per network: `C`, `V` and `I` under each schedule, transients, and the share of `C` in steps 0
to 100. The unit of resampling is the network; intervals are 95% percentile intervals from a
cluster bootstrap with 2,000 resamples, of `I = 1 − ΣV / ΣC` pooled over networks.

| | Hypothesis | Decided by |
|---|---|---|
| K1 | Checkpoints miss changes | Under S1, the interval of `I` lies above 1% |
| K2 | Coarser spacing misses more | `I` under U10 < U100 < U1000, each pair with disjoint intervals |
| K3 | Most changes come early | The share of `C` in steps 0 to 100 has its interval above 50% |
| K4 | Width matters | `I` under S1 is larger at width 8 than at width 2 (disjoint intervals) |

**Stop rule (from the plan).** If the interval of `I` under S1 lies below 1%, E2 stops and that
is its result. If it contains 1%, the result is reported as undecided and E2 also stops.

## Limits and censoring

A network is censored if any of its steps is refused as a degenerate motion, or if a single step
exceeds the study's 15-minute safety limit or 20,000 regions. Censored networks are listed with
the reason and left out of the pooled measures; their share is reported.

## Checks that run with it

- `make films` passes first: films between the study's checkpoints agree with the enumerator at
  two random times in every interval between events.
- Consecutive films join: the regions at the end of step `s` are those at the start of step `s + 1`.
- At every checkpoint of S2, the film's regions equal the enumerator's, and their count equals the
  global study's count for the same network and step.

## Deviations

None yet.
