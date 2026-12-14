# Certificates

“Trust me, I counted them” is not a proof. So Mangrove can write a certificate that a separate program of about 150 lines
checks, using nothing but Python's own fractions.

```python
import json
from pathlib import Path

from mangrove.certificate import certify_count
from mangrove.io import load

net, _ = load(Path("network.json"))
Path("certificate.json").write_text(json.dumps(certify_count(net)))
```

```sh
python checker/check_count.py network.json certificate.json
```

## Why it is a proof

Walk through the neurons in order. At each step you are in a cell where all earlier neurons have a fixed state, so the
next neuron's input `z` is an affine function there. There are three cases.

**It changes sign in the cell.** Follow both sides.

**It does not.** One side is claimed to be empty, and that needs a reason. Say `z ≤ 0` is claimed, and the cell is given
by inequalities `g_i(x) ≥ 0`. The certificate lists numbers `λ_i ≥ 0` such that

    z + Σ λ_i g_i = c,   a constant with c ≤ 0.

Since every `λ_i g_i` is at least 0 in the cell, `z ≤ c ≤ 0` there. Checking this is only addition and
multiplication. Farkas' lemma says that such numbers always exist when the claim is true.

**No neurons are left.** The cell is a region, and the certificate gives a point strictly inside it.

Every region with an interior follows its own signs down this tree and is never turned away, because each closed
branch is proved empty. Two leaves differ in some neuron, so no region is counted twice. The number of leaves is
therefore exactly the number of activation regions (Definition 2).

A wrong certificate cannot pass by accident: leave out a region and some branch needs a proof that does not exist.
The tests alter certificates in each of these ways and require a rejection.

## Certified maxima

The same tree proves the largest value of the output on a box `∏ [lower_k, upper_k]`. That number answers every
question of the form "is `f ≤ t` on the box?" at once: yes exactly when the maximum `M` is at most `t`. A verifier
that says *holds* can be checked against it, which is what [the verifier exam](../study/verifiers.md) needs.

```py
from mangrove.certificate import certify_maximum

certificate = certify_maximum(net, lower, upper)  # lists of Fractions
```

```sh
python checker/check_maximum.py network.json certificate.json
```

Two things are proved.

**Nothing is larger.** On each leaf the output is affine, `f(x) = ⟨a, x⟩ + b`. The leaf carries numbers `λ_i ≥ 0`
with `(f − M) + Σ λ_i g_i` a constant at most 0, so `f ≤ M` on the leaf, by the same argument as above. The leaves
cover the box: a split keeps both closed halves, and a branch left out has no interior, so its points are limits of
points in the leaves, where `f ≤ M` already holds, and `f` is continuous.

**`M` is reached.** The certificate names a point of the box, and the checker evaluates the network there in exact
arithmetic and finds `M`.

**Several outputs.** Verification properties are rarely about one output. ACAS Xu's property 3, for instance, is
violated where output 0 is at most each of the others. Such an unsafe set is a list of conditions `h_j(y) ≥ 0`, each
linear in the outputs, and it meets the box exactly when the largest value of `min_j h_j(f(x))` is at least 0. Pass
the rows `(c_j, d_j)` of `h_j(y) = ⟨c_j, y⟩ + d_j` as `objective`. On a leaf the certificate then carries weights
`μ_j ≥ 0` summing to 1, and the bound is shown for `Σ μ_j h_j`, which is never below `min_j h_j`. The weights are the
dual of the linear program `max t` subject to `t ≤ h_j(x)`, so they exist whenever the bound is true.

**Large boxes.** `certify_maximum_grid` cuts each axis into equal pieces and certifies every sub-box on its own, in
parallel. The checker confirms that the cuts start and end at the box's faces and increase, and that the parts are
exactly the grid's cells; the closed cells then cover the box, so the largest of the parts' maxima is the maximum on
the box. A region that crosses a cut is examined once in each cell it meets, which costs time but not correctness.

## Certified maxima without visiting every region

A tree has a leaf for every region, and a network with a few layers of 50 neurons has far too many. But most of a box is
nowhere near the maximum, and to dismiss a part of it a rough upper bound is enough.

```py
from mangrove.search import prove_at_most, search_maximum

search_maximum(net, lower, upper)  # the exact maximum, the same number as before
prove_at_most(net, lower, upper, at_most)  # only "f ≤ at_most on the box", usually much cheaper
```

```sh
python checker/check_search.py network.json certificate.json
```

The box is cut in two, again and again. Each part ends in one of two ways: it is small enough for a tree like the one
above, or its upper bound is already at most `M`. The certificate only says *which*. It contains no bounds: the checker
works them out itself, so there is nothing to believe.

**The bound.** Follow a neuron's input back to the box, layer by layer. Where a neuron is certainly on or off, its `relu`
is a linear function already. Where it is undecided, with input `z` between `l < 0` and `u > 0`, replace `relu(z)` by its chord
`u (z − l) / (u − l)`, which lies above it, or by `0` or `z`, which lie below it, depending on the sign in front. What is left is
a linear function on the box, and its largest value is at a corner. Verifiers have used this bound for years
([CROWN](https://arxiv.org/abs/1811.00866), DeepPoly); they compute it in floating point.

**Why it is exact enough to be a proof.** The checker uses whole numbers over `2^64`. Every coefficient it rounds
multiplies something that is never negative: the output of a `relu`, or a coordinate that runs from 0 to 1 across the part.
Rounding such a coefficient *up* can only make an upper bound larger. A larger upper bound is still an upper bound, so
rounding may cost a few more cuts but can never prove something false. The chord is safe for the same reason: any
steeper line through `(l, 0)` is above `relu` as well.

**What it buys.** Time to the exact maximum on a box of side 0.4 around a test point, for banknote classifiers with four
inputs and two or three hidden layers. "Over 120" means that visiting every region was stopped after 120 seconds.

| Hidden layers | Regions in the box | Visiting every region | Search | Checking the proof |
|---|---|---|---|---|
| 2 × 16 | 120 | 1.1 s | 0.03 s | 0.01 s |
| 2 × 32 | 879 | 18.9 s | 0.1 s | 0.03 s |
| 2 × 128 | not known | over 120 s | 1.0 s | 0.5 s |
| 3 × 32 | 555 | 33.1 s | 0.3 s | 0.2 s |
| 3 × 128 | not known | over 120 s | 5.8 s | 4.3 s |

Where both finish they give the same fraction. The same benchmark proves property 3 of the aircraft collision-avoidance network
[ACAS Xu](https://arxiv.org/abs/1702.01135) 1_1, with five inputs and six layers of 50, on its whole box: `min_j (y_j − y_0) ≤
−1/1000` takes 122 seconds to prove and 91 to check, with a certificate of 62 kB. (`make bench-search` at `de4604d`, one
process on a laptop that was also busy with something else.)

**Where floating point is used.** To choose where to cut and what to look at first. Choosing badly wastes time.

## What it does not cover

The count of *pieces* (Definition 4) also depends on which regions touch, and is not certified. The checker also cannot
know whether the network file is the network you meant.
