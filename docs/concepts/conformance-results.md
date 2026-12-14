# What happened when the tools met

Five programs that take ReLU networks apart were given the same 77 networks and marked against the exact answers. Five of the
networks are hand-made to be awkward, 54 have random weights, and 18 were trained. Each program was asked only for what it
claims to compute ([how the marking works](conformance.md)).

Every disagreement has an explanation. polypart, SplineCam, parx and the exact mode of TropicalNN.jl were right every time
they finished on an ordinary network. One program has two bugs, and both can be fixed in a few lines.

![Outcomes per tool](../research/conformance/report-light.svg#only-light)
![Outcomes per tool](../research/conformance/report-dark.svg#only-dark)

| Program | Networks | Agrees | Wrong, proven | Rounding | Ran out of time | Too awkward |
|---|---|---|---|---|---|---|
| polypart | 27 | 27 | 0 | 0 | 0 | 0 |
| SplineCam | 77 | 73 | 0 | 0 | 0 | 4 |
| parx | 77 | 71 | 0 | 0 | 3 | 3 |
| TropicalNN.jl, floating point | 77 | 71 | 0 | 1 | 5 | 0 |
| TropicalNN.jl, exact | 77 | 57 | 0 | 0 | 20 | 0 |
| canonicalpoly, as published | 77 | 45 | 13 | 5 | 9 | 5 |
| canonicalpoly, two bugs fixed | 77 | 58 | 0 | 5 | 9 | 5 |

Please do not read this as a league table. The programs answer different questions, on different parts of space, and "ran out
of time" means 300 seconds on one laptop.

## One at a time

**polypart** handles one hidden layer, so it sat 27 of the papers, and agreed cell by cell on all of them. It is exact too and
works in a different way, so this marks our own homework as much as its own.

**SplineCam** agreed on all 72 random and trained networks. The four misses are networks built to have several folds meeting at
one point, which random weights never do. On three of them it stops with an error. On the fourth, two cones touching at the
origin, it reports 16 regions where there are 6; ten of the 16 have no area.

**parx** takes any depth and any number of inputs, and agreed region for region on all 71 random and trained networks it
finished; the three it did not finish are the largest three-input networks, with 16,000 to 23,000 regions. It walks from region
to region by flipping one neuron at a time, so it cannot cross a fold that two neurons share. Three of the awkward networks are
made of such folds, and there it stops early: one region of six on the two cones, two of four where neurons are repeated.

**TropicalNN.jl** was never wrong. In floating point it missed one region out of 5,028 on one network, and that region is thinner than
the tolerance it declares. Its exact mode pays for being exact in time.

**canonicalpoly** finds corners, not regions. As published it reports corners that do not exist, on 13 networks. "Do not exist" is
meant literally: for each one, an exact linear program proves that no point of the plane or space has the signs it
claims. There are two causes. It solves systems of equations without checking that they have a solution, and
one bound in three dimensions says `n - k` where it needs `k`, which also makes it skip real corners. With both changed, all 13
become clean. The [details and the fix](https://github.com/azzs11/mangrove/tree/main/adapters/canonicalpoly) are in the
repository.

The five rounding cases are one corner each, either a hair out of place or so far away that single precision cannot
tell the two folds that make it from parallel ones.

## The small print

The networks, the exact answers and the programs' outputs belong to commit `241fc5a`. The marking was done by the code of commit
`30a2b7e`, on networks regenerated there and byte-identical to `241fc5a`'s. 65 of the TropicalNN.jl results were computed one
commit before `241fc5a` on a byte-identical set of networks, and copied. An earlier
version of the marking [accused canonicalpoly unfairly](conformance.md#when-it-was-our-fault); that is fixed here.

The [full report](../research/conformance/report.md) lists every disagreement, and
[`report.json`](../research/conformance/report.json) has all the marks. None of the authors has been asked for comment yet.
