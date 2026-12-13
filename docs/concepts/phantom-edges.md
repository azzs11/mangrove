# Phantom edges: where activation regions and linear regions part

Some borders on the map separate a country from itself. This page is about why, and how to prove it.

The region figure draws three kinds of line over the network's output:

- the **decision boundary** `f = 0`;
- **creases**, where neighbouring activation regions compute different affine maps, so the
  function bends;
- **phantom edges**, where the activation pattern changes but the affine map does not.

A phantom edge separates two regions that Definition 2 (proper activation regions) counts apart
and Definition 4 (open connected pieces) counts as one. Every gap between those two counts on
a plane domain is made of phantom edges, and the figure shows where they are. Other region
tools colour each region at random, which makes a crease and a phantom look the same.

## When an edge is a phantom

Let neuron `j` of layer `l` change sign across an edge, while every other neuron keeps its sign
(true on the relative interior of any edge; a second sign change there would make the point a
vertex). Write `z_j(x)` for `j`'s pre-activation, and `g_j` for its gain to the output: the
product of the weight matrices of layers `l+1, …` restricted to the neurons active on that edge.
Neuron `j` contributes `relu(z_j)`, which is `z_j` on one side and `0` on the other, so the two
output maps differ by exactly

    g_j · z_j(x).

Since `z_j` is not constant (it changes sign), **the edge is a phantom if and only if
`g_j = 0`**.

In a dense network with no zero weights, `j` feeds every neuron of layer `l+1`. Then `g_j = 0`
needs either an exact cancellation between paths, which generic weights rule out, or a later
layer whose neurons are all inactive. A fully inactive layer also makes the output constant.
So, generically:

> Phantom edges lie inside **dead plateaus**: regions where some later layer is entirely
> inactive and the network's output is constant.

The exceptions are exact cancellations. The test network in `tests/test_plot.py` has a zero
output weight and shows one: a phantom edge with no dead layer, and a non-constant output on one
side.

`mangrove.plot.regions.phantom_audit` checks every phantom edge of a figure against this
statement. It counts the sides where the output is flat, and the sides where a layer after the
flipping neuron is fully inactive. Exact cancellations show up as a shortfall in either count.
The tests run it on seeded random networks with three neurons per layer, which do have phantom
edges.

## Where it happens in trained networks

The region benchmark (`runs/benchmarks/regions-2026-12-11T100717+0000.json`, commit `a657fd8`)
counts every definition for 24 networks trained on two moons and two circles, on
`[-1, 1]^2`. Definitions 2 and 4 differ for three of them, all of width 4:

| Network | R2 | R4 |
|---|---|---|
| moons, depth 2, width 4 | 19 | 16 |
| circles, depth 2, width 4 | 35 | 27 |
| circles, depth 3, width 4 | 66 | 57 |

They agree for all 21 networks of width 8, 16 and 32. The mechanism above explains why: a layer
of four neurons can switch off entirely, and a layer of sixteen almost never does. In the
circles networks the plateau is the inside of the inner ring. The network is certain there, its
output is flat, and Definition 2 still counts several regions.

`make figures` draws these networks. It writes an explorer page beside each figure: hovering a
region highlights its whole Definition 4 piece, and the tooltip gives the region's activation
pattern and output map, so a plateau shows up as one piece made of several regions, with a
layer reading `0000`. It also writes the exact polygons, edges
and audit counts (`runs/figures/<commit>/`). The audit counts for the trained networks will be
quoted here from a run at a tagged commit.

## Why this matters for counting

Region counts are used as a measure of expressivity, and local-complexity estimators count
activation regions near data. Structure inside a dead plateau adds to those counts while the
function does nothing there. This gives one concrete mechanism for the definitions to separate
during training, which the survey identifies as unmeasured. It also suggests that the gap is driven
by the width of the narrowest layer, which is consistent with Wang's observation (IJCAI 2022)
that the two counts are closer when layer widths are similar: Wang fixed the total number of
neurons, and at a fixed total, similar widths make the narrowest layer as wide as possible. This
is a hypothesis. The study in P4 measures the gap across width, depth and training time.
