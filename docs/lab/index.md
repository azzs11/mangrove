# The lab

Train a small network and watch its exact regions form. Everything runs on this page; nothing is uploaded.

<div class="mg-lab"></div>

## What you are looking at

The network takes a point in the square and returns a number: red if positive, blue if negative. The dots are
the training data.

- **Cells.** A neuron is either on or off at each point. Within a cell that choice is fixed, so the network is
  a single formula `a x₁ + b x₂ + c`. Point at a cell to read it.
- **Crease.** Crossing it switches a neuron and changes the formula. The function bends here.
- **Phantom edge.** Crossing it switches a neuron and changes nothing. A later layer is usually off
  altogether, so nobody is listening to that neuron.
- **Decision boundary.** The output is zero, and the predicted class flips.

**Activation regions** counts the cells (Definition 2). **Pieces of the function** counts them after joining
cells across phantom edges (Definition 4). When the two differ, "the number of linear regions" depends on
who is counting. [How the counting works](../concepts/regions.md).

## Things to try

1. **See it from the side.** *3D view* lifts every region to the height of the output. Drag to turn it.
2. **Make the definitions disagree.** Choose circles, two hidden layers and three or four neurons per layer,
   then press *New network* a few times. Phantom edges tend to appear where the network is sure and its output is flat.
3. **Make them agree.** Set eight neurons per layer. A whole layer of eight switches off less often, so phantom edges are rarer.
4. **Round the weights.** Pause, then drag *Weight precision* to the left. The picture is always exact for
   the rounded network, so you can see when rounding starts to move the boundary and when it removes regions.
5. **Share or keep it.** *Copy link* stores the settings and seed; the same link trains the same network in the
   same browser. *Save network* downloads a file that Python reads without rounding:

```python
from pathlib import Path

from mangrove.io import load
from mangrove.regions import Domain, count_regions

net, _ = load(Path("network.json"))
print(count_regions(net, Domain.box(2)))
```

## Is it really exact?

Training uses ordinary floating point. For the geometry, each weight is rounded to a multiple of `1/2^k`, with
`k` set by the slider, and **that** network is analysed with integers only. Its regions and counts carry no
rounding error. Only the pixels are rounded.

The page has its own implementation, so it is checked against the Python one: 48 networks trained by this code,
on four datasets and three precisions, give the same counts under Definitions 2, 4 and 6
(`tests/test_lab.py`, `tests/lab.test.mjs`).
