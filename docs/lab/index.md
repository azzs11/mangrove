# The lab

Train a small network and watch the coastline argue with itself. It all happens on this page. Nothing is uploaded, mostly
because there is nowhere to upload it to.

<div class="mg-lab"></div>

## Reading the chart

The network takes a point in the square and gives back a number. Positive is land, negative is sea. Crosses are data that
ought to be on land, rings are data that ought to be at sea, and training is the process of moving the coast until
they stop complaining.

- **A region** is a patch where the same neurons are on throughout. Inside one, the network is a single formula,
  `a x₁ + b x₂ + c`. Point at it and it will tell you.
- **A real fold** is where a neuron switches and the formula changes.
- **A phantom edge** is where a neuron switches and the formula does not. Usually a later layer has gone completely
  silent there, so nobody is listening.

**Activation regions** counts patches (Definition 2). **Pieces of the function** joins patches across phantom edges first
(Definition 4). When the two disagree, “how many linear regions does it have?” has two right answers, which is an
uncomfortable number of right answers. [The full set of six](../concepts/regions.md).

## Things to try

1. **Start an argument.** Choose the atoll, two layers and three or four neurons, then keep pressing *New network*.
   Phantom edges turn up out at sea, where the network is so sure of itself that its output goes flat.
2. **End the argument.** Go up to eight neurons. Getting a whole layer of eight to go quiet at once is much harder.
3. **Sink it.** Pause, then drag *Weight precision* left. The chart is always exact for the rounded network, so you can
   see precisely when the rounding starts to matter.
4. **Look at it sideways.** *3D view*, then drag.
5. **Take it home.** *Copy link* keeps the settings and the seed. *Save network* gives you a file that Python reads
   without rounding a thing:

```python
from pathlib import Path

from mangrove.io import load
from mangrove.regions import Domain, count_regions

net, _ = load(Path("network.json"))
print(count_regions(net, Domain.box(2)))
```

## Is it really exact?

The training is ordinary floating point, like everybody's. Then each weight is rounded to a multiple of `1/2^k`, where the
slider sets `k`, and *that* network is worked out in whole numbers from start to finish. Its counts contain no rounding
error. The pixels do, but the pixels are only for you.

This page does its own geometry, separate from the Python version, so the two keep an eye on each other: on 48 networks
trained by this code, over four datasets and three precisions, they agree on every count under Definitions 2, 4 and 6
(`tests/test_lab.py`, `tests/lab.test.mjs`).
