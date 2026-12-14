# Mangrove

**Exact maps of what a ReLU network does.** [Play with it in your browser](https://azzs11.github.io/mangrove/).

![A small network drawn as a landscape while it trains. Land is where it says yes, sea is where it says no, and pointing at a spot reads out the height.](https://raw.githubusercontent.com/azzs11/mangrove/main/docs/images/readme/hero.webp)

A ReLU network is made of flat pieces, joined along straight folds. People count those pieces to say how powerful a network
is, and watch the count move to say what it is learning. There are at least six definitions of "piece", the tools that do the
counting do not always agree, and some well-known results rest on estimates.

Mangrove does the sums in fractions, so nothing is rounded, and then checks everybody's homework. Including its own.

## Films: what checkpoints miss

![The film player. Green ticks are regions being born, magenta ticks are regions dying, and cameras mark the checkpoints. Moving the cameras apart lowers the number of changes they catch.](https://raw.githubusercontent.com/azzs11/mangrove/main/docs/images/readme/film.webp)

Studies of training usually look at saved checkpoints, which is like following a football match through one photograph every ten minutes.
Mangrove finds **every** birth and death of a region between two sets of weights, with a proof that none is missed. Above, each
change is a tick and each checkpoint is a camera.

## An explanation you can poke

![Scrolling through the front page: holding a neuron's line, then watching folds, regions and phantom borders appear.](https://raw.githubusercontent.com/azzs11/mangrove/main/docs/images/readme/story.webp)

| | |
|---|---|
| ![The lab with a region selected, showing its formula and which neurons are on](https://raw.githubusercontent.com/azzs11/mangrove/main/docs/images/readme/lab.webp) | ![The same network tipped over into a landscape](https://raw.githubusercontent.com/azzs11/mangrove/main/docs/images/readme/landscape.webp) |
| **The lab.** Train a network, point at a region, read its formula. | **The gull's view.** The same map, tipped over. Drag to turn it. |

Everything on [the site](https://azzs11.github.io/mangrove/) is computed in the page.

## Proofs you can check

Ask for the largest output of a network on a box and you get an exact fraction, the point where it is reached, and a proof. A
[separate program](https://github.com/azzs11/mangrove/tree/main/checker) that uses only Python's standard library confirms it. Networks with five inputs and six layers of
50 neurons are within reach: the collision-avoidance network ACAS Xu 1_1 is proved to satisfy its property 3 in
[about two minutes](https://azzs11.github.io/mangrove/concepts/certificates/#certified-maxima-without-visiting-every-region).

With exact answers in hand, we set an exam for two well-known neural-network verifiers: 1,344 questions, with margins from
comfortable to absurd. [Here is how they did](https://azzs11.github.io/mangrove/study/verifiers-results/).

## Use it on your own network

```sh
sudo apt install build-essential libcdd-dev libgmp-dev     # macOS: see the guide
pip install "mangrove-tropical[torch,onnx]"
```

```python
from fractions import Fraction

import torch

from mangrove.network import ExactMLP
from mangrove.regions import Domain, count_regions
from mangrove.search import search_maximum

model = torch.nn.Sequential(
    torch.nn.Linear(2, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 1),
)  # train it first; any weights work

net = ExactMLP.from_torch(model)  # every weight becomes the fraction it already is
counts = count_regions(net, Domain.box(2))
print(counts.r2, "activation regions,", counts.r4, "pieces of the function")

proof = search_maximum(net, [Fraction(-1)] * 2, [Fraction(1)] * 2)
print("largest output", proof["maximum"])
```

Or skip the Python, with a network saved from the lab page or an ONNX file:

```sh
mangrove count network.json
mangrove bound network.onnx --at-most=3
```

Counting regions is happiest with two to four inputs and layers up to 16 wide; finding the largest output goes several times
further. The [guide](https://azzs11.github.io/mangrove/guide/start/) has the details, and a way to run everything in Docker.

## What is in the box

| | | Read more |
|---|---|---|
| `mangrove.regions` | Every region on a box, all of `R^n` or a local ball, counted under five of the six definitions, with bounds for the sixth | [Regions](https://azzs11.github.io/mangrove/concepts/regions/) |
| `mangrove.kinetics` | Every change of the regions between two networks | [Films](https://azzs11.github.io/mangrove/lab/films/) |
| `mangrove.rounding` | Rounded weights and the exact area where a network and its rounded copy disagree | [Anatomy of rounding](https://azzs11.github.io/mangrove/study/rounding/) |
| `mangrove.certificate`, `mangrove.search` | A count, or the largest output on a box, with its proof, which [a short separate program](https://github.com/azzs11/mangrove/tree/main/checker) checks using only Python's standard library | [Certificates](https://azzs11.github.io/mangrove/concepts/certificates/) |
| `mangrove.dual` | Newton polygons, dual subdivisions, tropical curves and the decision boundary | [Tropical objects](https://azzs11.github.io/mangrove/concepts/tropical-objects/) |
| `mangrove.conformance` | One exam for other people's region counters, and for ours | [Conformance](https://azzs11.github.io/mangrove/concepts/conformance/) |
| `mangrove.network`, `mangrove.io` | PyTorch in, exact fractions out, and a JSON format that keeps them exact | [Exact networks](https://azzs11.github.io/mangrove/concepts/exact-networks/) |

Some borders between regions turn out not to separate anything. They are called [phantom edges](https://azzs11.github.io/mangrove/concepts/phantom-edges/),
and they are the reason two honest people can count the same network and disagree.

## Where things stand

| | |
|---|---|
| Region counts, certified counts, tropical objects | Working and tested |
| Certified maxima | Working and tested, up to about five inputs and a few layers of 50 to 100 neurons |
| Films | Working for networks with two inputs |
| Comparison with other tools | [Done](https://azzs11.github.io/mangrove/concepts/conformance-results/): five programs, 77 networks, no disagreement left unexplained |
| The study of regions during training | [Done](https://azzs11.github.io/mangrove/study/results/), with the [rules fixed in advance](https://azzs11.github.io/mangrove/study/protocol/): 9 of 11 hypotheses held |
| The exam for verifiers | [Done](https://azzs11.github.io/mangrove/study/verifiers-results/) for α,β-CROWN and Marabou |
| Release | [0.1.0 on PyPI](https://pypi.org/project/mangrove-tropical/), an early version: names may still change |

The [plan](https://azzs11.github.io/mangrove/plan/) says what comes next and what would make us stop.

## Working on it

```sh
make check      # lint, strict types and tests, as CI runs them
make shell      # a shell in the container
make clean-env  # remove the images and containers again
```

Everything runs in a container without network access, so your machine stays as it was. The [contributor's guide](https://azzs11.github.io/mangrove/guide/contribute/)
says where things are and lists ideas waiting for someone. The images above are taken from the real site by
[`scripts/record_site.mjs`](https://github.com/azzs11/mangrove/blob/main/scripts/record_site.mjs), which also fails if the page stops responding to a visitor.

## Licence

Mangrove's source is under the [Apache License 2.0](https://github.com/azzs11/mangrove/blob/main/LICENSE). It depends on `pycddlib`, which is GPL-2.0-or-later, so a
distribution that includes both falls under the GPL. `adapters/canonicalpoly` is a separate program under GPL-3.0-or-later.
The typefaces in `docs/fonts` are under the SIL Open Font License 1.1.
