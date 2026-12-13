# Mangrove

**Exact maps of what a ReLU network does.**

![A small network drawn as a landscape while it trains. Land is where it says yes, sea is where it says no, and pointing at a spot reads out the height.](docs/images/readme/hero.webp)

A ReLU network is made of flat pieces, joined along straight folds. People count those pieces to say how powerful a network
is, and watch the count move to say what it is learning. There are at least six definitions of "piece", the tools that do the
counting do not always agree, and some well-known results rest on estimates.

Mangrove does the sums in fractions, so nothing is rounded, and then checks everybody's homework. Including its own.

## Films: what checkpoints miss

![The film player. Green ticks are regions being born, magenta ticks are regions dying, and cameras mark the checkpoints. Moving the cameras apart lowers the number of changes they catch.](docs/images/readme/film.webp)

Studies of training usually look at saved checkpoints, which is like following a football match through one photograph every ten minutes.
Mangrove finds **every** birth and death of a region between two sets of weights, with a proof that none is missed. Above, each
change is a tick and each checkpoint is a camera.

## An explanation you can poke

![Scrolling through the front page: holding a neuron's line, then watching folds, regions and phantom borders appear.](docs/images/readme/story.webp)

| | |
|---|---|
| ![The lab with a region selected, showing its formula and which neurons are on](docs/images/readme/lab.webp) | ![The same network tipped over into a landscape](docs/images/readme/landscape.webp) |
| **The lab.** Train a network, point at a region, read its formula. | **The gull's view.** The same map, tipped over. Drag to turn it. |

Everything on the site is computed in the page. To see it yourself:

```sh
make build && make docs
python3 -m http.server 8000 -d site   # then open http://localhost:8000
```

## Use it on your own network

You need Docker and `make`. `make shell` opens a shell with everything in it.

```python
import torch

from mangrove.network import ExactMLP
from mangrove.regions import Domain, count_regions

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
```

Or save a network from the lab page and skip the Python:

```sh
mangrove count network.json
```

It is happiest with two to four inputs and layers up to 16 wide. For more inputs, count in a small neighbourhood of a point.
The [guide](docs/guide/start.md) has the details.

## What is in the box

| | | Read more |
|---|---|---|
| `mangrove.regions` | Every region on a box, all of `R^n` or a local ball, counted under five of the six definitions, with bounds for the sixth | [Regions](docs/concepts/regions.md) |
| `mangrove.kinetics` | Every change of the regions between two networks | [Films](docs/lab/films.md) |
| `mangrove.rounding` | Rounded weights and the exact area where a network and its rounded copy disagree | [Anatomy of rounding](docs/study/rounding.md) |
| `mangrove.certificate` | A count, or the largest output on a box, with its proof, which [a 150-line program](checker/) checks using only Python's standard library | [Certificates](docs/concepts/certificates.md) |
| `mangrove.dual` | Newton polygons, dual subdivisions, tropical curves and the decision boundary | [Tropical objects](docs/concepts/tropical-objects.md) |
| `mangrove.conformance` | One exam for other people's region counters, and for ours | [Conformance](docs/concepts/conformance.md) |
| `mangrove.network`, `mangrove.io` | PyTorch in, exact fractions out, and a JSON format that keeps them exact | [Exact networks](docs/concepts/exact-networks.md) |

Some borders between regions turn out not to separate anything. They are called [phantom edges](docs/concepts/phantom-edges.md),
and they are the reason two honest people can count the same network and disagree.

## Where things stand

| | |
|---|---|
| Region counts, certificates, tropical objects | Working and tested |
| Films | Working for networks with two inputs |
| Comparison with other tools | [Done](docs/concepts/conformance-results.md): four programs, 77 networks, no disagreement left unexplained |
| The study of regions during training | [Rules fixed in advance](docs/study/protocol.md), not run yet |
| Release on PyPI | Not yet |

The [plan](docs/plan.md) says what comes next and what would make us stop.

## Working on it

```sh
make check      # lint, strict types and tests, as CI runs them
make shell      # a shell in the container
make clean-env  # remove the images and containers again
```

Everything runs in a container without network access, so your machine stays as it was. The [contributor's guide](docs/guide/contribute.md)
says where things are and lists ideas waiting for someone. The images above are taken from the real site by
[`scripts/record_site.mjs`](scripts/record_site.mjs), which also fails if the page stops responding to a visitor.

## Licence

Mangrove's source is under the [Apache License 2.0](LICENSE). It depends on `pycddlib`, which is GPL-2.0-or-later, so a
distribution that includes both falls under the GPL. `adapters/canonicalpoly` is a separate program under GPL-3.0-or-later.
The typefaces in `docs/fonts` are under the SIL Open Font License 1.1.
