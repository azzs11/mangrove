# Use it on your network

Bring a trained PyTorch `Sequential` made of `Linear` and `ReLU` layers. Nothing more exotic for now: no convolutions, no
attention, no hard feelings. It is not on PyPI yet, so clone the repository. You need Docker and `make`.

```sh
make build   # once
make shell   # a shell with Python, PyTorch and Mangrove
```

## Count regions

```python
import torch

from mangrove.network import ExactMLP
from mangrove.regions import Domain, count_regions

torch.manual_seed(0)
model = torch.nn.Sequential(
    torch.nn.Linear(2, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 1),
)  # train it first; any weights work

net = ExactMLP.from_torch(model)  # every weight becomes the fraction it already is
counts = count_regions(net, Domain.box(2))  # on the square [-1, 1]²
print(counts.r2, "activation regions,", counts.r4, "pieces of the function")
```

`Domain.box(n)` is the cube `[-1, 1]^n` and `Domain.whole_space(n)` is all of `R^n`. The fields `r1` to `r6` follow the
[six definitions](../concepts/regions.md); `r3_bounds` is an interval.

## Without writing Python

Save a network from the [lab](../lab/index.md), or with `mangrove.io.save`, and ask from the shell:

```sh
python -m mangrove count network.json             # every definition, side by side
python -m mangrove certify network.json           # a count with its proof
python -m mangrove film before.json after.json    # every change between two networks
```

`--box 3/2` works on a larger square. Fractions are welcome here.

## How large a network?

Small. Counting regions is provably nasty in the worst case, and no amount of enthusiasm fixes that. Two to four inputs and
layers up to 16 wide are comfortable. `max_regions` and `time_limit` stop a count that grows too
large, with a `TractabilityLimit` error instead of a partial answer.

If your network has 784 inputs, do not despair. Count inside a small neighbourhood of one point instead
([local neighbourhoods](../concepts/regions.md#local-neighbourhoods)).
