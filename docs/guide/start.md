# Use it on your network

Mangrove reads a trained PyTorch `Sequential` of `Linear` and `ReLU` layers. It is not on PyPI yet, so run it from a
clone of the repository. You need Docker and `make`.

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

## How large a network?

Exact counting is hard in the worst case, and the cost grows with the number of regions. Two to four inputs with
layers up to 16 wide are the intended range. `max_regions` and `time_limit` stop a count that grows too
large, with a `TractabilityLimit` error instead of a partial answer.

For many inputs, count inside a small neighbourhood of one point instead
([local neighbourhoods](../concepts/regions.md#local-neighbourhoods)).
