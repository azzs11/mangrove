# Use it on your network

Bring a trained PyTorch `Sequential` made of `Linear` and `ReLU` layers, or an ONNX file of the same shape. Nothing more
exotic for now: no convolutions, no attention, no hard feelings.

## Install

Mangrove runs on Linux and macOS with Python 3.12 or later. One dependency, `pycddlib`, is compiled during installation
and needs the cddlib and GMP libraries first.

=== "Debian or Ubuntu"

    ```sh
    sudo apt install build-essential libcdd-dev libgmp-dev
    pip install "mangrove-tropical[torch,onnx] @ git+https://github.com/azzs11/mangrove"
    ```

=== "macOS"

    ```sh
    brew install cddlib gmp
    export CFLAGS="-I$(brew --prefix)/include" LDFLAGS="-L$(brew --prefix)/lib"
    pip install "mangrove-tropical[torch,onnx] @ git+https://github.com/azzs11/mangrove"
    ```

=== "Docker, nothing installed"

    ```sh
    git clone https://github.com/azzs11/mangrove && cd mangrove
    make build && make shell
    ```

The package is called `mangrove-tropical` and imported as `mangrove`. The extras are optional: `torch` to read PyTorch
models, `onnx` to read ONNX files, `plot` for figures.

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

## Find the largest output

Is `f(x) ≤ t` everywhere on a box? The exact maximum answers that for every `t` at once.

```python
from fractions import Fraction

from mangrove.search import search_maximum

lower, upper = [Fraction(-1)] * 2, [Fraction(1)] * 2
proof = search_maximum(net, lower, upper)
print(proof["maximum"], "at", proof["point"])
```

`proof` is also a [certificate](../concepts/certificates.md#certified-maxima-without-visiting-every-region) that a short
separate program can check. If you only need one bound, `prove_at_most` is faster.

## Without writing Python

Save a network from the [lab](../lab/index.md), or with `mangrove.io.save`, or take an ONNX file, and ask from the shell:

```sh
mangrove count network.json             # every definition, side by side
mangrove certify network.json           # a count with its proof
mangrove bound network.onnx             # the largest output on [-1, 1]^n, with its proof
mangrove bound network.onnx --lower=0,0 --upper=1/2,1 --at-most=3
mangrove film before.json after.json    # every change between two networks
```

`--box 3/2` works on a larger square. Fractions are welcome here.

## How large a network?

It depends on the question.

**Counting regions** is provably nasty in the worst case, and no amount of enthusiasm fixes that. Two to four inputs and
layers up to 16 wide are comfortable. `max_regions` and `time_limit` stop a count that grows too large, with a
`TractabilityLimit` error instead of a partial answer. If your network has 784 inputs, do not despair. Count inside a
small neighbourhood of one point instead ([local neighbourhoods](../concepts/regions.md#local-neighbourhoods)).

**The largest output** does not need every region, so it goes much further. The number of inputs matters most, because
the box is cut along them: up to five or six is realistic, with layers of 50 to 100 neurons.
