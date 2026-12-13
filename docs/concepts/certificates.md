# Certified counts

“Trust me, I counted them” is not a proof. So Mangrove can write a certificate that a separate program of about 130 lines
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

## What it does not cover

The count of *pieces* (Definition 4) also depends on which regions touch, and is not certified. The checker also cannot
know whether the network file is the network you meant.
