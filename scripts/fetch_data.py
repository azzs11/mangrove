"""Download the study's datasets into data/ and check each file's SHA-256 (decision 003, 3.5).

Standard library only. This is the one script that needs a network; `make data` runs it in a
container that has one and nothing else to lose.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MNIST = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {
    "train-images-idx3-ubyte.gz": (
        MNIST + "train-images-idx3-ubyte.gz",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    ),
    "train-labels-idx1-ubyte.gz": (
        MNIST + "train-labels-idx1-ubyte.gz",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    ),
    "t10k-images-idx3-ubyte.gz": (
        MNIST + "t10k-images-idx3-ubyte.gz",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    ),
    "t10k-labels-idx1-ubyte.gz": (
        MNIST + "t10k-labels-idx1-ubyte.gz",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
    "banknote+authentication.zip": (
        "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip",
        "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
    ),
}


def main() -> int:
    DATA.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        target = DATA / name
        content = target.read_bytes() if target.is_file() else None
        if content is None:
            with urllib.request.urlopen(url, timeout=120) as response:
                content = response.read()
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            print(f"{name}: SHA-256 {actual}, expected {expected}", file=sys.stderr)
            return 1
        if not target.is_file():
            target.write_bytes(content)
        print(f"{name}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
