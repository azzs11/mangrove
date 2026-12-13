"""Readers for the downloaded datasets (decision 003, 3.5; ``make data`` fetches the files)."""

from __future__ import annotations

import gzip
import io
import struct
import zipfile
from pathlib import Path

import numpy as np
import numpy.typing as npt

__all__ = ["load_banknote", "load_mnist", "read_idx"]

type Floats = npt.NDArray[np.float64]
type Labels = npt.NDArray[np.int64]

_UINT8 = 0x08


def read_idx(path: Path) -> npt.NDArray[np.uint8]:
    """One gzipped ``idx`` file of unsigned bytes: magic ``00 00 08 rank``, dims, then data."""
    raw = gzip.decompress(path.read_bytes())
    zero, dtype, rank = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype != _UINT8:
        raise ValueError(f"{path.name}: not an idx file of unsigned bytes")
    shape = struct.unpack(f">{rank}I", raw[4 : 4 + 4 * rank])
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * rank).reshape(shape)


def load_mnist(root: Path, split: str) -> tuple[Floats, Labels]:
    """Images as rows of ``[0, 1]^784`` (pixel / 255, as torchvision's ToTensor) and labels."""
    stem = {"train": "train", "test": "t10k"}[split]
    images = read_idx(root / f"{stem}-images-idx3-ubyte.gz")
    labels = read_idx(root / f"{stem}-labels-idx1-ubyte.gz")
    return images.reshape(len(images), -1) / 255.0, labels.astype(np.int64)


def load_banknote(root: Path) -> tuple[Floats, Labels]:
    """The 1372 banknotes: four wavelet features and the class."""
    with zipfile.ZipFile(root / "banknote+authentication.zip") as archive:
        text = archive.read("data_banknote_authentication.txt").decode("ascii")
    table = np.loadtxt(io.StringIO(text), delimiter=",")
    return table[:, :-1], table[:, -1].astype(np.int64)
