# SPDX-License-Identifier: GPL-3.0-or-later
"""Apply two fixes to canonicalpoly's polyhedra/cx.py, for the "fixed" variant of the adapter.

Both were found by the conformance harness and are documented in this folder's README. Each
replacement must match exactly once, so a change upstream fails the build instead of being
patched silently.

1. Face-dimension bound. A face cut out by in_dim - k earlier bent hyperplanes has dimension k,
   and k new hyperplanes meet it in isolated points only if its image has dimension >= k. The
   code asks for >= in_dim - k, which is the same number only when in_dim = 2k, so in three or
   more dimensions it discards real vertices.
2. Rank test. A square system of rank below in_dim has no unique solution; the zero sets are
   parallel there. torch.linalg.solve still returns a point (around 1e17 in float64), which was
   kept as a vertex. Such solutions are now marked non-finite and dropped.
"""

from __future__ import annotations

import sys
from pathlib import Path

HELPER = '''def _solve_full_rank(a, b):
    """Solutions of a batch of square systems; rank-deficient ones are set to +inf."""
    x = torch.linalg.solve(a, b)
    x[torch.linalg.matrix_rank(a) < a.shape[-1]] = float("inf")
    return x


'''

REPLACEMENTS = [
    ("def multiply(v1, v2): ", HELPER + "def multiply(v1, v2): ", 1),
    (
        "good_initial_BHs = total_ones >= in_dim - k",
        "good_initial_BHs = total_ones >= k",
        1,
    ),
    ("points = torch.linalg.solve(", "points = _solve_full_rank(", 4),
    (
        "    for  temp_pt, temp_ss in zip(points, ssv): \n",
        "    for  temp_pt, temp_ss in zip(points, ssv): \n"
        "        if not torch.isfinite(temp_pt).all():\n"
        "            continue\n",
        1,
    ),
]


def main(path: str) -> None:
    file = Path(path)
    text = file.read_text()
    for old, new, count in REPLACEMENTS:
        found = text.count(old)
        if found != count:
            sys.exit(f"expected {count} of {old!r} in {path}, found {found}")
        text = text.replace(old, new)
    file.write_text(text)


if __name__ == "__main__":
    main(sys.argv[1])
