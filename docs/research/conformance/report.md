# Conformance report

Suite and oracle at commit `30a2b7e27faa7a259fbf002cfdb6bbd4d2574684`. Classes: agree; D definition; G genericity;
N numerical; F failure; E proven error; U unexplained;
oracle-limit (the oracle hit its time limit).

![Outcome per case](report-light.svg)

| Tool | Mode | Kind | agree | D | G | N | F | E | U | oracle-limit |
|---|---|---|---|---|---|---|---|---|---|---|
| tropicalnn | oscar | hand | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tropicalnn | oscar | random | 38 | 0 | 0 | 0 | 16 | 0 | 0 | 0 |
| tropicalnn | oscar | trained | 14 | 0 | 0 | 0 | 4 | 0 | 0 | 0 |
| tropicalnn | highs | hand | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| tropicalnn | highs | random | 48 | 0 | 0 | 1 | 5 | 0 | 0 | 0 |
| tropicalnn | highs | trained | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| splinecam | float64 | hand | 1 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| splinecam | float64 | random | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| splinecam | float64 | trained | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| canonicalpoly | float32 | hand | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| canonicalpoly | float32 | random | 31 | 0 | 0 | 4 | 9 | 10 | 0 | 0 |
| canonicalpoly | float32 | trained | 14 | 0 | 0 | 1 | 0 | 3 | 0 | 0 |
| canonicalpoly | float32-fixed | hand | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| canonicalpoly | float32-fixed | random | 41 | 0 | 0 | 4 | 9 | 0 | 0 | 0 |
| canonicalpoly | float32-fixed | trained | 17 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| polypart | exact | hand | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| polypart | exact | random | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| polypart | exact | trained | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| parx | float64 | hand | 2 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
| parx | float64 | random | 51 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| parx | float64 | trained | 18 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Disagreements

- `hand-concurrent-lines` splinecam/float64: **G**, tool None, oracle 6. error: ValueError: sorting issue
- `hand-concurrent-lines` canonicalpoly/float32: **G**, tool None, oracle 1. error: RuntimeError: shape mismatch: value tensor of shape [2] cannot be broadcast to indexing result of shape [3]
- `hand-concurrent-lines` canonicalpoly/float32-fixed: **G**, tool None, oracle 1. error: RuntimeError: shape mismatch: value tensor of shape [2] cannot be broadcast to indexing result of shape [3]
- `hand-dead-neurons` canonicalpoly/float32: **G**, tool None, oracle 0. error: _LinAlgError: torch.linalg.solve: (Batch element 0): The solver failed because the input matrix is singular.
- `hand-dead-neurons` canonicalpoly/float32-fixed: **G**, tool None, oracle 0. error: _LinAlgError: torch.linalg.solve: (Batch element 0): The solver failed because the input matrix is singular.
- `hand-duplicated-neurons` splinecam/float64: **G**, tool None, oracle 4. error: ValueError: sorting issue
- `hand-duplicated-neurons` canonicalpoly/float32: **G**, tool None, oracle 1. error: _LinAlgError: torch.linalg.solve: (Batch element 1): The solver failed because the input matrix is singular.
- `hand-duplicated-neurons` canonicalpoly/float32-fixed: **G**, tool None, oracle 1. error: _LinAlgError: torch.linalg.solve: (Batch element 1): The solver failed because the input matrix is singular.
- `hand-duplicated-neurons` parx/float64: **G**, tool 2, oracle 4. missed 2, split 0, unmatched 0, mislabelled 0
- `hand-stargalla-fig1` splinecam/float64: **G**, tool None, oracle 5. error: ValueError: sorting issue
- `hand-stargalla-fig1` canonicalpoly/float32: **G**, tool None, oracle 1. error: _LinAlgError: torch.linalg.solve: (Batch element 2): The solver failed because the input matrix is singular.
- `hand-stargalla-fig1` canonicalpoly/float32-fixed: **G**, tool None, oracle 1. error: _LinAlgError: torch.linalg.solve: (Batch element 2): The solver failed because the input matrix is singular.
- `hand-stargalla-fig1` parx/float64: **G**, tool 3, oracle 5. missed 2, split 0, unmatched 0, mislabelled 0
- `hand-two-cones` splinecam/float64: **G**, tool 16, oracle 6. missed 0, split 3, unmatched 7; 10 regions of zero area, areas cover 1.000 of the slice
- `hand-two-cones` canonicalpoly/float32: **G**, tool None, oracle 1. error: _LinAlgError: torch.linalg.solve: (Batch element 1): The solver failed because the input matrix is singular.
- `hand-two-cones` canonicalpoly/float32-fixed: **G**, tool None, oracle 1. error: _LinAlgError: torch.linalg.solve: (Batch element 1): The solver failed because the input matrix is singular.
- `hand-two-cones` parx/float64: **G**, tool 1, oracle 6. missed 5, split 0, unmatched 0, mislabelled 0
- `random-n2-d2-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 572. timeout: timeout
- `random-n2-d2-w16-s1` tropicalnn/oscar: **F**, tool None, oracle 579. timeout: timeout
- `random-n2-d2-w16-s2` tropicalnn/oscar: **F**, tool None, oracle 542. timeout: timeout
- `random-n2-d2-w8-s0` canonicalpoly/float32: **E**, tool 141, oracle 140. missing 0, extra 1, misplaced 0; 1 of the extra vertices certified spurious, 1 of them from an exactly singular system
- `random-n2-d2-w8-s1` canonicalpoly/float32: **N**, tool 140, oracle 140. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n2-d2-w8-s1` canonicalpoly/float32-fixed: **N**, tool 140, oracle 140. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n2-d3-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 1389. timeout: timeout
- `random-n2-d3-w16-s1` tropicalnn/oscar: **F**, tool None, oracle 1281. timeout: timeout
- `random-n2-d3-w16-s2` tropicalnn/oscar: **F**, tool None, oracle 1306. timeout: timeout
- `random-n2-d3-w16-s2` canonicalpoly/float32: **N**, tool 1328, oracle 1328. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n2-d3-w16-s2` canonicalpoly/float32-fixed: **N**, tool 1328, oracle 1328. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n2-d3-w4-s0` canonicalpoly/float32: **E**, tool 47, oracle 38. missing 0, extra 9, misplaced 0; 9 of the extra vertices certified spurious, 9 of them from an exactly singular system
- `random-n2-d3-w4-s2` canonicalpoly/float32: **E**, tool 50, oracle 49. missing 0, extra 1, misplaced 0; 1 of the extra vertices certified spurious, 1 of them from an exactly singular system
- `random-n2-d3-w8-s0` tropicalnn/oscar: **F**, tool None, oracle 270. timeout: timeout
- `random-n2-d3-w8-s0` canonicalpoly/float32: **E**, tool 307, oracle 284. missing 0, extra 23, misplaced 0; 23 of the extra vertices certified spurious, 23 of them from an exactly singular system
- `random-n2-d3-w8-s1` canonicalpoly/float32: **N**, tool 314, oracle 314. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n2-d3-w8-s1` canonicalpoly/float32-fixed: **N**, tool 314, oracle 314. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n3-d2-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 5028. timeout: timeout
- `random-n3-d2-w16-s0` tropicalnn/highs: **N**, tool 5027, oracle 5028. missing 1 piece(s), extra 0; every missed piece is thinner than the 1e-6 tolerance
- `random-n3-d2-w16-s0` canonicalpoly/float32: **F**, tool None, oracle 5260. timeout: timeout
- `random-n3-d2-w16-s0` canonicalpoly/float32-fixed: **F**, tool None, oracle 5260. timeout: timeout
- `random-n3-d2-w16-s1` tropicalnn/oscar: **F**, tool None, oracle 4747. timeout: timeout
- `random-n3-d2-w16-s1` tropicalnn/highs: **F**, tool None, oracle 4747. timeout: timeout
- `random-n3-d2-w16-s1` canonicalpoly/float32: **F**, tool None, oracle 4212. timeout: timeout
- `random-n3-d2-w16-s1` canonicalpoly/float32-fixed: **F**, tool None, oracle 4212. timeout: timeout
- `random-n3-d2-w16-s2` tropicalnn/oscar: **F**, tool None, oracle 5158. timeout: timeout
- `random-n3-d2-w16-s2` tropicalnn/highs: **F**, tool None, oracle 5158. timeout: timeout
- `random-n3-d2-w16-s2` canonicalpoly/float32: **F**, tool None, oracle 5012. timeout: timeout
- `random-n3-d2-w16-s2` canonicalpoly/float32-fixed: **F**, tool None, oracle 5012. timeout: timeout
- `random-n3-d2-w4-s0` canonicalpoly/float32: **E**, tool 42, oracle 34. missing 0, extra 8, misplaced 0; 8 of the extra vertices certified spurious, 8 of them from an exactly singular system
- `random-n3-d2-w4-s1` canonicalpoly/float32: **E**, tool 30, oracle 27. missing 2, extra 5, misplaced 0; 5 of the extra vertices certified spurious, 5 of them from an exactly singular system
- `random-n3-d2-w4-s2` canonicalpoly/float32: **E**, tool 46, oracle 43. missing 6, extra 9, misplaced 0; 9 of the extra vertices certified spurious, 9 of them from an exactly singular system
- `random-n3-d2-w8-s0` canonicalpoly/float32: **N**, tool 684, oracle 684. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n3-d2-w8-s0` canonicalpoly/float32-fixed: **N**, tool 683, oracle 684. missing 1, extra 0, misplaced 0; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `random-n3-d3-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 20295. timeout: timeout
- `random-n3-d3-w16-s0` tropicalnn/highs: **F**, tool None, oracle 20295. timeout: timeout
- `random-n3-d3-w16-s0` canonicalpoly/float32: **F**, tool None, oracle 20790. timeout: timeout
- `random-n3-d3-w16-s0` canonicalpoly/float32-fixed: **F**, tool None, oracle 20790. timeout: timeout
- `random-n3-d3-w16-s0` parx/float64: **F**, tool None, oracle 20295. timeout: timeout
- `random-n3-d3-w16-s1` tropicalnn/oscar: **F**, tool None, oracle 16751. timeout: timeout
- `random-n3-d3-w16-s1` tropicalnn/highs: **F**, tool None, oracle 16751. timeout: timeout
- `random-n3-d3-w16-s1` canonicalpoly/float32: **F**, tool None, oracle 15688. timeout: timeout
- `random-n3-d3-w16-s1` canonicalpoly/float32-fixed: **F**, tool None, oracle 15688. timeout: timeout
- `random-n3-d3-w16-s1` parx/float64: **F**, tool None, oracle 16751. timeout: timeout
- `random-n3-d3-w16-s2` tropicalnn/oscar: **F**, tool None, oracle 22708. timeout: timeout
- `random-n3-d3-w16-s2` tropicalnn/highs: **F**, tool None, oracle 22708. timeout: timeout
- `random-n3-d3-w16-s2` canonicalpoly/float32: **F**, tool None, oracle 23854. timeout: timeout
- `random-n3-d3-w16-s2` canonicalpoly/float32-fixed: **F**, tool None, oracle 23854. timeout: timeout
- `random-n3-d3-w16-s2` parx/float64: **F**, tool None, oracle 22708. timeout: timeout
- `random-n3-d3-w4-s0` canonicalpoly/float32: **E**, tool 135, oracle 133. missing 42, extra 44, misplaced 0; 44 of the extra vertices certified spurious, 44 of them from an exactly singular system
- `random-n3-d3-w4-s1` canonicalpoly/float32: **E**, tool 72, oracle 68. missing 20, extra 24, misplaced 0; 24 of the extra vertices certified spurious, 24 of them from an exactly singular system
- `random-n3-d3-w4-s2` canonicalpoly/float32: **E**, tool 127, oracle 104. missing 37, extra 60, misplaced 0; 60 of the extra vertices certified spurious, 60 of them from an exactly singular system
- `random-n3-d3-w8-s0` tropicalnn/oscar: **F**, tool None, oracle 2340. timeout: timeout
- `random-n3-d3-w8-s0` canonicalpoly/float32: **F**, tool None, oracle 2196. timeout: timeout
- `random-n3-d3-w8-s0` canonicalpoly/float32-fixed: **F**, tool None, oracle 2196. timeout: timeout
- `random-n3-d3-w8-s1` tropicalnn/oscar: **F**, tool None, oracle 2360. timeout: timeout
- `random-n3-d3-w8-s1` canonicalpoly/float32: **F**, tool None, oracle 2549. timeout: timeout
- `random-n3-d3-w8-s1` canonicalpoly/float32-fixed: **F**, tool None, oracle 2549. timeout: timeout
- `random-n3-d3-w8-s2` tropicalnn/oscar: **F**, tool None, oracle 2652. timeout: timeout
- `random-n3-d3-w8-s2` canonicalpoly/float32: **F**, tool None, oracle 2585. timeout: timeout
- `random-n3-d3-w8-s2` canonicalpoly/float32-fixed: **F**, tool None, oracle 2585. timeout: timeout
- `trained-circles-d2-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 416. timeout: timeout
- `trained-circles-d2-w8-s0` canonicalpoly/float32: **E**, tool 157, oracle 155. missing 0, extra 2, misplaced 0; 2 of the extra vertices certified spurious, 2 of them from an exactly singular system
- `trained-circles-d3-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 727. timeout: timeout
- `trained-moons-d2-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 476. timeout: timeout
- `trained-moons-d2-w4-s0` canonicalpoly/float32: **E**, tool 34, oracle 32. missing 0, extra 2, misplaced 0; 2 of the extra vertices certified spurious, 2 of them from an exactly singular system
- `trained-moons-d3-w16-s0` tropicalnn/oscar: **F**, tool None, oracle 922. timeout: timeout
- `trained-moons-d3-w16-s0` canonicalpoly/float32: **N**, tool 914, oracle 914. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `trained-moons-d3-w16-s0` canonicalpoly/float32-fixed: **N**, tool 914, oracle 914. missing 0, extra 0, misplaced 1; each within 1e-3 of its place, or from equations float32 cannot tell from singular ones
- `trained-moons-d3-w4-s0` canonicalpoly/float32: **E**, tool 39, oracle 33. missing 0, extra 6, misplaced 0; 6 of the extra vertices certified spurious, 6 of them from an exactly singular system
