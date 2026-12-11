# 007: Visual design of figures, reports and the docs site

Status: accepted (2026-12-11)
Date: 2026-12-11
Depends on: 003, 005, 006

## Context

Mangrove has four views. Each one shows exact objects, so a view must never suggest more, or
less, than the computation says.

1. **Region figures** (P5): a network's linear regions and decision boundary on a 2D domain.
   This is the figure people will remember the project by.
2. **Conformance report** (P3): how often each tool agrees with the oracle, and why it does not.
3. **Study plots** (P4): estimator error and definition sensitivity across width, depth and
   training time, with confidence intervals.
4. **Docs site** (P6): mkdocs-material with MathJax, in the plan's stack.

Comparable work, read at the commits in decision 006 and in the survey:

- SplineCam and canonicalpoly colour each region with a random or cycled colour. With hundreds
  of regions this carries no information, and neighbouring regions often get similar colours.
- TropicalNN.jl draws region outlines only.
- Humayun et al. shade by local complexity, a magnitude.

None of them distinguishes an activation boundary from a change of affine map, even though that
is exactly the difference between R2 and R4.

## Options for the region figure

| # | Fill | Edges | Comment |
|---|---|---|---|
| a | A random colour per region (SplineCam) | Black | Colour carries no data; neighbouring regions can look alike; fails colour-blind checks by construction |
| b | Graph colouring with 4 to 6 hues, so neighbours differ | Black | Readable, but colour still means nothing, and hues get reused across the plot |
| c | Network output on a diverging scale, blue for negative, red for positive, grey at 0 | Hairlines; the decision boundary in primary ink | The fill is data, and the decision boundary is where the sign flips |
| d | Local slope magnitude ‖∇f‖ on a one-hue scale | Hairlines | Shows where the function bends most; good as a second panel |
| e | Outlines only (TropicalNN.jl) | Black | Honest but flat; the boundary is not visible |

## Options for the interactive view

| # | Option | Comment |
|---|---|---|
| i | matplotlib only | Static, deterministic SVG and PDF output; no hover |
| ii | matplotlib, plus plotly HTML | Hover for free, but a 3.5 MB bundle, and its default styling fights a validated palette |
| iii | matplotlib, plus one self-contained HTML explorer (plain SVG and a little JS, no CDN) | Offline and reproducible; hover shows each region's pattern, exact affine map and counts; no server |
| iv | A Streamlit or Panel app | Needs a running server; not reproducible from a tagged commit |

## Choice

**Region figure: c as the default, with d as an optional second panel. Interactive view: iii.**

Edges carry the definitions:

| Edge | Drawn as | Meaning |
|---|---|---|
| Decision boundary (f = 0) | 2 px, primary ink | Where the classification flips |
| Change of affine map | 1 px, primary ink at 60% | A boundary between Definition 4 pieces |
| Activation boundary inside one piece | 1 px dashed, secondary ink | Separates activation regions that share one affine map: counted by R2, not by R4 |

A layer-coloured variant (edges coloured by the layer of the neuron that bends) is offered for
networks of depth 3 or less. On top of a neutral grey fill it uses categorical slots 1 to 3.
That is the most a map-like figure can carry, because every pair of colours appears side by
side.

### Palette

Validated with the six-check palette validator (CVD and normal-vision separation, lightness
band, chroma, contrast), in both modes.

| Role | Light | Dark | Check |
|---|---|---|---|
| Diverging output fill | blue `#257de0` ↔ grey `#efefef` ↔ red `#ec4647` | blue `#338ced` ↔ `#383838` ↔ red `#eb6263` | Equal steps per arm, with lightness monotone on each arm (asserted in the figure tests) |
| Slope magnitude | one-hue blue ramp, steps 100 to 700 | the same ramp | Lightness monotone |
| Layers 1, 2, 3 (all pairs) | `#257de0` `#f47230` `#00b894` | `#338ced` `#e76624` `#00a888` | All checks pass. Worst all-pairs CVD ΔE 12.6 light, 12.8 dark (target ≥ 8). Light-mode contrast is below 3:1 for two slots, so layer names are labelled directly |
| Conformance classes D, G, N, F, U, oracle-limit (stacked, adjacent pairs) | `#257de0` `#f47230` `#00b894` `#f2a600` `#ee7fac` `#6a4ce2` | `#338ced` `#e76624` `#00a888` `#d28e05` `#e24d8b` `#9887ef` | All checks pass. Worst adjacent CVD ΔE 11.8 light, 11.1 dark. Light contrast is below 3:1 for four slots, so every segment carries a direct label and the report keeps its table |
| "agree" | warm grey `#bbb9b6` | `#3c315b` | Emphasis: agreement is context; the disagreement classes carry the colour |
| Surfaces and inks | surface `#fffdf8`, ink `#191919`, secondary `#6e6e6e`, hairline `#e8e6e2`, baseline `#d2d0cc` | `#0d0621`, `#f4f2fb`, `#a39fb8`, `#241a3d`, `#3c315b` | Text contrast: ink 17.3 and 17.8, secondary 5.0 and 7.7 (WCAG AA is 4.5). Every data palette above re-validated on these surfaces: all checks pass |

Green is left out of the class palette on purpose, so that no class reads as "good". Status
colours are not used for classes either.

### Rules every view follows

- Colour comes last and always does one job: polarity (output), magnitude (slope) or identity
  (at most three layers or six classes). Hues are assigned in a fixed order and never cycled.
  Region identity is never coloured.
- One y-axis per chart. Two measures on different scales become two panels.
- Every chart with two or more series has a legend, and direct labels where there are four or
  fewer. Every figure comes with its data, as a table in the report or as JSON next to the image.
- Titles say what is shown, not what to conclude. Each figure states its commit, domain and
  definition in a caption line.
- Dark mode is chosen deliberately: its colour steps come from the table above, not from an
  automatic inversion.
- Type: the system sans for everything, and tabular figures in tables and on axis ticks. MathJax
  is used only for mathematics.
- Static figures come from one matplotlib style file, `mangrove.mplstyle`, and are written as
  SVG (docs) and PDF (paper) from the same script.

## Look and feel (amended 2026-12-11)

The pages take their feel from phantom.com's site, read from its stylesheets: a lavender accent,
warm off-white surfaces with warm greys, a deep purple-black for dark mode, large rounded cards,
pill-shaped buttons and tight headlines. The feel is adapted, not the brand: no logo, name or
typeface is used.

| Token | Light | Dark | Use |
|---|---|---|---|
| Accent | `#ab9ff2` | `#ab9ff2` | Fills only in light mode (2.3:1 on the surface), always with ink text on top (8.4:1): buttons, the selected piece's badge, focus rings. Readable as text in dark mode (8.4:1) |
| Accent text | `#5b4bc4` | `#ab9ff2` | Links and emphasis (6.4:1 light) |
| Tint | `#e2dffe` | `#2a2148` | Callout cards |
| Card | `#f6f3ee` | `#1a1230` | Panels that hold a figure or table |

- The accent never marks data. It sits next to the oracle-limit class colour, so it stays in
  the page chrome.
- Shape: cards with a 24 px radius, tooltips with 16 px, pill buttons. Shadows are soft
  (`0 4px 16px` at low opacity) and used only for floating elements.
- Type: the system sans. Headlines are set at weight 600 with letter-spacing −0.02em and
  line-height 1.2; body text at 16 px and line-height 1.45, with tabular figures.
- The diverging midpoints stay neutral grey (`#efefef`, `#383838`). A purple-tinted midpoint
  would put a hue where the scale means "zero".

## Consequences

- `mangrove.plot` (P5) implements the region figure and the explorer. Its tests check the
  palette values against this record and the lightness monotonicity of the diverging arms, so
  the record and the code cannot drift apart.
- The conformance report (decision 006) gets one stacked-bar chart per tool and mode, built to
  these rules, next to its table.
- The docs site uses mkdocs-material with its palette set to these surfaces and inks, and its
  own light and dark schemes.
- Plotly, named in the plan's stack, is not used. The explorer is plain SVG, so it works offline
  and is byte-for-byte reproducible.
