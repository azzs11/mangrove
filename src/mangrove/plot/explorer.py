"""The region explorer of decision 007: one self-contained HTML file, plain SVG and a little JS.

Hovering a region highlights every region of its Definition 4 piece, so the activation regions
that one affine piece merges (across phantom edges) light up together. The tooltip and a table
give each region's activation pattern and exact output map.

The fill is exact, not sampled. The network output f is affine on each region, and the colour
scale is piecewise linear in sRGB with knots at -M, 0 and M, so an SVG linear gradient along
the gradient of f, with stops at the region's extreme values and at f = 0 when it crosses zero,
reproduces the scale exactly (SVG interpolates gradients in sRGB by default). M is the largest
|f| on the square, attained at a region vertex because f is affine on each region.
"""

from __future__ import annotations

import html
import json
from fractions import Fraction
from typing import Any

from mangrove.plot.palette import DARK, LIGHT, Mode
from mangrove.plot.regions import RegionGeometry, phantom_audit

__all__ = ["colour_stops", "explorer_html"]

SIZE = 560  # side of the plot square in SVG pixels


def _mix(c0: str, c1: str, t: Fraction) -> str:
    """sRGB interpolation between two hex colours, as SVG and matplotlib's colour maps do."""
    a = [int(c0[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b, strict=True))


def _colour(value: Fraction, bound: Fraction, mode: Mode) -> str:
    neg, mid, pos = mode.diverging
    if value >= 0:
        return _mix(mid, pos, value / bound)
    return _mix(mid, neg, -value / bound)


def colour_stops(
    low: Fraction, high: Fraction, bound: Fraction, mode: Mode
) -> list[tuple[Fraction, str]]:
    """Gradient stops (offset, colour) for f running linearly from ``low`` to ``high``."""
    stops = [(Fraction(0), _colour(low, bound, mode))]
    if low < 0 < high:  # the scale's middle knot falls inside the region
        stops.append((-low / (high - low), _colour(Fraction(0), bound, mode)))
    stops.append((Fraction(1), _colour(high, bound, mode)))
    return stops


def _f(
    m: tuple[tuple[tuple[Fraction, ...], ...], tuple[Fraction, ...]], p: tuple[Fraction, Fraction]
) -> Fraction:
    (a,), (c,) = m
    return a[0] * p[0] + a[1] * p[1] + c


def _svg(geometry: RegionGeometry, mode: Mode, bound: Fraction, prefix: str) -> str:
    h = geometry.half_width

    def xy(p: tuple[Fraction, Fraction]) -> str:
        x = (p[0] + h) / (2 * h) * SIZE
        y = (h - p[1]) / (2 * h) * SIZE
        return f"{float(x):.3f},{float(y):.3f}"

    defs: list[str] = []
    shapes: list[str] = []
    for i, (polygon, m) in enumerate(zip(geometry.polygons, geometry.maps, strict=True)):
        values = [_f(m, p) for p in polygon]
        low, high = min(values), max(values)
        path = "M" + "L".join(xy(p) for p in polygon) + "Z"
        if low == high:
            fill = _colour(low, bound, mode)
        else:
            (a,), _ = m
            start = polygon[values.index(low)]
            # Along a from the lowest vertex, f rises by |a|^2 per unit of a: reaching the
            # highest value takes (high - low) / |a|^2 units.
            t = (high - low) / (a[0] ** 2 + a[1] ** 2)
            end = (start[0] + t * a[0], start[1] + t * a[1])
            (x1, y1), (x2, y2) = (tuple(xy(p).split(",")) for p in (start, end))
            stops = "".join(
                f'<stop offset="{float(o):.6f}" stop-color="{c}"/>'
                for o, c in colour_stops(low, high, bound, mode)
            )
            defs.append(
                f'<linearGradient id="{prefix}g{i}" gradientUnits="userSpaceOnUse" '
                f'x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">{stops}</linearGradient>'
            )
            fill = f"url(#{prefix}g{i})"
        shapes.append(f'<path class="region" data-i="{i}" d="{path}" fill="{fill}"/>')

    lines: list[str] = []
    for kind in ("phantom", "crease"):
        for e in geometry.edges:
            if e.kind == kind:
                (x1, y1), (x2, y2) = (xy(e.p).split(","), xy(e.q).split(","))
                lines.append(f'<line class="{kind}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')
    for p, q in geometry.boundary:
        (x1, y1), (x2, y2) = (xy(p).split(","), xy(q).split(","))
        lines.append(f'<line class="boundary" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')

    return (
        f'<svg class="plot {prefix}" viewBox="0 0 {SIZE} {SIZE}" role="img" '
        f'aria-label="Linear regions and decision boundary">'
        f"<defs>{''.join(defs)}</defs><g>{''.join(shapes)}</g>"
        f'<g class="edges">{"".join(lines)}</g>'
        f'<rect class="frame" x="0" y="0" width="{SIZE}" height="{SIZE}"/></svg>'
    )


def _q(v: Fraction) -> str:
    return f"{v.numerator}/{v.denominator}"


def _bar(mode: Mode, prefix: str) -> str:
    neg, mid, pos = mode.diverging
    return (
        f'<svg class="bar {prefix}" viewBox="0 0 {SIZE} 10" preserveAspectRatio="none">'
        f'<defs><linearGradient id="{prefix}bar"><stop offset="0" stop-color="{neg}"/>'
        f'<stop offset="0.5" stop-color="{mid}"/><stop offset="1" stop-color="{pos}"/>'
        f'</linearGradient></defs><rect width="{SIZE}" height="10" fill="url(#{prefix}bar)"/></svg>'
    )


def _theme(mode: Mode) -> str:
    """CSS custom properties for one mode (decision 007, palette and "Look and feel")."""
    tokens = {
        "surface": mode.surface,
        "card": mode.card,
        "tint": mode.tint,
        "ink": mode.ink,
        "ink2": mode.ink_secondary,
        "hairline": mode.hairline,
        "line": mode.baseline,
        "accent": mode.accent,
        "accent-text": mode.accent_text,
    }
    return ";".join(f"--{k}:{v}" for k, v in tokens.items())


_CSS = """
:root{%(light)s}[data-theme=dark]{%(dark)s}
*{box-sizing:border-box}
body{margin:0;padding:32px 20px;background:var(--surface);color:var(--ink);
 font:16px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
 font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
main{max-width:%(width)spx;margin:auto}
header{display:flex;align-items:flex-start;justify-content:space-between;gap:16px}
.eyebrow{color:var(--accent-text);font-size:13px;font-weight:600;margin-bottom:4px}
h1{font-size:28px;font-weight:600;letter-spacing:-.02em;line-height:1.2;margin:0 0 8px}
.lede{color:var(--ink2);margin:0}
.lede b{color:var(--ink);font-weight:600}
.card{background:var(--card);border-radius:24px;padding:20px;margin-top:20px}
.callout{background:var(--tint);border-radius:24px;padding:16px 20px;margin-top:16px;
 font-size:14px}
.caption,.note{color:var(--ink2);font-size:13px}
.light,.dark{display:none}[data-theme=light] .light,[data-theme=dark] .dark{display:block}
.plot{width:100%%;height:auto;display:block;border-radius:12px;overflow:hidden}
.region{stroke:none;transition:opacity .15s}.region.on{stroke:var(--ink);stroke-width:2}
.region.dim{opacity:.28}
.crease{stroke:var(--ink);stroke-opacity:.6;stroke-width:1}
.phantom{stroke:var(--ink2);stroke-width:1;stroke-dasharray:4 3}
.boundary{stroke:var(--ink);stroke-width:2;stroke-linecap:round}
.edges{pointer-events:none}.frame{fill:none}
.bar{width:100%%;height:10px;display:block;margin-top:14px;border-radius:5px}
.ticks{display:flex;justify-content:space-between;color:var(--ink2);font-size:12px;margin-top:4px}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin:0 0 14px;font-size:13px}
.legend svg{vertical-align:middle;margin-right:6px}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);
 border-radius:16px;padding:12px 14px;font-size:13px;display:none;max-width:360px;
 box-shadow:0 4px 16px rgba(13,6,33,.18)}
#tip .t{font-weight:600;margin-bottom:4px}
#tip .badge{display:inline-block;margin-top:6px;background:var(--accent);color:#0d0621;
 border-radius:100px;padding:2px 10px;font-weight:600;font-size:12px}
#tip code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
button{font:inherit;font-size:13px;font-weight:600;color:#0d0621;background:var(--accent);
 border:0;border-radius:100px;padding:8px 16px;cursor:pointer;white-space:nowrap}
button:focus-visible,summary:focus-visible{outline:2px solid var(--accent-text);outline-offset:2px}
details{margin-top:20px;font-size:13px}
summary{cursor:pointer;font-weight:600;color:var(--accent-text)}
table{border-collapse:collapse;width:100%%;margin-top:10px}
td,th{text-align:left;padding:4px 8px;border-bottom:1px solid var(--hairline)}
th{color:var(--ink2);font-weight:500}
"""

_JS = """
const data = JSON.parse(document.getElementById('data').textContent);
const tip = document.getElementById('tip');
const fmt = v => Number(v).toPrecision(4).replace(/\\.?0+$/, '');
const num = s => { const [p, q] = s.split('/'); return Number(p) / Number(q); };
document.documentElement.dataset.theme =
  matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
document.getElementById('theme').onclick = () => {
  const d = document.documentElement.dataset;
  d.theme = d.theme === 'dark' ? 'light' : 'dark';
};
function mark(i, on) {
  const piece = data.regions[i].piece;
  document.querySelectorAll('.region').forEach(el => {
    const r = data.regions[+el.dataset.i];
    el.classList.toggle('dim', on && r.piece !== piece);
    el.classList.toggle('on', on && +el.dataset.i === i);
  });
}
document.querySelectorAll('.region').forEach(el => {
  const i = +el.dataset.i, r = data.regions[i];
  el.addEventListener('mouseenter', () => {
    mark(i, true);
    const [a1, a2] = r.slope.map(num), c = num(r.offset);
    const size = data.regions.filter(s => s.piece === r.piece).length;
    tip.innerHTML = `<div class="t">Region ${i + 1} of ${data.regions.length}</div>` +
      `pattern <code>${r.pattern.join(' · ')}</code><br>` +
      `f(x) = ${fmt(a1)} x₁ + ${fmt(a2)} x₂ + ${fmt(c)}` +
      (a1 === 0 && a2 === 0 ? ' (constant)' : '') + '<br>' +
      `<span class="badge">piece ${r.piece + 1} of ${data.pieces} · ` +
      `${size} activation region${size > 1 ? 's' : ''}</span>`;
    tip.style.display = 'block';
  });
  el.addEventListener('mousemove', e => {
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 360) + 'px';
    tip.style.top = (e.clientY + 14) + 'px';
  });
  el.addEventListener('mouseleave', () => { mark(i, false); tip.style.display = 'none'; });
});
"""


def _legend_line(cls: str, label: str) -> str:
    return (
        f'<span><svg width="28" height="8"><line class="{cls}" x1="1" y1="4" x2="27" y2="4"/>'
        f"</svg>{html.escape(label)}</span>"
    )


def explorer_html(geometry: RegionGeometry, *, title: str, caption: str) -> str:
    """A complete HTML document for ``geometry``, with no external resources."""
    corners = [
        _f(m, p) for poly, m in zip(geometry.polygons, geometry.maps, strict=True) for p in poly
    ]
    bound = max(abs(v) for v in corners) or Fraction(1)
    regions: list[dict[str, Any]] = [
        {
            "pattern": ["".join("1" if b else "0" for b in layer) for layer in pattern],
            "slope": [_q(v) for v in m[0][0]],
            "offset": _q(m[1][0]),
            "piece": piece,
        }
        for pattern, m, piece in zip(
            geometry.patterns, geometry.maps, geometry.piece_of, strict=True
        )
    ]
    audit = phantom_audit(geometry)
    n_phantom = sum(e.kind == "phantom" for e in geometry.edges)
    data = {
        "half_width": _q(geometry.half_width),
        "pieces": geometry.pieces,
        "regions": regions,
        "phantom_audit": {
            "sides": audit.sides,
            "flat": audit.flat,
            "dead_later_layer": audit.dead_layer,
        },
    }
    css = _CSS % {"light": _theme(LIGHT), "dark": _theme(DARK), "width": SIZE + 40}
    rows = "".join(
        f"<tr><td>{i + 1}</td><td>{r['piece'] + 1}</td><td>{' · '.join(r['pattern'])}</td>"
        f"<td>{r['slope'][0]}, {r['slope'][1]}</td><td>{r['offset']}</td></tr>"
        for i, r in enumerate(regions)
    )
    legend = "".join(
        (
            _legend_line("boundary", "decision boundary f = 0"),
            _legend_line(
                "crease", f"crease: the affine map changes ({len(geometry.edges) - n_phantom})"
            ),
            _legend_line("phantom", f"phantom: only the activation pattern changes ({n_phantom})"),
        )
    )
    b = float(bound)
    if n_phantom:
        callout = (
            f"<b>{n_phantom} phantom edges.</b> The activation pattern changes across them, "
            f"the function does not. Of their {audit.sides} sides, {audit.dead_layer} lie where "
            f"a later layer is fully inactive and {audit.flat} where the output is constant."
        )
    else:
        callout = (
            "<b>No phantom edges.</b> Every change of activation pattern changes the function "
            "here, so Definitions 2 and 4 agree."
        )
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Linear regions: {html.escape(title)}</title><style>{css}</style></head>
<body><main>
<header><div><div class="eyebrow">Linear regions</div><h1>{html.escape(title)}</h1>
<p class="lede"><b>{geometry.activation_regions}</b> activation regions (Def. 2) make
<b>{geometry.pieces}</b> pieces (Def. 4). Hover a region to light up its whole piece.</p></div>
<button id="theme" type="button">Light / dark</button></header>
<section class="card">
<div class="legend">{legend}</div>
<div class="light">{_svg(geometry, LIGHT, bound, "l")}{_bar(LIGHT, "l")}</div>
<div class="dark">{_svg(geometry, DARK, bound, "d")}{_bar(DARK, "d")}</div>
<div class="ticks"><span>{-b:.3g}</span><span>network output f(x)</span><span>{b:.3g}</span></div>
</section>
<div class="callout">{callout}</div>
<p class="note">{html.escape(caption.rstrip("."))}. The fill is exact: f is affine on each
region and drawn as a gradient. Exact rational maps are in the table and the embedded data.</p>
<details><summary>All regions</summary><table>
<tr><th>Region</th><th>Piece</th><th>Pattern</th><th>Slope</th><th>Offset</th></tr>{rows}
</table></details>
</main><div id="tip" role="tooltip"></div>
<script type="application/json" id="data">{json.dumps(data)}</script>
<script>{_JS}</script></body></html>
"""
