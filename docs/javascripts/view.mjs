// Draws a network's exact regions as a flat map or as a landscape, with one renderer for both.
//
// The network is affine on every region, so its graph over a region is a flat facet and the projection of
// that facet is an affine image of the region. Colour is a linear gradient on it for the same reason.
// Seen from above (pitch 0) the landscape is the map, so tilting turns one into the other.
import { pieces, regions, snap, toPoint } from "./lab-core.mjs";

// Chart colours: the sea is palest where it is deepest, the strip between the tides is green,
// land is buff. Knots are [height / largest height, colour]; the two at 0 meet under the coastline.
const CHART = {
  default: { knots: [[-1, "#f1f6f0"], [-0.4, "#bcdde2"], [0, "#7fb9c9"], [0, "#a8bd78"], [0.14, "#ecd994"], [1, "#d79a3c"]], quiet: ["#eef4ee", "#b7d3ae"], ink: "#1d2a33", soft: "#586872", paper: "#f1f6f0", note: "#a60f66" },
  slate: { knots: [[-1, "#0c1a21"], [-0.4, "#143542"], [0, "#2a6475"], [0, "#54682f"], [0.14, "#5f5327"], [1, "#b07a2a"]], quiet: ["#12242c", "#345443"], ink: "#efe8d2", soft: "#a3b0ae", paper: "#0c1a21", note: "#ff86c8" },
};
const channels = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const mix = (p, q, t) => {
  const [u, v] = [channels(p), channels(q)];
  return `rgb(${u.map((x, i) => Math.round(x + (v[i] - x) * t)).join()})`;
};
function tint(knots, v) {
  const t = Math.max(-1, Math.min(1, v));
  const half = t < 0 ? knots.filter((k) => k[0] < 0 || k === knots[2]) : knots.slice(3);
  const i = Math.max(1, half.findIndex((k) => k[0] >= t));
  const [[v0, c0], [v1, c1]] = [half[i - 1], half[i]];
  return mix(c0, c1, (t - v0) / (v1 - v0));
}

export const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
export const onTheme = (f) =>
  new MutationObserver(f).observe(document.body, { attributeFilter: ["data-md-color-scheme"] });

function inside(points, [x, y]) { // convex, either orientation
  let side = 0;
  return points.every(([x1, y1], i) => {
    const [x2, y2] = points[(i + 1) % points.length];
    const c = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
    if (Math.abs(c) < 1e-12) return true;
    if (!side) side = Math.sign(c);
    return Math.sign(c) === side;
  });
}

/** Everything needed to draw float layers with weights rounded to 2^-bits. */
export function scene(layers, bits, data = []) {
  const net = snap(layers, bits);
  const cells = regions(net);
  const counts = pieces(cells);
  const unit = 2 ** (bits * layers.length);
  const shapes = cells.map((c, i) => {
    const points = c.verts.map(toPoint);
    const map = c.map.map((v) => Number(v) / unit);
    const values = points.map(([x, y]) => map[0] * x + map[1] * y + map[2]);
    const centre = [0, 1].map((k) => points.reduce((s, p) => s + p[k], 0) / points.length);
    const on = c.pattern.join("").replaceAll("0", "").length;
    return { points, map, values, centre, on, pattern: c.pattern, piece: counts.pieceOf[i], phantoms: [], dots: [] };
  });
  for (const { side, cells: pair } of counts.phantoms) {
    const ends = side.map(toPoint);
    pair.forEach((i) => shapes[i].phantoms.push(ends));
  }
  for (const d of data) shapes.find((s) => inside(s.points, d))?.dots.push(d);
  const bound = Math.max(1e-12, ...shapes.flatMap((s) => s.values.map(Math.abs)));
  return { net, shapes, counts, bound };
}

function camera(w, h, { yaw = 0, pitch = 0, zoom = 1, cx = 0.5, cy = 0.5 }) {
  const [c, s, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  // A square turned by 45 degrees is wider by √2; shrink as it tilts so that it stays in view.
  const k = (Math.min(w, h) / 2) * zoom * (1 - 0.3 * Math.min(1, sp * 1.6));
  return {
    depth: ([x, y]) => x * s + y * c,
    at: ([x, y], z) => [w * cx + k * (x * c - y * s), h * cy - k * ((x * s + y * c) * cp + z * sp)],
  };
}

/** A height as text: two decimals while the whole landscape is still low, one after that. */
export const sounding = (v, bound) => Math.abs(v).toFixed(bound < 3 ? 2 : 1);

/** Draws a scene on a canvas and returns a function from canvas coordinates to a region index. */
export function draw(canvas, sc, o = {}) {
  const [w, h] = [canvas.clientWidth, canvas.clientHeight];
  const dpr = Math.min(2, devicePixelRatio || 1);
  if (!w || !h) return () => -1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  const c = CHART[document.body.dataset.mdColorScheme] ?? CHART.default;
  const cam = camera(w, h, o);
  const height = 0.62;
  const lift = (v) => (height * v) / sc.bound;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const colour = (v) => tint(c.knots, v / sc.bound);
  const line = (pts, style, width, dash = []) => {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
    ctx.strokeStyle = style;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
  };
  ctx.lineCap = ctx.lineJoin = "round";
  const chosen = sc.shapes[o.selected];
  const order = sc.shapes.map((_, i) => i).sort((a, b) => cam.depth(sc.shapes[b].centre) - cam.depth(sc.shapes[a].centre));
  const drawn = [];
  const found = [];
  const numbers = [];
  for (const i of order) {
    const s = sc.shapes[i];
    const f = ([x, y]) => s.map[0] * x + s.map[1] * y + s.map[2];
    const at = (p) => cam.at(p, o.plain ? 0 : lift(f(p)));
    const pts = s.points.map(at);
    drawn.push([i, pts]);
    const lo = Math.min(...s.values);
    const hi = Math.max(...s.values);
    let fill = colour(lo);
    if (o.plain) {
      const t = s.on / Math.max(1, o.plain);
      fill = mix(...c.quiet, t);
    } else if (hi - lo > 1e-9 * sc.bound) {
      // Screen position is S = A p + t on this facet, so the gradient of f on screen is A^-T ∇f.
      const [q, qx, qy] = [at([0, 0]), at([1, 0]), at([0, 1])];
      const A = [qx[0] - q[0], qy[0] - q[0], qx[1] - q[1], qy[1] - q[1]];
      const det = A[0] * A[3] - A[1] * A[2];
      if (Math.abs(det) > 1e-3) {
        const g = [(A[3] * s.map[0] - A[2] * s.map[1]) / det, (A[0] * s.map[1] - A[1] * s.map[0]) / det];
        const t = (hi - lo) / (g[0] ** 2 + g[1] ** 2);
        const p = pts[s.values.indexOf(lo)];
        fill = ctx.createLinearGradient(...p, p[0] + t * g[0], p[1] + t * g[1]);
        fill.addColorStop(0, colour(lo));
        for (const [v, tone] of c.knots) {
          const at01 = (v * sc.bound - lo) / (hi - lo);
          if (at01 > 0 && at01 < 1) fill.addColorStop(at01, tone);
        }
        fill.addColorStop(1, colour(hi));
      }
    }
    const faded = (chosen && chosen.piece !== s.piece) || (o.lit && !o.lit.has(i));
    ctx.globalAlpha = faded ? 0.35 : 1;
    ctx.beginPath();
    pts.forEach((p, k) => (k ? ctx.lineTo(...p) : ctx.moveTo(...p)));
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.globalAlpha = faded ? 0.2 : 0.5;
    line([...pts, pts[0]], c.ink, 1);
    ctx.globalAlpha = 1;
    for (const ends of o.plain ? [] : s.phantoms) {
      const e = ends.map(at);
      line(e, fill, 2.5); // cover the crease, then dash
      line(e, c.note, o.glow ? 2.5 : 1.25, o.glow ? [6, 5] : [4, 4]);
    }
    if (!o.plain) {
      const ends = [];
      s.values.forEach((v, k) => {
        const u = s.values[(k + 1) % s.values.length];
        if (v < 0 !== u < 0) {
          const [p, q] = [s.points[k], s.points[(k + 1) % s.points.length]];
          ends.push(at([0, 1].map((m) => p[m] + (v / (v - u)) * (q[m] - p[m]))));
        }
      });
      if (ends.length === 2) line(ends, c.ink, 3);
    }
    if (o.dots !== false) {
      for (const d of s.dots) { // land: a cross; sea: a ring. Told apart by shape, not only by colour.
        const [x, y] = at(d);
        ctx.beginPath();
        if (d[2]) {
          ctx.moveTo(x - 3.2, y - 3.2);
          ctx.lineTo(x + 3.2, y + 3.2);
          ctx.moveTo(x + 3.2, y - 3.2);
          ctx.lineTo(x - 3.2, y + 3.2);
        } else ctx.arc(x, y, 3.1, 0, 7);
        ctx.strokeStyle = c.ink;
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }
    if (o.soundings) numbers.push([s, pts, at(s.centre)]);
    if (o.lit?.has(i)) found.push(at(s.centre));
  }
  // Heights at the middle of each region, as a chart prints soundings. Small regions go without.
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const [s, pts, p] of numbers) {
    const area = Math.abs(pts.reduce((sum, [x, y], k) => {
      const [u, v] = pts[(k + 1) % pts.length];
      return sum + x * v - u * y;
    }, 0)) / 2;
    if (area < 1500) continue;
    const v = s.map[0] * s.centre[0] + s.map[1] * s.centre[1] + s.map[2];
    ctx.font = `italic ${Math.min(22, 11 + area / 2500)}px "IM Fell English", serif`;
    ctx.fillStyle = c.ink;
    ctx.globalAlpha = 0.8;
    ctx.fillText(sounding(v, sc.bound), ...p);
    ctx.globalAlpha = 1;
  }
  for (const p of found) {
    ctx.beginPath();
    ctx.arc(...p, 4, 0, 7);
    ctx.fillStyle = c.note;
    ctx.fill();
  }
  if (chosen) {
    const pts = drawn.find(([i]) => i === o.selected)[1];
    line([...pts, pts[0]], c.ink, 2.5);
  }
  const hit = (p) => drawn.findLast(([, pts]) => inside(pts, p))?.[0] ?? -1;
  // The height under a canvas point: undo the facet's own projection.
  hit.height = (p) => {
    const s = sc.shapes[hit(p)];
    if (!s) return null;
    const at = (q) => cam.at(q, lift(s.map[0] * q[0] + s.map[1] * q[1] + s.map[2]));
    const [q, qx, qy] = [at([0, 0]), at([1, 0]), at([0, 1])];
    const [a, b, d, e] = [qx[0] - q[0], qy[0] - q[0], qx[1] - q[1], qy[1] - q[1]];
    const [u, v] = [p[0] - q[0], p[1] - q[1]];
    const det = a * e - b * d;
    return (s.map[0] * (e * u - b * v) + s.map[1] * (a * v - d * u)) / det + s.map[2];
  };
  return hit;
}

/** Turns a landscape by dragging. `view` has yaw and pitch; `changed` redraws. */
export function draggable(canvas, view, changed) {
  let last = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (view.pitch < 0.05) return;
    last = [e.clientX, e.clientY];
    view.held = true;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!last) return;
    view.yaw += (e.clientX - last[0]) * 0.008;
    view.pitch = Math.min(1.35, Math.max(0.3, view.pitch + (e.clientY - last[1]) * -0.006));
    last = [e.clientX, e.clientY];
    changed();
  });
  for (const end of ["pointerup", "pointercancel"]) {
    canvas.addEventListener(end, () => {
      last = null;
      view.held = false;
    });
  }
}
