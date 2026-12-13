// Draws a network's exact regions as a flat map or as a landscape, with one renderer for both.
//
// The network is affine on every region, so its graph over a region is a flat facet and the projection of
// that facet is an affine image of the region. Colour is a linear gradient on it for the same reason.
// Seen from above (pitch 0) the landscape is the map, so tilting turns one into the other.
import { pieces, regions, snap, toPoint } from "./lab-core.mjs";

const COLOURS = { // decision 007: diverging output fill; layers[0] is the one accent used on the plot
  default: { neg: [37, 125, 224], mid: [239, 239, 239], pos: [236, 70, 71], ink: "#191919", ink2: "#6e6e6e", paper: "#fffdf8", mark: "#f47230" },
  slate: { neg: [51, 140, 237], mid: [56, 56, 56], pos: [235, 98, 99], ink: "#f4f2fb", ink2: "#a39fb8", paper: "#0d0621", mark: "#e76624" },
};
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
  const c = COLOURS[document.body.dataset.mdColorScheme] ?? COLOURS.default;
  const cam = camera(w, h, o);
  const height = 0.62;
  const lift = (v) => (height * v) / sc.bound;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const rgb = (v) => `rgb(${v.map(Math.round).join()})`;
  const colour = (v) => {
    const t = Math.min(1, Math.abs(v) / sc.bound);
    const end = v < 0 ? c.neg : c.pos;
    return rgb(c.mid.map((m, i) => m + (end[i] - m) * t));
  };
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
      const t = 0.05 + (0.4 * s.on) / Math.max(1, o.plain);
      fill = rgb(c.mid.map((m, k) => m + (c.neg[k] - m) * t));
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
        if (lo < 0 && hi > 0) fill.addColorStop(-lo / (hi - lo), colour(0));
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
      line(e, o.glow ? c.mark : c.ink2, o.glow ? 2.5 : 1.25, o.glow ? [6, 5] : [4, 4]);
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
      for (const d of s.dots) {
        ctx.beginPath();
        ctx.arc(...at(d), 3, 0, 7);
        ctx.fillStyle = rgb(d[2] ? c.pos : c.neg);
        ctx.fill();
        ctx.strokeStyle = c.paper;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
    if (o.lit?.has(i)) found.push(at(s.centre));
  }
  for (const p of found) {
    ctx.beginPath();
    ctx.arc(...p, 4, 0, 7);
    ctx.fillStyle = c.mark;
    ctx.fill();
  }
  if (chosen) {
    const pts = drawn.find(([i]) => i === o.selected)[1];
    line([...pts, pts[0]], c.ink, 2.5);
  }
  return (p) => drawn.findLast(([, pts]) => inside(pts, p))?.[0] ?? -1;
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
