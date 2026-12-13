// The lab: trains a network in the page and draws its exact regions (decision 010).
// Geometry comes from lab-core.mjs; floats are used only for training and for drawing.
import { Trainer, TooManyRegions, dataset, pieces, regions, snap, toDocument, toPoint } from "./lab-core.mjs";

const COLOURS = { // decision 007: diverging output fill
  default: { neg: [37, 125, 224], mid: [239, 239, 239], pos: [236, 70, 71], ink: "#191919", ink2: "#6e6e6e", paper: "#fffdf8" },
  slate: { neg: [51, 140, 237], mid: [56, 56, 56], pos: [235, 98, 99], ink: "#f4f2fb", ink2: "#a39fb8", paper: "#0d0621" },
};
const DATA = { moons: "Moons", circles: "Circles", spirals: "Spirals", xor: "XOR" };
const DEFAULTS = { data: "circles", depth: 2, width: 4, bits: 20, seed: 28 };
const LIMITS = { depth: [1, 3], width: [2, 8], bits: [0, 20], seed: [0, 9999] };
const STOP = 3000;
const PER_FRAME = 6; // slow enough to watch: about eight seconds in all
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

function fromHash() {
  const given = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  const s = { ...DEFAULTS };
  if (given.data in DATA) s.data = given.data;
  for (const [k, [lo, hi]] of Object.entries(LIMITS)) {
    const v = Number.parseInt(given[k], 10);
    if (v >= lo && v <= hi) s[k] = v;
  }
  return s;
}

const options = (values, chosen) =>
  values.map(([v, t]) => `<option value="${v}"${v === chosen ? " selected" : ""}>${t}</option>`).join("");
const range = (lo, hi) => Array.from({ length: hi - lo + 1 }, (_, i) => [lo + i, lo + i]);

function template(s) {
  return `
  <div class="lab-stage">
    <canvas class="lab-plot" tabindex="0" role="img" aria-label="Linear regions of the network on the square from -1 to 1. Use the arrow keys to move between regions."></canvas>
    <p class="lab-key"><span class="k-boundary">decision boundary</span><span class="k-crease">crease</span><span class="k-phantom">phantom edge</span></p>
  </div>
  <div class="lab-side">
    <div class="lab-buttons"><button class="md-button md-button--primary" data-do="play">Train</button><button class="md-button" data-do="reset">New network</button></div>
    <dl class="lab-counts" aria-live="off">
      <div><dt>Activation regions</dt><dd data-out="r2">0</dd></div>
      <div><dt>Pieces of the function</dt><dd data-out="r4">0</dd></div>
      <div><dt>Phantom edges</dt><dd data-out="phantom">0</dd></div>
      <div><dt>Accuracy</dt><dd data-out="accuracy">0</dd></div>
    </dl>
    <figure class="lab-history"><svg viewBox="0 0 300 64" preserveAspectRatio="none" aria-hidden="true"><polyline class="h-r2"/><polyline class="h-r4"/></svg>
      <figcaption>Regions (solid) and pieces (dashed) over <span data-out="step">0</span> training steps</figcaption></figure>
    <div class="lab-controls">
      <label>Data <select name="data">${options(Object.entries(DATA), s.data)}</select></label>
      <label>Hidden layers <select name="depth">${options(range(...LIMITS.depth), s.depth)}</select></label>
      <label>Neurons per layer <select name="width">${options(range(...LIMITS.width), s.width)}</select></label>
      <label class="wide">Weight precision: <output data-out="bits"></output>
        <input type="range" name="bits" min="0" max="20" value="${s.bits}"></label>
    </div>
    <div class="lab-detail" role="status" data-out="detail"></div>
    <div class="lab-buttons"><button class="md-button" data-do="link">Copy link</button><button class="md-button" data-do="save">Save network</button></div>
  </div>`;
}

class Lab {
  constructor(root) {
    this.root = root;
    this.state = fromHash();
    root.innerHTML = template(this.state);
    this.canvas = root.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.out = Object.fromEntries([...root.querySelectorAll("[data-out]")].map((e) => [e.dataset.out, e]));
    this.play = root.querySelector('[data-do="play"]');
    root.addEventListener("click", (e) => {
      const what = e.target.closest("[data-do]")?.dataset.do;
      if (what) this[what === "play" ? "toggle" : what]();
    });
    root.querySelector(".lab-controls").addEventListener("input", (e) => this.change(e.target));
    this.canvas.addEventListener("pointermove", (e) => {
      const box = this.canvas.getBoundingClientRect();
      const p = [(2 * (e.clientX - box.left)) / box.width - 1, 1 - (2 * (e.clientY - box.top)) / box.height];
      this.select(this.shapes.findIndex((s) => inside(s.points, p)));
    });
    this.canvas.addEventListener("pointerleave", () => this.select(-1));
    this.canvas.addEventListener("keydown", (e) => {
      const move = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!move) return;
      e.preventDefault();
      const n = this.shapes.length;
      this.select(this.selected < 0 ? 0 : (this.selected + move + n) % n);
    });
    new ResizeObserver(() => this.draw()).observe(this.canvas);
    new MutationObserver(() => this.draw()).observe(document.body, { attributeFilter: ["data-md-color-scheme"] });
    this.restart();
    // Start from something worth looking at; the first steps are then watched, not waited for.
    this.trainer.train(calm ? 600 : 60);
    this.record();
    if (!calm) this.toggle();
  }

  restart() {
    const { data, depth, width, seed } = this.state;
    this.trainer = new Trainer(dataset(data, seed), depth, width, seed);
    this.history = [];
    this.selected = -1;
    this.record();
  }

  reset() {
    this.state.seed = Math.floor(Math.random() * 10000);
    this.restart();
    if (!this.running) this.toggle();
  }

  change(input) {
    const { name, value } = input;
    this.state[name] = name === "data" ? value : Number(value);
    if (name === "bits") this.analyse();
    else {
      this.restart();
      if (!this.running) this.toggle();
    }
  }

  toggle() {
    if (!this.running && this.trainer.step >= STOP) this.restart();
    this.running = !this.running;
    this.play.textContent = this.running ? "Pause" : "Train";
    if (this.running) requestAnimationFrame(() => this.frame());
  }

  frame() {
    if (!this.running || !this.root.isConnected) return;
    const start = performance.now();
    for (let i = 0; i < PER_FRAME && this.trainer.step < STOP && performance.now() - start < 10; i++) {
      this.trainer.train();
    }
    // Exact geometry gets at most about half of the time, however many regions there are.
    if (start - (this.last ?? 0) > Math.max(60, 2 * this.cost)) this.record();
    if (this.trainer.step >= STOP) {
      this.record();
      this.toggle();
    } else requestAnimationFrame(() => this.frame());
  }

  record() {
    this.analyse();
    if (this.counts) this.history.push([this.trainer.step, this.counts.r2, this.counts.r4]);
    this.drawHistory();
  }

  analyse() {
    const start = performance.now();
    this.net = snap(this.trainer.layers, this.state.bits);
    try {
      const cells = regions(this.net);
      this.counts = pieces(cells);
      const unit = 2 ** (this.state.bits * this.net.layers.length);
      this.shapes = cells.map((c, i) => {
        const points = c.verts.map(toPoint);
        const map = c.map.map((v) => Number(v) / unit);
        return { points, map, pattern: c.pattern, piece: this.counts.pieceOf[i], values: points.map(([x, y]) => map[0] * x + map[1] * y + map[2]) };
      });
      this.lines = this.counts.phantoms.map((s) => s.map(toPoint));
    } catch (error) {
      if (!(error instanceof TooManyRegions)) throw error;
      this.counts = null;
      this.shapes = [];
      this.lines = [];
    }
    this.last = performance.now();
    this.cost = this.last - start;
    this.selected = Math.min(this.selected, this.shapes.length - 1);
    const c = this.counts;
    this.out.r2.textContent = c ? c.r2 : "over 1500";
    this.out.r4.textContent = c ? c.r4 : "–";
    this.out.phantom.textContent = c ? c.phantoms.length : "–";
    this.out.accuracy.textContent = `${(100 * this.trainer.accuracy()).toFixed(0)}%`;
    this.out.step.textContent = this.trainer.step;
    this.out.bits.textContent = this.state.bits ? `multiples of 1/${2 ** this.state.bits}` : "whole numbers";
    this.describe();
    this.draw();
  }

  select(i) {
    if (i === this.selected) return;
    this.selected = i;
    this.describe();
    this.draw();
  }

  describe() {
    const s = this.shapes[this.selected];
    if (!s) {
      this.out.detail.innerHTML = "Point at a region to see which neurons are on and the formula the network computes there.";
      return;
    }
    const size = this.shapes.filter((t) => t.piece === s.piece).length;
    const f = (v) => (Object.is(v, -0) ? 0 : v).toPrecision(3);
    const flat = s.map[0] === 0 && s.map[1] === 0;
    const formula = flat ? `${f(s.map[2])} (constant)` : `${f(s.map[0])} x₁ + ${f(s.map[1])} x₂ + ${f(s.map[2])}`.replaceAll("+ -", "− ");
    this.out.detail.innerHTML = `<b>f(x) = ${formula}</b>Neurons on (1) and off (0), by layer: <code>${s.pattern.join(" · ")}</code>` +
      (size > 1 ? `<span>One of ${size} activation regions that share this formula. Counting patterns counts them ${size} times.</span>` : "");
  }

  draw() {
    const side = this.canvas.clientWidth;
    if (!side || !this.shapes) return;
    const dpr = devicePixelRatio || 1;
    this.canvas.width = this.canvas.height = Math.round(side * dpr);
    const { ctx } = this;
    const c = COLOURS[document.body.dataset.mdColorScheme] ?? COLOURS.default;
    const X = ([x, y]) => [((x + 1) * side) / 2, ((1 - y) * side) / 2];
    ctx.scale(dpr, dpr);
    ctx.fillStyle = c.paper;
    ctx.fillRect(0, 0, side, side);
    const bound = Math.max(1e-12, ...this.shapes.flatMap((s) => s.values.map(Math.abs)));
    const colour = (v) => {
      const t = Math.min(1, Math.abs(v) / bound);
      const end = v < 0 ? c.neg : c.pos;
      return `rgb(${c.mid.map((m, i) => Math.round(m + (end[i] - m) * t)).join()})`;
    };
    const path = (points) => {
      ctx.beginPath();
      points.map(X).forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
      ctx.closePath();
    };
    const stroke = (p, q) => {
      ctx.beginPath();
      ctx.moveTo(...X(p));
      ctx.lineTo(...X(q));
      ctx.stroke();
    };
    const chosen = this.shapes[this.selected];
    for (const s of this.shapes) {
      // f is affine here, so a linear gradient between its extremes is the exact colour scale.
      const lo = Math.min(...s.values);
      const hi = Math.max(...s.values);
      const g2 = s.map[0] ** 2 + s.map[1] ** 2;
      let fill = colour(lo);
      if (hi - lo > 1e-9 * bound) {
        const p = s.points[s.values.indexOf(lo)];
        const t = (hi - lo) / g2;
        fill = ctx.createLinearGradient(...X(p), ...X([p[0] + t * s.map[0], p[1] + t * s.map[1]]));
        fill.addColorStop(0, colour(lo));
        if (lo < 0 && hi > 0) fill.addColorStop(-lo / (hi - lo), colour(0));
        fill.addColorStop(1, colour(hi));
      }
      s.fill = fill;
      path(s.points);
      ctx.globalAlpha = chosen && chosen.piece !== s.piece ? 0.35 : 1;
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.globalAlpha = 0.45;
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
    // A phantom edge is redrawn: cover the crease with the fill's own colour, then dash.
    for (const [p, q] of this.lines) {
      const mid = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
      ctx.strokeStyle = this.shapes.find((s) => inside(s.points, mid))?.fill ?? c.paper;
      ctx.lineWidth = 2;
      stroke(p, q);
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = c.ink2;
      ctx.lineWidth = 1.25;
      stroke(p, q);
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    for (const { points, values } of this.shapes) {
      const ends = [];
      values.forEach((v, i) => {
        const w = values[(i + 1) % values.length];
        if (v < 0 !== w < 0) {
          const t = v / (v - w);
          const [p, q] = [points[i], points[(i + 1) % points.length]];
          ends.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
        }
      });
      if (ends.length === 2) stroke(...ends);
    }
    for (const [x, y, label] of this.trainer.data) {
      ctx.beginPath();
      ctx.arc(...X([x, y]), 3, 0, 7);
      ctx.fillStyle = `rgb(${(label ? c.pos : c.neg).join()})`;
      ctx.fill();
      ctx.strokeStyle = c.paper;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    if (chosen) {
      path(chosen.points);
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
  }

  drawHistory() {
    const top = Math.max(1, ...this.history.map((h) => h[1]));
    const end = Math.max(1, this.trainer.step);
    for (const [k, name] of [[1, "h-r2"], [2, "h-r4"]]) {
      const points = this.history.map((h) => `${((300 * h[0]) / end).toFixed(1)},${(62 - (58 * h[k]) / top).toFixed(1)}`);
      this.root.querySelector(`.${name}`).setAttribute("points", points.join(" "));
    }
  }

  async link() {
    const url = new URL(location.href);
    url.hash = new URLSearchParams(this.state).toString();
    history.replaceState(null, "", url);
    const button = this.root.querySelector('[data-do="link"]');
    try {
      await navigator.clipboard.writeText(url.href);
      button.textContent = "Link copied";
    } catch {
      button.textContent = "Link is in the address bar";
    }
    setTimeout(() => (button.textContent = "Copy link"), 2000);
  }

  save() {
    const { data, seed, bits } = this.state;
    const note = `${data}, seed ${seed}, step ${this.trainer.step}, weights over 2^${bits}`;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(toDocument(this.net, note))], { type: "application/json" }));
    a.download = "network.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
}

function inside(points, [x, y]) { // convex, counter-clockwise
  return points.every(([x1, y1], i) => {
    const [x2, y2] = points[(i + 1) % points.length];
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) >= -1e-9;
  });
}

document.querySelectorAll(".mg-lab").forEach((root) => new Lab(root));
