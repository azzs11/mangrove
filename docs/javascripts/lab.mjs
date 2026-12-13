// The lab: trains a network in the page and draws its exact regions.
// Geometry comes from lab-core.mjs and drawing from view.mjs.
import { Trainer, TooManyRegions, dataset, toDocument } from "./lab-core.mjs";
import { calm, draggable, draw, onTheme, scene } from "./view.mjs";

const DATA = { moons: "Two moons", circles: "An atoll", spirals: "Spirals", xor: "Chequers" };
const DEFAULTS = { data: "circles", depth: 2, width: 4, bits: 20, seed: 28 };
const LIMITS = { depth: [1, 3], width: [2, 8], bits: [0, 20], seed: [0, 9999] };
const STOP = 3000;
const PER_FRAME = 6; // slow enough to watch: about eight seconds in all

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
    <p class="lab-key"><span class="k-boundary">coast, where the answer flips</span><span class="k-crease">a real fold</span><span class="k-phantom">a phantom edge</span><span class="k-marks">× belongs on land, ○ at sea</span></p>
  </div>
  <div class="lab-side">
    <div class="lab-buttons"><button class="md-button md-button--primary" data-do="play">Train</button><button class="md-button" data-do="reset">New network</button><button class="md-button" data-do="tilt">3D view</button></div>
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
    this.view = { yaw: 0, pitch: 0 };
    this.hit = () => -1;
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
      if (!this.view.held) this.select(this.hit([e.clientX - box.left, e.clientY - box.top]));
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
    onTheme(() => this.draw());
    draggable(this.canvas, this.view, () => this.draw());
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
    try {
      this.scene = scene(this.trainer.layers, this.state.bits, this.trainer.data);
      ({ net: this.net, shapes: this.shapes, counts: this.counts } = this.scene);
    } catch (error) {
      if (!(error instanceof TooManyRegions)) throw error;
      this.counts = null;
      this.shapes = [];
      this.scene = { shapes: [], bound: 1 };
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
      this.out.detail.innerHTML = "Point at a region and it will tell you its entire personality. It is one line of algebra.";
      return;
    }
    const size = this.shapes.filter((t) => t.piece === s.piece).length;
    const f = (v) => (Object.is(v, -0) ? 0 : v).toPrecision(3);
    const flat = s.map[0] === 0 && s.map[1] === 0;
    const formula = flat ? `${f(s.map[2])} (constant)` : `${f(s.map[0])} x₁ + ${f(s.map[1])} x₂ + ${f(s.map[2])}`.replaceAll("+ -", "− ");
    this.out.detail.innerHTML = `<b>f(x) = ${formula}</b>Neurons on (1) and off (0), by layer: <code>${s.pattern.join(" · ")}</code>` +
      (size > 1 ? `<span>It has ${size - 1} twin${size > 2 ? "s" : ""} with the same formula, next door or near it. Whether that makes ${size} regions or one depends on whom you ask.</span>` : "");
  }

  draw() {
    if (this.scene) this.hit = draw(this.canvas, this.scene, { ...this.view, selected: this.selected, dots: this.view.pitch === 0 });
  }

  tilt() {
    const flat = this.view.pitch === 0;
    Object.assign(this.view, flat ? { yaw: 0.6, pitch: 0.95 } : { yaw: 0, pitch: 0 });
    this.root.querySelector('[data-do="tilt"]').textContent = flat ? "Map view" : "3D view";
    this.draw();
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

document.querySelectorAll(".mg-lab").forEach((root) => new Lab(root));
