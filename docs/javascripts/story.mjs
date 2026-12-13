// The front page: a landscape that trains while it turns, and a scroll-through explanation.
// Every picture and every number is computed here from a network trained in the page.
import { Trainer, dataset } from "./lab-core.mjs";
import { calm, draggable, draw, onTheme, scene } from "./view.mjs";

/** Calls f(seconds) on every frame while the element is on screen. */
function whileVisible(element, f) {
  let running = false;
  const tick = (t) => {
    if (!running) return;
    f(t / 1000);
    requestAnimationFrame(tick);
  };
  new IntersectionObserver(([e]) => {
    const start = e.isIntersecting && !running;
    running = e.isIntersecting;
    if (start) requestAnimationFrame(tick);
  }).observe(element);
}

function hero(canvas) {
  const SHOW = [["circles", 2, 8, 2], ["moons", 2, 8, 5], ["spirals", 3, 8, 1], ["xor", 2, 6, 4]];
  const STEPS = 900;
  let k = 0;
  let trainer;
  let sc;
  const view = { yaw: 0.6, pitch: 0.95 };
  const wide = () => canvas.clientWidth > 900;
  const paint = () => draw(canvas, sc, { ...view, dots: false, zoom: wide() ? 1.08 : 1, cx: wide() ? 0.71 : 0.5, cy: wide() ? 0.5 : 0.68 });
  const begin = () => {
    const [name, depth, width, seed] = SHOW[k++ % SHOW.length];
    trainer = new Trainer(dataset(name, seed), depth, width, seed, 0.015);
    if (calm) trainer.train(STEPS);
    sc = scene(trainer.layers, 16);
  };
  begin();
  let rest = 0;
  let last = 0;
  if (calm) {
    new ResizeObserver(paint).observe(canvas);
    onTheme(paint);
  } else {
    whileVisible(canvas, (t) => {
      if (!view.held) view.yaw += Math.min(0.05, t - last) * 0.16;
      last = t;
      if (trainer.step < STEPS) {
        trainer.train(3);
        sc = scene(trainer.layers, 16);
        rest = t;
      } else if (t - rest > 5) begin();
      paint();
    });
  }
  draggable(canvas, view, paint);
}

function story(root) {
  const canvas = root.querySelector("canvas");
  const label = root.querySelector(".story-label");
  const steps = [...root.querySelectorAll(".story-step")];
  const data = dataset("circles", 28);
  const trainer = new Trainer(data, 2, 4, 28);
  trainer.train(3000);
  const [first, second, last] = trainer.layers;
  const one = [{ w: [[1]], b: [0] }];
  const full = scene(trainer.layers, 20, data);
  const pick = (n) => [{ w: first.w.slice(0, n), b: first.b.slice(0, n) }, { w: [Array(n).fill(0)], b: [0] }];
  const rounded = [20, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5].map((b) => [b, scene(trainer.layers, b, data)]);
  const s = (n, word) => `<b>${n}</b> ${word}${n === 1 ? "" : "s"}`;
  // [scene at time t, drawing options at time t, label at time t]
  const acts = {
    data: { scene: scene([{ w: [[0, 0]], b: [0] }, one[0]], 4, data), options: { plain: 1 }, label: () => s(data.length, "point") },
    neuron: { scene: scene(pick(1), 20, data), options: { plain: 2 }, label: (x) => s(x.counts.r2, "region") },
    layer: { scene: scene(pick(4), 20, data), options: { plain: 5 }, label: (x) => s(x.counts.r2, "region") },
    bend: { scene: scene([first, second, { w: [Array(second.w.length).fill(0)], b: [0] }], 20, data), options: { plain: 9 }, label: (x) => s(x.counts.r2, "region") },
    colour: { scene: full, options: {}, label: (x) => s(x.counts.r2, "region") },
    phantom: { scene: full, options: { glow: true, dots: false }, label: (x) => `${s(x.counts.r2, "region")}, ${s(x.counts.r4, "piece")}` },
    landscape: { scene: full, options: { dots: false }, pitch: 0.95, label: () => "Drag to turn it" },
    round: {
      at: (t) => rounded[calm ? 4 : Math.floor(t / 0.9) % rounded.length],
      options: { dots: false },
      label: (x, b) => `weights in steps of <b>${b ? `1/${2 ** b}` : 1}</b>: ${s(x.counts.r2, "region")}`,
    },
    proof: {
      scene: full,
      options: { dots: false },
      lit: (t) => (calm ? full.shapes.length : Math.min(full.shapes.length, Math.floor((t % 7) / 0.15))),
      label: (x, _, n) => `<b>${n}</b> of ${x.counts.r2} found`,
    },
  };
  const view = { yaw: 0, pitch: 0 };
  let name = steps[0].dataset.act;
  let since = 0;
  let clock = 0;
  let old = null; // the previous picture, fading out
  const paint = () => {
    const act = acts[name];
    const t = clock - since;
    const [bits, sc] = act.at ? act.at(t) : [null, act.scene];
    const n = act.lit?.(t);
    const lit = act.lit ? new Set(Array.from({ length: n }, (_, i) => i)) : undefined;
    draw(canvas, sc, { ...view, ...act.options, lit });
    if (old && t < 0.45) {
      const ctx = canvas.getContext("2d");
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = 1 - t / 0.45;
      ctx.drawImage(old, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 1;
    } else old = null;
    const text = act.label(sc, bits, n);
    if (label.innerHTML !== text) label.innerHTML = text;
  };
  const enter = (next) => {
    if (next === name) return;
    if (!calm && canvas.width) {
      old = document.createElement("canvas");
      [old.width, old.height] = [canvas.width, canvas.height];
      old.getContext("2d").drawImage(canvas, 0, 0);
    }
    name = next;
    since = clock;
    steps.forEach((e) => e.classList.toggle("is-on", e.dataset.act === name));
    if (calm) {
      view.pitch = acts[name].pitch ?? 0;
      view.yaw = view.pitch ? 0.6 : 0;
      paint();
    }
  };
  // The step whose middle is nearest to the reading line is the one being read.
  const read = () => {
    const eye = innerHeight * (innerWidth > 900 ? 0.5 : 0.75);
    const off = (e) => {
      const b = e.getBoundingClientRect();
      return Math.abs((b.top + b.bottom) / 2 - eye);
    };
    enter(steps.reduce((a, b) => (off(b) < off(a) ? b : a)).dataset.act);
  };
  addEventListener("scroll", read, { passive: true });
  steps[0].classList.add("is-on");
  read();
  if (calm) {
    new ResizeObserver(paint).observe(canvas);
    onTheme(paint);
  } else {
    whileVisible(canvas, (t) => {
      const dt = Math.min(0.05, t - clock);
      clock = t;
      const tilt = acts[name].pitch;
      if (!view.held) {
        const ease = 1 - Math.exp(-5 * dt);
        if (tilt && view.pitch < 0.3) view.pitch += (tilt - view.pitch) * ease + 0.002;
        else if (tilt) view.yaw += dt * 0.2;
        else {
          view.pitch += (0 - view.pitch) * ease;
          view.yaw += (Math.round(view.yaw / (2 * Math.PI)) * 2 * Math.PI - view.yaw) * ease;
        }
        if (tilt && view.pitch < tilt - 0.01) view.pitch += (tilt - view.pitch) * ease;
      }
      paint();
    });
  }
  draggable(canvas, view, paint);
}

document.querySelectorAll(".mg-hero canvas").forEach(hero);
document.querySelectorAll(".mg-story").forEach(story);
