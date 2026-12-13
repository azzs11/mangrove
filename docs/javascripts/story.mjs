// The front page: a landscape that trains while it turns, and a scroll-through explanation.
// Every picture and every number is computed here from a network trained in the page.
import { Trainer, dataset } from "./lab-core.mjs";
import { calm, draggable, draw, onTheme, scene, sounding } from "./view.mjs";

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
  const readout = canvas.parentElement.querySelector(".hero-readout");
  let pointer = null;
  const paint = () => {
    const hit = draw(canvas, sc, { ...view, dots: false, soundings: true, zoom: wide() ? 1.16 : 1, cx: wide() ? 0.69 : 0.5, cy: wide() ? 0.53 : 0.7 });
    const i = pointer ? hit(pointer) : -1;
    if (i < 0) readout.textContent = `${sc.shapes.length} flat countries after ${trainer.step} lessons. Point at one.`;
    else {
      const v = hit.height(pointer);
      const size = sounding(v, sc.bound);
      readout.textContent = `Country ${i + 1} of ${sc.shapes.length}. You are ${size} ${v > 0 ? "above the sea. The network says yes." : "under water. The network says no."}`;
    }
  };
  canvas.addEventListener("pointermove", (e) => {
    const box = canvas.getBoundingClientRect();
    pointer = [e.clientX - box.left, e.clientY - box.top];
    if (calm) paint();
  });
  canvas.addEventListener("pointerleave", () => (pointer = null));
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
  const slider = root.querySelector("input");
  let coarse;
  const round = () => (coarse = [Number(slider.value), scene(trainer.layers, Number(slider.value), data)]);
  round();
  // The reader's own neuron: a line through the pointer, square to the direction from the middle.
  let mine = null;
  const neuron = ([x, y]) => {
    const r = Math.hypot(x, y) || 1;
    const [u, v] = [x / r || 1, y / r];
    mine = scene([{ w: [[u, v]], b: [-(u * x + v * y)] }, { w: [[0]], b: [0] }], 20, data);
  };
  const s = (n, word) => `<b>${n}</b> ${word}${n === 1 ? "" : "s"}`;
  // [scene at time t, drawing options at time t, label at time t]
  const own = scene(pick(1), 20, data);
  const acts = {
    data: { scene: scene([{ w: [[0, 0]], b: [0] }, one[0]], 4, data), options: { plain: 1 }, label: () => s(data.length, "point") },
    neuron: { at: () => [null, mine ?? own], options: { plain: 1 }, label: () => (mine ? "your neuron" : "its first neuron") },
    layer: { scene: scene(pick(4), 20, data), options: { plain: 4 }, label: (x) => s(x.counts.r2, "region") },
    bend: { scene: scene([first, second, { w: [Array(second.w.length).fill(0)], b: [0] }], 20, data), options: { plain: 8 }, label: (x) => s(x.counts.r2, "region") },
    colour: { scene: full, options: { dots: false, soundings: true }, label: (x) => s(x.counts.r2, "region") },
    phantom: { scene: full, options: { glow: true, dots: false }, label: (x) => `${s(x.counts.r2, "region")}, ${s(x.counts.r4, "piece")}` },
    landscape: { scene: full, options: { dots: false, soundings: true }, pitch: 0.95, label: () => "drag me round" },
    round: {
      at: () => coarse,
      options: {},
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
  slider.addEventListener("input", () => {
    round();
    paint();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (name !== "neuron") return;
    const b = canvas.getBoundingClientRect();
    neuron([(2 * (e.clientX - b.left)) / b.width - 1, 1 - (2 * (e.clientY - b.top)) / b.height]);
    paint();
  });
}

/** Letters widen as the pointer comes near. The text itself stays in aria-label. */
function elastic(title) {
  if (calm || !matchMedia("(hover: hover)").matches) return;
  const text = title.textContent;
  title.setAttribute("aria-label", text);
  title.innerHTML = text.split(" ").map((w) => `<span class="word" aria-hidden="true">${[...w].map((l) => `<i>${l}</i>`).join("")}</span>`).join(" ");
  const letters = [...title.querySelectorAll("i")];
  const width = letters.map(() => 78);
  let mouse = null;
  addEventListener("pointermove", (e) => (mouse = [e.clientX, e.clientY]), { passive: true });
  whileVisible(title, (t) => {
    // Read every position first, then write, so the browser lays out once per frame.
    const boxes = letters.map((l) => l.getBoundingClientRect());
    letters.forEach((l, i) => {
      const b = boxes[i];
      const d = mouse ? Math.hypot(mouse[0] - (b.left + b.right) / 2, (mouse[1] - (b.top + b.bottom) / 2) * 1.4) : 1e4;
      const goal = 78 + 72 * Math.exp(-((d / 130) ** 2)) + 5 * Math.sin(t * 1.3 + i * 0.7);
      width[i] += (goal - width[i]) * 0.14;
      l.style.fontVariationSettings = `"wdth" ${width[i].toFixed(1)}`;
    });
  });
}

document.querySelectorAll(".hero-text h1").forEach(elastic);
document.querySelectorAll(".mg-hero canvas").forEach(hero);
document.querySelectorAll(".mg-story").forEach(story);
