// The film player: trains a network, finds every region change between consecutive steps with film-core.mjs, and
// shows which of them a study looking only at checkpoints would have seen.
import { Trainer, dataset, snap } from "./lab-core.mjs";
import { film, toNumber } from "./film-core.mjs";
import { calm, draw, onTheme, scene } from "./view.mjs";

const STEPS = 300;
const BITS = 12;
const REELS = [["circles", 28], ["xor", 4], ["moons", 5]]; // what "Another network" goes through first
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

const TEMPLATE = `
<div class="film-chart"><canvas tabindex="0" role="img" aria-label="The network's regions at the chosen moment of training"></canvas></div>
<div class="film-side">
  <p class="film-sum"><b data-out="seen"></b> of <b data-out="all"></b> changes show up in the photographs</p>
  <label class="film-gap"><span data-out="gap"></span><input type="range" min="2" max="100" value="30" step="1" data-in="gap"></label>
  <p class="film-note" aria-live="polite" data-out="note"></p>
  <div class="film-buttons">
    <button class="md-button md-button--primary" data-do="play">Play</button>
    <button class="md-button" data-do="back" aria-label="Previous change">← change</button>
    <button class="md-button" data-do="next" aria-label="Next change">change →</button>
    <button class="md-button" data-do="another">Another network</button>
  </div>
</div>
<div class="film-strip"><canvas></canvas><input type="range" min="0" max="${STEPS}" step="0.01" value="0" data-in="time" aria-label="Moment of training, in steps"></div>`;

class Player {
  constructor(root) {
    this.root = root;
    root.innerHTML = TEMPLATE;
    [this.chart, this.strip] = root.querySelectorAll("canvas");
    this.out = Object.fromEntries([...root.querySelectorAll("[data-out]")].map((e) => [e.dataset.out, e]));
    this.gap = root.querySelector('[data-in="gap"]');
    this.slider = root.querySelector('[data-in="time"]');
    this.reel = 0;
    this.gap.addEventListener("input", () => this.paint());
    this.slider.addEventListener("input", () => {
      this.stop();
      this.go(Number(this.slider.value));
    });
    const on = (name, f) => root.querySelector(`[data-do="${name}"]`).addEventListener("click", f);
    on("play", () => (this.playing ? this.stop() : this.play()));
    on("next", () => this.jump(1));
    on("back", () => this.jump(-1));
    on("another", () => this.shoot());
    new ResizeObserver(() => this.paint()).observe(this.strip);
    onTheme(() => this.paint());
    this.shoot();
  }

  /** Train, then work out the changes a few milliseconds at a time so that the page stays responsive. */
  shoot() {
    this.stop();
    const [name, seed] = REELS[this.reel] ?? [REELS[this.reel % REELS.length][0], this.reel * 7 + 1];
    this.reel++;
    this.data = dataset(name, seed);
    const trainer = new Trainer(this.data, 2, 4, seed, 0.02);

    const copy = () => trainer.layers.map((l) => ({ w: l.w.map((r) => [...r]), b: [...l.b] }));
    this.frames = [copy()];
    for (let i = 0; i < STEPS; i++) {
      trainer.train(1);
      this.frames.push(copy());
    }
    this.events = []; // {t, born, died} with t in steps
    this.sets = []; // the regions at every whole step
    this.known = 0;
    this.time = 0;
    const job = (this.job = {});
    const work = () => {
      if (this.job !== job) return;
      const until = performance.now() + 8;
      while (this.known < STEPS && performance.now() < until) {
        const i = this.known++;
        const f = film(snap(this.frames[i], BITS), snap(this.frames[i + 1], BITS));
        this.sets[i] ??= f.start;
        this.sets[i + 1] = f.end;
        for (const e of f.events) this.events.push({ ...e, t: i + toNumber(e.lo) });
      }
      this.paint();
      if (this.known < STEPS) requestAnimationFrame(work);
      else if (!calm) this.play();
    };
    requestAnimationFrame(work);
  }

  /** The weights at a moment: on the straight line between two training steps. */
  weights(time) {
    const i = Math.min(STEPS - 1, Math.floor(time));
    const s = time - i;
    const mix = (x, y) => x + s * (y - x);
    return this.frames[i].map((l, k) => {
      const m = this.frames[i + 1][k];
      return { w: l.w.map((r, j) => r.map((v, n) => mix(v, m.w[j][n]))), b: l.b.map((v, j) => mix(v, m.b[j])) };
    });
  }

  go(time, focus = null) {
    this.time = Math.max(0, Math.min(STEPS, time));
    this.focus = focus;
    this.slider.value = this.time;
    this.paint();
  }

  jump(way) {
    this.stop();
    const now = this.focus?.t ?? this.time;
    const e = way > 0 ? this.events.find((x) => x.t > now + 1e-9) : this.events.findLast((x) => x.t < now - 1e-9);
    if (!e) return;
    // Stand a little to the side on which the region exists, but not past the neighbouring change.
    const side = e.died.length ? -1 : 1;
    const i = this.events.indexOf(e) + side;
    const room = this.events[i] ? Math.abs(this.events[i].t - e.t) / 2 : 0.4;
    this.go(e.t + side * Math.min(0.4, room), e);
  }

  play() {
    if (this.time >= STEPS - 0.01) this.time = 0;
    const token = (this.playing = {});
    this.root.querySelector('[data-do="play"]').textContent = "Pause";
    let last = null;
    const tick = (now) => {
      if (this.playing !== token) return;
      const box = this.root.getBoundingClientRect();
      const dt = last === null ? 0 : Math.min(0.05, (now - last) / 1000);
      last = now;
      if (box.bottom > 0 && box.top < innerHeight) {
        this.go(this.time + dt * 16);
        if (this.time >= STEPS) return this.stop();
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  stop() {
    this.playing = null;
    this.root.querySelector('[data-do="play"]').textContent = "Play";
  }

  paint() {
    if (!this.frames) return;
    const css = getComputedStyle(this.root);
    const c = (name) => css.getPropertyValue(name).trim();
    const gap = Number(this.gap.value);
    const all = this.events.reduce((n, e) => n + e.born.length + e.died.length, 0);
    const photos = [];
    for (let i = 0; i <= this.known; i += gap) photos.push(i);
    let seen = 0;
    for (let k = 1; k < photos.length; k++) {
      const [a, b] = [this.sets[photos[k - 1]], this.sets[photos[k]]];
      seen += [...a].filter((p) => !b.has(p)).length + [...b].filter((p) => !a.has(p)).length;
    }
    // Changes after the last photograph are not counted against it.
    const end = photos.at(-1);
    const inView = this.events.filter((e) => e.t < end).reduce((n, e) => n + e.born.length + e.died.length, 0);
    this.out.seen.textContent = seen;
    this.out.all.textContent = inView;
    this.out.gap.textContent = `One photograph every ${gap} steps`;

    const sc = scene(this.weights(this.time), 20, this.data);
    const names = this.focus && new Set([...this.focus.died, ...this.focus.born]);
    const at = names ? sc.shapes.findIndex((s) => names.has(s.pattern.join("|"))) : -1;
    draw(this.chart, sc, {});
    if (at >= 0) this.ring(sc.shapes[at].centre, c("--note"));
    this.out.note.innerHTML = this.focus ? this.tell(this.focus) : `Step ${this.time.toFixed(1)}: ${plural(sc.shapes.length, "region")}.${
      this.known < STEPS ? " Still developing the film…" : ` ${plural(all, "change")} in ${STEPS} steps.`}`;
    this.timeline(photos, c);
  }

  tell({ t, born, died }) {
    const name = (p) => `<code>${p}</code>`;
    const when = `Step ${t.toFixed(3)}.`;
    if (died.length === 1 && born.length === 1) return `${when} Region ${name(died[0])} shrinks to a point and ${name(born[0])} grows out of it. The count stays the same, so nobody counting would know.`;
    const parts = [];
    if (died.length) parts.push(`${died.map(name).join(", ")} ${died.length > 1 ? "vanish" : "vanishes"}`);
    if (born.length) parts.push(`${born.map(name).join(", ")} ${born.length > 1 ? "appear" : "appears"}`);
    return `${when} ${parts.join(" and ")}.`;
  }

  ring([x, y], colour) {
    const [w, h] = [this.chart.clientWidth, this.chart.clientHeight];
    const ctx = this.chart.getContext("2d");
    ctx.beginPath();
    ctx.arc((w * (x + 1)) / 2, (h * (1 - y)) / 2, 16, 0, 7);
    ctx.strokeStyle = colour;
    ctx.lineWidth = 3;
    ctx.stroke();
  }

  /** Births above the line, deaths below, the count between them, and the photographs. */
  timeline(photos, c) {
    const canvas = this.strip;
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    if (!w) return;
    const dpr = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * dpr)) [canvas.width, canvas.height] = [w * dpr, h * dpr].map(Math.round);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const x = (t) => 8 + ((w - 16) * t) / STEPS; // 8: half the slider's thumb
    const line = (x0, y0, x1, y1, style, width) => {
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      ctx.stroke();
    };
    const [top, mid, low] = [18, h * 0.56, h - 14];
    for (const p of photos) {
      line(x(p), top, x(p), low, c("--soft"), 1);
      ctx.fillStyle = c("--ink");
      ctx.fillRect(x(p) - 4, top - 9, 8, 6);
      ctx.fillRect(x(p) - 2, top - 11, 4, 2);
    }
    line(x(0), mid, x(STEPS), mid, c("--ink"), 1);
    for (const e of this.events) {
      const strong = e === this.focus ? 4 : 1.6;
      if (e.born.length) line(x(e.t), mid - 2, x(e.t), mid - 2 - 10 * Math.min(3, e.born.length), c("--born"), strong);
      if (e.died.length) line(x(e.t), mid + 2, x(e.t), mid + 2 + 10 * Math.min(3, e.died.length), c("--note"), strong);
    }
    line(x(this.time), top - 4, x(this.time), h, c("--ink"), 2.5);
  }
}

document.querySelectorAll(".mg-film").forEach((e) => new Player(e));
