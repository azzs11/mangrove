// Every birth and death of a region while the weights move in a straight line, in integers.
//
// The method and the proof that nothing is missed are those of src/mangrove/kinetics.py: the structure can
// change only when three lines of one region meet, which is a root of a determinant. This is a second
// implementation; tests/film.test.mjs and tests/test_film.py compare the two.
//
// A polynomial of degree d on [0, 1] is stored as integers c with p(t) = sum c[k] (1-t)^(d-k) t^k. A weight going
// from A to B is [A, B], a product is a convolution, and the sign changes in c bound the roots in (0, 1)
// (Descartes, in the variable t / (1-t)). Times are dyadic: {n, k} means n / 2^k.
import { regions } from "./lab-core.mjs";

const big = (v) => (v < 0n ? -v : v);

function mul(p, q) {
  const r = Array(p.length + q.length - 1).fill(0n);
  p.forEach((a, i) => {
    if (a !== 0n) q.forEach((b, j) => (r[i + j] += a * b));
  });
  return r;
}
const add = (p, q) => p.map((a, i) => a + q[i]);
const sub = (p, q) => p.map((a, i) => a - q[i]);

function det(p, q, r) {
  const m = (a, b) => sub(mul(q[a], r[b]), mul(q[b], r[a]));
  return add(sub(mul(p[0], m(1, 2)), mul(p[1], m(0, 2))), mul(p[2], m(0, 1)));
}

function variations(c) {
  let last = 0n;
  let n = 0;
  for (const v of c) {
    if (v === 0n) continue;
    if (last !== 0n && v > 0n !== last > 0n) n++;
    last = v;
  }
  return n;
}

const align = (a, b) => {
  const k = Math.max(a.k, b.k);
  return [a.n << BigInt(k - a.k), b.n << BigInt(k - b.k), k];
};
const less = (a, b) => {
  const [x, y] = align(a, b);
  return x < y;
};
const same = (a, b) => !less(a, b) && !less(b, a);
const middle = (a, b) => {
  const [x, y, k] = align(a, b);
  return { n: x + y, k: k + 1 };
};
export const toNumber = ({ n, k }) => Number((n << 60n) >> BigInt(k)) / 2 ** 60;

/** The polynomial on (a, b), rescaled to (0, 1) and to some positive multiple. */
function on(c, a, b) {
  if (a.n === 0n && b.n === 1n && b.k === 0) return c;
  const [x, y, k] = align(a, b);
  const one = 1n << BigInt(k);
  const t = [x, y];
  const s = [one - x, one - y];
  let out = [c[c.length - 1]]; // Horner, homogeneous
  let power = [1n];
  for (let i = c.length - 2; i >= 0; i--) {
    power = mul(power, s);
    // out has degree d - 1 - i and gains a factor t; the new term carries the matching power of s.
    out = add(mul(out, t), power.map((v) => v * c[i]));
  }
  return out;
}

function valueSign(c, t) {
  const one = 1n << BigInt(t.k);
  let out = 0n;
  let power = 1n;
  for (let i = c.length - 1; i >= 0; i--) {
    out = out * t.n + c[i] * power;
    power *= one - t.n;
  }
  return out > 0n ? 1 : out < 0n ? -1 : 0;
}

const trim = (c) => {
  let n = c.length;
  while (n > 0 && c[n - 1] === 0n) n--;
  return c.slice(0, n);
};
function primitive(c) {
  let g = 0n;
  for (const v of c) {
    let [a, b] = [g, big(v)];
    while (b) [a, b] = [b, a % b];
    g = a;
  }
  return g > 1n ? c.map((v) => v / g) : c;
}
function remainder(p, q) {
  let r = trim(p);
  const lead = q[q.length - 1];
  while (r.length >= q.length) {
    const top = r[r.length - 1];
    const shift = r.length - q.length;
    r = trim(r.map((v, i) => v * lead - (i >= shift ? top * q[i - shift] : 0n)));
  }
  return primitive(r);
}
function gcd(p, q) {
  let [a, b] = [primitive(trim(p)), primitive(trim(q))];
  if (a.length < b.length) [a, b] = [b, a];
  while (b.length) [a, b] = [b, remainder(a, b)];
  return a;
}
function squarefree(c) {
  const p = primitive(trim(c));
  const g = gcd(p, p.slice(1).map((v, i) => v * BigInt(i + 1)));
  if (g.length < 2) return p;
  // Exact division up to a constant.
  let r = p;
  const out = Array(p.length - g.length + 1).fill(0n);
  const lead = g[g.length - 1];
  while (r.length >= g.length) {
    const shift = r.length - g.length;
    const top = r[r.length - 1];
    out.forEach((v, i) => (out[i] = v * lead));
    out[shift] += top;
    r = trim(r.map((v, i) => v * lead - (i >= shift ? top * g[i - shift] : 0n)));
  }
  return primitive(out);
}

/** The first (or last) root in (a, b), as {c, lo, hi} with no other root of c in (lo, hi), or lo = hi. */
function extreme(c, a, b, last) {
  const n = variations(on(c, a, b));
  if (n === 0) return null;
  if (n === 1) return { c, lo: a, hi: b };
  const p = squarefree(c);
  const search = (x, y) => {
    const m = variations(on(p, x, y));
    if (m <= 1) return m ? { c: p, lo: x, hi: y } : null;
    const mid = middle(x, y);
    const near = last ? search(mid, y) : search(x, mid);
    if (near) return near;
    if (valueSign(p, mid) === 0) return { c: p, lo: mid, hi: mid };
    return last ? search(x, mid) : search(mid, y);
  };
  return search(a, b);
}

function halve(root) {
  if (same(root.lo, root.hi)) return;
  const mid = middle(root.lo, root.hi);
  if (valueSign(root.c, mid) === 0) root.lo = root.hi = mid;
  else if (variations(on(root.c, root.lo, mid)) % 2) root.hi = mid;
  else root.lo = mid;
}

/** Isolating a root says only that it is the one in its interval; a time needs the interval to be short. */
const narrow = ({ lo, hi }) => {
  const [x, y, k] = align(lo, hi);
  return (y - x) << 24n <= 1n << BigInt(k);
};

/** -1, 0 or 1. Equal roots show up in the gcd and different ones separate, so this ends. */
function compare(a, b) {
  const common = gcd(a.c, b.c);
  for (;;) {
    const [exactA, exactB] = [same(a.lo, a.hi), same(b.lo, b.hi)];
    if (exactA && exactB) return less(a.lo, b.lo) ? -1 : less(b.lo, a.lo) ? 1 : 0;
    if (exactA || exactB) {
      const [point, other] = exactA ? [a.lo, b] : [b.lo, a];
      if (less(other.lo, point) && less(point, other.hi) && valueSign(other.c, point) === 0) return 0;
    } else {
      const lo = less(a.lo, b.lo) ? b.lo : a.lo;
      const hi = less(a.hi, b.hi) ? a.hi : b.hi;
      if (common.length > 1 && less(lo, hi) && variations(on(common, lo, hi)) % 2) return 0;
    }
    if (!less(b.lo, a.hi)) return -1;
    if (!less(a.lo, b.hi)) return 1;
    halve(a);
    halve(b);
  }
}

export class Degenerate extends Error {}

const SIDES = [[0n, 1n, 1n], [1n, 0n, -1n], [0n, 1n, -1n], [1n, 0n, 1n]].map((l) => l.map((v) => [v]));

class Motion {
  constructor(a, b) {
    Object.assign(this, { a, b });
    this.hidden = a.layers.slice(0, -1).map((l, k) => ({
      w: l.w.map((row, j) => row.map((v, i) => [v, b.layers[k].w[j][i]])),
      b: l.b.map((v, j) => [v, b.layers[k].b[j]]),
    }));
    this.rows = new Map(); // prefix of a pattern -> lines of the next layer
    this.dets = new Map();
  }

  /** Lines of the layer after the prefix; `maps` are the outputs of the layer before. */
  lines(pattern, k) {
    const key = pattern.slice(0, k).join();
    if (!this.rows.has(key)) {
      const one = this.a.bits;
      const before = k ? this.lines(pattern, k - 1) : null;
      const lift = Array.from({ length: k }, () => [1n, 1n]).reduce(mul, [1n << BigInt(one * k)]);
      const rows = this.hidden[k].w.map((row, j) => {
        if (!k) return [row[0], row[1], this.hidden[0].b[j]];
        const z = [0, 1, 2].map(() => Array(k + 2).fill(0n));
        row.forEach((w, i) => {
          if (pattern[k - 1][i] === "1") for (let m = 0; m < 3; m++) z[m] = add(z[m], mul(w, before[i][m]));
        });
        z[2] = add(z[2], mul(this.hidden[k].b[j], lift));
        return z;
      });
      this.rows.set(key, rows);
    }
    return this.rows.get(key);
  }

  /** The exact network at a dyadic time. */
  at({ n, k }) {
    const one = 1n << BigInt(k);
    const blend = (x, y) => (one - n) * x + n * y;
    return {
      bits: this.a.bits + k,
      layers: this.a.layers.map((l, i) => ({
        w: l.w.map((row, j) => row.map((v, m) => blend(v, this.b.layers[i].w[j][m]))),
        b: l.b.map((v, j) => blend(v, this.b.layers[i].b[j])),
      })),
    };
  }

  structure(t) {
    const cells = regions(this.at(t));
    const seen = new Map();
    for (const cell of cells) {
      const lines = [...SIDES, ...this.hidden.flatMap((_, k) => this.lines(cell.pattern, k))];
      const home = [];
      let offset = SIDES.length;
      this.hidden.forEach((l, k) => l.w.forEach(() => home.push(cell.pattern.slice(0, k).join())));
      const name = (i) => (i < offset ? `${i}` : `${i}@${home[i - offset]}`);
      cell.lines.forEach((edge, i) => {
        const p = cell.lines.at(i - 1).id;
        const q = edge.id;
        for (let r = 0; r < lines.length; r++) {
          if (r === p || r === q) continue;
          const key = [p, q, r].sort((x, y) => x - y).map(name).join("|");
          if (seen.has(key)) continue;
          if (!this.dets.has(key)) this.dets.set(key, det(lines[p], lines[q], lines[r]));
          const d = this.dets.get(key);
          if (valueSign(d, t) === 0) throw new Degenerate("three lines meet at a time that must be generic");
          seen.set(key, d);
        }
      });
    }
    return { patterns: new Set(cells.map((c) => c.pattern.join("|"))), conditions: [...seen.values()] };
  }
}

/**
 * All changes of the regions on (0, 1) between two snapped networks of one shape.
 * Returns {start, end, events}, each event {lo, hi, born, died}, at a time in [lo, hi] at most 2^-24 long, with patterns written like "101|01".
 */
export function film(a, b) {
  const motion = new Motion(a, b);
  const nearest = (s, lo, hi, last) => {
    let best = null;
    for (const c of s.conditions) {
      const root = extreme(c, last && best ? best.lo : lo, !last && best ? best.hi : hi, last);
      if (root && (!best || compare(root, best) === (last ? 1 : -1))) best = root;
    }
    return best;
  };
  const events = [];
  const zero = { n: 0n, k: 0 };
  const one = { n: 1n, k: 0 };
  const first = motion.structure(zero);
  const final = motion.structure(one);
  const todo = [[zero, first, one, final]];
  while (todo.length) {
    const [lo, left, hi, right] = todo.pop();
    const p = nearest(left, lo, hi, false);
    const q = p && nearest(right, lo, hi, true);
    const order = p && q ? compare(p, q) : 1;
    const died = [...left.patterns].filter((x) => !right.patterns.has(x));
    const born = [...right.patterns].filter((x) => !left.patterns.has(x));
    if (order > 0) {
      if (died.length || born.length) throw new Error("the structure changed without an event");
    } else if (order === 0) {
      if (died.length || born.length) {
        while (!narrow(p)) halve(p);
        events.push({ lo: p.lo, hi: p.hi, born, died });
      }
    } else {
      while (!less(p.hi, q.lo)) {
        halve(p);
        halve(q);
      }
      let t = middle(p.hi, q.lo);
      let cells;
      while (!cells) {
        try {
          cells = motion.structure(t);
        } catch (error) {
          if (!(error instanceof Degenerate)) throw error;
          t = middle(p.hi, t); // possible only at finitely many times
        }
      }
      todo.push([t, cells, hi, right], [lo, left, t, cells]);
    }
  }
  return { start: first.patterns, end: final.patterns, events };
}
