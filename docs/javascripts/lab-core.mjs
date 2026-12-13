// Exact activation regions of a small ReLU network with two inputs, in integers. No dependencies.
//
// Weights are snapped to multiples of 2^-bits, so the analysed network has integer weights over one
// power of two. After layer l every affine map [a, b, c], meaning a x + b y + c, is an integer triple
// over 2^(bits·l). A sign never depends on that scale, so it is dropped and no fraction is formed.
//
// A cell is a convex polygon. Vertices are homogeneous integers [X, Y, W] with W > 0, always the
// cross product of two of the original lines, so numbers do not grow with the number of cuts.
// Cells are split neuron by neuron as in mangrove.regions, and the result has the same meaning: the
// full-dimensional activation regions (Definition 2) on [-1, 1]^2, and their merging into
// open connected pieces (Definition 4). tests/lab.test.mjs and tests/test_lab.py compare the two.

const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
const sign = (v) => (v > 0n ? 1 : v < 0n ? -1 : 0);

function meet(l, m) {
  const p = [l[1] * m[2] - l[2] * m[1], l[2] * m[0] - l[0] * m[2], l[0] * m[1] - l[1] * m[0]];
  return p[2] < 0n ? p.map((v) => -v) : p;
}

const ratio = (p, q) => {
  // Keeps 60 significant bits, so big integers never overflow a double.
  const cut = BigInt(Math.max(0, q.toString(2).length - 60));
  return Number(p >> cut) / Number(q >> cut);
};
export const toPoint = (v) => [ratio(v[0], v[2]), ratio(v[1], v[2])];

/** Integer weights over 2^bits from float layers [{w, b}]. */
export function snap(layers, bits) {
  const s = 2 ** bits;
  const r = (v) => BigInt(Math.round(v * s));
  return { bits, layers: layers.map(({ w, b }) => ({ w: w.map((row) => row.map(r)), b: b.map(r) })) };
}

/** One side of a polygon that the line cuts properly; `side` is 1 or -1. */
function clip(cell, signs, line, side) {
  const verts = [];
  const lines = [];
  const n = cell.verts.length;
  for (let i = 0; i < n; i++) {
    const a = signs[i] * side;
    const b = signs[(i + 1) % n] * side;
    if (a > 0 || (a === 0 && b > 0)) {
      verts.push(cell.verts[i]);
      lines.push(cell.lines[i]);
    } else if (a === 0) {
      verts.push(cell.verts[i]);
      lines.push(line);
    }
    if (a * b < 0) {
      verts.push(meet(cell.lines[i], line));
      lines.push(a > 0 ? line : cell.lines[i]);
    }
  }
  return { verts, lines };
}

function affine(layer, maps, scale) {
  return layer.w.map((row, j) => {
    const z = [0n, 0n, layer.b[j] * scale];
    row.forEach((w, i) => {
      if (w !== 0n) for (let k = 0; k < 3; k++) z[k] += w * maps[i][k];
    });
    return z;
  });
}

export class TooManyRegions extends Error {}

/** Regions [{verts, lines, pattern, map}] of a snapped network; map is over 2^(bits · layers). */
export function regions(net, limit = 1500) {
  let cells = [
    {
      verts: [[-1n, -1n, 1n], [1n, -1n, 1n], [1n, 1n, 1n], [-1n, 1n, 1n]],
      lines: [[0n, 1n, 1n], [1n, 0n, -1n], [0n, 1n, -1n], [1n, 0n, 1n]],
      maps: [[1n, 0n, 0n], [0n, 1n, 0n]],
      pattern: [],
    },
  ];
  cells[0].lines.forEach((l, i) => (l.id = i)); // film-core.mjs needs to know which line an edge is on
  let known = 4;
  let scale = 1n;
  const step = 1n << BigInt(net.bits);
  for (const layer of net.layers.slice(0, -1)) {
    const next = [];
    for (const cell of cells) {
      const z = affine(layer, cell.maps, scale);
      z.forEach((l, j) => (l.id = known + j));
      let parts = [{ verts: cell.verts, lines: cell.lines, bits: [] }];
      for (const line of z) {
        const out = [];
        for (const part of parts) {
          const signs = part.verts.map((v) => sign(dot(line, v)));
          const up = signs.some((s) => s > 0);
          const down = signs.some((s) => s < 0);
          if (up && down) {
            out.push({ ...clip(part, signs, line, 1), bits: [...part.bits, 1] });
            out.push({ ...clip(part, signs, line, -1), bits: [...part.bits, 0] });
          } else out.push({ ...part, bits: [...part.bits, up ? 1 : 0] });
        }
        parts = out;
        if (next.length + parts.length > limit) throw new TooManyRegions(`more than ${limit}`);
      }
      for (const p of parts) {
        next.push({
          verts: p.verts,
          lines: p.lines,
          maps: z.map((m, j) => (p.bits[j] ? m : [0n, 0n, 0n])),
          pattern: [...cell.pattern, p.bits.join("")],
        });
      }
    }
    cells = next;
    known += layer.b.length;
    scale *= step;
  }
  const last = net.layers[net.layers.length - 1];
  return cells.map(({ verts, lines, maps, pattern }) => ({
    verts, lines, pattern, map: affine(last, maps, scale)[0],
  }));
}

/** The segment two cells share, as two vertices, or null if they meet in a point or not at all. */
function sharedSide(a, b) {
  for (let i = 0; i < a.verts.length; i++) {
    const line = a.lines[i];
    const axis = line[1] !== 0n ? 0 : 1; // a coordinate that varies along the line
    const less = (p, q) => p[axis] * q[2] < q[axis] * p[2];
    for (let j = 0; j < b.verts.length; j++) {
      const r = b.verts[j];
      const s = b.verts[(j + 1) % b.verts.length];
      if (dot(line, r) !== 0n || dot(line, s) !== 0n) continue;
      const p = a.verts[i];
      const q = a.verts[(i + 1) % a.verts.length];
      const [p0, p1] = less(p, q) ? [p, q] : [q, p];
      const [r0, r1] = less(r, s) ? [r, s] : [s, r];
      const lo = less(p0, r0) ? r0 : p0;
      const hi = less(p1, r1) ? p1 : r1;
      if (less(lo, hi)) return [lo, hi];
    }
  }
  return null;
}

/** Definition 4: merge regions with one affine map that share a side. Those sides are phantoms {side, cells}. */
export function pieces(cells) {
  const parent = cells.map((_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  const byMap = new Map();
  cells.forEach((c, i) => {
    const key = c.map.join();
    byMap.set(key, [...(byMap.get(key) ?? []), i]);
  });
  const phantoms = [];
  for (const group of byMap.values()) {
    for (let x = 0; x < group.length; x++) {
      for (let y = x + 1; y < group.length; y++) {
        const side = sharedSide(cells[group[x]], cells[group[y]]);
        if (side) {
          phantoms.push({ side, cells: [group[x], group[y]] });
          parent[find(group[x])] = find(group[y]);
        }
      }
    }
  }
  const pieceOf = cells.map((_, i) => find(i));
  return { pieceOf, phantoms, r2: cells.length, r4: new Set(pieceOf).size, r6: byMap.size };
}

/** The network in Mangrove's exchange format; mangrove.io.loads reads it without rounding. */
export function toDocument(net, note) {
  const q = (v) => {
    let den = 1n << BigInt(net.bits);
    while (den > 1n && v % 2n === 0n) [v, den] = [v / 2n, den / 2n];
    return `${v}/${den}`;
  };
  return {
    format: "mangrove.network",
    version: 1,
    activation: "relu",
    layers: net.layers.map(({ w, b }) => ({ weight: w.map((r) => r.map(q)), bias: b.map(q) })),
    provenance: { source: "lab", note },
  };
}

// -- data and training, in ordinary floating point ------------------------------------------------

export function random(seed) { // mulberry32
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const normal = (rnd) => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());

/** Points [x, y, label] in or near [-1, 1]^2. */
export function dataset(name, seed, n = 200) {
  const rnd = random(seed + 1000);
  return Array.from({ length: n }, (_, i) => {
    const label = i % 2;
    const t = rnd();
    let x;
    let y;
    if (name === "moons") {
      const a = Math.PI * t;
      [x, y] = label ? [1 - Math.cos(a), 0.5 - Math.sin(a)] : [Math.cos(a), Math.sin(a)];
      [x, y] = [(x - 0.5) / 1.7, (y - 0.25) / 1.0];
    } else if (name === "circles") {
      const r = label ? 0.38 : 0.85;
      [x, y] = [r * Math.cos(2 * Math.PI * t), r * Math.sin(2 * Math.PI * t)];
    } else if (name === "spirals") {
      const a = 3.2 * Math.PI * Math.sqrt(t) + label * Math.PI;
      const r = 0.92 * Math.sqrt(t);
      [x, y] = [r * Math.cos(a), r * Math.sin(a)];
    } else {
      [x, y] = [2 * t - 1, 2 * rnd() - 1];
      return [0.9 * x, 0.9 * y, x * y > 0 ? 1 : 0];
    }
    return [x + 0.05 * normal(rnd), y + 0.05 * normal(rnd), label];
  });
}

/** A ReLU MLP with one output, trained by full-batch Adam on the logistic loss. */
export class Trainer {
  constructor(data, depth, width, seed, rate = 0.01) {
    const rnd = random(seed);
    const sizes = [2, ...Array(depth).fill(width), 1];
    this.data = data;
    this.rate = rate;
    this.step = 0;
    this.layers = sizes.slice(1).map((m, k) => {
      const s = 1 / Math.sqrt(sizes[k]);
      const u = () => s * (2 * rnd() - 1);
      return {
        w: Array.from({ length: m }, () => Array.from({ length: sizes[k] }, u)),
        b: Array.from({ length: m }, u),
      };
    });
    const zeros = () =>
      this.layers.map((l) => ({ w: l.w.map((r) => r.map(() => 0)), b: l.b.map(() => 0) }));
    this.zeros = zeros;
    this.m = zeros();
    this.v = zeros();
  }

  forward(x) {
    const hs = [x];
    this.layers.forEach(({ w, b }, k) => {
      const h = hs[k];
      const last = k === this.layers.length - 1;
      hs.push(
        w.map((row, j) => {
          let z = b[j];
          for (let i = 0; i < h.length; i++) z += row[i] * h[i];
          return last || z > 0 ? z : 0;
        }),
      );
    });
    return hs;
  }

  accuracy() {
    const right = this.data.filter(([x, y, t]) => this.forward([x, y]).at(-1)[0] > 0 === (t === 1));
    return right.length / this.data.length;
  }

  train(steps = 1) {
    for (; steps > 0; steps--) {
      const g = this.zeros();
      for (const [x, y, t] of this.data) {
        const hs = this.forward([x, y]);
        let d = [(1 / (1 + Math.exp(-hs.at(-1)[0])) - t) / this.data.length];
        for (let k = this.layers.length - 1; k >= 0; k--) {
          const h = hs[k];
          const back = h.map(() => 0);
          d.forEach((dj, j) => {
            if (dj === 0) return;
            g[k].b[j] += dj;
            h.forEach((hi, i) => {
              g[k].w[j][i] += dj * hi;
              back[i] += dj * this.layers[k].w[j][i];
            });
          });
          d = k > 0 ? back.map((v, i) => (h[i] > 0 ? v : 0)) : back;
        }
      }
      this.step++;
      const c1 = 1 - 0.9 ** this.step;
      const c2 = 1 - 0.999 ** this.step;
      const adam = (p, gr, m, v) =>
        p.forEach((_, i) => {
          m[i] = 0.9 * m[i] + 0.1 * gr[i];
          v[i] = 0.999 * v[i] + 0.001 * gr[i] ** 2;
          p[i] -= (this.rate * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8);
        });
      this.layers.forEach((l, k) => {
        adam(l.b, g[k].b, this.m[k].b, this.v[k].b);
        l.w.forEach((row, j) => adam(row, g[k].w[j], this.m[k].w[j], this.v[k].w[j]));
      });
    }
  }
}
