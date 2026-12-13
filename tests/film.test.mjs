// The browser's films against tests/fixtures/film.json, which tests/test_film.py checks with mangrove.kinetics.
// `node tests/film.test.mjs --write` regenerates the fixture.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import * as core from "../docs/javascripts/lab-core.mjs";
import { film, toNumber } from "../docs/javascripts/film-core.mjs";

const path = new URL("fixtures/film.json", import.meta.url);
const cases = [];
let seed = 100;
for (const data of ["moons", "circles", "xor"]) {
  for (const [depth, width] of [[1, 5], [2, 4], [3, 3]]) {
    // A short stretch of training, as in the lab, and a long one with many changes.
    for (const [from, to] of [[40, 44], [0, 120]]) cases.push({ data, depth, width, from, to, seed: seed++ });
  }
}
const run = (c) => {
  const trainer = new core.Trainer(core.dataset(c.data, c.seed), c.depth, c.width, c.seed, 0.03);
  trainer.train(c.from);
  const a = core.snap(trainer.layers, 12);
  trainer.train(c.to - c.from);
  return [a, core.snap(trainer.layers, 12)];
};
const tell = (f) => f.events.map((e) => ({ t: toNumber(e.lo), born: e.born.sort(), died: e.died.sort() }));
const rows = cases.map((c) => {
  const [a, b] = run(c);
  return { ...c, events: tell(film(a, b)), networks: [a, b].map((n) => core.toDocument(n, "film fixture")) };
});
if (process.argv.includes("--write")) {
  writeFileSync(path, `[\n${rows.map((r) => JSON.stringify(r)).join(",\n")}\n]\n`);
}
// Training uses floats, whose last digits may differ between machines, so the stored networks are replayed.
const q = (s) => {
  const [n, d] = s.split("/").map(BigInt);
  return (n << 12n) / d;
};
let changes = 0;
for (const row of JSON.parse(readFileSync(path, "utf8"))) {
  const [a, b] = row.networks.map((n) => ({
    bits: 12,
    layers: n.layers.map((l) => ({ w: l.weight.map((r) => r.map(q)), b: l.bias.map(q) })),
  }));
  const there = film(a, b);
  assert.deepEqual(tell(there), row.events);
  const back = film(b, a).events.reverse().map((e) => [e.died.sort(), e.born.sort()]);
  assert.deepEqual(back, row.events.map((e) => [e.born, e.died]));
  changes += row.events.length;
}
console.log(`${cases.length} films, ${changes} events: same as the fixture, forwards and backwards`);
