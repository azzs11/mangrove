// The browser's region counter against tests/fixtures/lab.json, whose counts tests/test_lab.py checks
// with the Python oracle. `node tests/lab.test.mjs --write` regenerates the fixture.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import * as core from "../docs/javascripts/lab-core.mjs";

const path = new URL("fixtures/lab.json", import.meta.url);
const cases = [];
let seed = 0;
for (const data of ["moons", "circles", "spirals", "xor"]) {
  for (const [depth, width] of [[1, 6], [2, 3], [2, 6], [3, 4]]) {
    // Coarse grids produce zero weights, parallel lines and concurrent creases.
    for (const bits of [1, 3, 20]) cases.push({ data, depth, width, bits, steps: 300, seed: seed++ });
  }
}
const run = (c) => {
  const trainer = new core.Trainer(core.dataset(c.data, c.seed), c.depth, c.width, c.seed);
  trainer.train(c.steps);
  return core.snap(trainer.layers, c.bits);
};
const count = (net) => {
  const { r2, r4, r6 } = core.pieces(core.regions(net));
  return { r2, r4, r6 };
};

if (process.argv.includes("--write")) {
  const rows = cases.map((c) => {
    const net = run(c);
    return { ...c, ...count(net), network: core.toDocument(net, "lab fixture") };
  });
  writeFileSync(path, `[\n${rows.map((r) => JSON.stringify(r)).join(",\n")}\n]\n`);
}

const rational = (bits) => (s) => {
  const [p, q] = s.split("/").map(BigInt);
  return (p << BigInt(bits)) / q;
};
for (const row of JSON.parse(readFileSync(path, "utf8"))) {
  const q = rational(row.bits);
  const layers = row.network.layers.map((l) => ({ w: l.weight.map((r) => r.map(q)), b: l.bias.map(q) }));
  const { r2, r4, r6 } = row;
  assert.deepEqual(count({ bits: row.bits, layers }), { r2, r4, r6 }, JSON.stringify(row).slice(0, 90));
}
console.log(`${cases.length} networks: browser counts match the fixture`);
