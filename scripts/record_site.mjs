// Pictures for the README, taken from the real site in a headless Chrome on this machine.
//
//   make docs && python3 -m http.server 8000 -d site &
//   node scripts/record_site.mjs http://127.0.0.1:8000 runs/recording    then    make recording
//
// Each take works the page like a visitor would. It writes runs/recording/<take>/*.png and fails on any script error.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [site, out, only] = process.argv.slice(2);
const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const profile = mkdtempSync(join(tmpdir(), "record-"));
const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--hide-scrollbars", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const port = await new Promise((resolve) => {
  let log = "";
  chrome.stderr.on("data", (d) => {
    log += d;
    const m = log.match(/ws:\/\/127\.0\.0\.1:(\d+)\//);
    if (m) resolve(m[1]);
  });
});
const [target] = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).filter((t) => t.type === "page");
const socket = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => (socket.onopen = r));
const pending = new Map();
const errors = [];
let id = 0;
socket.onmessage = ({ data }) => {
  const m = JSON.parse(data);
  if (m.id) pending.get(m.id)(m.result ?? m.error);
  if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
};
const send = (method, params = {}) => new Promise((r) => {
  pending.set(++id, r);
  socket.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result?.value;
await send("Page.enable");
await send("Runtime.enable");

async function open(path, { width = 1200, height = 720, scheme = "default", scale = 1 } = {}) {
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: false });
  await send("Page.navigate", { url: `${site}/${path}` });
  await wait(900);
  await evaluate(`document.body.dataset.mdColorScheme = "${scheme}"`);
  await evaluate("document.fonts.ready.then(() => 1)");
}
const mouse = (type, x, y, buttons = 0) => send("Input.dispatchMouseEvent", { type, x, y, buttons, button: type === "mouseMoved" && !buttons ? "none" : "left", clickCount: 1 });
const box = (selector) => evaluate(`(() => { const b = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; })()`);
const centre = (selector, offset = 0) => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); const b = e.getBoundingClientRect(); scrollTo({ top: scrollY + b.top + b.height / 2 - innerHeight / 2 + ${offset}, behavior: "instant" }); })()`);
const text = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).textContent`);
async function click(selector) {
  const [x, y, w, h] = await box(selector);
  await mouse("mousePressed", x + w / 2, y + h / 2, 1);
  await mouse("mouseReleased", x + w / 2, y + h / 2);
}
async function still(name, clip) {
  const { data } = await send("Page.captureScreenshot", { format: "png", ...(clip && { clip: { x: clip[0], y: clip[1] + (await evaluate("scrollY")), width: clip[2], height: clip[3], scale: 1 } }) });
  mkdirSync(join(out, name.split("/")[0]), { recursive: true });
  writeFileSync(join(out, `${name}.png`), Buffer.from(data, "base64"));
}
/** `frames` pictures with `act(i)` before each. */
async function reel(name, frames, clip, act) {
  rmSync(join(out, name), { recursive: true, force: true });
  for (let i = 0; i < frames; i++) {
    await act(i);
    await still(`${name}/${String(i).padStart(3, "0")}`, clip);
  }
}
const check = (truth, what) => {
  if (!truth) throw new Error(`the page did not respond: ${what}`);
};

const takes = {
  async hero() {
    await open("");
    let seen = "";
    await reel("hero", 70, null, async (i) => {
      if (i === 0) await wait(1500);
      await mouse("mouseMoved", 90 + i * 14, 160 + 220 * (i / 70) ** 2);
      await wait(60);
      seen = await text(".hero-readout");
    });
    check(/You are/.test(seen), "pointing at the landscape");
  },
  async story() {
    await open("");
    await reel("story", 110, null, async (i) => {
      if (i === 0) await centre("[data-act=neuron]");
      if (i < 22) {
        const [x, y, w, h] = await box(".story-stage canvas");
        const a = i / 4;
        await mouse("mouseMoved", x + w * (0.5 + 0.25 * Math.cos(a)), y + h * (0.5 + 0.25 * Math.sin(a)));
        if (i === 12) check((await text(".story-label")) === "your neuron", "holding a neuron");
      } else await evaluate(`scrollBy({ top: 55, behavior: "instant" })`);
      await wait(45);
    });
  },
  async drag() {
    await open("");
    await centre("[data-act=landscape]");
    await wait(2500);
    const [x, y, w, h] = await box(".story-stage canvas");
    const look = () => evaluate(`document.querySelector(".story-stage canvas").toDataURL().length`);
    const before = await look();
    await mouse("mousePressed", x + w / 2, y + h / 2, 1);
    for (let i = 0; i < 10; i++) await mouse("mouseMoved", x + w / 2 + i * 12, y + h / 2, 1);
    await mouse("mouseReleased", x + w / 2 + 120, y + h / 2);
    await wait(200);
    check((await look()) !== before, "dragging the landscape");
    await still("stills/landscape");
  },
  async lab() {
    await open("lab/", { height: 900 });
    await wait(9000);
    const [x, y, w, h] = await box(".mg-lab canvas");
    await mouse("mouseMoved", x + w * 0.45, y + h * 0.45);
    await wait(300);
    check(/x/.test(await text('.lab-detail')) && !/Point at/.test(await text(".lab-detail")), "pointing at a region");
    await centre(".mg-lab");
    await still("stills/lab");
    await click('[data-do="tilt"]');
    await wait(300);
    check((await text('[data-do="tilt"]')) === "Map view", "the 3D button");
    await still("stills/lab-3d");
  },
  async film() {
    await open("lab/films/", { height: 900 });
    await centre(".mg-film");
    await wait(3000);
    const b = await box(".mg-film");
    const clip = [b[0] - 12, b[1], b[2] + 24, b[3]];
    const count = () => text('[data-out="seen"]').then(Number);
    const set = (v) => evaluate(`(() => { const e = document.querySelector('[data-in="gap"]'); e.value = ${v}; e.dispatchEvent(new Event("input")); })()`);
    await set(2);
    const many = await count();
    await set(30);
    check((await count()) < many, "moving the cameras apart");
    await reel("film", 100, clip, async (i) => {
      if (i === 0) await evaluate(`document.querySelector('[data-do="play"]').textContent === "Pause" || document.querySelector('[data-do="play"]').click()`);
      if (i >= 50 && i < 80 && i % 5 === 0) await click('[data-do="next"]');
      if (i >= 80) await set(30 + (i - 80) * 3);
      await wait(60);
      if (i === 60) check(!/\.000\./.test(await text(".film-note")), "a moment between steps");
      if (i === 60) check(/Step \d+\.\d{3}\./.test(await text(".film-note")), "stepping to a change");
    });
    await set(30);
    await still("stills/film", clip);
  },
  async dark() {
    await open("", { scheme: "slate" });
    await wait(2500);
    await still("stills/dark");
    await open("", { width: 400, height: 800 });
    await wait(1500);
    await still("stills/phone");
    check((await evaluate("document.documentElement.scrollWidth")) <= 400, "fitting a phone");
  },
};

let failed = 0;
for (const [name, take] of Object.entries(takes)) {
  if (only && !only.split(",").includes(name)) continue;
  try {
    await take();
    console.log(`${name}: ok`);
  } catch (error) {
    failed++;
    console.log(`${name}: ${error.message}`);
  }
}
for (const e of errors) console.log(`script error: ${e}`);
socket.close();
chrome.kill();
await wait(500);
rmSync(profile, { recursive: true, force: true });
process.exit(failed || errors.length ? 1 : 0);
