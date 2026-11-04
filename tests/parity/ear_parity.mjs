// Parity: web/ear.js against src/ear/room.py.
//
//   python -m tests.parity.make_ear_reference   # once, writes data/parity/ear/
//   node tests/parity/ear_parity.mjs
//
// Continuous outputs: worst |js - py| relative to the fixture's max |value| (TOL, as in parity.mjs).
// Lengths are discrete: exact agreement.

import { readFileSync } from "node:fs";
import { renderBinaural } from "../../web/ear.js";

const DIR = new URL("../../data/parity/ear/", import.meta.url);
const TOL = 1e-6;

const f64 = (f) => { const b = readFileSync(new URL(f, DIR)); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };

function relErr(a, b) {
  let worst = 0, scale = 0;
  for (const v of b) scale = Math.max(scale, Math.abs(v));
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return worst / (scale || 1);
}

const manifest = JSON.parse(readFileSync(new URL("manifest.json", DIR)));
let fail = 0;

for (const { name, kind } of manifest) {
  if (kind !== "render_binaural") continue;
  const meta = JSON.parse(readFileSync(new URL(`${name}.json`, DIR)));
  const sources = meta.sources.map((s, i) => ({
    signal: f64(`${name}.src${i}.f64`), azimuthDeg: s.azimuth_deg, distanceM: s.distance_m,
    preset: s.preset, gainDb: s.gain_db,
  }));
  const { left, right } = renderBinaural(sources);
  const pyL = f64(`${name}.left.f64`), pyR = f64(`${name}.right.f64`);
  const msgs = [];
  if (left.length !== right.length || left.length !== pyL.length) msgs.push(`length ${left.length}/${right.length} vs ${pyL.length}`);
  const eL = left.length === pyL.length ? relErr(left, pyL) : Infinity;
  const eR = right.length === pyR.length ? relErr(right, pyR) : Infinity;
  if (!(eL <= TOL) || !(eR <= TOL)) msgs.push("above tolerance");
  fail += msgs.length > 0;
  console.log(`${name.padEnd(14)} L ${eL.toExponential(1)}  R ${eR.toExponential(1)}  ${msgs.length ? "FAIL " + msgs.join("; ") : "ok"}`);
}

console.log(fail ? `\nEAR PARITY FAIL (${fail} fixtures)` : "\nEAR PARITY OK");
process.exit(fail ? 1 : 0);
