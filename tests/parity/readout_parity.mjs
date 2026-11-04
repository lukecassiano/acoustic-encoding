// End-to-end parity: the page readout against src/perception, for listeners 001 and 003 on four clips.
//
//   python -m tests.parity.make_readout_reference   # once, writes data/parity/readout/
//   node tests/parity/readout_parity.mjs [--verbose]
//
// Chain per clip: y22 -> prepare -> extract -> designRows -> xbarFromDesign -> pageFeatures, and
// y44 -> listen -> l1Summary, then predict / contributions / stability / theoryPredict against Python's.
// Reads the real local bundles in data/web (gitignored). Continuous stages: worst |js - py| relative to
// the stage's max |value|; stability fractions (and ranks) must match exactly.

import { readFileSync } from "node:fs";
import { extract, prepare } from "../../web/features.js";
import { designRows, loadBundle } from "../../web/model.js";
import { l1Summary, listen } from "../../web/ear.js";
import { bootContributions, contributions, GROUPS, l0FromFeatures, loadReadout, pageFeatures, predict, rawLogRms,
         RATINGS, reasons, stability, theoryPredict, xbarFromDesign } from "../../web/readout.js";

const DIR = new URL("../../data/parity/readout/", import.meta.url);
const WEB = new URL("../../data/web/", import.meta.url);
const TOL = { l1: 1e-6, xbar: 1e-5, l0: 1e-6, x: 1e-5, pred: 1e-5, contrib: 1e-5, boot: 1e-5, theory: 1e-5 };
const verbose = process.argv.includes("--verbose");

const f64 = (f) => { const b = readFileSync(new URL(f, DIR)); return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const get = async (p) => { const b = readFileSync(new URL(p, WEB)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };

function relErr(js, py) {
  const a = Array.from(js), b = Array.from(py);
  if (a.length !== b.length) return Infinity;
  let worst = 0, scale = 0;
  for (const v of b) scale = Math.max(scale, Math.abs(v));
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  return Number.isFinite(worst) ? worst / (scale || 1) : Infinity;
}

let fail = 0;
const worst = {};
function check(stage, label, js, py) {
  const e = relErr(js, py), bad = !(e <= TOL[stage]);
  fail += bad;
  worst[stage] = Math.max(worst[stage] ?? 0, e);
  if (bad || verbose) console.log(`  ${label.padEnd(34)} ${e.toExponential(1)} ${bad ? "FAIL" : "ok"}`);
}
function exact(label, a, b) {
  if (a !== b) { fail++; console.log(`  ${label.padEnd(34)} FAIL ${a} vs ${b}`); }
}

const manifest = JSON.parse(readFileSync(new URL("manifest.json", DIR)));
const listeners = {};
for (const sub of manifest.subs) listeners[sub] = { bundle: await loadBundle(get, sub), readout: await loadReadout(get, sub) };
const samples = [];

for (const { name } of manifest.clips) {
  const py = JSON.parse(readFileSync(new URL(`${name}.json`, DIR)));
  const y22 = f64(`${name}.y22.f64`), y44 = f64(`${name}.y44.f64`);
  console.log(name);
  const feats = extract(prepare(y22));
  const l1 = l1Summary(listen([{ signal: y44, azimuthDeg: 0, distanceM: 1, preset: "studio", gainDb: 0 }]));
  check("l1", "L1", l1, py.l1);
  const l0 = l0FromFeatures(feats, rawLogRms(y22));
  check("l0", "L0", l0, py.l0);
  for (const sub of manifest.subs) {
    const { bundle, readout } = listeners[sub], ref = py.listeners[sub], tag = `${sub}`;
    const xbar = xbarFromDesign(designRows(feats, bundle.meta));
    if (sub === manifest.subs[0]) check("xbar", "xbar", xbar, py.xbar);
    const x = pageFeatures(l1, xbar, bundle.wRegion, readout.R);
    check("x", `${tag} page features`, x, ref.x);
    const pred = predict(readout, x), con = contributions(readout, x), stab = stability(readout, x);
    // Python references use Python's own L1 / xbar; JS-from-JS values differ by the L1 / xbar stage errors only.
    check("pred", `${tag} prediction`, RATINGS.map((r) => pred[r]), RATINGS.map((r) => ref.pred[r]));
    check("contrib", `${tag} contributions`, RATINGS.flatMap((r) => GROUPS.map((g) => con[r][g])),
          RATINGS.flatMap((r) => GROUPS.map((g) => ref.contrib[r][g])));
    check("boot", `${tag} boot group contributions`, bootContributions(readout, x), ref.boot_contrib.flat(2));
    for (const r of RATINGS) for (const g of GROUPS) {
      exact(`${tag} ${r} ${g} rank`, stab[r][g].rank, ref.stability[r][g].rank);
      for (const k of ["rankFrac", "signFrac", "frac"]) exact(`${tag} ${r} ${g} ${k}`, stab[r][g][k], ref.stability[r][g][k]);
    }
    const th = theoryPredict(readout, l0, l1);
    check("theory", `${tag} theory`, RATINGS.map((r) => th[r]), RATINGS.map((r) => ref.theory[r]));
    if (name === "jazz" || name === "probe30") samples.push([name, sub, reasons(readout, x, l1, { xbar, wRegion: bundle.wRegion })]);
  }
}
console.log("worst relative error per stage:", Object.entries(worst).map(([k, v]) => `${k} ${v.toExponential(1)}`).join("  "));
console.log("sample reasons:");
for (const [n, s, rs] of samples) for (const r of RATINGS) console.log(`  ${n}/${s} ${rs[r].tags.join("+")}${rs[r].stable ? "" : " (shared)"}: ${rs[r].text}`);
console.log(fail ? `READOUT PARITY FAIL (${fail})` : "READOUT PARITY OK");
process.exit(fail ? 1 : 0);
