// Parity: web/ear.js against src/ear/room.py, cochlea.py and brainstem.py, stage by stage.
//
//   python -m tests.parity.make_ear_reference   # once, writes data/parity/ear/
//   node tests/parity/ear_parity.mjs
//
// Continuous stages: worst |js - py| relative to the stage's max |value| (TOL, as in parity.mjs).
// Discrete outputs (lengths, frame/window counts, the ITD NaN mask): exact agreement.
// Each fixture's ear signals are Python's (identical inputs), so every stage is judged on its own;
// render_binaural fixtures check the room stage first and then listen() end to end.

import { readFileSync } from "node:fs";
import { butterBandSos, cochlea, erbSpace, hcLowpass, hear, headItdS, isoWeights, l1FromFrames, l1Summary, L1_NAMES,
         listen, MOD_HI_HZ, MOD_LO_HZ, MOD_ORDER, renderBinaural, sosfiltfilt }
  from "../../web/ear.js";
import { EAR_SR, FRAME_S, N_CH, PHON_LOW_EPS, PHON_LOW_EXP, PHON_LOW_SCALE, PHON_REF } from "../../web/ear-constants.js";

const DIR = new URL("../../data/parity/ear/", import.meta.url);
const TOL = 1e-6;
const verbose = process.argv.includes("--verbose");

const f64 = (f) => { const b = readFileSync(new URL(f, DIR)); return new Float64Array(b.buffer, b.byteOffset, b.byteLength / 8); };

// js: array or array of rows; py: flat Float64Array. NaN must coincide exactly; NaNs are excluded from the error.
function relErr(js, py) {
  const a = ArrayBuffer.isView(js) || typeof js[0] === "number" ? Array.from(js) : js.flatMap((r) => Array.from(r));
  if (a.length !== py.length) return { err: Infinity, note: `length ${a.length} vs ${py.length}` };
  let worst = 0, scale = 0, nanMismatch = 0;
  for (const v of py) if (!Number.isNaN(v)) scale = Math.max(scale, Math.abs(v));
  for (let i = 0; i < a.length; i++) {
    const na = Number.isNaN(a[i]), nb = Number.isNaN(py[i]);
    if (na !== nb) nanMismatch++;
    else if (!na) worst = Math.max(worst, Math.abs(a[i] - py[i]));
  }
  const err = Number.isFinite(worst) ? worst / (scale || 1) : Infinity;
  return nanMismatch ? { err: Infinity, note: `NaN mask differs at ${nanMismatch}` } : { err };
}

let fail = 0;
const report = (label, r) => {
  const bad = !(r.err <= TOL);
  fail += bad;
  if (bad || verbose) console.log(`  ${label.padEnd(22)} ${Number.isFinite(r.err) ? r.err.toExponential(1) : "inf"}  ${bad ? "FAIL " + (r.note ?? "") : "ok"}`);
  return r.err;
};
const check = (label, cond, note) => { if (!cond) { fail++; console.log(`  ${label.padEnd(22)} FAIL ${note}`); } };
const worstPerStage = {};
const track = (stage, e) => { worstPerStage[stage] = Math.max(worstPerStage[stage] ?? 0, e); };

// ---- shared stages
const shared = JSON.parse(readFileSync(new URL("shared.json", DIR)));
console.log("shared");
track("cfs", report("cfs", relErr(erbSpace(), f64("cfs.f64"))));
track("iso226_w", report("iso226_w", relErr(isoWeights(erbSpace()), f64("iso226_w.f64"))));
{
  const [b, a] = hcLowpass(shared.hc_ba.sr);
  track("hc_ba", report("hc_ba", relErr([...b, ...a], Float64Array.from([...shared.hc_ba.b, ...shared.hc_ba.a]))));
}
{
  const js = shared.head_itd.map((h) => headItdS(h.azimuth_deg));
  track("head_itd_s", report("head_itd_s", relErr(js, Float64Array.from(shared.head_itd.map((h) => h.itd_s)))));
}
{
  const sos = butterBandSos(MOD_ORDER, MOD_LO_HZ, MOD_HI_HZ, 1 / FRAME_S);
  track("mod_sos", report("mod_sos", relErr(sos.flatMap((r) => Array.from(r)), Float64Array.from(shared.mod_sos.flat()))));
  const [rows, cols] = shared.sosfiltfilt_shape, m = f64("sosfiltfilt.in.f64"), py = f64("sosfiltfilt.out.f64");
  const js = Array.from({ length: rows }, (_, i) => sosfiltfilt(sos, m.slice(i * cols, (i + 1) * cols)));
  track("sosfiltfilt", report("sosfiltfilt", relErr(js, py)));
  check("L1_NAMES", L1_NAMES.length === 66 && L1_NAMES[0] === "env_00" && L1_NAMES[32] === "mod_00" && L1_NAMES[65] === "phon_p95", "names");
}
{
  let msg = null;
  try { renderBinaural([]); } catch (e) { msg = e.message; }
  check("renderBinaural([])", msg !== null && !/RangeError|invalid array length/i.test(msg), `expected a clear Error, got ${msg}`);
}

// ---- fixtures
const manifest = JSON.parse(readFileSync(new URL("manifest.json", DIR)));
for (const { name, kind } of manifest) {
  const meta = JSON.parse(readFileSync(new URL(`${name}.json`, DIR)));
  const before = fail;
  console.log(name);
  const pyL = f64(`${name}.left.f64`), pyR = f64(`${name}.right.f64`);
  let sources = null;
  if (kind === "render_binaural") {
    sources = meta.sources.map((s, i) => ({
      signal: f64(`${name}.src${i}.f64`), azimuthDeg: s.azimuth_deg, distanceM: s.distance_m,
      preset: s.preset, gainDb: s.gain_db,
    }));
    const { left, right } = renderBinaural(sources);
    check("render length", left.length === pyL.length && right.length === pyR.length, `${left.length}/${right.length} vs ${pyL.length}`);
    track("render", report("render left", relErr(left, pyL)));
    track("render", report("render right", relErr(right, pyR)));
  }

  if (meta.lite) {  // long fixture: env, phon (pins long-signal gammatone drift) and the L1 summary only
    const co = { left: cochlea(pyL, EAR_SR), right: cochlea(pyR, EAR_SR) };
    for (const ear of ["left", "right"]) {
      check(`${ear} n_frames`, co[ear].env[0].length === meta.n_frames, `${co[ear].env[0].length} vs ${meta.n_frames}`);
      track("env_long", report(`${ear} env`, relErr(co[ear].env, f64(`${name}.${ear}.env.f64`))));
      track("phon_long", report(`${ear} phon`, relErr(co[ear].loud.phon, f64(`${name}.${ear}.phon.f64`))));
    }
    const py = f64(`${name}.l1.f64`), js = l1Summary(co);
    check("l1 length", js.length === 66 && py.length === 66, `${js.length}/${py.length}`);
    track("l1", report("l1", relErr(js, py)));
    track("l1", report("l1FromFrames", relErr(l1FromFrames(co.left.env, co.right.env, co.left.loud.phon, co.right.loud.phon), py)));
    if (fail === before) console.log("  ok");
    continue;
  }
  const out = hear(pyL, pyR, EAR_SR);
  for (const ear of ["left", "right"]) {
    const co = out[ear];
    check(`${ear} n_frames`, co.env[0].length === meta.n_frames, `${co.env[0].length} vs ${meta.n_frames}`);
    for (const stage of ["bm", "hc", "env"]) track(stage, report(`${ear} ${stage}`, relErr(co[stage], f64(`${name}.${ear}.${stage}.f64`))));
    for (const stage of ["sone", "specific"]) track(stage, report(`${ear} ${stage}`, relErr(co.loud[stage], f64(`${name}.${ear}.${stage}.f64`))));
    // phon switches formula at sone = 1 with a 0.007-phon step. Where Python's sone is within TOL of 1
    // (tone_1k_40db sits there by calibration: |sone - 1| ~ 1e-14), either side is a tie; the expected
    // value there is the branch JS took, evaluated at Python's sone. Everywhere else: Python's phon.
    const pySone = f64(`${name}.${ear}.sone.f64`), expPhon = Float64Array.from(f64(`${name}.${ear}.phon.f64`));
    let ties = 0;
    for (let t = 0; t < expPhon.length; t++) {
      const s = pySone[t], js = co.loud.sone[t];
      if (Math.abs(s - 1) <= TOL && (s >= 1) !== (js >= 1)) {
        ties++;
        expPhon[t] = Math.max(js >= 1 ? PHON_REF + 10 * Math.log2(Math.max(s, 1)) : PHON_LOW_SCALE * (s + PHON_LOW_EPS) ** PHON_LOW_EXP, 0);
      }
    }
    track("phon", report(`${ear} phon`, relErr(co.loud.phon, expPhon)));
    if (ties && (verbose || ear === "left")) console.log(`  ${ear} phon: ${ties}/${expPhon.length} frames at the sone = 1 branch tie (either branch accepted)`);
  }
  check("n_win", out.cues.itdS.length === N_CH && out.cues.itdS[0].length === meta.n_win, `${out.cues.itdS[0]?.length} vs ${meta.n_win}`);
  track("itd_s", report("itd_s", relErr(out.cues.itdS, f64(`${name}.itd_s.f64`))));
  track("ild_db", report("ild_db", relErr(out.cues.ildDb, f64(`${name}.ild_db.f64`))));
  track("prominence", report("prominence", relErr(out.cues.prominence, f64(`${name}.prominence.f64`))));
  track("spl_db", report("spl_db", relErr(out.splDb, Float64Array.from(meta.spl_db))));

  if (name === "silence") {
    check("silence itd all NaN", out.cues.itdS.every((r) => r.every(Number.isNaN)), "some ITD finite");
    check("silence sone 0", out.left.loud.sone.every((v) => v === 0), "nonzero sone");
    // Python's phon at sone 0 is PHON_LOW_SCALE * PHON_LOW_EPS ** PHON_LOW_EXP (2.797), not 0: match Python.
    const py = f64("silence.left.phon.f64");
    check("silence phon = python", out.left.loud.phon.every((v, i) => v === py[i]), "phon differs from Python");
  }
  if (sources && name === "noise_front") {  // listen() wiring: JS room + JS ear, end to end
    const l = listen(sources);
    track("listen", report("listen left sone", relErr(l.left.loud.sone, f64(`${name}.left.sone.f64`))));
    track("listen", report("listen itd_s", relErr(l.cues.itdS, f64(`${name}.itd_s.f64`))));
  }
  if (fail === before) console.log("  ok");
}

console.log("\nworst relative error per stage:");
for (const [k, v] of Object.entries(worstPerStage)) console.log(`  ${k.padEnd(12)} ${v.toExponential(2)}`);

// ---- informational: 45 s of noise through listen()
if (!process.argv.includes("--no-timing")) {
  let s = 1;
  const rand = () => (s = (s * 16807) % 2147483647) / 2147483647 - 0.5;
  const sig = Float64Array.from({ length: 45 * EAR_SR }, rand);
  const t0 = performance.now();
  const r = listen([{ signal: sig, azimuthDeg: 30, distanceM: 1.5, preset: "studio" }]);
  console.log(`\ntiming: 45 s of noise through listen(): ${((performance.now() - t0) / 1000).toFixed(1)} s (JS, informational; ${r.cues.itdS[0].length} cue windows)`);
}

console.log(fail ? `\nEAR PARITY FAIL (${fail} checks)` : "\nEAR PARITY OK");
process.exit(fail ? 1 : 0);
