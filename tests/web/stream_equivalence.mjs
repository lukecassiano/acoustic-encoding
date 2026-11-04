// Streaming Renderer / CochleaStream against the offline web/ear.js: node tests/web/stream_equivalence.mjs
// Fixtures: data/parity/ear/ (source signals + configs); the comparison target is offline JS, to 1e-9.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { cochlea, cues, renderBinaural } from "../../web/ear.js";
import { EAR_SR, N_CH } from "../../web/ear-constants.js";
import { CochleaStream, RAMP_S, Renderer } from "../../web/ear-stream.js";

const DIR = new URL("../../data/parity/ear/", import.meta.url);
const f64 = (f) => { const b = readFileSync(new URL(f, DIR)); return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const TOL = 1e-9;
const worst = {};
const track = (k, e) => { worst[k] = Math.max(worst[k] ?? 0, e); };

// worst |a - b| / max(1, max |b|); NaN must coincide.
function dev(a, b) {
  assert.equal(a.length, b.length, "length");
  let w = 0, s = 1;
  for (let i = 0; i < b.length; i++) if (!Number.isNaN(b[i])) s = Math.max(s, Math.abs(b[i]));
  for (let i = 0; i < b.length; i++) {
    assert.equal(Number.isNaN(a[i]), Number.isNaN(b[i]), `NaN mask at ${i}`);
    if (!Number.isNaN(b[i])) w = Math.max(w, Math.abs(a[i] - b[i]));
  }
  return w / s;
}

function loadFixture(name) {
  const cfg = JSON.parse(readFileSync(new URL(`${name}.json`, DIR)));
  return cfg.sources.map((s, i) => ({
    signal: Float32Array.from(f64(`${name}.src${i}.f64`).subarray(0, s.n)),
    azimuthDeg: s.azimuth_deg, distanceM: s.distance_m, preset: s.preset, gainDb: s.gain_db,
  }));
}

function pushBlocks(stream, L, R, sizes) {
  const acc = { env: [[], []], phon: [[], []], itdS: [], ildDb: [], prominence: [] };
  for (let c = 0; c < N_CH; c++) { acc.env[0].push([]); acc.env[1].push([]); acc.itdS.push([]); acc.ildDb.push([]); acc.prominence.push([]); }
  const take = (r) => {
    for (let e = 0; e < 2; e++) { for (let c = 0; c < N_CH; c++) acc.env[e][c].push(...r.env[e][c]); acc.phon[e].push(...r.phon[e]); }
    for (let c = 0; c < N_CH; c++) { acc.itdS[c].push(...r.itdS[c]); acc.ildDb[c].push(...r.ildDb[c]); acc.prominence[c].push(...r.prominence[c]); }
  };
  let i = 0, k = 0;
  while (i < L.length) {
    const n = Math.min(sizes[k++ % sizes.length], L.length - i);
    take(stream.push(L.subarray(i, i + n), R.subarray(i, i + n)));
    i += n;
  }
  take(stream.flush());
  return acc;
}

const tests = {
  staticConfigEqualsOffline() {
    for (const name of ["noise_front", "horn_offaxis", "two_sources", "rear_close", "tone_left"]) {
      const specs = loadFixture(name);
      const longest = Math.max(...specs.map((s) => s.signal.length));
      // offline cuts each source's filter ringing at the source's own length; a stream cannot know a source
      // has ended, so the reference gets every source zero-padded to the longest (same input to both)
      const padded = (sig) => { const p = new Float64Array(longest); p.set(sig); return p; };
      const ref = renderBinaural(specs.map((s) => ({ ...s, signal: padded(s.signal) })));
      const r = new Renderer(EAR_SR);
      r.setSources(specs.map(({ signal, ...p }) => p));
      const L = new Float64Array(longest), R = new Float64Array(longest);
      for (let i = 0; i < longest; i += 128) {
        const n = Math.min(128, longest - i);
        const ins = specs.map((s) => { const b = new Float32Array(n); b.set(s.signal.subarray(i, Math.min(i + n, s.signal.length))); return b; });
        r.process(ins, L.subarray(i, i + n), R.subarray(i, i + n));
      }
      track("renderer", Math.max(dev(L, ref.left.subarray(0, longest)), dev(R, ref.right.subarray(0, longest))));

      // cochlea stream on the (float32) rendered ears, ragged block sizes, against offline cochlea/cues
      const l32 = Float32Array.from(L), r32 = Float32Array.from(R);
      const cl = cochlea(Float64Array.from(l32)), cr = cochlea(Float64Array.from(r32));
      const cu = cues(cl, cr, EAR_SR);
      const acc = pushBlocks(new CochleaStream(EAR_SR), l32, r32, [128, 1000, 7, 441, 4096, 1]);
      for (const [e, o] of [[0, cl], [1, cr]]) {
        for (let c = 0; c < N_CH; c++) track("env", dev(acc.env[e][c], o.env[c]));
        track("phon", dev(acc.phon[e], o.loud.phon));
      }
      for (let c = 0; c < N_CH; c++) {
        track("itd", dev(acc.itdS[c], cu.itdS[c]));
        track("ild", dev(acc.ildDb[c], cu.ildDb[c]));
        track("prominence", dev(acc.prominence[c], cu.prominence[c]));
      }
      // cues:false returns the frames and no windows
      const nc = pushBlocks(new CochleaStream(EAR_SR, { cues: false }), l32, r32, [4410]);
      for (let c = 0; c < N_CH; c++) { assert.equal(nc.itdS[c].length, 0); track("env_nocues", dev(nc.env[0][c], cl.env[c])); }
      track("phon_nocues", dev(nc.phon[1], cr.loud.phon));
    }
    for (const [k, v] of Object.entries(worst)) assert.ok(v <= TOL, `${k} ${v}`);
  },

  clampAndSmooth() {
    const sr = EAR_SR, N = Math.round(RAMP_S * sr), dc = 0.5;
    const r = new Renderer(sr);
    const spec = (d) => [{ azimuthDeg: 0, distanceM: d, preset: "studio", gainDb: 0 }];
    const run = (n, out) => { const l = new Float64Array(n), rr = new Float64Array(n); r.process([new Float32Array(n).fill(dc)], l, rr); out.push(...l); return l[n - 1]; };
    const out = [];
    r.setSources(spec(1));
    const settle = run(4410, out);
    const levels = [settle];
    const steps = [0, 50];                       // 1 m -> 0 (clamped 0.1) -> 50 (clamped 20)
    for (const d of steps) { r.setSources(spec(d)); levels.push(run(8820, out)); }
    assert.ok(out.every(Number.isFinite), "finite");
    const fresh = (d) => { const q = new Renderer(sr); q.setSources(spec(d)); const l = new Float64Array(8820), rr = new Float64Array(8820); q.process([new Float32Array(8820).fill(dc)], l, rr); return l[8819]; };
    assert.ok(Math.abs(levels[1] - fresh(0.1)) < 1e-9, "0 m clamps to 0.1 m");
    assert.ok(Math.abs(levels[2] - fresh(20)) < 1e-9, "50 m clamps to 20 m");
    assert.ok(Math.abs(levels[1] / levels[0] - 10) < 1e-6 && Math.abs(levels[2] / levels[0] - 0.05) < 1e-6, "1/r gain");
    let maxJump = 0;
    // scan both moves; the initial switch-on step (before sample 4410, DC settled by then) is excluded
    for (let i = 4411; i < out.length; i++) maxJump = Math.max(maxJump, Math.abs(out[i] - out[i - 1]));
    const bound = Math.max(Math.abs(levels[1] - levels[0]), Math.abs(levels[2] - levels[1])) / N;
    assert.ok(maxJump <= bound * (1 + 1e-9), `jump ${maxJump} > ramp ${bound}`);
    console.log(`  clampAndSmooth: max jump ${maxJump.toExponential(3)} vs ramp bound ${bound.toExponential(3)}`);
  },
};

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log(`ok   ${name}`); } catch (e) { fail++; console.log(`FAIL ${name}\n${e.stack}`); }
}
console.log("worst deviation:", Object.entries(worst).map(([k, v]) => `${k} ${v.toExponential(1)}`).join("  "));
process.exit(fail ? 1 : 0);
