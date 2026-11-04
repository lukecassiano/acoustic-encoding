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
  presetFadeSurvivesMoves() {
    const sr = EAR_SR, N = Math.round(RAMP_S * sr), dc = 0.5, B = 64;
    const spec = (az, d, preset) => [{ azimuthDeg: az, distanceM: d, preset, gainDb: 0 }];
    const mk = () => { const r = new Renderer(sr); r.setSources(spec(0, 1, "studio")); return r; };
    const out = [];
    const run = (r, n) => { for (let i = 0; i < n; i += B) { const l = new Float64Array(B), rr = new Float64Array(B); r.process([new Float32Array(B).fill(dc)], l, rr); out.push(...l); } };
    const maxJump = (from) => { let m = 0; for (let i = from; i < out.length; i++) m = Math.max(m, Math.abs(out[i] - out[i - 1])); return m; };
    // (a) preset change, then azimuth + distance change 256 samples (~6 ms) later, inside the fade
    let r = mk(); run(r, 4416); const base = out.length;
    r.setSources(spec(0, 1, "subwoofer")); run(r, 256);
    const xk0 = r.src[0].xk;
    r.setSources(spec(40, 2, "subwoofer"));
    assert.equal(r.src[0].xk, xk0, "(a) a move does not restart the crossfade");
    assert.ok(r.src[0].prev, "(a) the old chain is kept until the fade ends");
    run(r, 4416);
    assert.equal(r.src[0].prev, null, "(a) fade completed");
    const fresh = new Renderer(sr); fresh.setSources(spec(40, 2, "subwoofer"));
    const fl = new Float64Array(8820), fr = new Float64Array(8820); fresh.process([new Float32Array(8820).fill(dc)], fl, fr);
    assert.ok(Math.abs(out[out.length - 1] - fl[8819]) < 1e-6, "(a) fade completes at the new preset and position");
    // bound: the level change (1 m -> 2 m gain halves) over one ramp, plus the preset difference over one ramp
    const ja = maxJump(base), bound = (dc + Math.max(...out.slice(base).map(Math.abs))) / N * 1.5;
    assert.ok(ja <= bound, `(a) jump ${ja} > ${bound}`);
    // (b) two preset changes within one ramp
    out.length = 0; r = mk(); run(r, 4416);
    const base2 = out.length;
    r.setSources(spec(0, 1, "subwoofer")); run(r, 256);
    r.setSources(spec(0, 1, "horn")); run(r, 256);
    r.setSources(spec(0, 1, "studio"));
    assert.ok(r.src[0].prev && r.src[0].queued === "studio", "(b) second change is queued behind the running fade");
    run(r, 4416);
    assert.ok(out.every(Number.isFinite));
    const jb = maxJump(base2), boundB = 2 * dc / N * 1.5;
    assert.ok(jb <= boundB, `(b) jump ${jb} > ${boundB}`);
    assert.ok(Math.abs(out[out.length - 1] - dc) < 1e-6, "(b) ends at the last preset (studio = pass-through)");
    console.log(`  presetFade: jump (a) ${ja.toExponential(2)} <= ${bound.toExponential(2)}; (b) ${jb.toExponential(2)} <= ${boundB.toExponential(2)}`);
  },

  processDoesNotAllocate() {
    const r = new Renderer(EAR_SR);
    r.setSources([{ azimuthDeg: 30, distanceM: 2, preset: "laptop" }, { azimuthDeg: -50, distanceM: 3, preset: "horn" }]);
    const ins = [new Float32Array(128).fill(0.1), new Float32Array(128).fill(0.1)], l = new Float64Array(128), rr = new Float64Array(128);
    for (let i = 0; i < 2000; i++) r.process(ins, l, rr);  // warm up
    globalThis.gc?.();
    const before = process.memoryUsage().heapUsed;
    for (let i = 0; i < 10000; i++) r.process(ins, l, rr);
    const grew = process.memoryUsage().heapUsed - before;
    console.log(`  process x10000: heap grew ${grew} bytes${globalThis.gc ? "" : " (run with --expose-gc for a tight check)"}`);
    assert.ok(grew < 1e6, `heap grew ${grew}`);
  },

  endSourceCutsTailsLikeOffline() {
    // with endSource at each source's own length, the stream equals renderBinaural over its whole output,
    // tail included (offline filters each source over its own length only)
    for (const name of ["two_sources", "horn_offaxis"]) {
      const specs = loadFixture(name);
      const ref = renderBinaural(specs);
      const r = new Renderer(EAR_SR);
      r.setSources(specs.map(({ signal, ...p }) => p));
      const n = ref.left.length, L = new Float64Array(n), R = new Float64Array(n);
      let i = 0;
      while (i < n) {
        let m = Math.min(128, n - i);
        for (const s of specs) if (s.signal.length > i && s.signal.length < i + m) m = s.signal.length - i;
        const ins = specs.map((s) => { const b = new Float32Array(m); if (i < s.signal.length) b.set(s.signal.subarray(i, Math.min(i + m, s.signal.length))); return b; });
        r.process(ins, L.subarray(i, i + m), R.subarray(i, i + m));
        i += m;
        specs.forEach((s, k) => { if (s.signal.length === i) r.endSource(k); });
      }
      track("endSource", Math.max(dev(L, ref.left), dev(R, ref.right)));
    }
    assert.ok(worst.endSource <= TOL, `endSource ${worst.endSource}`);
    // refuses during a preset crossfade, and for a missing source
    const r = new Renderer(EAR_SR);
    r.setSources([{ azimuthDeg: 0, distanceM: 1, preset: "studio" }]);
    r.setSources([{ azimuthDeg: 0, distanceM: 1, preset: "horn" }]);
    assert.throws(() => r.endSource(0), /crossfade/);
    assert.throws(() => r.endSource(3), RangeError);
  },

  pushAfterFlushThrows() {
    const s = new CochleaStream(EAR_SR); s.flush();
    assert.throws(() => s.push(new Float32Array(4), new Float32Array(4)), /flushed/);
  },
};

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log(`ok   ${name}`); } catch (e) { fail++; console.log(`FAIL ${name}\n${e.stack}`); }
}
console.log("worst deviation:", Object.entries(worst).map(([k, v]) => `${k} ${v.toExponential(1)}`).join("  "));
process.exit(fail ? 1 : 0);
