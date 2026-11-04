// Unit tests for web/readout.js on a small synthetic readout (no data/ files needed).
//   node tests/web/readout_unit.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { analysisModel, contributions, featureLabel, GROUPS, NOTICE_SETUP, NOTICE_SHORT, outOfEvidence, pageFeatures, predict, readClip, reasons,
         stability, topFeatures, xbarFromDesign } from "../../web/readout.js";
import { L1_NAMES } from "../../web/ear.js";

const R = 2, NFULL = 66 + 2 * R;
function makeReadout({ coefScale = 1, bootSign = 1, nBoot = 20 } = {}) {
  const nKept = NFULL, coef = Array.from({ length: nKept }, (_, j) => (j === 64 ? 0.5 : j === 66 ? 2 : j === 68 ? 0.4 : 0.01) * coefScale);
  const boot = new Float32Array(nBoot * 2 * (nKept + 1));
  for (let b = 0; b < nBoot; b++) for (let r = 0; r < 2; r++) {
    const o = (b * 2 + r) * (nKept + 1);
    for (let k = 0; k < nKept; k++) boot[o + k] = coef[k] * (k >= 66 && b % 2 ? bootSign : 1);
  }
  const keepPos = new Int32Array(NFULL).map((_, j) => j);
  return {
    R, nFull: NFULL, nKept, keep: Array.from({ length: nKept }, (_, k) => k), keepPos, n_boot: nBoot, boot,
    groupOfKept: Uint8Array.from({ length: nKept }, (_, j) => (j < 66 ? 0 : j < 66 + R ? 1 : 2)),
    mean: new Float64Array(nKept).fill(0), std: new Float64Array(nKept).fill(1),
    coefs: { valence: Float64Array.from(coef), arousal: Float64Array.from(coef) }, intercept: { valence: 5, arousal: 5 },
    train_min: new Array(NFULL).fill(-10), train_max: new Array(NFULL).fill(10),
    config: { azimuth: 0, distance: 1, preset: "studio", gain_db: 0 },
    theory: { valence: { names: ["mode"] }, arousal: { names: ["phon_mean"] } },
    xbar_train_mean: new Array(340).fill(0), design_names: Array.from({ length: 340 }, (_, c) => `f${c % 60}@${1 + Math.floor(c / 60)}`),
  };
}
const SRC = [{ azimuthDeg: 0, distanceM: 1, preset: "studio", gainDb: 0 }];
const CTX = { xbar: Float64Array.from({ length: 340 }, (_, c) => Math.cos(c)), wRegion: Float32Array.from({ length: 340 * R }, (_, i) => Math.sin(i)) };
const x0 = () => Float64Array.from({ length: NFULL }, (_, j) => (j < 66 ? 1 : 1.5));
const tests = {};
const test = (name, fn) => { tests[name] = fn; };

test("readoutRefusesShortClip", () => {
  const ro = makeReadout();
  assert.ok(outOfEvidence(ro, x0(), SRC, 8).includes(NOTICE_SHORT));
  assert.deepEqual(outOfEvidence(ro, x0(), SRC, 9.0), []);
  let called = 0;
  const deps = { designRows: () => { called++; return []; }, pageFeatures: () => { called++; } };
  const res = readClip({ feats: {}, l1: new Float64Array(66), clipSec: 8, readout: ro, bundle: { meta: {}, wRegion: new Float32Array(0) }, sources: SRC }, deps);
  assert.equal(res.status, "too_short");
  assert.deepEqual(res.notices, [NOTICE_SHORT]);
  assert.equal(called, 0);
  const noNaN = (v) => v === null || typeof v !== "object" ? !(typeof v === "number" && Number.isNaN(v)) : Object.values(v).every(noNaN);
  assert.ok(noNaN(res));
  assert.match(NOTICE_SHORT, /9 s/);
});

test("outOfEvidenceFlagsRange", () => {
  const ro = makeReadout();
  ro.train_min = new Array(NFULL).fill(0.02); // silence: L1 envelopes and loudness are at/near zero
  const x = x0();
  for (let j = 0; j < 66; j++) x[j] = 0;
  const out = outOfEvidence(ro, x, SRC, 15);
  assert.equal(out.length, 1);
  assert.match(out[0], /outside the range/);
  assert.deepEqual(outOfEvidence(ro, x0(), SRC, 15), []);
  assert.equal(outOfEvidence(ro, x0(), [{ ...SRC[0], azimuthDeg: 30 }], 15).length, 1);
  assert.equal(outOfEvidence(ro, x0(), [SRC[0], SRC[0]], 15).length, 1);
  assert.deepEqual(outOfEvidence(ro, x0(), [], 15), ["No speaker is playing."]);
  assert.deepEqual(outOfEvidence(ro, x0(), [{ ...SRC[0], azimuthDeg: -0.4, distanceM: 1.005, gainDb: 0.005 }], 15), []);
  assert.equal(outOfEvidence(ro, x0(), [{ ...SRC[0], azimuthDeg: -2 }], 15).length, 1);
  assert.equal(outOfEvidence(ro, x0(), [{ ...SRC[0], preset: "horn" }], 15).length, 1);
});

test("sharedWhenUnstable", () => {
  const stableRo = makeReadout();
  const rs = reasons(stableRo, x0(), new Float64Array(66), CTX);
  assert.equal(rs.valence.stable, true);
  assert.match(rs.valence.text, /^Predicted high valence, mostly from the (acoustic|structural) pathway: .+ and .+\.$/);
  const ro = makeReadout({ bootSign: -1 }); // cortical coefficients flip sign in every other boot row
  const st = stability(ro, x0());
  assert.equal(st.valence.acoustic.stable, false);
  const out = reasons(ro, x0(), new Float64Array(66), {});
  assert.equal(out.valence.stable, false);
  assert.equal(out.valence.text, "Predicted high valence; the credit is shared between the ear and both cortical pathways.");
});

test("listenerSwitchReusesL1", () => {
  const l1 = new Float64Array(66).fill(1), feats = { acoustic: Array.from({ length: 8 }, () => new Float64Array(60)), structural: Array.from({ length: 8 }, () => new Float64Array(8)) };
  const calls = [];
  const deps = {
    designRows: () => Array.from({ length: 8 }, (_, t) => Float64Array.from({ length: 340 }, (_, c) => (t + c) % 7)),
    pageFeatures: (a, xbar, w, r) => { calls.push({ l1: a, xbar }); return pageFeatures(a, xbar, w, r); },
  };
  const bundleA = { meta: {}, wRegion: Float32Array.from({ length: 340 * R }, (_, i) => Math.sin(i)) };
  const bundleB = { meta: {}, wRegion: Float32Array.from({ length: 340 * R }, (_, i) => Math.cos(i)) };
  const ro = makeReadout();
  ro.l0_names = Array.from({ length: 69 }, (_, i) => `n${i}`);
  ro.theory = { valence: { names: ["phon_mean"], mean: [0], std: [1], s_mean: 0, slope: 1, y_mean: 5 } };
  const a = readClip({ feats, l1, clipSec: 15, rawLogRms: -2, readout: ro, bundle: bundleA, sources: SRC }, deps);
  const b = readClip({ feats, l1, clipSec: 15, rawLogRms: -2, readout: ro, bundle: bundleB, sources: SRC }, deps);
  assert.equal(calls.length, 2);
  assert.equal(calls[0].l1, l1);
  assert.equal(calls[1].l1, l1); // the same L1 object, never recomputed
  assert.notDeepEqual(Array.from(a.x.slice(66)), Array.from(b.x.slice(66)));
  assert.deepEqual(Array.from(a.x.slice(0, 66)), Array.from(b.x.slice(0, 66)));
  const src = readFileSync(new URL("../../web/readout.js", import.meta.url), "utf8").replace(/\/\/.*$/gm, "");
  assert.ok(!/\blisten\b/.test(src), "readout.js never calls listen");
});

test("topGroupOpposesNetIsShared", () => {
  const ro = makeReadout(), x = x0();
  x[64] = 2.7; x[66] = -1.5075; x[68] = 3.71; // ear +2, acoustic -3 (largest), structural +1.5: net > 0
  const c = contributions(ro, x).valence, net = predict(ro, x).valence - ro.intercept.valence;
  assert.ok(Math.abs(c.acoustic) > Math.abs(c.ear) && Math.abs(c.acoustic) > Math.abs(c.structural));
  assert.ok(c.acoustic < 0 && net > 0);
  assert.equal(stability(ro, x).valence.acoustic.stable, true); // stable, yet it opposes the net
  const rs = reasons(ro, x, new Float64Array(66), CTX);
  assert.equal(rs.valence.stable, false);
  assert.match(rs.valence.text, /^Predicted high valence; the credit is shared between /);
  const y = x0(); y[66] = 3; // acoustic dominates and agrees with the net: feature sentence
  const ok = reasons(ro, y, new Float64Array(66), CTX);
  assert.equal(ok.valence.stable, true);
  assert.match(ok.valence.text, /^Predicted high valence, mostly from the acoustic pathway/);
});

test("reasonListsOnlyFeaturesPushingTheSameWay", () => {
  const ro = makeReadout(), x = x0();
  const W = Float32Array.from({ length: 340 * R }, (_, i) => Math.sin(i)), xbar = Float64Array.from({ length: 340 }, (_, c) => Math.cos(c));
  const c = contributions(ro, x).valence.structural;
  const f = topFeatures(ro, x, "structural", 99, { xbar, wRegion: W, sameSign: c });
  assert.ok(f.every((v) => Math.sign(v.contrib) === Math.sign(c)));
  assert.ok(f.length < 60);
  const none = topFeatures(ro, x, "ear", 2, { sameSign: -1 });
  assert.equal(none.length, 0);
  const rs = reasons(ro, x, new Float64Array(66), { xbar, wRegion: W });
  assert.deepEqual(rs.valence.tags.length, 1);
  assert.ok(!/ and \./.test(rs.valence.text));
});

test("readClipRequiresRawLogRms", () => {
  const ro = makeReadout();
  const deps = { designRows: () => Array.from({ length: 8 }, () => new Float64Array(340)), pageFeatures };
  const args = { feats: {}, l1: new Float64Array(66), clipSec: 15, readout: ro, bundle: { meta: {}, wRegion: new Float32Array(340 * R) }, sources: SRC };
  assert.throws(() => readClip(args, deps), /rawLogRms/);
  assert.throws(() => readClip({ ...args, rawLogRms: NaN }, deps), /rawLogRms/);
});

test("contributionsAddUp", () => {
  const ro = makeReadout(), x = x0(), c = contributions(ro, x), p = predict(ro, x);
  for (const r of ["valence", "arousal"]) assert.ok(Math.abs(GROUPS.reduce((s, g) => s + c[r][g], 0) + ro.intercept[r] - p[r]) < 1e-12);
});

test("topFeaturesAttributionAddsUpAndLabels", () => {
  const ro = makeReadout();
  const W = Float32Array.from({ length: 340 * R }, (_, i) => Math.sin(i)), xbar = Float64Array.from({ length: 340 }, (_, c) => Math.cos(c));
  const l1 = new Float64Array(66).fill(0.5), x = pageFeatures(l1, xbar, W, R);
  const all = topFeatures(ro, x, "acoustic", 99, { xbar, wRegion: W });
  const total = all.reduce((s, f) => s + f.contrib, 0);
  assert.ok(Math.abs(total - contributions(ro, x).valence.acoustic) < 1e-9);
  assert.equal(all.length, 60); // summed over delays per feature name
  assert.equal(topFeatures(ro, x, "ear", 2).length, 2);
  assert.equal(featureLabel("phon_mean", 68.4), "loudness at the ear (68 phon)");
  assert.equal(featureLabel("mode"), "mode");
  assert.equal(featureLabel("key_clarity"), "key clarity");
  assert.equal(featureLabel("no_such_feature"), "no_such_feature");
  assert.equal(L1_NAMES.length, 66);
});

test("xbarFromDesignMeansRowsFromTrStart", () => {
  const rows = Array.from({ length: 8 }, (_, t) => Float64Array.from([t, 2 * t]));
  assert.deepEqual(Array.from(xbarFromDesign(rows)), [6, 12]);
});

test("analysisGreyedOutOfEvidence", () => {
  const ro = makeReadout();
  ro.heldout = { valence: { r2: 0.494, r: 0.706 }, arousal: { r2: 0.4557, r: 0.678 } };
  const at = (deg, extra = {}) => ({ speakers: [{ id: 1, x: Math.sin(deg * Math.PI / 180), z: -Math.cos(deg * Math.PI / 180),
                                                  preset: "studio", gainDb: 0, sourceId: "probe:major", ...extra }] });
  const off = analysisModel(ro, x0(), new Float64Array(66), at(45), 15);
  assert.equal(off.status, "ok");
  assert.equal(off.greyed, true);
  assert.ok(off.notices.includes(NOTICE_SETUP), "a 45 deg speaker is outside the trained setup");
  assert.equal(off.heldoutText, "held-out R² valence 0.49 · arousal 0.46 (DEAM test songs)");
  const on = analysisModel(ro, x0(), new Float64Array(66), at(0), 15);
  assert.equal(on.greyed, false);
  assert.deepEqual(on.notices, []);
  const p = predict(ro, x0());
  const inScale = (v) => v >= 1 && v <= 9;
  assert.deepEqual(on.dot, { valence: p.valence, arousal: p.arousal, offScale: { valence: !inScale(p.valence), arousal: !inScale(p.arousal) } });
  assert.ok(on.dot.offScale.valence, "this synthetic readout predicts above the DEAM scale, and says so");
  assert.equal(on.roomNote, null);
  assert.equal(analysisModel(ro, x0(), new Float64Array(66), at(0), 15, { roomChanged: true }).roomNote, "scored at play start");
  // speakers without a source are not played and do not count
  assert.equal(analysisModel(ro, x0(), new Float64Array(66), { speakers: [...at(0).speakers, { ...at(60).speakers[0], id: 2, sourceId: null }] }, 15).greyed, false);
  const short = analysisModel(ro, null, null, at(0), 8);
  assert.equal(short.status, "too_short");
  assert.equal(short.dot, null);
  assert.deepEqual(short.notices, [NOTICE_SHORT]);
  // contribution bars: three per rating, each marked stable or shared
  const bars = on.bars.valence;
  assert.deepEqual(bars.map((b) => b.group), GROUPS);
  assert.ok(bars.every((b) => typeof b.stable === "boolean" && b.label === (b.stable ? "stable" : "shared")));
  const c = contributions(ro, x0()).valence;
  bars.forEach((b) => assert.equal(b.value, c[b.group]));
});

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log(`ok   ${name}`); } catch (e) { fail++; console.log(`FAIL ${name}\n${e.stack}`); }
}
console.log(fail ? `${fail} FAILED` : "ALL OK");
process.exit(fail ? 1 : 0);
