// Page readout: the simulated listener's own states -> predicted valence and arousal, with exact
// per-group contributions, bootstrap stability and template-filled reasons (spec 7.2, 7.3).
// Mirrors src/perception: levels.py (l0, xbar, TR_START), run.py (page_features) and export.py
// (the coefficient convention). The page never refits: it applies what export.py wrote.
//
//   z = (x[keep] - scaler_mean) / scaler_std        x = [L1 (66) | L2 acoustic (R) | L2 structural (R)]
//   y = z . coef + intercept                        readout_boot.f32: (n_boot, 2, n_kept + 1), axis 1 = ratings
//
// Pure functions; runs in the browser, a worker or Node.

import { erbSpace, L1_NAMES } from "./ear.js";
import { designRows } from "./model.js";
import { RoomState } from "./room.js";

export const TR_START = 5;           // 5 * 1.5 s = 7.5 s (levels.TR_START)
export const MIN_CLIP_SEC = 9;       // levels.MIN_DURATION_S
export const STABLE_FRAC = 0.9;      // spec 7.3
export const GROUPS = ["ear", "acoustic", "structural"];
export const RATINGS = ["valence", "arousal"];
const N_EAR = L1_NAMES.length;       // 66
const N_ACOUSTIC_COLS = 300;         // design columns 0..300 acoustic, 300..340 structural (levels.ACOUSTIC_COLS)
const N_COLS = 340;
const N_L0_ACOUSTIC = 60, N_L0_STRUCTURAL = 8;

// ------------------------------------------------------------------ loading

// Readout of one listener: readout.json + readout_boot.f32 (via get(path) -> Promise<ArrayBuffer>).
export async function loadReadout(get, sub) {
  const doc = JSON.parse(new TextDecoder().decode(await get(`sub-${sub}/readout.json`)));
  const bootBuf = await get(`sub-${sub}/readout_boot.f32`);
  const boot = new Float32Array(bootBuf);
  const nKept = doc.keep.length, R = doc.groups.acoustic.length, nFull = N_EAR + 2 * R;
  if (boot.length !== doc.n_boot * 2 * (nKept + 1)) {
    throw new Error(`readout_boot.f32 has ${boot.length} values, expected ${doc.n_boot} x 2 x ${nKept + 1}`);
  }
  if (doc.scaler_mean.length !== nKept || doc.scaler_std.length !== nKept) throw new Error("readout.json: scaler width");
  const keepPos = new Int32Array(nFull).fill(-1);
  doc.keep.forEach((j, k) => { keepPos[j] = k; });
  const groupOfKept = Uint8Array.from(doc.keep, (j) => (j < N_EAR ? 0 : j < N_EAR + R ? 1 : 2));
  return {
    ...doc, sub, R, nFull, nKept, boot, keepPos, groupOfKept,
    mean: Float64Array.from(doc.scaler_mean), std: Float64Array.from(doc.scaler_std),
    coefs: Object.fromEntries(RATINGS.map((r) => [r, Float64Array.from(doc.coef[r])])),
  };
}

// ------------------------------------------------------------------ levels

// levels.xbar: mean of the design rows from TR_START on (z-scored, nuisance-removed rows from designRows).
export function xbarFromDesign(rows, trStart = TR_START) {
  const n = rows.length - trStart;
  if (n <= 0) throw new RangeError(`xbarFromDesign: ${rows.length} TR rows, need more than ${trStart}`);
  const out = new Float64Array(rows[0].length);
  for (let t = trStart; t < rows.length; t++) for (let c = 0; c < out.length; c++) out[c] += rows[t][c];
  for (let c = 0; c < out.length; c++) out[c] /= n;
  return out;
}

// levels.l0 raw term: log(rms of the raw 22.05 kHz excerpt + 1e-8)
export function rawLogRms(y22) {
  let ss = 0;
  for (let i = 0; i < y22.length; i++) ss += y22[i] * y22[i];
  return Math.log(Math.sqrt(ss / y22.length) + 1e-8);
}

// levels.l0: clip means over TR rows >= TR_START of the 60 acoustic and 8 structural features, then raw_log_rms (69).
export function l0FromFeatures(feats, rawLogRmsValue) {
  const out = new Float64Array(N_L0_ACOUSTIC + N_L0_STRUCTURAL + 1);
  const n = feats.acoustic.length - TR_START;
  if (n <= 0) throw new RangeError(`l0FromFeatures: ${feats.acoustic.length} TR rows, need more than ${TR_START}`);
  for (let t = TR_START; t < feats.acoustic.length; t++) {
    for (let f = 0; f < N_L0_ACOUSTIC; f++) out[f] += feats.acoustic[t][f];
    for (let f = 0; f < N_L0_STRUCTURAL; f++) out[N_L0_ACOUSTIC + f] += feats.structural[t][f];
  }
  for (let f = 0; f < N_L0_ACOUSTIC + N_L0_STRUCTURAL; f++) out[f] /= n;
  out[N_L0_ACOUSTIC + N_L0_STRUCTURAL] = rawLogRmsValue;
  return out;
}

// run.page_features: [L1 | L2 acoustic | L2 structural]; wRegion is (340 x R) row-major.
export function pageFeatures(l1, xbar, wRegion, R) {
  if (l1.length !== N_EAR) throw new RangeError(`pageFeatures: L1 has ${l1.length} values, expected ${N_EAR}`);
  if (xbar.length !== N_COLS || wRegion.length !== N_COLS * R) throw new RangeError("pageFeatures: xbar / W shape");
  const x = new Float64Array(N_EAR + 2 * R);
  x.set(l1);
  for (let c = 0; c < N_COLS; c++) {
    const v = xbar[c], base = N_EAR + (c < N_ACOUSTIC_COLS ? 0 : R);
    for (let r = 0; r < R; r++) x[base + r] += v * wRegion[c * R + r];
  }
  return x;
}

// ------------------------------------------------------------------ readout

function zOf(ro, x) {
  if (x.length !== ro.nFull) throw new RangeError(`readout: x has ${x.length} values, expected ${ro.nFull}`);
  const z = new Float64Array(ro.nKept);
  for (let k = 0; k < ro.nKept; k++) z[k] = (x[ro.keep[k]] - ro.mean[k]) / ro.std[k];
  return z;
}

export function predict(ro, x) {
  const z = zOf(ro, x), out = {};
  for (const r of RATINGS) {
    let y = ro.intercept[r];
    const c = ro.coefs[r];
    for (let k = 0; k < z.length; k++) y += c[k] * z[k];
    out[r] = y;
  }
  return out;
}

// c_g = sum over kept j in g of coef_j z_j; the groups plus the intercept add up to predict().
export function contributions(ro, x) {
  const z = zOf(ro, x), out = {};
  for (const r of RATINGS) {
    const c = ro.coefs[r], s = [0, 0, 0];
    for (let k = 0; k < z.length; k++) s[ro.groupOfKept[k]] += c[k] * z[k];
    out[r] = { ear: s[0], acoustic: s[1], structural: s[2] };
  }
  return out;
}

const sign = (v) => (v > 0 ? 1 : v < 0 ? -1 : 0);

// rank position of each group by |c| (descending; ties by group order)
function ranks(c) {
  const order = [0, 1, 2].sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]) || a - b);
  const rank = [0, 0, 0];
  order.forEach((g, pos) => { rank[g] = pos; });
  return rank;
}

// Group contributions of every bootstrap refit at this x: Float64Array(n_boot * 2 * 3), index (b * 2 + r) * 3 + g.
export function bootContributions(ro, x) {
  const z = zOf(ro, x), n = ro.nKept + 1, out = new Float64Array(ro.n_boot * 2 * 3);
  for (let b = 0; b < ro.n_boot; b++) {
    for (let r = 0; r < 2; r++) {
      const off = (b * 2 + r) * n, o = (b * 2 + r) * 3;
      for (let k = 0; k < ro.nKept; k++) out[o + ro.groupOfKept[k]] += ro.boot[off + k] * z[k];
    }
  }
  return out;
}

// Spec 7.3: a group is stable when it keeps its rank position (|c_g| order) and its sign in >= 90% of the boot rows.
// rankFrac / signFrac: share of rows that agree with the main readout; frac: share that agree on both.
export function stability(ro, x) {
  const main = contributions(ro, x), bc = bootContributions(ro, x), out = {};
  RATINGS.forEach((r, ri) => {
    const c = GROUPS.map((g) => main[r][g]), rm = ranks(c), cnt = GROUPS.map(() => [0, 0, 0]);
    for (let b = 0; b < ro.n_boot; b++) {
      const o = (b * 2 + ri) * 3, row = [bc[o], bc[o + 1], bc[o + 2]], rb = ranks(row);
      for (let g = 0; g < 3; g++) {
        const sr = rb[g] === rm[g], ss = sign(row[g]) === sign(c[g]);
        cnt[g][0] += sr; cnt[g][1] += ss; cnt[g][2] += sr && ss;
      }
    }
    out[r] = Object.fromEntries(GROUPS.map((g, i) => {
      const [a, s, both] = cnt[i].map((v) => v / ro.n_boot);
      return [g, { rankStable: a >= STABLE_FRAC, signStable: s >= STABLE_FRAC, rankFrac: a, signFrac: s, frac: both,
                   stable: both >= STABLE_FRAC, rank: rm[i] }];
    }));
  });
  return out;
}

// ------------------------------------------------------------------ feature labels (fixed map, no free text)

const NOTE = { C: "C", Cs: "C#", D: "D", Ds: "D#", E: "E", F: "F", Fs: "F#", G: "G", Gs: "G#", A: "A", As: "A#", B: "B" };
const FIXED = {
  centroid: "spectral brightness", bandwidth: "spectral spread", rms: "signal level", tempo: "tempo",
  pulse_clarity: "pulse clarity", onset_rate: "onset density", beat_cv: "beat irregularity",
  key_clarity: "key clarity", mode: "mode", roughness: "roughness", harmonic_change: "harmonic change",
};
let CFS = null;
const hz = (ch) => {
  CFS ??= erbSpace();
  const f = CFS[ch];
  return f >= 1000 ? `${(f / 1000).toFixed(1)} kHz` : `${Math.round(f)} Hz`;
};
const phon = (v) => (Number.isFinite(v) ? v.toFixed(0) : "?");

// Label for a feature name; unmapped names fall back to the raw name. value fills {v} where a label has one.
export function featureLabel(name, value) {
  let m;
  if (name === "phon_mean") return `loudness at the ear (${phon(value)} phon)`;
  if (name === "phon_p95") return `peak loudness at the ear (${phon(value)} phon)`;
  if ((m = /^env_(\d+)$/.exec(name))) return `ear energy near ${hz(+m[1])}`;
  if ((m = /^mod_(\d+)$/.exec(name))) return `ear modulation near ${hz(+m[1])}`;
  if ((m = /^mel_(\d+)$/.exec(name))) return `spectral energy (mel band ${+m[1]})`;
  if ((m = /^mfcc_(\d+)$/.exec(name))) return `timbre (MFCC ${+m[1]})`;
  if ((m = /^chroma_(\w+)$/.exec(name)) && NOTE[m[1]]) return `pitch class ${NOTE[m[1]]}`;
  return FIXED[name] ?? name;
}

// ------------------------------------------------------------------ top features

// ctx: { rating = "valence", xbar, wRegion } (xbar and wRegion are needed for the two cortical groups).
// Ear: L1 columns by |coef z|. Cortical: each region's contribution is split over the design columns by
// coef_j / std_j * (xbar_c - xbar_train_mean_c) * W[c, region] (exact up to the constant that the training mean
// absorbs), then summed over delays per feature name ("mel_03@2" -> "mel_03"). Returns the k largest by |contrib|.
// ctx.sameSign (optional, a number): keep only features whose contribution has the sign of that number.
export function topFeatures(ro, x, group, k = 2, { rating = "valence", xbar = null, wRegion = null, sameSign = null } = {}) {
  const gi = GROUPS.indexOf(group);
  if (gi < 0) throw new RangeError(`topFeatures: unknown group ${group}`);
  const coef = ro.coefs[rating];
  const items = [];
  if (gi === 0) {
    for (let j = 0; j < N_EAR; j++) {
      const kp = ro.keepPos[j];
      if (kp < 0) continue;
      items.push({ name: L1_NAMES[j], value: x[j], contrib: coef[kp] * (x[j] - ro.mean[kp]) / ro.std[kp] });
    }
  } else {
    if (!xbar || !wRegion) throw new Error("topFeatures: cortical groups need ctx.xbar and ctx.wRegion");
    const R = ro.R, lo = gi === 1 ? 0 : N_ACOUSTIC_COLS, hi = gi === 1 ? N_ACOUSTIC_COLS : N_COLS;
    const base = N_EAR + (gi - 1) * R, byName = new Map();
    for (let c = lo; c < hi; c++) {
      let w = 0;
      for (let r = 0; r < R; r++) {
        const kp = ro.keepPos[base + r];
        if (kp >= 0) w += coef[kp] / ro.std[kp] * wRegion[c * R + r];
      }
      const name = ro.design_names[c].split("@")[0], e = byName.get(name) ?? { name, value: 0, contrib: 0, n: 0 };
      e.contrib += w * (xbar[c] - ro.xbar_train_mean[c]);
      e.value += xbar[c]; e.n++;
      byName.set(name, e);
    }
    for (const e of byName.values()) items.push({ name: e.name, value: e.value / e.n, contrib: e.contrib });
  }
  const kept = sameSign == null ? items : items.filter((f) => sign(f.contrib) === sign(sameSign) && f.contrib !== 0);
  kept.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
  return kept.slice(0, k);
}

// ------------------------------------------------------------------ theory baseline

// readout.theory_baseline from the exported constants: y_mean + slope * (sum_j (x_j - mean_j) / std_j - s_mean)
export function theoryPredict(ro, l0, l1) {
  const out = {};
  for (const [rating, t] of Object.entries(ro.theory)) {
    let s = 0;
    t.names.forEach((nm, i) => {
      const i1 = L1_NAMES.indexOf(nm), v = i1 >= 0 ? l1[i1] : l0[ro.l0_names.indexOf(nm)];
      if (v === undefined) throw new Error(`theoryPredict: feature ${nm} is in neither L1 nor l0_names`);
      s += (v - t.mean[i]) / t.std[i];
    });
    out[rating] = t.y_mean + t.slope * (s - t.s_mean);
  }
  return out;
}

// ------------------------------------------------------------------ out of evidence

export const NOTICE_SHORT = `The clip is shorter than ${MIN_CLIP_SEC} s; the readout needs at least ${MIN_CLIP_SEC} s of audio.`;
export const NOTICE_SETUP = "The listening setup differs from the one the readout was trained on (one speaker at the front, 1 m, studio preset, 0 dB gain).";
export const NOTICE_SPEAKERS = "More than one speaker: the readout was trained on a single speaker.";

// The readout was trained at exactly 0 deg / 1 m / studio / 0 dB; the tolerances only absorb float noise from room geometry.
export const SETUP_TOL = { azimuthDeg: 0.5, distanceM: 0.01, gainDb: 0.01 };
export const NOTICE_NO_SPEAKER = "No speaker is playing.";

// Reasons the readout has no evidence for this input; [] means in evidence. sources: array of
// { azimuthDeg, distanceM, preset, gainDb } (what RoomState.toSources produces).
export function outOfEvidence(ro, x, sources, clipSec) {
  const out = [];
  if (!(clipSec >= MIN_CLIP_SEC)) out.push(NOTICE_SHORT);
  const src = sources ?? [];
  if (src.length === 0) out.push(NOTICE_NO_SPEAKER);
  else if (src.length > 1) out.push(NOTICE_SPEAKERS);
  else {
    const s = src[0];
    const ok = Math.abs(s.azimuthDeg ?? 0) <= SETUP_TOL.azimuthDeg && Math.abs((s.distanceM ?? 1) - 1) <= SETUP_TOL.distanceM
      && (s.preset ?? "studio") === "studio" && Math.abs(s.gainDb ?? 0) <= SETUP_TOL.gainDb;
    if (!ok) out.push(NOTICE_SETUP);
  }
  const bad = [];
  for (let k = 0; k < ro.nKept; k++) {
    const j = ro.keep[k], v = x[j];
    if (!(v >= ro.train_min[j] && v <= ro.train_max[j])) bad.push(j);
  }
  if (bad.length) {
    const name = (j) => (j < N_EAR ? featureLabel(L1_NAMES[j], x[j]) : `${j < N_EAR + ro.R ? "acoustic" : "structural"}-pathway region ${(j - N_EAR) % ro.R}`);
    out.push(`${bad.length} of ${ro.nKept} inputs fall outside the range the readout was trained on (${bad.slice(0, 3).map(name).join(", ")}${bad.length > 3 ? ", ..." : ""}).`);
  }
  return out;
}

// ------------------------------------------------------------------ reasons

const PHRASE = { ear: "the ear (loudness, modulation)", acoustic: "the acoustic pathway", structural: "the structural pathway" };
const SHORT = { ear: "the ear", acoustic: "the acoustic pathway", structural: "the structural pathway" };
const TAG = { ear: "biology", acoustic: "data", structural: "data" };

function sharedPhrase(groups) {
  if (groups.length === 3) return "the ear and both cortical pathways";
  return groups.map((g) => SHORT[g]).join(" and ");
}

// { valence: { text, tags, stable }, arousal: ... }. ctx: { xbar, wRegion } for the cortical top features.
// The stable top group gets the feature sentence; otherwise the shared sentence names the groups that
// rank in the top two or are themselves unstable.
export function reasons(ro, x, l1, ctx = {}) {
  const pred = predict(ro, x), stab = stability(ro, x), con = contributions(ro, x), out = {};
  for (const rating of RATINGS) {
    const hl = pred[rating] >= ro.intercept[rating] ? "high" : "low", st = stab[rating];
    const top = GROUPS.find((g) => st[g].rank === 0);
    const net = pred[rating] - ro.intercept[rating];
    if (st[top].stable && sign(con[rating][top]) === sign(net)) {
      const feats = topFeatures(ro, x, top, 2, { rating, ...ctx, sameSign: con[rating][top] });
      const list = feats.map((f) => featureLabel(f.name, f.value)).join(" and ");
      out[rating] = { text: `Predicted ${hl} ${rating}, mostly from ${PHRASE[top]}${list ? `: ${list}` : ""}.`, tags: [TAG[top]], stable: true };
    } else {
      const groups = GROUPS.filter((g) => st[g].rank <= 1 || !st[g].stable);
      out[rating] = {
        text: `Predicted ${hl} ${rating}; the credit is shared between ${sharedPhrase(groups)}.`,
        tags: [...new Set(groups.map((g) => TAG[g]))], stable: false,
      };
    }
  }
  return out;
}

// ------------------------------------------------------------------ orchestrator

const DEPS = { designRows, pageFeatures };

// One clip, one listener. feats: extract output (cached per clip), l1: the 66 L1 values (cached per clip; the same
// object is handed to pageFeatures for every listener), bundle: model.js loadBundle output, readout: loadReadout
// output, rawLogRms (required; levels.l0's raw term, from rawLogRms(y22)); sources: ear-spec array. deps lets a test spy on the calls.
// A clip under MIN_CLIP_SEC returns before any feature is computed (its xbar would be empty).
export function readClip({ feats, l1, clipSec, readout, bundle, sources, rawLogRms: rawLog }, deps = DEPS) {
  if (!(clipSec >= MIN_CLIP_SEC)) return { status: "too_short", notices: [NOTICE_SHORT] };
  if (!Number.isFinite(rawLog)) throw new Error("readClip: rawLogRms (of the 22.05 kHz clip) is required");
  const xbar = xbarFromDesign(deps.designRows(feats, bundle.meta));
  const x = deps.pageFeatures(l1, xbar, bundle.wRegion, readout.R);
  const ctx = { xbar, wRegion: bundle.wRegion };
  return {
    status: "ok", x, xbar,
    prediction: predict(readout, x),
    contributions: contributions(readout, x),
    stability: stability(readout, x),
    reasons: reasons(readout, x, l1, ctx),
    theory: theoryPredict(readout, l0FromFeatures(feats, rawLog), l1),
    notices: outOfEvidence(readout, x, sources, clipSec),
  };
}


// ------------------------------------------------------------------ Analysis tab view-model

export const DEAM_SCALE = [1, 9];      // DEAM's 9-point valence and arousal ratings
const GROUP_TAG = TAG;
const num2 = (v) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(2)}`;

// "held-out R² valence 0.49 · arousal 0.46 (DEAM test songs)" for a {valence|arousal: {r2, r}} block.
export function heldoutText(h) {
  return `held-out R² valence ${num2(h.valence.r2)} · arousal ${num2(h.arousal.r2)} (DEAM test songs)`;
}
export const heldoutRText = (h) => `r valence ${num2(h.valence.r)} · arousal ${num2(h.arousal.r)}`;

// Ear specs of the speakers that play in a frozen room (RoomState.snapshot; speakers without a source are
// silent and do not count). An array is taken to be ear specs already.
function specsOfSnapshot(snapshot) {
  if (Array.isArray(snapshot)) return snapshot;
  const r = new RoomState();
  r.speakers = (snapshot?.speakers ?? []).map((s) => ({ ...s }));
  const playing = Object.fromEntries(r.speakers.filter((s) => s.sourceId != null).map((s) => [s.sourceId, true]));
  return r.toSources(playing).map(({ signal, ...spec }) => spec);
}

// What the Analysis panel shows for one clip and one listener (spec 7.2). x: pageFeatures output (null when
// the clip is too short), l1: the 66 L1 values, snapshot: the room at play start, clipSec: clip length.
// opts.clip: readClip's result for the same x (its reasons, theory, contributions and stability are reused);
// opts.ctx ({ xbar, wRegion }): lets reasons be computed here when there is no clip; opts.roomChanged: the
// room moved during playback (the readout scores the play-start room and says so).
//   { status, greyed, notices, dot: {valence, arousal, offScale} | null, heldout, heldoutText, rText,
//     intercept, bars: {rating: [{group, value, stable, frac, label, tag}]}, reasons: [{rating, text, tags,
//     stable}], theory: {dot, heldout, heldoutText, rText, names} | null, roomNote }
export function analysisModel(ro, x, l1, snapshot, clipSec, { clip = null, ctx = null, roomChanged = false } = {}) {
  const out = {
    status: "ok", heldout: ro.heldout, heldoutText: heldoutText(ro.heldout), rText: heldoutRText(ro.heldout),
    intercept: ro.intercept, roomNote: roomChanged ? "scored at play start" : null,
    greyed: false, notices: [], dot: null, bars: null, reasons: null, theory: null,
  };
  if (!(clipSec >= MIN_CLIP_SEC)) return { ...out, status: "too_short", greyed: true, notices: [NOTICE_SHORT] };
  if (!x) throw new Error("analysisModel: x is required for a clip of at least MIN_CLIP_SEC");
  out.notices = outOfEvidence(ro, x, specsOfSnapshot(snapshot), clipSec);
  out.greyed = out.notices.length > 0;
  const pred = clip?.prediction ?? predict(ro, x);
  const [lo, hi] = DEAM_SCALE;
  out.dot = { valence: pred.valence, arousal: pred.arousal,
              offScale: { valence: !(pred.valence >= lo && pred.valence <= hi), arousal: !(pred.arousal >= lo && pred.arousal <= hi) } };
  const con = clip?.contributions ?? contributions(ro, x), st = clip?.stability ?? stability(ro, x);
  out.bars = Object.fromEntries(RATINGS.map((r) => [r, GROUPS.map((g) => ({
    group: g, value: con[r][g], stable: st[r][g].stable, frac: st[r][g].frac,
    label: st[r][g].stable ? "stable" : "shared", tag: GROUP_TAG[g],
  }))]));
  const rs = clip?.reasons ?? (ctx ? reasons(ro, x, l1, ctx) : null);
  if (rs) out.reasons = RATINGS.map((r) => ({ rating: r, ...rs[r] }));
  const th = clip?.theory;
  if (th && ro.theory && RATINGS.every((r) => ro.theory[r]?.heldout && Number.isFinite(th[r]))) {
    const h = Object.fromEntries(RATINGS.map((r) => [r, ro.theory[r].heldout]));
    const value = (nm) => { const i = L1_NAMES.indexOf(nm); return i >= 0 && l1 ? l1[i] : undefined; };
    out.theory = {
      dot: { valence: th.valence, arousal: th.arousal }, heldout: h, heldoutText: heldoutText(h), rText: heldoutRText(h),
      names: Object.fromEntries(RATINGS.map((r) => [r, ro.theory[r].names.map((nm) => featureLabel(nm, value(nm)))])),
    };
  }
  return out;
}
