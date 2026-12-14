// Ear worker: the live cochlea and brainstem for the Listen tab, and the offline play-start L1.
//
//   in:  { type: "port" } + ports[0]     MessagePort from web/room-worklet.js, which sends
//                                        { type: "start" | "block" | "end", id, l, r } (44.1 kHz binaural)
//        { type: "offline", id, specs, signals }   the play-start configuration (ear specs, 44.1 kHz signals)
//   out: { type: "frame", id, n, env, phon, itd, ild, spl, trace, t, dropped }  per worklet block (~43 Hz), display only:
//          env    [left, right] Float32Array(n * N_CH), frame-major: the block's n new 10 ms hair-cell envelopes
//          phon   [left, right] Float32Array(n), loudness of those frames
//          itd    s, > 0 when the LEFT ear leads (NaN: no correlation peak); ild dB, > 0 when left is louder.
//                 Summaries of the cue windows completed in this block (listen.js cueSummary); the last value
//                 is repeated when a block completes none.
//          spl    [left, right] dB SPL, power-averaged over ~0.3 s
//          trace  [left, right] Float32Array(TRACE): the most recent samples at each ear
//          t      ear-model time at the end of this block (s since the stream (re)started)
//          dropped  blocks skipped so far because the worker lagged real time by > MAX_LAG_MS
//        { type: "progress", id, frac }    offline job
//        { type: "l1", id, l1, ms }        Float64Array(66) (L1_NAMES order); l1 = null with `error` on failure
//
// The offline L1 runs listen.js offlineL1 (Renderer -> CochleaStream{cues:false}, streamed, never full-rate
// bm / hc). It yields every 0.25 s of signal so live blocks keep flowing; a newer offline job cancels an older one.

import { CochleaStream } from "./ear-stream.js";
import { EAR_SR, N_CH } from "./ear-constants.js";
import { cueSummary, offlineL1 } from "./listen.js";

const TRACE = 256;                 // 5.8 ms: a 650 us ITD is ~29 samples of it
const SPL_TAU_S = 0.3;
const MAX_LAG_MS = 300;            // live display only: blocks older than this are skipped, never queued up
const OFFLINE_BLOCK = EAR_SR / 4;  // offline work between yields: short, so live blocks never wait long

let live = null;

function onEar(e) {
  const m = e.data;
  if (m.type === "start") {
    live = { id: m.id, stream: new CochleaStream(EAR_SR), pw: [NaN, NaN], itd: NaN, ild: NaN, skipping: false, dropped: 0 };
    return;
  }
  if (!live || m.id !== live.id) return;
  if (m.type === "end") { live = null; return; }
  if (m.type !== "block" || !m.l.length) return;
  // On a machine slower than real time the live view skips ahead rather than fall ever further behind; the
  // stream restarts after a gap (a display glitch, never in the offline L1).
  if (Date.now() - m.sent > MAX_LAG_MS) { live.skipping = true; live.dropped++; return; }
  if (live.skipping) { live.stream = new CochleaStream(EAR_SR); live.skipping = false; }
  const res = live.stream.push(m.l, m.r);
  const n = res.phon[0].length;
  const env = [0, 1].map((e) => {
    const out = new Float32Array(n * N_CH);
    for (let c = 0; c < N_CH; c++) for (let f = 0; f < n; f++) out[f * N_CH + c] = res.env[e][c][f];
    return out;
  });
  const cue = cueSummary(res.itdS, res.ildDb);
  if (cue.n) { live.itd = cue.itd; live.ild = cue.ild; }
  const a = 1 - Math.exp(-m.l.length / EAR_SR / SPL_TAU_S);
  for (let e = 0; e < 2; e++) {
    const p = 10 ** (res.splDb[e] / 10);
    live.pw[e] = Number.isNaN(live.pw[e]) ? p : live.pw[e] + a * (p - live.pw[e]);
  }
  const k = Math.min(TRACE, m.l.length);
  const trace = [m.l.slice(m.l.length - k), m.r.slice(m.r.length - k)];
  self.postMessage({
    type: "frame", id: live.id, n, env, phon: res.phon.map((p) => Float32Array.from(p)),
    itd: live.itd, ild: live.ild, spl: live.pw.map((p) => 10 * Math.log10(p)), trace, t: live.stream.t / EAR_SR, dropped: live.dropped,
  }, [...env.map((x) => x.buffer), ...trace.map((x) => x.buffer)]);
}

let offlineId = 0;

async function offline({ id, specs, signals }) {
  offlineId = id;
  const t0 = performance.now();
  let lastPost = -1;
  try {
    const { l1 } = await offlineL1(specs, signals, {
      block: OFFLINE_BLOCK,
      onProgress: (f) => {
        const pct = Math.floor(f * 50);
        if (pct !== lastPost) { lastPost = pct; self.postMessage({ type: "progress", id, frac: f }); }
      },
      yieldFn: () => new Promise((resolve, reject) => setTimeout(() => (offlineId === id ? resolve() : reject(new Error("cancelled"))), 0)),
    });
    self.postMessage({ type: "l1", id, l1, ms: performance.now() - t0 });
  } catch (err) {
    if (err.message !== "cancelled") self.postMessage({ type: "l1", id, l1: null, error: err.message, ms: performance.now() - t0 });
  }
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === "port") e.ports[0].onmessage = onEar;
  else if (m.type === "offline") offline(m);
};
