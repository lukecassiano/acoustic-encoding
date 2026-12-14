// Listen tab, pure logic (Node-testable): what happens at play start, what a later room change means for
// the CAMP layer, and the offline play-start L1 that the Analysis tab's readout scores.
//
//   playStart({ room, sources }, { resample }) -> play
//     room: RoomState; sources: { [sourceId]: { y22: Float32Array (22.05 kHz), y44: Float32Array (44.1 kHz) } }
//     play.snapshot           the frozen room at play start (RoomState.snapshot)
//     play.ids                speakers that have a source, in room order (they are the play's sources)
//     play.sources            their ear specs { azimuthDeg, distanceM, preset, gainDb } (Python azimuth sign,
//                             from RoomState.toSources: the only azimuth conversion)
//     play.signals            their 44.1 kHz copies (what the worklet plays and the ear model hears)
//     play.campInput          CAMP's input, 22.05 kHz (spec 2): the mono mix of the speaker-filtered sources
//                             before the head. All studio: the existing 22.05 kHz decodes mixed directly (one
//                             speaker: the decode itself), so Encoding and Listen predict identically. Otherwise
//                             the filters run on the 44.1 kHz copies and resample(mix, 44100, 22050) brings the
//                             mix down (OfflineAudioContext on the page). Gain and distance are not in the mix:
//                             level never reaches CAMP (prepare() normalizes it), so moves and gain cannot
//                             change CAMP's input.
//     play.rawLogRms          levels.l0's raw term on campInput (un-normalized), for the readout's theory baseline
//     play.campStale          false; updatePlay sets it when a later preset (or source) change alters CAMP's input
//     play.roomChangedSincePlay  false; updatePlay sets it (and keeps it) on any change after play start

import { C_SOUND, EAR_SR, HEAD_RADIUS, MAX_DIST, N_CH } from "./ear-constants.js";
import { frameLen, l1FromFrames, speakerFilter } from "./ear.js";
import { CochleaStream, Renderer } from "./ear-stream.js";
import { rawLogRms } from "./readout.js";
import { RoomState } from "./room.js";

export const CAMP_SR = 22050;  // features.js SR

const withSource = (snap, sources) => snap.speakers.filter((s) => s.sourceId != null && (!sources || sources[s.sourceId]));

// Sum of Float32Arrays, zero-padded to the longest.
function mixF32(xs) {
  const out = new Float32Array(Math.max(...xs.map((x) => x.length)));
  for (const x of xs) for (let i = 0; i < x.length; i++) out[i] += x[i];
  return out;
}

// Ear spec of one speaker (RoomState.toSources: the one place azimuth is negated to Python's sign).
function specOf(sp) {
  const r = new RoomState();
  r.speakers = [sp];
  const [{ signal, ...spec }] = r.toSources({ [sp.sourceId]: true });
  return spec;
}

export async function playStart({ room, sources }, { resample } = {}) {
  const snapshot = room.snapshot();
  const active = withSource(snapshot, sources);
  if (!active.length) throw new Error("playStart: no speaker has a source");
  const src = active.map((s) => sources[s.sourceId]);
  let campInput;
  if (active.every((s) => s.preset === "studio")) {
    campInput = active.length === 1 ? src[0].y22 : mixF32(src.map((s) => s.y22));
  } else {
    if (!resample) throw new Error("playStart: a non-studio speaker needs resample()");
    const mix44 = mixF32(active.map((s, i) => speakerFilter(src[i].y44, s.preset, EAR_SR)));
    campInput = await resample(mix44, EAR_SR, CAMP_SR);
  }
  // rawLogRms is taken on campInput: for non-studio speakers that is the filtered mix, not the raw excerpt.
  // Accepted: such setups are out of the readout's evidence anyway (one studio speaker at 0 deg / 1 m).
  return Object.freeze({
    snapshot, ids: active.map((s) => s.id), sources: active.map(specOf), signals: src.map((s) => s.y44),
    campInput, clipSec: campInput.length / CAMP_SR, rawLogRms: rawLogRms(campInput),
    campStale: false, roomChangedSincePlay: false,
  });
}

// What reaches CAMP from a room: which speakers carry which source through which preset.
const campKey = (snap) => JSON.stringify(withSource(snap).map((s) => [s.id, s.sourceId, s.preset]));

// The play after a room change (now: a RoomState snapshot). The snapshot never changes.
export function updatePlay(play, now) {
  return Object.freeze({
    ...play,
    campStale: campKey(now) !== campKey(play.snapshot),
    roomChangedSincePlay: play.roomChangedSincePlay || !RoomState.equals(play.snapshot, now),
  });
}

// Current ear specs of the play's speakers (for the worklet mid-play); null if one of them was removed.
export function liveSpecs(room, play) {
  const out = [];
  for (const id of play.ids) {
    const sp = room.speakers.find((s) => s.id === id);
    if (!sp) return null;
    out.push(specOf(sp));
  }
  return out;
}

// renderBinaural's output length for inputs of nIn samples: the longest source plus the largest delay.
export function renderedLength(nIn, sr = EAR_SR) {
  const maxDelay = MAX_DIST / C_SOUND + HEAD_RADIUS / C_SOUND * (Math.PI / 2 + 1);
  return nIn + Math.ceil(maxDelay * sr) + 1;
}

const nextTask = () => new Promise((r) => setTimeout(r, 0));

// L1 of a static configuration, streamed: Renderer -> CochleaStream({cues: false}) in blocks over the sources
// (zero-padded to the longest) for exactly renderedLength() samples, then flush() and l1FromFrames, without
// materializing full-rate bm / hc. Each source's filter tails are cut at its own end (Renderer.endSource),
// as renderBinaural does, so this equals
// Python's L1 path (levels.l1_summary(ear.listen(sources))) for any number of sources, to rounding. Yields to
// the event loop between blocks (the ear worker keeps serving live blocks meanwhile).
export async function offlineL1(specs, signals, { onProgress = () => {}, block = 2 * EAR_SR, yieldFn = nextTask } = {}) {
  if (specs.length !== signals.length || !specs.length) throw new Error("offlineL1: one spec per signal");
  const sr = EAR_SR, nIn = Math.max(...signals.map((s) => s.length)), nOut = renderedLength(nIn, sr);
  const nFrames = Math.floor(nOut / frameLen(sr));
  const env = [0, 1].map(() => Array.from({ length: N_CH }, () => new Float64Array(nFrames)));
  const phon = [new Float64Array(nFrames), new Float64Array(nFrames)];
  const r = new Renderer(sr), cs = new CochleaStream(sr, { cues: false });
  r.setSources(specs);
  let fi = 0;
  const take = (res) => {
    const nNew = res.phon[0].length;
    for (let e = 0; e < 2; e++) {
      for (let c = 0; c < N_CH; c++) env[e][c].set(res.env[e][c], fi);
      phon[e].set(res.phon[e], fi);
    }
    fi += nNew;
  };
  for (let i = 0; i < nOut;) {
    let n = Math.min(block, nOut - i);
    for (const s of signals) if (s.length > i && s.length < i + n) n = s.length - i;  // stop at a source's end
    const ins = signals.map((s) => {
      const b = new Float64Array(n);
      if (i < s.length) b.set(s.subarray(i, Math.min(i + n, s.length)));
      return b;
    });
    const L = new Float64Array(n), R = new Float64Array(n);
    r.process(ins, L, R);
    i += n;
    signals.forEach((s, k) => { if (s.length === i) r.endSource(k); });
    take(cs.push(L, R));
    onProgress(i / nOut);
    if (i < nOut) await yieldFn();
  }
  take(cs.flush());
  if (fi !== nFrames) throw new Error(`offlineL1: ${fi} frames, expected ${nFrames}`);
  return { l1: l1FromFrames(env[0], env[1], phon[0], phon[1]), nOut, nFrames };
}

// ---------------------------------------------------------------- source keys and choices

// Key of the next loaded clip: index only, so a clip's name (a file or song title, any characters) never
// becomes a key, an attribute value or HTML.
export function clipKey(sources) {
  let n = 0;
  while (`clip:${n}` in sources) n++;
  return `clip:${n}`;
}

// The options of a speaker's source select, in order: { value, label, group } (group null: top level).
// Labels are plain text for textContent.
export function sourceChoices(probes, sources) {
  return [
    { value: "", label: "no source", group: null },
    ...probes.map((p) => ({ value: `probe:${p.id}`, label: p.name, group: "Test stimuli" })),
    ...Object.entries(sources).filter(([k]) => k.startsWith("clip:")).map(([k, s]) => ({ value: k, label: s.name, group: "Loaded" })),
  ];
}

// ---------------------------------------------------------------- display summaries of the brainstem cues

// One ITD / ILD for display from the per-channel cue windows a block completed: the median ITD over all
// channels and windows with a correlation peak (robust to the phase-ambiguous mid channels), the mean ILD.
export function cueSummary(itdS, ildDb) {
  const itd = [], n = itdS.length ? itdS[0].length : 0;
  let ild = 0, m = 0;
  for (let c = 0; c < itdS.length; c++) {
    for (const v of itdS[c]) if (Number.isFinite(v)) itd.push(v);
    for (const v of ildDb[c]) { ild += v; m++; }
  }
  itd.sort((a, b) => a - b);
  const h = itd.length >> 1;
  return { itd: itd.length ? (itd.length % 2 ? itd[h] : (itd[h - 1] + itd[h]) / 2) : NaN, ild: m ? ild / m : NaN, n };
}

// ITD (s; > 0 when the left ear leads, the ear model's convention) as words, so its sign cannot be misread.
export function itdText(s) {
  if (!Number.isFinite(s)) return "—";
  const us = Math.round(Math.abs(s) * 1e6);
  return us < 5 ? "0 µs, centred" : `${s > 0 ? "left" : "right"} ear leads by ${us} µs`;
}
