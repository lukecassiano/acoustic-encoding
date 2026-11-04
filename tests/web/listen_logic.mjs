// Listen-tab pure logic (web/listen.js): node tests/web/listen_logic.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { RoomState } from "../../web/room.js";
import { cochlea, renderBinaural, speakerFilter } from "../../web/ear.js";
import { EAR_SR } from "../../web/ear-constants.js";
import { clipKey, cueSummary, itdText, liveSpecs, offlineL1, playStart, sourceChoices, updatePlay } from "../../web/listen.js";

const DIR = new URL("../../data/parity/ear/", import.meta.url);
const f64 = (f) => { const b = readFileSync(new URL(f, DIR)); return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
// error relative to the stage's max |value| (tests/parity/parity.mjs convention)
const relErr = (a, b) => {
  assert.equal(a.length, b.length, "length");
  let m = 0, s = 0;
  for (let i = 0; i < b.length; i++) { s = Math.max(s, Math.abs(b[i])); m = Math.max(m, Math.abs(a[i] - b[i])); }
  return m / (s || 1);
};

const clip = (n, f = 220) => ({
  y22: Float32Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * f * i / 22050)),
  y44: Float32Array.from({ length: 2 * n }, (_, i) => Math.sin(2 * Math.PI * f * i / 44100)),
});
const noResample = () => { throw new Error("resample must not be called for studio speakers"); };

function room1(preset = "studio") {
  const room = new RoomState();
  room.add({ x: 0, z: -1, preset, sourceId: "a" });
  return room;
}

const tests = {
  async playStartSnapshot() {
    const room = room1(), sources = { a: clip(1000) };
    const play = await playStart({ room, sources }, { resample: noResample });
    const before = JSON.stringify(play.snapshot);
    room.move(room.speakers[0].id, 2, 0);
    const next = updatePlay(play, room.snapshot());
    assert.equal(JSON.stringify(next.snapshot), before, "snapshot unchanged by a later move");
    assert.equal(next.snapshot, play.snapshot);
    assert.equal(next.roomChangedSincePlay, true);
    assert.equal(next.campStale, false, "a move does not make CAMP stale");
    // the readout setup is taken from the snapshot, in ear-spec shape, Python sign (front: 0)
    assert.deepEqual(play.sources, [{ azimuthDeg: 0, distanceM: 1, preset: "studio", gainDb: 0 }]);
    // moving back keeps the "changed during playback" flag (it did change while playing)
    room.move(room.speakers[0].id, 0, -1);
    assert.equal(updatePlay(next, room.snapshot()).roomChangedSincePlay, true);
  },
  async typeChangeMarksStale() {
    const room = room1(), sources = { a: clip(1000) };
    const play = await playStart({ room, sources }, { resample: noResample });
    room.speakers[0].preset = "horn";
    const next = updatePlay(play, room.snapshot());
    assert.equal(next.campStale, true);
    assert.equal(next.roomChangedSincePlay, true);
    room.speakers[0].preset = "studio";             // back to what CAMP was computed for: not stale any more
    assert.equal(updatePlay(next, room.snapshot()).campStale, false);
  },
  async gainChangeNotStale() {
    const room = room1(), sources = { a: clip(1000) };
    const play = await playStart({ room, sources }, { resample: noResample });
    room.speakers[0].gainDb = -12;
    const next = updatePlay(play, room.snapshot());
    assert.equal(next.campStale, false);
    assert.equal(next.roomChangedSincePlay, true);
  },
  async studioCampInputIsRaw() {
    const room = room1(), sources = { a: clip(1000) };
    const play = await playStart({ room, sources }, { resample: noResample });
    assert.equal(play.campInput, sources.a.y22, "one studio speaker: CAMP input is the 22.05 kHz decode itself");
    assert.equal(play.clipSec, 1000 / 22050);
    assert.equal(play.signals[0], sources.a.y44, "the ear gets the 44.1 kHz copy");
    // two studio speakers: the 22.05 kHz decodes mixed directly (zero-padded to the longest), no resampling
    const two = new RoomState();
    two.add({ x: 0, z: -1, sourceId: "a" }); two.add({ x: 1, z: 0, sourceId: "b", gainDb: -6 });
    const s2 = { a: clip(1000), b: clip(600, 330) };
    const p2 = await playStart({ room: two, sources: s2 }, { resample: noResample });
    assert.equal(p2.campInput.length, 1000);
    for (const i of [0, 17, 599, 600, 999]) assert.equal(p2.campInput[i], Math.fround(s2.a.y22[i] + (i < 600 ? s2.b.y22[i] : 0)));
  },
  async nonStudioFiltersAt44k() {
    const room = room1("laptop"), sources = { a: clip(1000) };
    let got = null;
    const resample = async (x, from, to) => { got = { x, from, to }; return new Float32Array(Math.ceil(x.length * to / from)); };
    const play = await playStart({ room, sources }, { resample });
    assert.equal(got.from, EAR_SR); assert.equal(got.to, 22050);
    const ref = speakerFilter(Float64Array.from(sources.a.y44), "laptop", EAR_SR);
    assert.ok(relErr(Float64Array.from(got.x), ref) < 1e-6, "the speaker filter runs on the 44.1 kHz copy");
    assert.equal(play.campInput.length, 1000);
  },
  async speakersWithoutSourceSkipped() {
    const room = new RoomState();
    room.add({ x: 0, z: -1 });
    await assert.rejects(playStart({ room, sources: {} }, { resample: noResample }), /no speaker has a source/);
    room.add({ x: 1, z: 0, sourceId: "a" });
    const play = await playStart({ room, sources: { a: clip(500) } }, { resample: noResample });
    assert.equal(play.ids.length, 1);
    assert.equal(play.sources[0].azimuthDeg, -90, "listener's right is Python -90 (one negation, in toSources)");
    // live specs follow the room, for the play's speakers only, in the play's order
    room.move(play.ids[0], 0, 2);
    const live = liveSpecs(room, play);
    assert.equal(live.length, 1);
    assert.equal(live[0].azimuthDeg, 180);
    assert.equal(live[0].distanceM, 2);
    room.remove(play.ids[0]);
    assert.equal(liveSpecs(room, play), null, "a play speaker was removed");
  },
  sourceKeysCarryNoNames() {
    const sources = {};
    const evil = `Theme From "Shaft" <img src=x onerror=alert(1)> & 'co'`;
    for (const name of [evil, "a"]) sources[clipKey(sources)] = { name };
    sources["probe:major"] = { name: "Major progression" };
    assert.deepEqual(Object.keys(sources).filter((k) => k.startsWith("clip:")), ["clip:0", "clip:1"]);
    for (const k of Object.keys(sources)) assert.match(k, /^(clip:\d+|probe:[a-z]+)$/, "keys are index-only");
    const ch = sourceChoices([{ id: "major", name: "Major progression" }], sources);
    assert.deepEqual(ch.map((c) => c.value), ["", "probe:major", "clip:0", "clip:1"], "probe sources are listed once, via the probes");
    assert.equal(ch[2].label, evil, "the name is a plain-text label (set with textContent)");
    assert.equal(ch[2].group, "Loaded");
  },
  itdSignIsLabelled() {
    // ear model: ITD > 0 when the LEFT ear leads (Python convention)
    assert.equal(itdText(-650e-6), "right ear leads by 650 µs");
    assert.equal(itdText(650e-6), "left ear leads by 650 µs");
    assert.equal(itdText(NaN), "—");
    assert.equal(itdText(2e-6), "0 µs, centred");
    const s = cueSummary([Float64Array.of(-7e-4), Float64Array.of(-6e-4), Float64Array.of(NaN)],
                         [Float64Array.of(-6), Float64Array.of(-8), Float64Array.of(-7)]);
    assert.ok(Math.abs(s.itd - -6.5e-4) < 1e-12 && Math.abs(s.ild - -7) < 1e-12 && s.n === 1);
    assert.equal(cueSummary([new Float64Array(0)], [new Float64Array(0)]).n, 0);
  },
  async offlineL1MatchesPython() {
    // excerpt_like: one studio source at 0 deg / 1 m, 20 s; its l1.f64 is Python's L1 (src/perception/levels.py)
    const meta = JSON.parse(readFileSync(new URL("excerpt_like.json", DIR)));
    const s = meta.sources[0], signal = f64("excerpt_like.src0.f64").subarray(0, s.n);
    const spec = { azimuthDeg: s.azimuth_deg, distanceM: s.distance_m, preset: s.preset, gainDb: s.gain_db };
    let last = 0, calls = 0;
    const out = await offlineL1([spec], [signal], { onProgress: (f) => { assert.ok(f >= last); last = f; calls++; } });
    assert.equal(out.nOut, meta.n_out, "n_out = renderBinaural's length");
    assert.equal(out.nFrames, meta.n_frames);
    const err = relErr(out.l1, f64("excerpt_like.l1.f64"));
    console.log(`  offline L1 vs Python: rel err ${err.toExponential(2)} (${calls} progress calls)`);
    assert.ok(err <= 1e-6, `L1 ${err}`);
    assert.equal(last, 1);
  },
  async offlineL1MultiSourceEqualsOffline() {
    // two sources of different lengths, filters and offsets: equals the offline (Python) path on the unpadded sources
    const n = 8.2 * EAR_SR | 0;
    let seed = 5; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
    const a = Float32Array.from({ length: n }, () => 0.1 * rnd()), b = Float32Array.from({ length: n - 9000 }, () => 0.05 * rnd());
    const specs = [{ azimuthDeg: 30, distanceM: 2, preset: "laptop", gainDb: -3 }, { azimuthDeg: -120, distanceM: 0.5, preset: "horn", gainDb: 0 }];
    const out = await offlineL1(specs, [a, b], { block: 30000 });
    const { left, right } = renderBinaural(specs.map((sp, i) => ({ ...sp, signal: [a, b][i] })));
    const cl = cochlea(left), cr = cochlea(right);
    const { l1FromFrames } = await import("../../web/ear.js");
    const ref = l1FromFrames(cl.env, cr.env, cl.loud.phon, cr.loud.phon);
    assert.equal(out.nOut, left.length);
    const err = relErr(out.l1, ref);
    assert.ok(err <= 1e-6, `multi-source L1 ${err}`);
  },
};

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { await fn(); console.log("ok   " + name); } catch (e) { fail++; console.log("FAIL " + name + "\n" + e.stack); }
}
process.exit(fail ? 1 : 0);
