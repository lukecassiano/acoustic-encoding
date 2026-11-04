// web/room-worklet.js in Node, with the AudioWorklet globals stubbed: node tests/web/room_worklet.mjs
// Pins "what you hear is the model": the worklet's output equals renderBinaural for a static configuration,
// over the whole rendered length, and its blocks to the ear worker carry exactly those samples.
import assert from "node:assert/strict";
import { renderBinaural } from "../../web/ear.js";
import { EAR_SR } from "../../web/ear-constants.js";
import { renderedLength } from "../../web/listen.js";

let Processor = null;
globalThis.sampleRate = EAR_SR;
globalThis.AudioWorkletProcessor = class { constructor() { this.port = { posted: [], postMessage(m) { this.posted.push(m); } }; } };
globalThis.registerProcessor = (name, cls) => { assert.equal(name, "room-renderer"); Processor = cls; };
await import("../../web/room-worklet.js");

// worst |a - b| / max |b|
function dev(a, b) {
  assert.equal(a.length, b.length, "length");
  let w = 0, s = 0;
  for (let i = 0; i < b.length; i++) { s = Math.max(s, Math.abs(b[i])); w = Math.max(w, Math.abs(a[i] - b[i])); }
  return w / (s || 1);
}

function run(specs, signals) {
  const node = new Processor();
  const ear = { posted: [], postMessage(m, transfer) { this.posted.push({ m, transfer }); } };
  node.port.onmessage({ data: { type: "port" }, ports: [ear] });
  node.port.onmessage({ data: { type: "sources", specs } });
  node.port.onmessage({ data: { type: "signals", id: 7, samples: signals } });
  const L = [], R = [];
  for (let q = 0; q < 1e6 && !node.port.posted.some((m) => m.type === "ended"); q++) {
    const out = [new Float32Array(128), new Float32Array(128)];
    assert.equal(node.process([], [out]), true);
    L.push(...out[0]); R.push(...out[1]);
  }
  return { node, ear, L: Float64Array.from(L), R: Float64Array.from(R) };
}

const tests = {
  outputIsTheModel() {
    let seed = 9; const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
    // lengths that end mid-quantum, so the per-source cut lands inside a 128-sample render quantum
    const a = Float32Array.from({ length: 44100 + 77 }, () => 0.2 * rnd());
    const b = Float32Array.from({ length: 30000 + 5 }, () => 0.1 * rnd());
    const specs = [{ azimuthDeg: -90, distanceM: 1.5, preset: "studio", gainDb: 0 }, { azimuthDeg: 30, distanceM: 3, preset: "horn", gainDb: -6 }];
    const { node, ear, L, R } = run(specs, [a, b]);
    const nOut = renderedLength(a.length);
    const ended = node.port.posted.find((m) => m.type === "ended");
    assert.equal(ended.id, 7); assert.equal(ended.frames, Math.ceil(nOut / 128) * 128); assert.equal(ended.natural, true);
    const ref = renderBinaural(specs.map((s, i) => ({ ...s, signal: [a, b][i] })));
    assert.equal(ref.left.length, nOut, "nOut = renderedLength = renderBinaural's length");
    const e = Math.max(dev(L.subarray(0, nOut), ref.left), dev(R.subarray(0, nOut), ref.right));
    console.log(`  worklet output vs renderBinaural: rel err ${e.toExponential(2)} (float32 output)`);
    assert.ok(e < 1e-6, `output ${e}`);
    // ear port: start, 1024-sample blocks, one final partial block, end; transferred, and the same samples
    const msgs = ear.posted.map((p) => p.m);
    assert.equal(msgs[0].type, "start"); assert.equal(msgs.at(-1).type, "end");
    const blocks = ear.posted.filter((p) => p.m.type === "block");
    const sizes = blocks.map((p) => p.m.l.length), total = sizes.reduce((s, n) => s + n, 0);
    assert.equal(total, ended.frames, "every rendered sample reaches the ear worker");
    assert.ok(sizes.slice(0, -1).every((n) => n === 1024), "1024-sample blocks");
    assert.equal(sizes.at(-1), total % 1024 || 1024, "the final block is partial");
    for (const p of blocks) { assert.deepEqual(p.transfer, [p.m.l.buffer, p.m.r.buffer]); assert.equal(typeof p.m.sent, "number"); }
    const bl = Float64Array.from(blocks.flatMap((p) => Array.from(p.m.l)));
    assert.equal(dev(bl, L), 0, "blocks carry the audible samples");
  },
  stopEndsThePlay() {
    const node = new Processor();
    const ear = { posted: [], postMessage(m) { this.posted.push(m); } };
    node.port.onmessage({ data: { type: "port" }, ports: [ear] });
    node.port.onmessage({ data: { type: "sources", specs: [{ azimuthDeg: 0, distanceM: 1 }] } });
    node.port.onmessage({ data: { type: "signals", id: 3, samples: [new Float32Array(44100).fill(0.1)] } });
    for (let q = 0; q < 10; q++) node.process([], [[new Float32Array(128), new Float32Array(128)]]);
    node.port.onmessage({ data: { type: "stop" } });
    const ended = node.port.posted.find((m) => m.type === "ended");
    assert.equal(ended.natural, false); assert.equal(ended.frames, 1280);
    assert.equal(ear.posted.at(-1).type, "end");
    const out = [new Float32Array(128).fill(5), new Float32Array(128).fill(5)];
    node.process([], [out]);
    assert.equal(out[0][0], 5, "silent after stop: the output is left untouched (zero-filled by the browser)");
    // mismatched signals are refused, not thrown inside the audio thread
    node.port.onmessage({ data: { type: "signals", id: 4, samples: [new Float32Array(10), new Float32Array(10)] } });
    assert.equal(node.port.posted.at(-1).type, "error");
  },
};

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log("ok   " + name); } catch (e) { fail++; console.log("FAIL " + name + "\n" + e.stack); }
}
process.exit(fail ? 1 : 0);
