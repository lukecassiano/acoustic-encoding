// AudioWorklet: the Listen tab's audible output IS the model's rendering (spec 7.1). Each speaker's 44.1 kHz
// signal goes through web/ear-stream.js's Renderer (speaker colouration -> distance -> spherical head), the
// binaural result goes to the speakers / headphones, and the same samples go, in 1024-sample blocks, to the
// ear worker over a MessagePort for the live cochlea. Runs in an AudioContext at EAR_SR (44,100 Hz).
//
//   node.port in:  { type: "port" } + ports[0]          the MessagePort to web/ear-worker.js
//                  { type: "sources", specs }            ear specs (Python azimuth sign), applied live (20 ms glide)
//                  { type: "signals", id, samples }      Float32Array per spec: starts play `id` from sample 0
//                  { type: "stop" }
//   node.port out: { type: "ended", id, frames, natural }       after the last source and its delay tail
//   ear port out:  { type: "start", id } then { type: "block", id, l, r, sent } (Float32Array(1024); the last may
//                  be shorter; sent: Date.now(), so the worker can tell how far it lags) then { type: "end", id }

import { C_SOUND, HEAD_RADIUS, MAX_DIST } from "./ear-constants.js";
import { Renderer } from "./ear-stream.js";

const BLOCK = 1024;
const TAIL = Math.ceil((MAX_DIST / C_SOUND + HEAD_RADIUS / C_SOUND * (Math.PI / 2 + 1)) * sampleRate) + 1;

class RoomProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.renderer = new Renderer(sampleRate);
    this.specs = [];
    this.sig = null; this.id = 0; this.pos = 0; this.nOut = 0;
    this.ear = null;
    this.ins = []; this.L = new Float64Array(128); this.R = new Float64Array(128);
    this.blkL = new Float32Array(BLOCK); this.blkR = new Float32Array(BLOCK); this.fill = 0;
    this.port.onmessage = (e) => this.onMessage(e);
  }

  onMessage(e) {
    const m = e.data;
    if (m.type === "port") this.ear = e.ports[0];
    else if (m.type === "sources") {
      this.specs = m.specs;
      if (this.sig && this.specs.length === this.sig.length) this.renderer.setSources(this.specs);
    } else if (m.type === "signals") {
      if (m.samples.length !== this.specs.length) {
        this.port.postMessage({ type: "error", id: m.id, message: "signals do not match sources" });
        return;
      }
      this.renderer = new Renderer(sampleRate);       // fresh filter and delay state per play
      this.renderer.setSources(this.specs);
      this.sig = m.samples; this.id = m.id; this.pos = 0; this.fill = 0;
      this.nOut = Math.max(...m.samples.map((s) => s.length)) + TAIL;
      this.ins = m.samples.map(() => new Float32Array(128));
      this.ear?.postMessage({ type: "start", id: m.id });
    } else if (m.type === "stop") this.finish(false);
  }

  finish(natural) {
    if (!this.sig) return;
    if (this.fill) this.flushBlock();
    this.ear?.postMessage({ type: "end", id: this.id });
    this.port.postMessage({ type: "ended", id: this.id, frames: this.pos, natural });
    this.sig = null;
  }

  flushBlock() {
    const l = this.blkL.slice(0, this.fill), r = this.blkR.slice(0, this.fill);
    this.ear?.postMessage({ type: "block", id: this.id, l, r, sent: Date.now() }, [l.buffer, r.buffer]);
    this.fill = 0;
  }

  process(inputs, outputs) {
    const out = outputs[0];
    if (!this.sig || !out.length) return true;
    const n = out[0].length;
    if (this.L.length !== n) { this.L = new Float64Array(n); this.R = new Float64Array(n); this.ins = this.sig.map(() => new Float32Array(n)); }
    const p = this.pos;
    for (let i = 0; i < this.sig.length; i++) {
      const s = this.sig[i], b = this.ins[i], m = Math.min(n, Math.max(0, s.length - p));
      for (let u = 0; u < m; u++) b[u] = s[p + u];
      for (let u = m; u < n; u++) b[u] = 0;
    }
    // A source that ends inside this quantum is cut there (Renderer.endSource), as renderBinaural cuts each
    // source's filter ringing at its own length: what you hear is the model's output, sample for sample.
    // The quantum is split only at a source's end (the subarrays are the only allocation, once per source).
    let u0 = 0;
    while (u0 < n) {
      let u1 = n;
      for (const s of this.sig) { const e = s.length - p; if (e > u0 && e < u1) u1 = e; }
      if (u0 === 0 && u1 === n) this.renderer.process(this.ins, this.L, this.R);
      else this.renderer.process(this.ins.map((b) => b.subarray(u0, u1)), this.L.subarray(u0, u1), this.R.subarray(u0, u1));
      for (let i = 0; i < this.sig.length; i++) {
        if (this.sig[i].length === p + u1) { try { this.renderer.endSource(i); } catch { /* preset fade running: let it ring */ } }
      }
      u0 = u1;
    }
    out[0].set(this.L);
    if (out[1]) out[1].set(this.R);
    for (let u = 0; u < n; u++) {
      this.blkL[this.fill] = this.L[u]; this.blkR[this.fill] = this.R[u];
      if (++this.fill === BLOCK) this.flushBlock();
    }
    this.pos += n;
    if (this.pos >= this.nOut) this.finish(true);
    return true;
  }
}

registerProcessor("room-renderer", RoomProcessor);
