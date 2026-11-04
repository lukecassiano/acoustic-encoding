// Block DSP for live use: the offline ear (web/ear.js) re-cast as stateful processors.
//
//   Renderer       speaker colouration -> distance gain / delay -> head shadow, per source, block by block.
//   CochleaStream  gammatone bank -> hair cells -> 10 ms envelopes, loudness (phon) and windowed ITD / ILD,
//                  holding only filter state and the short tail the next frame / window needs.
//
// At a static configuration both reproduce ear.js (renderBinaural / cochlea / cues) to rounding error; the
// coefficient and algorithm code is ear.js's, imported here. Azimuth is ear.js's convention (+90 = left).

import { C_SOUND, CUE_ENERGY_FLOOR, EAR_SR, GT_ORDER, HC_EXP, HEAD_RADIUS, MAX_DIST, MIN_DIST, N_CH, PRESETS,
         REF_DIST } from "./ear-constants.js";
import { biquadDf2t, cueWindowing, dot, earDelay, earTheta, erbSpace, frameLen, gammatoneChannel,
         hcLowpass, ildFromEnergy, isoWeights, itdFromCorrelation, loudnessFromPower, rbj, roundHalfEven,
         shadowCoeffs, splDb } from "./ear.js";

export const RAMP_S = 0.02;  // parameter changes (azimuth, distance, gain, preset) glide linearly over this long

const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);

// ---------------------------------------------------------------- Renderer

// Target parameters of one source: [gain, then per ear (left, right): shadow b0, b1, a1, delay (s)].
// The gain is applied after the delay so that a gain ramp is a pure level ramp.
function targets(spec, sr) {
  const d = clamp(spec.distanceM, MIN_DIST, MAX_DIST);
  const p = [10 ** ((spec.gainDb ?? 0) / 20) * REF_DIST / d];
  for (const th of earTheta(spec.azimuthDeg)) {
    const [b, a] = shadowCoeffs(th, sr);
    p.push(b[0], b[1], a[1], roundHalfEven(d / C_SOUND * sr) / sr + earDelay(th));
  }
  return p;
}

function chainFor(preset, sr) {
  if (!PRESETS[preset]) throw new Error(`unknown preset ${preset}`);
  return PRESETS[preset].biquads.map(([kind, f0, q, db]) => {
    const [b, a] = rbj(kind, f0, q, db, sr);
    return { b0: b[0], b1: b[1], b2: b[2], a1: a[1], a2: a[2], x1: 0, x2: 0, y1: 0, y2: 0 };
  });
}

// Direct form I, accumulated in the order of ear.js's lfilter. Allocation-free.
function runChain(chain, x) {
  for (let i = 0; i < chain.length; i++) {
    const s = chain[i];
    const y = s.b0 * x + s.b1 * s.x1 + s.b2 * s.x2 - s.a1 * s.y1 - s.a2 * s.y2;
    s.x2 = s.x1; s.x1 = x; s.y2 = s.y1; s.y1 = y;
    x = y;
  }
  return x;
}

export class Renderer {
  constructor(sr = EAR_SR) {
    this.sr = sr;
    this.rampN = Math.max(1, Math.round(RAMP_S * sr));
    const maxDelay = MAX_DIST / C_SOUND + HEAD_RADIUS / C_SOUND * (Math.PI / 2 + 1);
    this.ringLen = 2 ** Math.ceil(Math.log2(Math.ceil(maxDelay * sr) + 4));
    this.src = [];
  }

  // specs: [{ azimuthDeg, distanceM, gainDb?, preset? }]. Sources are matched by index; a surviving source
  // glides to its new parameters, a new one starts at them, a dropped one is removed at once.
  // Preset changes crossfade the speaker chains over RAMP_S on their own counter (xk), independent of the
  // parameter ramp (k), so moving a source mid-fade does not disturb the fade. A preset change that arrives
  // mid-fade is queued (latest wins) and starts when the running fade finishes: never a discontinuity.
  setSources(specs) {
    this.src = specs.map((spec, i) => {
      const to = targets(spec, this.sr), preset = spec.preset ?? "studio", s = this.src[i];
      if (!s) {
        return { preset, chain: chainFor(preset, this.sr), prev: null, queued: null, xk: 0,
                 from: to, to, cur: to.slice(), k: this.rampN,
                 ring: [new Float64Array(this.ringLen), new Float64Array(this.ringLen)], w: 0, x1: [0, 0], y1: [0, 0] };
      }
      s.from = s.cur.slice(); s.to = to; s.k = 0;
      if (s.prev) s.queued = preset !== s.preset ? preset : null;      // fading: queue (or cancel the queue)
      else if (preset !== s.preset) this._startFade(s, preset);
      return s;
    });
  }

  _startFade(s, preset) {
    s.prev = s.chain; s.chain = chainFor(preset, this.sr); s.preset = preset; s.xk = 0; s.queued = null;
  }

  // Source i has ended: zero its speaker-chain and head-shadow state. Its input is zero from here on, so its
  // filter outputs are exactly zero while the delay line still drains what was written before. This is
  // renderBinaural's (and Python's) cut of each source's filter ringing at its own length. Static configuration
  // only: throws while a preset crossfade is running.
  endSource(i) {
    const s = this.src[i];
    if (!s) throw new RangeError(`Renderer.endSource: no source ${i}`);
    if (s.prev) throw new Error("Renderer.endSource: a preset crossfade is running");
    for (const b of s.chain) { b.x1 = 0; b.x2 = 0; b.y1 = 0; b.y2 = 0; }
    s.x1[0] = s.x1[1] = 0; s.y1[0] = s.y1[1] = 0;
  }

  // inputs: one Float32Array/Float64Array per source, each outL.length samples. Overwrites outL / outR.
  // Allocation-free (runs in the AudioWorklet).
  process(inputs, outL, outR) {
    const n = outL.length, N = this.rampN, mask = this.ringLen - 1, sr = this.sr, src = this.src;
    if (inputs.length !== src.length) throw new Error("Renderer.process: inputs do not match sources");
    outL.fill(0); outR.fill(0);
    for (let si = 0; si < src.length; si++) {
      const s = src[si], x = inputs[si], from = s.from, to = s.to, cur = s.cur, x1 = s.x1, y1 = s.y1, ring0 = s.ring[0], ring1 = s.ring[1];
      for (let u = 0; u < n; u++) {
        if (s.k < N) {
          s.k++;
          if (s.k === N) { for (let j = 0; j < 9; j++) cur[j] = to[j]; }
          else { const t = s.k / N; for (let j = 0; j < 9; j++) cur[j] = from[j] + (to[j] - from[j]) * t; }
        }
        // speaker colouration, crossfaded from the old preset while one is changing
        let v = runChain(s.chain, x[u]);
        if (s.prev !== null) {
          const pv = runChain(s.prev, x[u]);
          s.xk++;
          v = pv + (v - pv) * (s.xk / N);
          if (s.xk >= N) { s.prev = null; if (s.queued !== null) this._startFade(s, s.queued); }
        }
        const pos = s.w++;
        for (let e = 0; e < 2; e++) {
          const o = 1 + 4 * e, ring = e ? ring1 : ring0;
          const y = cur[o] * v + cur[o + 1] * x1[e] - cur[o + 2] * y1[e];  // head shadow, one pole / one zero
          x1[e] = v; y1[e] = y;
          ring[pos & mask] = y;
          const D = cur[o + 3] * sr, i = Math.floor(D), f = D - i;  // fractional delay, linear interpolation
          const val = (1 - f) * ring[(pos - i) & mask] + f * ring[(pos - i - 1) & mask];
          if (e) outR[u] += cur[0] * val; else outL[u] += cur[0] * val;
        }
      }
    }
  }
}

// ---------------------------------------------------------------- CochleaStream
//
// Worker-side: allocates per push (frame arrays, cue windows). Not for the AudioWorklet.

// Growable window onto a sample stream: absolute indices [off, off + len); data before `keep` is dropped
// when space is needed. reserve(n) hands out the next n slots to write into, commit(n) accepts them.
class Buf {
  constructor() { this.data = new Float64Array(8192); this.off = 0; this.len = 0; this.keep = 0; }
  end() { return this.off + this.len; }
  reserve(n) {
    if (this.len + n > this.data.length) {
      const s = Math.max(0, this.keep - this.off);
      if (s > 0) { this.data.copyWithin(0, s, this.len); this.off += s; this.len -= s; }
      if (this.len + n > this.data.length) {
        const d = new Float64Array(Math.max(2 * this.data.length, this.len + n));
        d.set(this.data.subarray(0, this.len)); this.data = d;
      }
    }
    return this.data.subarray(this.len, this.len + n);
  }
  commit(n) { this.len += n; }
}

// dot() over two Bufs at absolute indices.
const bdot = (a, i, b, j, len) => dot(a.data, i - a.off, b.data, j - b.off, len);
const emptyRows = () => Array.from({ length: N_CH }, () => new Float64Array(0));

export class CochleaStream {
  // opts.cues = false skips the binaural cues (the expensive part): only env / phon / splDb are produced.
  constructor(sr = EAR_SR, { cues = true } = {}) {
    this.sr = sr; this.cuesOn = cues;
    this.cfs = erbSpace();
    this.weights = isoWeights(this.cfs);
    [this.hcB, this.hcA] = hcLowpass(sr);
    this.k = frameLen(sr);
    this.t = 0;      // samples consumed
    this.fill = 0;   // samples in the current (incomplete) 10 ms frame
    this.ears = [0, 1].map(() => ({
      gt: Array.from(this.cfs, () => new Float64Array(2 * GT_ORDER)),
      z: Array.from(this.cfs, () => new Float64Array(2)),
      sumE: new Float64Array(N_CH), sumP: new Float64Array(N_CH),
    }));
    this.scratchBm = new Float64Array(0); this.scratchHc = new Float64Array(0);
    if (cues) {
      this.win = cueWindowing(sr);
      const mk = () => Array.from({ length: N_CH }, () => new Buf());
      this.lb = mk(); this.lh = mk(); this.rb = mk(); this.rp = mk();  // rp: right hair cells, maxLag zeros first
      for (const b of this.rp) { b.reserve(this.win.maxLag).fill(0); b.commit(this.win.maxLag); }
      this.nextBlk = 0; this.nextWin = 0;
      this.blocks = Array.from({ length: N_CH }, () => []);  // blocks[c][i] is hop-block nextWin + i
      this.padded = false;
    }
  }

  // One ear's block through the cochlea -> its new env / power frames; bm / hc are appended to the cue buffers.
  _ear(e, x, bmBuf, hcBuf) {
    const n = x.length, ear = this.ears[e], k = this.k, nNew = Math.floor((this.fill + n) / k);
    const env = [], pow = [];
    if (this.scratchBm.length < n) { this.scratchBm = new Float64Array(n); this.scratchHc = new Float64Array(n); }
    for (let c = 0; c < N_CH; c++) {
      const bm = bmBuf ? bmBuf[c].reserve(n) : this.scratchBm.subarray(0, n);
      const hc = hcBuf ? hcBuf[c].reserve(n) : this.scratchHc.subarray(0, n);
      gammatoneChannel(x, this.cfs[c], this.sr, bm, ear.gt[c], this.t);
      for (let u = 0; u < n; u++) { const v = bm[u]; hc[u] = v > 0 ? v ** HC_EXP : 0; }
      biquadDf2t(this.hcB, this.hcA, hc, ear.z[c]);
      const eo = new Float64Array(nNew), po = new Float64Array(nNew);
      let se = ear.sumE[c], sp = ear.sumP[c], cnt = this.fill, fi = 0;
      for (let u = 0; u < n; u++) {
        se += hc[u]; sp += bm[u] * bm[u];
        if (++cnt === k) { eo[fi] = se / k; po[fi] = sp / k; fi++; se = 0; sp = 0; cnt = 0; }
      }
      ear.sumE[c] = se; ear.sumP[c] = sp;
      env.push(eo); pow.push(po);
      if (bmBuf) bmBuf[c].commit(n);
      if (hcBuf) hcBuf[c].commit(n);
    }
    return { env, pow };
  }

  // left / right: equal-length blocks of ear-canal signal. Returns only what the block completed:
  //   env   [leftEar, rightEar], each N_CH Float64Arrays of new 10 ms hair-cell envelope frames
  //   phon  [left, right] Float64Array of the new frames' loudness
  //   itdS, ildDb, prominence: per channel, Float64Array over the cue windows completed (empty if cues:false);
  //         a window completes maxLag samples after its end (the right ear's lag lookahead)
  //   splDb [left, right]: level of this block; [NaN, NaN] for an empty block (and from flush())
  // Throws after flush().
  push(left, right) {
    const n = left.length;
    if (this.flushed) throw new Error("CochleaStream.push: stream was flushed");
    if (right.length !== n) throw new Error("CochleaStream.push: left and right differ in length");
    const on = this.cuesOn;
    const l = this._ear(0, left, on && this.lb, on && this.lh);
    const r = this._ear(1, right, on && this.rb, on && this.rp);
    this.t += n;
    this.fill = (this.fill + n) % this.k;
    return {
      env: [l.env, r.env],
      phon: [loudnessFromPower(l.pow, this.weights).phon, loudnessFromPower(r.pow, this.weights).phon],
      splDb: n ? [splDb(left), splDb(right)] : [NaN, NaN],
      ...this._cues(),
    };
  }

  // End of stream: completes the cue windows still waiting on the zero padding past the last sample, as
  // offline cues() does. (A trailing partial 10 ms frame is dropped, as offline.) Call once.
  flush() {
    this.flushed = true;
    if (this.cuesOn && !this.padded) {
      for (const b of this.rp) { b.reserve(this.win.maxLag).fill(0); b.commit(this.win.maxLag); }
      this.padded = true;
    }
    return { env: [emptyRows(), emptyRows()], phon: [new Float64Array(0), new Float64Array(0)],
             splDb: [NaN, NaN], ...this._cues() };
  }

  // Cue windows whose samples (and the right ear's lag lookahead) have all arrived. The cross-correlation is
  // split into hop-long blocks shared by overlapping windows, exactly as ear.js cues().
  _cues() {
    if (!this.cuesOn) return { itdS: emptyRows(), ildDb: emptyRows(), prominence: emptyRows() };
    const { win, hop, maxLag: m } = this.win, L = 2 * m + 1, q = Math.floor(win / hop), rest = win - q * hop;
    const nReal = this.t, rpEnd = this.rp[0].end();
    while ((this.nextBlk + 1) * hop <= nReal && rpEnd >= (this.nextBlk + 1) * hop + 2 * m) {
      const b = this.nextBlk++;
      for (let c = 0; c < N_CH; c++) {
        const B = new Float64Array(L);
        for (let k = 0; k < L; k++) B[k] = bdot(this.lh[c], b * hop, this.rp[c], b * hop + k, hop);
        this.blocks[c].push(B);
      }
    }
    const itd = [], ild = [], prom = [];
    for (let c = 0; c < N_CH; c++) { itd.push([]); ild.push([]); prom.push([]); }
    const r = new Float64Array(L);
    for (;;) {
      const s0 = this.nextWin * hop;
      if (s0 + win > nReal || rpEnd < s0 + win + 2 * m || this.nextBlk < this.nextWin + q) break;
      for (let c = 0; c < N_CH; c++) {
        const lb = this.lb[c], rb = this.rb[c], lh = this.lh[c], rp = this.rp[c], blks = this.blocks[c];
        ild[c].push(ildFromEnergy(bdot(lb, s0, lb, s0, win), bdot(rb, s0, rb, s0, win)));
        const norm = Math.max(Math.sqrt(bdot(lh, s0, lh, s0, win) * bdot(rp, s0 + m, rp, s0 + m, win)), CUE_ENERGY_FLOOR);
        const sr0 = s0 + q * hop;
        for (let k = 0; k < L; k++) {
          let acc = 0;
          for (let j = 0; j < q; j++) acc += blks[j][k];
          r[k] = (acc + bdot(lh, sr0, rp, sr0 + k, rest)) / norm;
        }
        const cue = itdFromCorrelation(r, m, this.sr);
        itd[c].push(cue.itd); prom[c].push(cue.prominence);
        blks.shift();
      }
      this.nextWin++;
    }
    const keep = Math.min(this.nextBlk, this.nextWin) * hop;
    for (const set of [this.lb, this.lh, this.rb, this.rp]) for (const b of set) b.keep = keep;
    const f = (a) => a.map((x) => Float64Array.from(x));
    return { itdS: f(itd), ildDb: f(ild), prominence: f(prom) };
  }
}
