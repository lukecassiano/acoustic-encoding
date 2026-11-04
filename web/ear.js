// CAMP simulated listener: browser / Node port of the reference ear (float64 throughout).
//
// Room (src/ear/room.py): speaker colouration (RBJ biquads) -> 1/r gain and r/c delay -> Brown & Duda
// spherical head (one-pole/one-zero shadow per ear + fractional ITD delay). Azimuth: 0 ahead, +90 left.
// Cochlea (src/ear/cochlea.py): 32-channel ERB-spaced gammatone bank (complex one-poles at baseband),
// hair cells (rectify, x^0.3, 2nd-order Butterworth low-pass at 1 kHz), 10 ms envelopes, ISO 226-weighted
// loudness (sone, phon). Brainstem (src/ear/brainstem.py): per-channel windowed ITD (normalized
// cross-correlation of hair-cell output, parabolic peak), ILD (basilar-membrane energy) and prominence.
// Checked against the Python implementation, stage by stage, by tests/parity/ear_parity.mjs.
//
//   const { left, right } = renderBinaural([{ signal, azimuthDeg: 40, distanceM: 2, preset: "laptop" }]);
//   const ear = listen([{ signal, azimuthDeg: 40, distanceM: 2 }]);  // { left, right, cues, splDb }

import { ALPHA_MIN, C_SOUND, CAL_DB_AT_RMS_0_1, CUE_ENERGY_FLOOR, CUE_HOP_S, CUE_WIN_S, DIRECTIVITY_FLOOR,
         EAR_SR, F_HI, F_LO, FRAME_S, GT_B, GT_ORDER, HC_EXP, HC_LP_HZ, HEAD_RADIUS, ISO226_AF_FLOOR,
         ISO226_AF_OFFSET, ISO226_AF_SCALE, ISO226_ALPHA, ISO226_F, ISO226_L_REF, ISO226_LU, ISO226_PHON_REF,
         ISO226_TF, ITD_MAX_LAG_S, LOUD_EXP, LOUD_K, MAX_DIST, MIN_DIST, N_CH, PHON_LOW_EPS, PHON_LOW_EXP,
         PHON_LOW_SCALE, PHON_REF, PRESETS, REF_DIST, RMS_REF, SPL_MIN_DB, SPL_RMS_FLOOR, THETA_MIN_DEG }
  from "./ear-constants.js";

const mod = (a, n) => ((a % n) + n) % n; // Python's % for a positive modulus

// Python's round(): half to even.
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Direct-form-I IIR, a[0] == 1. Warm-up samples (n < filter order) take the bounds-checked loop; the
// rest run branch-free with the same accumulation order.
export function lfilter(b, a, x) {
  const y = new Float64Array(x.length);
  const nb = b.length, na = a.length, warm = Math.min(Math.max(nb, na) - 1, x.length);
  let n = 0;
  for (; n < warm; n++) {
    let acc = 0;
    for (let k = 0; k < nb; k++) if (n - k >= 0) acc += b[k] * x[n - k];
    for (let k = 1; k < na; k++) if (n - k >= 0) acc -= a[k] * y[n - k];
    y[n] = acc;
  }
  for (; n < x.length; n++) {
    let acc = 0;
    for (let k = 0; k < nb; k++) acc += b[k] * x[n - k];
    for (let k = 1; k < na; k++) acc -= a[k] * y[n - k];
    y[n] = acc;
  }
  return y;
}

// RBJ Audio EQ Cookbook biquad -> [b, a] normalised by a0.
export function rbj(kind, f0, q, db, sr) {
  const w0 = 2 * Math.PI * f0 / sr, cw = Math.cos(w0), alpha = Math.sin(w0) / (2 * q);
  let b, a;
  if (kind === "highpass") {
    b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]; a = [1 + alpha, -2 * cw, 1 - alpha];
  } else if (kind === "lowpass") {
    b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]; a = [1 + alpha, -2 * cw, 1 - alpha];
  } else if (kind === "peaking") {
    const A = 10 ** (db / 40);
    b = [1 + alpha * A, -2 * cw, 1 - alpha * A]; a = [1 + alpha / A, -2 * cw, 1 - alpha / A];
  } else throw new Error(`unknown biquad ${kind}`);
  return [b.map((v) => v / a[0]), a.map((v) => v / a[0])];
}

export function speakerFilter(x, preset, sr) {
  for (const [kind, f0, q, db] of PRESETS[preset].biquads) {
    const [b, a] = rbj(kind, f0, q, db, sr);
    x = lfilter(b, a, x);
  }
  return x;
}

export function directivity(preset, offAxisDeg) {
  const beta = PRESETS[preset].beta;
  return Math.max(DIRECTIVITY_FLOOR, (1 - beta) + beta * Math.cos(offAxisDeg * Math.PI / 180));
}

// Angle (rad, 0..pi) between the source direction and each ear axis (left +90, right -90).
export function earTheta(azimuthDeg) {
  const wrap = (d) => Math.abs(mod(d + 180, 360) - 180) * Math.PI / 180;
  return [wrap(azimuthDeg - 90), wrap(azimuthDeg + 90)];
}

// Brown-Duda ear delay (s), offset by a/c so it is non-negative.
export function earDelay(theta) {
  const ac = HEAD_RADIUS / C_SOUND;
  return (theta < Math.PI / 2 ? -ac * Math.cos(theta) : ac * (theta - Math.PI / 2)) + ac;
}

export function headItdS(azimuthDeg) {
  const [thL, thR] = earTheta(azimuthDeg);
  return earDelay(thR) - earDelay(thL);
}

// H(w) = (1 + j alpha w/2w0)/(1 + j w/2w0), bilinear with prewarping at w0 -> [b, a].
export function shadowCoeffs(theta, sr) {
  const w0 = C_SOUND / HEAD_RADIUS;
  const alpha = (1 + ALPHA_MIN / 2) + (1 - ALPHA_MIN / 2) * Math.cos(theta / (THETA_MIN_DEG * Math.PI / 180) * Math.PI);
  const tau = 1 / (2 * w0), k = w0 / Math.tan(w0 / (2 * sr));
  const b = [1 + alpha * tau * k, 1 - alpha * tau * k], a = [1 + tau * k, 1 - tau * k];
  return [b.map((v) => v / a[0]), a.map((v) => v / a[0])];
}

// Fractional delay by linear interpolation, zero-padded/truncated to nOut samples; adds into `out`.
export function addDelayed(out, x, seconds, sr) {
  const d = seconds * sr, i = Math.floor(d), f = d - i, nOut = out.length;
  for (const [shift, w] of [[i, 1 - f], [i + 1, f]]) {
    if (w && shift < nOut) {
      const m = Math.min(x.length, nOut - shift);
      for (let j = 0; j < m; j++) out[shift + j] += w * x[j];
    }
  }
}

export function renderBinaural(sources, sr = EAR_SR) {
  if (!sources || sources.length === 0) throw new Error("renderBinaural: need at least one source");
  const nIn = Math.max(...sources.map((s) => s.signal.length));
  const maxDelay = MAX_DIST / C_SOUND + HEAD_RADIUS / C_SOUND * (Math.PI / 2 + 1);
  const nOut = nIn + Math.ceil(maxDelay * sr) + 1;
  const left = new Float64Array(nOut), right = new Float64Array(nOut);
  for (const s of sources) {
    const d = Math.max(s.distanceM, MIN_DIST);
    const g = 10 ** ((s.gainDb ?? 0) / 20) * REF_DIST / d;
    const sig = speakerFilter(Float64Array.from(s.signal), s.preset ?? "studio", sr).map((v) => v * g);
    const [thL, thR] = earTheta(s.azimuthDeg);
    for (const [out, th] of [[left, thL], [right, thR]]) {
      const [b, a] = shadowCoeffs(th, sr);
      addDelayed(out, lfilter(b, a, sig), roundHalfEven(d / C_SOUND * sr) / sr + earDelay(th), sr);
    }
  }
  return { left, right };
}

// ---------------------------------------------------------------- cochlea (src/ear/cochlea.py)

// Glasberg & Moore equivalent rectangular bandwidth (Hz).
export const erb = (f) => 24.7 * (4.37 * f / 1000 + 1);

// n centre frequencies (Hz) equally spaced on the ERB-number scale between lo and hi (np.linspace).
export function erbSpace(n = N_CH, lo = F_LO, hi = F_HI) {
  const e = (f) => 21.4 * Math.log10(4.37 * f / 1000 + 1);
  const start = e(lo), stop = e(hi), step = n > 1 ? (stop - start) / (n - 1) : 0;  // n == 1: [lo], as numpy
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const v = n > 1 && i === n - 1 ? stop : i * step + start;
    out[i] = (10 ** (v / 21.4) - 1) * 1000 / 4.37;
  }
  return out;
}

// np.interp (clamped at both ends).
function interp(x, xp, fp) {
  const last = xp.length - 1;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[last]) return fp[last];
  let j = 0;
  while (xp[j + 1] <= x) j++;
  return (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]) * (x - xp[j]) + fp[j];
}

const LOG_ISO226_F = ISO226_F.map(Math.log);

// Equal-loudness contour (dB SPL) of `phon` at `freqs`, ISO 226:2003 section 4.1 (see cochlea.py).
export function iso226Contour(phon, freqs) {
  return Float64Array.from(freqs, (f) => {
    const lf = Math.log(f);
    const a = interp(lf, LOG_ISO226_F, ISO226_ALPHA), lu = interp(lf, LOG_ISO226_F, ISO226_LU),
          tf = interp(lf, LOG_ISO226_F, ISO226_TF);
    const af = ISO226_AF_SCALE * (10 ** (0.025 * phon) - ISO226_AF_OFFSET)
             + (ISO226_AF_FLOOR * 10 ** ((tf + lu) / 10 - 9)) ** a;
    return 10 / a * Math.log10(af) - lu + ISO226_L_REF;
  });
}

// Outer + middle-ear power weighting per channel: the inverted ISO226_PHON_REF-phon contour.
export function isoWeights(cfs) {
  return iso226Contour(ISO226_PHON_REF, cfs).map((c) => 10 ** (-(c - ISO226_PHON_REF) / 10));
}

// Gammatone one-pole coefficient for channel cf: exp(-2 pi GT_B ERB(cf) / sr); each stage's gain is 1 - pole.
export const gammatonePole = (cf, sr) => Math.exp(-2 * Math.PI * GT_B * erb(cf) / sr);

// Gammatone bank -> N_CH Float64Arrays, unit gain at each cf. Per channel: shift down by cf, GT_ORDER
// complex one-poles y = (1 - p) z + p y[-1] on separate real / imaginary parts, shift back, take 2 Re.
export function gammatone(x, cfs, sr) {
  const st = new Float64Array(2 * GT_ORDER);  // one-pole states [re0, im0, re1, im1, ...]
  return Array.from(cfs, (f) => gammatoneChannel(x, f, sr, new Float64Array(x.length), st));
}

// The shift phasor e^{j th}, th = -2 pi f t / sr, is exact (as cochlea.py computes it) every
// GT_RESYNC samples and advanced by rotation in between: cos/sin of a phase that grows to ~1e6 rad
// dominate the cost otherwise, and the rotation drifts by only ~GT_RESYNC ulps before each resync.
const GT_RESYNC = 128;

// t0 > 0 continues a stream: x is the block starting at absolute sample t0 and `st` carries the one-pole
// state from the previous block (t0 === 0 starts fresh); the phasor schedule follows the absolute index.
export function gammatoneChannel(x, f, sr, o, st, t0 = 0) {
  const p = gammatonePole(f, sr), g = 1 - p, n = x.length;
  const dth = -2 * Math.PI * f / sr, cd = Math.cos(dth), sd = Math.sin(dth);
  if (t0 === 0) st.fill(0);
  let c = 1, s = 0;
  for (let u = 0; u < n; u++) {
    const t = t0 + u;
    if (u === 0 || t % GT_RESYNC === 0) {
      const th = -2 * Math.PI * f * t / sr;
      c = Math.cos(th); s = Math.sin(th);
    } else {
      const c1 = c * cd - s * sd;
      s = s * cd + c * sd; c = c1;
    }
    let zr = x[u] * c, zi = x[u] * s;  // x e^{j th}
    for (let k = 0; k < 2 * GT_ORDER; k += 2) {
      zr = st[k] = p * st[k] + g * zr;
      zi = st[k + 1] = p * st[k + 1] + g * zi;
    }
    o[u] = 2 * (zr * c + zi * s);  // 2 Re(z e^{-j th})
  }
  return o;
}

// scipy.signal.butter(N, wn) low-pass (wn normalized to Nyquist), built as scipy builds it: analog
// prototype poles -exp(j pi m / 2N) -> lp2lp to the prewarped 4 tan(pi wn / 2) -> bilinear at fs = 2
// (zeros at -1) -> zpk2tf. Returns [b, a].
const cmul = ([a, b], [c, d]) => [a * c - b * d, a * d + b * c];
const cdiv = ([a, b], [c, d]) => {  // Smith's algorithm, as numpy
  if (Math.abs(c) >= Math.abs(d)) { const r = d / c, den = c + d * r; return [(a + b * r) / den, (b - a * r) / den]; }
  const r = c / d, den = c * r + d; return [(a * r + b) / den, (b * r - a) / den];
};
const poly = (roots) => roots.reduce((acc, z) => {  // np.poly: successive convolution with [1, -z]
  const out = Array.from({ length: acc.length + 1 }, () => [0, 0]);
  acc.forEach((c, i) => {
    out[i] = [out[i][0] + c[0], out[i][1] + c[1]];
    const m = cmul(c, [-z[0], -z[1]]);
    out[i + 1] = [out[i + 1][0] + m[0], out[i + 1][1] + m[1]];
  });
  return out;
}, [[1, 0]]);

export function butterLowpass(N, wn) {
  const fs = 2, fs2 = 2 * fs, warped = 2 * fs * Math.tan(Math.PI * wn / fs);
  const p = [];
  for (let m = -N + 1; m < N; m += 2) {
    const ang = Math.PI * m / (2 * N);
    p.push([-Math.cos(ang) * warped, -Math.sin(ang) * warped]);  // buttap pole, scaled by lp2lp
  }
  const k = warped ** N;
  const pz = p.map((q) => cdiv([fs2 + q[0], q[1]], [fs2 - q[0], -q[1]]));
  const den = p.reduce((acc, q) => cmul(acc, [fs2 - q[0], -q[1]]), [1, 0]);
  const kz = k * cdiv([1, 0], den)[0];
  const b = poly(Array.from({ length: N }, () => [-1, 0])).map((c) => kz * c[0]);
  const a = poly(pz).map((c) => c[0]);
  return [b, a];
}

// Hair-cell low-pass coefficients: butter(2, HC_LP_HZ / (sr / 2)) -> [b, a].
export const hcLowpass = (sr) => butterLowpass(2, HC_LP_HZ / (sr / 2));

// Biquad (a[0] == 1) in scipy lfilter's direct form II transposed, in place on x.
// `z` (optional [z0, z1]) carries the state across blocks.
export function biquadDf2t([b0, b1, b2], [, a1, a2], x, z = null) {
  let z0 = z ? z[0] : 0, z1 = z ? z[1] : 0;
  for (let n = 0; n < x.length; n++) {
    const xn = x[n], yn = z0 + b0 * xn;
    z0 = z1 + xn * b1 - yn * a1;
    z1 = xn * b2 - yn * a2;
    x[n] = yn;
  }
  if (z) { z[0] = z0; z[1] = z1; }
  return x;
}

// Hair cells: half-wave rectify, compress (HC_EXP), low-pass at HC_LP_HZ (2nd-order Butterworth).
export function hairCells(bm, sr) {
  const [b, a] = hcLowpass(sr);
  return bm.map((ch) => {
    const y = new Float64Array(ch.length);
    for (let t = 0; t < ch.length; t++) { const v = ch[t]; y[t] = v > 0 ? v ** HC_EXP : 0; }  // max(v, 0) ** HC_EXP
    return biquadDf2t(b, a, y);
  });
}

export const frameLen = (sr) => roundHalfEven(FRAME_S * sr);

// 10 ms frame means of each channel (trailing partial frame dropped); of its square when `square`.
export function frames(chs, sr, square = false) {
  const k = frameLen(sr);
  return chs.map((ch) => {
    const nf = Math.floor(ch.length / k), out = new Float64Array(nf);
    for (let i = 0; i < nf; i++) {
      let s = 0;
      if (square) for (let j = i * k, e = j + k; j < e; j++) s += ch[j] * ch[j];
      else for (let j = i * k, e = j + k; j < e; j++) s += ch[j];
      out[i] = s / k;
    }
    return out;
  });
}

// {sone, phon (n_frames), specific (N_CH rows of n_frames)} from basilar-membrane output.
export function loudness(bm, sr) {
  return loudnessFromPower(frames(bm, sr, true), isoWeights(erbSpace(bm.length)));
}

// Loudness from per-channel 10 ms mean-square frames `power` (N_CH rows) and iso226 weights `w`.
export function loudnessFromPower(power, w) {
  const specific = power.map((row, i) => row.map((pw) => LOUD_K * (w[i] * pw) ** LOUD_EXP));
  const nf = specific.length ? specific[0].length : 0;
  const sone = new Float64Array(nf), phon = new Float64Array(nf);
  for (const row of specific) for (let t = 0; t < nf; t++) sone[t] += row[t];
  for (let t = 0; t < nf; t++) {
    const s = sone[t];
    const ph = s >= 1 ? PHON_REF + 10 * Math.log2(Math.max(s, 1)) : PHON_LOW_SCALE * (s + PHON_LOW_EPS) ** PHON_LOW_EXP;
    phon[t] = Math.max(ph, 0);
  }
  return { sone, phon, specific };
}

export function cochlea(x, sr = EAR_SR) {
  const cfs = erbSpace();
  const bm = gammatone(x, cfs, sr);
  const hc = hairCells(bm, sr);
  return { cfs, bm, hc, env: frames(hc, sr), loud: loudness(bm, sr) };
}

// ---------------------------------------------------------------- brainstem (src/ear/brainstem.py)

// Cue windowing at sr: window and hop (samples), max ITD lag (samples), window count for n samples.
export function cueWindowing(sr) {
  const win = roundHalfEven(CUE_WIN_S * sr), hop = roundHalfEven(CUE_HOP_S * sr);
  const maxLag = roundHalfEven(ITD_MAX_LAG_S * sr);
  return { win, hop, maxLag, nWindows: (n) => (n < win ? 0 : 1 + Math.floor((n - win) / hop)) };
}

// ILD (dB, positive when left is louder) from the two ears' window energies.
export const ildFromEnergy = (el, er) =>
  10 * Math.log10(Math.max(el, CUE_ENERGY_FLOOR) / Math.max(er, CUE_ENERGY_FLOOR));

// ITD (s; NaN when no correlation is positive) and prominence from one window's normalized
// cross-correlation r[0..2m] (index k is lag k - m): first argmax, parabolic interpolation when the
// peak is interior and concave.
export function itdFromCorrelation(r, m, sr) {
  let k = 0, rmin = r[0];
  for (let i = 1; i <= 2 * m; i++) { if (r[i] > r[k]) k = i; if (r[i] < rmin) rmin = r[i]; }
  const peak = r[k], rm1 = r[Math.max(k - 1, 0)], rp1 = r[Math.min(k + 1, 2 * m)];
  const den = rm1 - 2 * peak + rp1;
  const frac = k > 0 && k < 2 * m && den < 0 ? 0.5 * (rm1 - rp1) / den : 0;
  return peak > 0 ? { itd: (k - m + frac) / sr, prominence: (peak - rmin) / peak } : { itd: NaN, prominence: 0 };
}

// sum_{t < len} x[i + t] y[j + t].
export function dot(x, i, y, j, len) {
  let s = 0;
  for (let t = i, u = j, e = i + len; t < e; t++, u++) s += x[t] * y[u];
  return s;
}

// Per-channel, per-window ITD (s, positive when the left ear leads), ILD (dB) and prominence; see
// brainstem.py. Input shorter than one window gives zero-length rows.
//
// The cross-correlation sum over a window is split into hop-long blocks (each shared by the
// overlapping windows) plus the remainder: r_w[k] = sum_{j < q} B[w + j][k] + rest, q = floor(win / hop).
// Same sum as brainstem.py, about half the multiply-adds (win = 2 hop + 1 at 44.1 kHz).
export function cues(left, right, sr) {
  const { win, hop, maxLag: m, nWindows } = cueWindowing(sr);
  const nCh = left.hc.length, n = left.hc[0].length, nWin = nWindows(n);
  const itdS = [], ildDb = [], prominence = [];
  const L = 2 * m + 1, q = Math.floor(win / hop), rest = win - q * hop, nBlk = nWin ? nWin - 1 + q : 0;
  const r = new Float64Array(L), rp = new Float64Array(n + 2 * m), B = new Float64Array(nBlk * L);
  for (let c = 0; c < nCh; c++) {
    const itd = new Float64Array(nWin), ild = new Float64Array(nWin), prom = new Float64Array(nWin);
    const lb = left.bm[c], rb = right.bm[c], lh = left.hc[c];
    rp.set(right.hc[c], m);  // R padded by m zeros each side so every lag has a full window
    for (let b = 0; b < nBlk; b++)  // block b: samples [b hop, (b + 1) hop); lag k - m at rp offset k
      for (let k = 0; k < L; k++) B[b * L + k] = dot(lh, b * hop, rp, b * hop + k, hop);
    for (let w = 0; w < nWin; w++) {
      const s0 = w * hop, sr0 = s0 + q * hop;
      ild[w] = ildFromEnergy(dot(lb, s0, lb, s0, win), dot(rb, s0, rb, s0, win));
      const norm = Math.max(Math.sqrt(dot(lh, s0, lh, s0, win) * dot(rp, s0 + m, rp, s0 + m, win)), CUE_ENERGY_FLOOR);
      for (let k = 0; k < L; k++) {
        let acc = 0;
        for (let j = 0; j < q; j++) acc += B[(w + j) * L + k];
        r[k] = (acc + dot(lh, sr0, rp, sr0 + k, rest)) / norm;
      }
      const cue = itdFromCorrelation(r, m, sr);
      itd[w] = cue.itd; prom[w] = cue.prominence;
    }
    itdS.push(itd); ildDb.push(ild); prominence.push(prom);
  }
  return { itdS, ildDb, prominence };
}

// Level at the ear (dB SPL): CAL_DB_AT_RMS_0_1 at RMS RMS_REF, floored at SPL_MIN_DB.
export function splDb(sig) {
  let s = 0;
  for (let i = 0; i < sig.length; i++) s += sig[i] * sig[i];
  const rms = Math.sqrt(s / sig.length);
  return Math.max(SPL_MIN_DB, CAL_DB_AT_RMS_0_1 + 20 * Math.log10(Math.max(rms, SPL_RMS_FLOOR) / RMS_REF));
}

// Ear-canal signals -> cochlear output per ear, binaural cues, and the level at each ear (dB SPL).
export function hear(left, right, sr = EAR_SR) {
  const cl = cochlea(left, sr), cr = cochlea(right, sr);
  return { left: cl, right: cr, cues: cues(cl, cr, sr), splDb: [splDb(left), splDb(right)] };
}

export function listen(sources) {
  const { left, right } = renderBinaural(sources);
  return hear(left, right);
}

// ---------------------------------------------------------------- L1 summary (src/perception/levels.py)

// A property of the summary, not of the ear model.
export const MOD_LO_HZ = 0.5, MOD_HI_HZ = 20.0, MOD_ORDER = 2;
export const L1_START_S = 7.5;
export const MOD_FLOOR = 1e-12;
export const L1_NAMES = [...Array.from({ length: N_CH }, (_, i) => `env_${String(i).padStart(2, "0")}`),
                         ...Array.from({ length: N_CH }, (_, i) => `mod_${String(i).padStart(2, "0")}`),
                         "phon_mean", "phon_p95"];

// scipy.signal.butter(N, [lo, hi], btype="band", fs=fs, output="sos"): buttap -> lp2bp_zpk -> bilinear_zpk
// -> zpk2sos(pairing="nearest"). Rows [b0 b1 b2 1 a1 a2]; the pole pair nearest the unit circle comes last
// and takes the zeros nearest it (+1 pair), the gain sits in the first section.
export function butterBandSos(N, lo, hi, fs) {
  const fs2 = 4, warp = (f) => 4 * Math.tan(Math.PI * (2 * f / fs) / 2);  // design at fs = 2
  const w0 = warp(lo), w1 = warp(hi), bw = w1 - w0, wo = Math.sqrt(w0 * w1);
  const csqrt = ([re, im]) => { const m = Math.hypot(re, im), r = Math.sqrt((m + re) / 2); return [r, (im < 0 ? -1 : 1) * Math.sqrt((m - re) / 2)]; };
  const lp = [];
  for (let m = -N + 1; m < N; m += 2) { const ang = Math.PI * m / (2 * N); lp.push([-Math.cos(ang) * bw / 2, -Math.sin(ang) * bw / 2]); }
  const pa = [];  // analog band-pass poles
  for (const p of lp) {
    const d = csqrt([p[0] * p[0] - p[1] * p[1] - wo * wo, 2 * p[0] * p[1]]);
    pa.push([p[0] + d[0], p[1] + d[1]], [p[0] - d[0], p[1] - d[1]]);
  }
  let k = bw ** N;  // lp2bp: k * bw^degree
  const pz = pa.map((q) => cdiv([fs2 + q[0], q[1]], [fs2 - q[0], -q[1]]));
  const den = pa.reduce((acc, q) => cmul(acc, [fs2 - q[0], -q[1]]), [1, 0]);
  k *= cdiv([fs2 ** N, 0], den)[0];  // bilinear gain: prod(fs2 - z) with N zeros at 0 -> fs2^N
  // zeros: N at +1 (from z = 0) and N at -1 (degree padding). Poles: keep one of each conjugate pair.
  const up = pz.filter((q) => q[1] > 0);
  if (up.length * 2 !== pz.length) throw new Error("butterBandSos: expected complex-conjugate poles only");
  const zeros = [...Array(N).fill(1), ...Array(N).fill(-1)];
  const sos = [];
  for (let s = up.length - 1; s >= 0; s--) {
    let w = 0;  // "worst" pole: closest to the unit circle
    for (let i = 1; i < up.length; i++) if (Math.abs(1 - Math.hypot(...up[i])) < Math.abs(1 - Math.hypot(...up[w]))) w = i;
    const [pr, pi] = up.splice(w, 1)[0];
    const take = () => {  // nearest remaining real zero (np.argmin: first on ties)
      let zi = 0;
      for (let i = 1; i < zeros.length; i++) if (Math.abs(zeros[i] - pr) < Math.abs(zeros[zi] - pr)) zi = i;
      return zeros.splice(zi, 1)[0];
    };
    const z1 = take(), z2 = take();
    sos[s] = Float64Array.of(1, -(z1 + z2), z1 * z2, 1, -2 * pr, pr * pr + pi * pi);
  }
  for (let i = 0; i < 3; i++) sos[0][i] *= k;
  return sos;
}

// Steady-state biquad state for a unit step (scipy lfilter_zi): direct form II transposed.
function biquadZi(s) {
  const g = (s[0] + s[1] + s[2]) / (s[3] + s[4] + s[5]);
  const z1 = s[2] - s[5] * g;
  return [s[1] - s[4] * g + z1, z1];
}

// scipy sosfilt on a copy of x with per-section initial state scale[s] * zi[s] (zi from `zis`, scaled by `xs`).
function sosfiltZi(sos, x, zis, xs) {
  const y = Float64Array.from(x);
  sos.forEach((s, i) => {
    let z0 = zis[i][0] * xs, z1 = zis[i][1] * xs;
    const b0 = s[0], b1 = s[1], b2 = s[2], a1 = s[4], a2 = s[5];
    for (let n = 0; n < y.length; n++) {
      const xn = y[n], yn = z0 + b0 * xn;
      z0 = z1 + xn * b1 - yn * a1;
      z1 = xn * b2 - yn * a2;
      y[n] = yn;
    }
  });
  return y;
}

// scipy.signal.sosfiltfilt defaults: odd padding of padlen = 3 * (2 * n_sections + 1 - min(#b2 == 0, #a2 == 0)),
// initial state from sosfilt_zi (cascade-scaled), forward then backward.
export function sosfiltfilt(sos, x) {
  const n = x.length, ns = sos.length;
  const nz = Math.min(sos.filter((s) => s[2] === 0).length, sos.filter((s) => s[5] === 0).length);
  const padlen = 3 * (2 * ns + 1 - nz);
  if (n <= padlen) throw new RangeError(`sosfiltfilt: input length ${n} must exceed padlen ${padlen}`);
  const zis = [];
  let scale = 1;
  for (const s of sos) {
    const z = biquadZi(s);
    zis.push([z[0] * scale, z[1] * scale]);
    scale *= (s[0] + s[1] + s[2]) / (s[3] + s[4] + s[5]);
  }
  const ext = new Float64Array(n + 2 * padlen);
  for (let i = 0; i < padlen; i++) ext[i] = 2 * x[0] - x[padlen - i];
  ext.set(x, padlen);
  for (let i = 0; i < padlen; i++) ext[padlen + n + i] = 2 * x[n - 1] - x[n - 2 - i];
  const fwd = sosfiltZi(sos, ext, zis, ext[0]);
  fwd.reverse();
  const bwd = sosfiltZi(sos, fwd, zis, fwd[0]);
  bwd.reverse();
  return bwd.slice(padlen, padlen + n);
}

const mean = (v) => { let s = 0; for (let i = 0; i < v.length; i++) s += v[i]; return s / v.length; };

// Fraction of each envelope's mean power that sits in the 0.5-20 Hz band (levels._modulation_depth).
function modulationDepth(env, sos) {
  return env.map((row) => {
    const band = sosfiltfilt(sos, row);
    for (let i = 0; i < band.length; i++) band[i] *= band[i];
    return mean(band) / Math.max(mean(row) ** 2, MOD_FLOOR);
  });
}

// np.percentile(v, q), default linear interpolation.
function percentile(v, q) {
  const s = Float64Array.from(v).sort(), pos = (q / 100) * (s.length - 1), i = Math.floor(pos), f = pos - i;
  return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * f : s[i];
}

// The 66 L1 numbers (L1_NAMES order) from 10 ms frames: envEar = N_CH Float64Arrays, phonEar = Float64Array.
// Per ear, frames from round(L1_START_S / FRAME_S) on: env means, modulation depth, phon mean and p95; then the
// mean of the two ears.
export function l1FromFrames(envL, envR, phonL, phonR) {
  const start = roundHalfEven(L1_START_S / FRAME_S), sos = butterBandSos(MOD_ORDER, MOD_LO_HZ, MOD_HI_HZ, 1 / FRAME_S);
  if (phonL.length <= start) throw new RangeError(`l1: ${phonL.length} frames, need more than ${start} (${L1_START_S} s)`);
  const ear = (env, phon) => {
    const e = env.map((r) => r.subarray(start)), p = phon.subarray(start);
    return [...e.map(mean), ...modulationDepth(e, sos), mean(p), percentile(p, 95)];
  };
  const a = ear(envL, phonL), b = ear(envR, phonR);
  return Float64Array.from(a, (v, i) => (v + b[i]) / 2);
}

export const l1Summary = (earOut) =>
  l1FromFrames(earOut.left.env, earOut.right.env, earOut.left.loud.phon, earOut.right.loud.phon);
