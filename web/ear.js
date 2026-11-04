// CAMP simulated listener, room half: browser / Node port of src/ear/room.py (float64 throughout).
//
// Speaker colouration (RBJ biquads) -> 1/r gain and r/c delay -> Brown & Duda spherical head
// (one-pole/one-zero shadow per ear + fractional ITD delay). Azimuth: 0 ahead, +90 listener's left.
// Checked against the Python implementation by tests/parity/ear_parity.mjs.
//
//   const { left, right } = renderBinaural([{ signal, azimuthDeg: 40, distanceM: 2, preset: "laptop" }]);

import { ALPHA_MIN, C_SOUND, DIRECTIVITY_FLOOR, EAR_SR, HEAD_RADIUS, MAX_DIST, MIN_DIST, PRESETS, REF_DIST,
         THETA_MIN_DEG } from "./ear-constants.js";

const mod = (a, n) => ((a % n) + n) % n; // Python's % for a positive modulus

// Python's round(): half to even.
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Direct-form-I IIR, a[0] == 1.
export function lfilter(b, a, x) {
  const y = new Float64Array(x.length);
  const nb = b.length, na = a.length;
  for (let n = 0; n < x.length; n++) {
    let acc = 0;
    for (let k = 0; k < nb; k++) if (n - k >= 0) acc += b[k] * x[n - k];
    for (let k = 1; k < na; k++) if (n - k >= 0) acc -= a[k] * y[n - k];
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
