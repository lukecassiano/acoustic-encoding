// Tonotopic sensory layer for the Listen tab. Maps the ear model's per-channel cochlear
// energy onto a frequency gradient along Heschl's gyrus (HG), with contralateral bias.
// BOTH mechanistic choices are ASSUMED (not fitted to data) and must be tagged "assumed"
// on the page (spec 2026-11-02-perception-layer-design.md section 2 and 7.1).
//
// Coordinate frame received by hgAxis: the web frame of index.html hemiData, i.e.
// x right, y up, z posterior (RAS -> [x, z, -y]; use rasToWeb below for raw pial.f32).
// pial is flat interleaved xyz for the whole mesh (left hemisphere first, nLeft vertices).
// Per-hemisphere recentering is irrelevant: only projections after PCA are used.

export const N_CH = 32; // ERB-spaced gammatone channels (src/ear/constants.py)
export const HG_REGION = 0; // index of "Heschl's gyrus" in meta.regions
export const SIGMA = 0.08; // Gaussian width of a channel on the 0..1 axis (assumed)

// Contralateral gain for monaural input. Source: Woldorff MG et al. (1999), Human Brain
// Mapping 7(1):49-66, "Lateralized auditory spatial perception and the contralaterality of
// cortical processing as studied with fMRI and MEG". Abstract: for monaural stimuli fMRI
// showed "a clear contralaterality in auditory cortex, with a contralaterality index
// (contralateral activity divided by the sum of contralateral and ipsilateral activity)
// of 67%." That index is exactly the gain: contra = 0.67, ipsi = 1 - 0.67 = 0.33.
// (MEG gave 55%; fMRI used here.)
// ASSUMED, beyond the source: (1) the 67% is an aggregate over auditory cortex (fMRI
// activation), not Heschl's gyrus specifically; applying it to HG vertices is an assumption.
// (2) It was measured for MONAURAL stimuli (the same study found little or no
// contralaterality, index 51%, for binaural stimuli perceived as lateralized).
// sensoryWeights applies the gain to each ear's envelope separately and sums them, i.e. it
// assumes linear superposition for binaural input, which the source does not test.
export const CONTRA_GAIN = 0.67;

export function rasToWeb(ras) {
  const out = new Float32Array(ras.length);
  for (let i = 0; i < ras.length; i += 3) { out[i] = ras[i]; out[i + 1] = ras[i + 2]; out[i + 2] = -ras[i + 1]; }
  return out;
}

// First principal axis of 3-D points by power iteration on the covariance matrix.
function principalAxis(pts) {
  const n = pts.length / 3, m = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) m[a] += pts[i * 3 + a] / n;
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < n; i++) {
    const d = [pts[i * 3] - m[0], pts[i * 3 + 1] - m[1], pts[i * 3 + 2] - m[2]];
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[a][b] += d[a] * d[b];
  }
  let v = [1, 0.7, 0.4];
  for (let it = 0; it < 200; it++) {
    const w = [0, 1, 2].map((a) => C[a][0] * v[0] + C[a][1] * v[1] + C[a][2] * v[2]);
    const nrm = Math.hypot(...w) || 1;
    v = w.map((x) => x / nrm);
  }
  return { mean: m, dir: v };
}

// Assumed (Formisano et al. 2003, Neuron 40:859): low frequencies anterolateral on HG,
// high posteromedial. pos = 0 anterolateral -> 1 posteromedial.
export function hgAxis(pial, vertexRegion, nLeft) {
  const nTot = pial.length / 3;
  const side = (h) => {
    const lo = h ? nLeft : 0, hi = h ? nTot : nLeft, ids = [];
    for (let v = lo; v < hi; v++) if (vertexRegion[v] === HG_REGION) ids.push(v);
    const idx = Uint32Array.from(ids), pos = new Float32Array(idx.length);
    if (idx.length < 2) return { idx, pos: pos.fill(0.5) };
    const pts = new Float32Array(idx.length * 3);
    idx.forEach((v, k) => pts.set(pial.subarray(v * 3, v * 3 + 3), k * 3));
    const { mean, dir } = principalAxis(pts);
    // "anterolateral-ness": anterior = -z; lateral = -x on the left, +x on the right.
    const lat = h ? 1 : -1;
    if (dir[0] * lat - dir[2] > 0) for (let a = 0; a < 3; a++) dir[a] = -dir[a]; // make +axis posteromedial
    let min = Infinity, max = -Infinity;
    for (let k = 0; k < idx.length; k++) {
      const p = (pts[k * 3] - mean[0]) * dir[0] + (pts[k * 3 + 1] - mean[1]) * dir[1] + (pts[k * 3 + 2] - mean[2]) * dir[2];
      pos[k] = p; min = Math.min(min, p); max = Math.max(max, p);
    }
    for (let k = 0; k < idx.length; k++) pos[k] = (pos[k] - min) / (max - min || 1);
    return { idx, pos };
  };
  return { left: side(0), right: side(1), n: nTot };
}

// Returns Float32Array(nVertices), zero outside HG. Output is UNNORMALISED: at a vertex it is
// sum_c (gL*envL[c] + gR*envR[c]) * exp(-(pos - c/(N_CH-1))^2 / (2 SIGMA^2)); the Gaussian sum
// is about SIGMA*sqrt(2*pi)*(N_CH-1) ~ 6.2 for a flat envelope, so values are ~6x the envelope.
// The consumer (Task 9) must normalise/scale for display; this function does not.
// out (optional): a Float32Array(nVertices) to reuse at display rate instead of allocating; it is zeroed first.
export function sensoryWeights(envL, envR, axis, contraGain = CONTRA_GAIN, out = null) {
  const nV = axis.n ?? Math.max(0, ...axis.left.idx, ...axis.right.idx) + 1;
  if (out) {
    if (out.length !== nV) throw new RangeError(`sensoryWeights: out has ${out.length} entries, need ${nV}`);
    out.fill(0);
  } else out = new Float32Array(nV);
  const k = -1 / (2 * SIGMA * SIGMA);
  const drive = (ax, gL, gR) => {
    for (let j = 0; j < ax.idx.length; j++) {
      const p = ax.pos[j];
      let s = 0;
      for (let c = 0; c < N_CH; c++) {
        const d = p - c / (N_CH - 1);
        s += (gL * envL[c] + gR * envR[c]) * Math.exp(k * d * d);
      }
      out[ax.idx[j]] = s;
    }
  };
  drive(axis.left, 1 - contraGain, contraGain);  // left HG: right ear is contralateral
  drive(axis.right, contraGain, 1 - contraGain); // right HG: left ear is contralateral
  return out;
}
