// node tests/web/tonotopy.mjs
import assert from "node:assert/strict";
import { hgAxis, sensoryWeights, CONTRA_GAIN, N_CH } from "../../web/tonotopy.js";

// Synthetic mesh in the web frame (x right, y up, z posterior). Per hemisphere: 20 HG
// vertices on a line from anterolateral (t=0) to posteromedial (t=1) plus 5 non-HG vertices.
const nHG = 20, nOther = 5, nLeft = nHG + nOther, N = 2 * nLeft;
const pial = new Float32Array(N * 3), region = new Uint8Array(N).fill(255);
const tOf = (i) => i / (nHG - 1);
for (let h = 0; h < 2; h++) {
  const sgn = h ? 1 : -1; // lateral direction in x
  for (let i = 0; i < nLeft; i++) {
    const v = h * nLeft + i, t = tOf(i);
    if (i < nHG) { // shuffle order a little by index parity is unnecessary; t increasing
      pial.set([sgn * (50 - 20 * t), 2 * Math.sin(i), -10 + 20 * t], v * 3);
      region[v] = 0;
    } else pial.set([sgn * 30, 40 + i, 0], v * 3);
  }
}
const axis = hgAxis(pial, region, nLeft);
const near = (a, b, e = 1e-3) => assert.ok(Math.abs(a - b) < e, `${a} vs ${b}`);

function axisOrientation() {
  for (const side of ["left", "right"]) {
    const { idx, pos } = axis[side];
    assert.equal(idx.length, nHG);
    for (let k = 0; k < idx.length; k++) near(pos[k], tOf(k), 0.02);
    assert.ok(pos[0] < 0.05 && pos[nHG - 1] > 0.95, `${side} anterolateral end must be 0`);
  }
  assert.equal(axis.right.idx[0], nLeft); // right indices are global
}
function lowFreqAnterolateral() {
  const e = new Float64Array(N_CH), z = new Float64Array(N_CH);
  e[0] = 1;
  const w = sensoryWeights(e, e, axis);
  const { idx, pos } = axis.left;
  let best = 0;
  for (let k = 1; k < idx.length; k++) if (w[idx[k]] > w[idx[best]]) best = k;
  assert.ok(pos[best] < 0.06);
  e.fill(0); e[N_CH - 1] = 1;
  const w2 = sensoryWeights(e, z, axis);
  best = 0;
  for (let k = 1; k < idx.length; k++) if (w2[idx[k]] > w2[idx[best]]) best = k;
  assert.ok(pos[best] > 0.94);
}
function contralateralDominance() {
  const l = new Float64Array(N_CH).fill(1), z = new Float64Array(N_CH);
  const sum = (w, ax) => ax.idx.reduce((s, i) => s + w[i], 0);
  let w = sensoryWeights(l, z, axis);
  assert.ok(sum(w, axis.right) > sum(w, axis.left));
  near(sum(w, axis.left) / sum(w, axis.right), (1 - CONTRA_GAIN) / CONTRA_GAIN, 1e-4);
  w = sensoryWeights(z, l, axis);
  assert.ok(sum(w, axis.left) > sum(w, axis.right));
  assert.ok(CONTRA_GAIN >= 0.5 && CONTRA_GAIN <= 1);
}
function nonHgVerticesZero() {
  const e = new Float64Array(N_CH).fill(1);
  const w = sensoryWeights(e, e, axis);
  assert.equal(w.length, N);
  const hg = new Set([...axis.left.idx, ...axis.right.idx]);
  for (let v = 0; v < N; v++) if (!hg.has(v)) assert.equal(w[v], 0);
  assert.ok(w[axis.left.idx[5]] > 0);
}
function reusableOutBuffer() {
  const e = Float64Array.from({ length: N_CH }, (_, c) => 1 + c), z = new Float64Array(N_CH);
  const ref = sensoryWeights(e, z, axis);
  const out = new Float32Array(N).fill(7);                  // stale contents must not survive
  const w = sensoryWeights(e, z, axis, CONTRA_GAIN, out);
  assert.equal(w, out);
  assert.deepEqual(Array.from(w), Array.from(ref));
  assert.throws(() => sensoryWeights(e, z, axis, CONTRA_GAIN, new Float32Array(3)), RangeError);
}
for (const f of [axisOrientation, lowFreqAnterolateral, contralateralDominance, nonHgVerticesZero, reusableOutBuffer]) {
  f(); console.log("ok", f.name);
}
