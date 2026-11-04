// Flat-map rasterizer (web/flatmap.js): no cracks between triangles; on the exported fsaverage6 patches
// (data/web/mesh/flat.f32, if present) no holes besides the medial walls.
//   node tests/web/flatmap.mjs
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { enclosedHoles, flatBounds, flatHeight, flatTransform, linToSrgb8, rasterize } from "../../web/flatmap.js";

const tests = {};
const test = (name, fn) => { tests[name] = fn; };
const cover = (img) => Uint8Array.from({ length: img.length / 4 }, (_, i) => (img[4 * i + 3] ? 1 : 0));

test("gridHasNoCracks", () => {
  // an n x n grid of squares split into triangles, both diagonals, plus a NaN vertex no face uses
  const n = 13, xy = [], faces = [];
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) xy.push(i * 1.37, j * 0.91);
  xy.push(NaN, NaN);
  const id = (i, j) => j * (n + 1) + i;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    if ((i + j) % 2) faces.push(id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j), id(i + 1, j + 1), id(i, j + 1));
    else faces.push(id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
  }
  const XY = Float32Array.from(xy), F = Uint32Array.from(faces), b = flatBounds(XY);
  assert.deepEqual([b.x0, b.y0], [0, 0]);
  const W = 211, H = flatHeight(b, W, 0), tf = flatTransform(b, W, H, 0);
  const rgb = new Uint8ClampedArray(XY.length / 2 * 3).fill(200);
  const img = new Uint8ClampedArray(W * H * 4);
  rasterize(XY, F, rgb, W, H, tf, img);
  const m = cover(img);
  let inside = 0, painted = 0;
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { inside++; painted += m[y * W + x]; }
  assert.equal(painted, inside, "every interior pixel is painted");
  assert.ok(img.every((v, i) => i % 4 === 3 || v === 0 || v === 200), "colours interpolate between equal vertices exactly");
});

test("colourInterpolatesAndYPointsUp", () => {
  const XY = Float32Array.from([0, 0, 10, 0, 0, 10]), F = Uint32Array.from([0, 1, 2]);
  const rgb = Uint8ClampedArray.from([255, 0, 0, 0, 255, 0, 0, 0, 255]);
  const W = 40, H = 40, tf = flatTransform(flatBounds(XY), W, H, 0), img = new Uint8ClampedArray(W * H * 4);
  rasterize(XY, F, rgb, W, H, tf, img);
  const at = (x, y) => Array.from(img.slice((y * W + x) * 4, (y * W + x) * 4 + 4));
  assert.equal(at(38, 1)[3], 0, "top right is outside: the right angle sits bottom left (y up)");
  assert.ok(at(1, 38)[0] > 230 && at(1, 38)[3] === 255, "bottom left is vertex 0's red");
  assert.ok(at(1, 1)[2] > 230, "top left is vertex 2's blue");
  assert.ok(at(38, 38)[1] > 230, "bottom right is vertex 1's green");
  assert.deepEqual(Array.from(linToSrgb8([0, 1, 0.2140411])), [0, 255, 127]);
});

test("exportedPatchHasOnlyMedialWallHoles", () => {
  const d = new URL("../../data/web/mesh/", import.meta.url);
  if (!existsSync(new URL("flat.f32", d))) { console.log("     (skipped: data/web/mesh/flat.f32 not exported)"); return; }
  const meta = JSON.parse(readFileSync(new URL("meta.json", d), "utf8"));
  const XY = new Float32Array(readFileSync(new URL("flat.f32", d)).buffer.slice(0));
  const F = new Uint32Array(readFileSync(new URL("flat_faces.u32", d)).buffer.slice(0));
  assert.equal(XY.length, meta.n_vertices * 2);
  assert.equal(F.length, meta.flat.n_faces * 3);
  const b = flatBounds(XY);
  for (const W of [600, 1200]) {
    const H = flatHeight(b, W), img = new Uint8ClampedArray(W * H * 4), rgb = new Uint8ClampedArray(meta.n_vertices * 3).fill(128);
    rasterize(XY, F, rgb, W, H, flatTransform(b, W, H), img);
    const holes = enclosedHoles(cover(img), W, H);
    const big = holes.filter((n) => n > 0.002 * W * H);
    console.log(`     ${W} x ${H}: enclosed uncovered regions ${holes.length}, sizes ${holes.slice(0, 6).join(", ")}`);
    assert.ok(big.length <= 2, "at most one enclosed medial wall per hemisphere (on these patches the wall opens to the edge)");
    assert.ok(holes.length - big.length === 0, `no small holes (found ${holes.length - big.length})`);
  }
});

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log(`ok   ${name}`); } catch (e) { fail++; console.log(`FAIL ${name}\n${e.stack}`); }
}
console.log(fail ? `${fail} FAILED` : "ALL OK");
process.exit(fail ? 1 : 0);
