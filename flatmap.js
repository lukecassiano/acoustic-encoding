// Flat cortical map for the Analysis tab (spec 7.2): the fsaverage6 flat patches (src/export_web.py
// export_flat) drawn into a 2D canvas by a small software rasterizer, so the 3D brain's own per-vertex
// colours (index.html paint) reach the flat map unchanged. Pure functions; runs in the browser or Node.
//
//   xy:    Float32Array (n_vertices * 2), mm; NaN for vertices off the patch (the medial wall)
//   faces: Uint32Array (n_faces * 3), the patches' cut faces
//   rgb:   per-vertex sRGB, 0..255, (n_vertices * 3)

// Bounding box of the patch (NaN vertices skipped).
export function flatBounds(xy) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let v = 0; v < xy.length; v += 2) {
    const x = xy[v], y = xy[v + 1];
    if (!(x === x && y === y)) continue;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  return { x0, x1, y0, y1 };
}

// mm -> pixels, aspect kept, centred in W x H with pad pixels around; y points up (dorsal at the top).
export function flatTransform(b, W, H, pad = 4) {
  const s = Math.min((W - 2 * pad) / (b.x1 - b.x0), (H - 2 * pad) / (b.y1 - b.y0));
  return { s, ox: W / 2 - s * (b.x0 + b.x1) / 2, oy: H / 2 + s * (b.y0 + b.y1) / 2 };
}

// Canvas height for a width that fits the patch's aspect ratio.
export const flatHeight = (b, W, pad = 4) => Math.round((W - 2 * pad) * (b.y1 - b.y0) / (b.x1 - b.x0) + 2 * pad);

// Fill out (Uint8ClampedArray W * H * 4, RGBA) with the patch: per-pixel colour interpolated from the three
// vertex colours (barycentric), pixel centres tested with a small tolerance so neighbouring triangles leave no
// cracks. Pixels off the patch keep what out held. Returns the number of pixels written.
export function rasterize(xy, faces, rgb, W, H, tf, out) {
  const { s, ox, oy } = tf;
  let written = 0;
  for (let f = 0; f < faces.length; f += 3) {
    const a = faces[f], b = faces[f + 1], c = faces[f + 2];
    const ax = ox + s * xy[2 * a], ay = oy - s * xy[2 * a + 1];
    const bx = ox + s * xy[2 * b], by = oy - s * xy[2 * b + 1];
    const cx = ox + s * xy[2 * c], cy = oy - s * xy[2 * c + 1];
    const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (!(Math.abs(area) > 1e-12)) continue;                // degenerate or NaN
    const inv = 1 / area, eps = -1e-6;
    const xa = Math.max(0, Math.floor(Math.min(ax, bx, cx))), xb = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)));
    const ya = Math.max(0, Math.floor(Math.min(ay, by, cy))), yb = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
    for (let py = ya; py <= yb; py++) {
      const y = py + 0.5;
      for (let px = xa; px <= xb; px++) {
        const x = px + 0.5;
        const wa = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * inv;
        const wb = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * inv;
        const wc = 1 - wa - wb;
        if (wa < eps || wb < eps || wc < eps) continue;
        const o = (py * W + px) * 4;
        out[o] = wa * rgb[3 * a] + wb * rgb[3 * b] + wc * rgb[3 * c];
        out[o + 1] = wa * rgb[3 * a + 1] + wb * rgb[3 * b + 1] + wc * rgb[3 * c + 1];
        out[o + 2] = wa * rgb[3 * a + 2] + wb * rgb[3 * b + 2] + wc * rgb[3 * c + 2];
        out[o + 3] = 255;
        written++;
      }
    }
  }
  return written;
}

// Linear RGB (0..1, three.js vertex colours) -> sRGB 0..255.
export function linToSrgb8(lin, out = new Uint8ClampedArray(lin.length), offset = 0) {
  for (let i = 0; i < lin.length; i++) {
    const c = Math.min(1, Math.max(0, lin[i]));
    out[offset + i] = 255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
  }
  return out;
}

// Uncovered regions of a W x H coverage mask (1 = painted) that do not touch the border: their sizes in
// pixels, largest first. On the fsaverage6 patches each hemisphere has one, its medial wall; any other is a
// rendering hole.
export function enclosedHoles(mask, W, H) {
  const seen = new Uint8Array(W * H), sizes = [], stack = [];
  for (let start = 0; start < W * H; start++) {
    if (mask[start] || seen[start]) continue;
    let n = 0, border = false;
    stack.push(start); seen[start] = 1;
    while (stack.length) {
      const p = stack.pop(), x = p % W, y = (p - x) / W;
      n++;
      if (x === 0 || y === 0 || x === W - 1 || y === H - 1) border = true;
      for (const q of [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, y > 0 ? p - W : -1, y < H - 1 ? p + W : -1]) {
        if (q >= 0 && !mask[q] && !seen[q]) { seen[q] = 1; stack.push(q); }
      }
    }
    if (!border) sizes.push(n);
  }
  return sizes.sort((a, b) => b - a);
}
