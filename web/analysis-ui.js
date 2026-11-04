// Analysis tab (spec 7.2): what the last Listen play predicts for the selected listener's perceived affect.
// First seen: one dot on the valence x arousal plane with its held-out accuracy beside it. Under it: the reason
// sentences with their source tags. "Show detail": per-group contributions (marked stable or shared), the theory
// baseline's dot with its own held-out accuracy, and the time-averaged predicted response on the 3D brain and on
// the flat map.
//
//   Listen run (listen-ui.js run(): feats, l1, clipSec, sources, rawLogRms, snapshot, roomChangedSincePlay)
//     -> readout.js readClip (per listener; feats and L1 are reused, only xbar -> L2 -> readout is redone)
//     -> readout.js analysisModel -> this panel
// index.html owns the brain: it asks brainFrame() what to paint while this tab is open, then calls drawFlat()
// so the flat map shows the very colours the 3D surface got.

import { DEAM_SCALE, MIN_CLIP_SEC, RATINGS, TR_START, analysisModel, heldoutRText, heldoutText, loadReadout, readClip } from "./readout.js";
import { flatBounds, flatHeight, flatTransform, linToSrgb8, rasterize } from "./flatmap.js";

const GROUP_NAME = { ear: "Ear (L1)", acoustic: "Acoustic pathway (L2)", structural: "Structural pathway (L2)" };
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const tag = (k) => `<span class="tag" data-kind="${k}">${k}</span>`;
const sgn = (v, d = 2) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)}`;
const one = (v) => v.toFixed(1);
const p99 = (arr) => { const a = Float32Array.from(arr, Math.abs).sort(); return Math.max(a[Math.floor(a.length * 0.99)] || 0, 1e-6); };

// Mean of the predicted vertex response over the scans the readout averages (TR_START on; all of them if the
// clip has no more), so the map and the dot describe the same window.
export function timeAverage(pred) {
  const K = pred.vertex.length / pred.nTr, t0 = pred.nTr > TR_START ? TR_START : 0, out = new Float32Array(K);
  for (let t = t0; t < pred.nTr; t++) for (let k = 0; k < K; k++) out[k] += pred.vertex[t * K + k];
  for (let k = 0; k < K; k++) out[k] /= pred.nTr - t0;
  return { values: out, from: t0, nTr: pred.nTr };
}

// deps (from index.html): $, get, run() -> the Listen run or null, bundle(), sub(), subjects(), setListener(sub),
//   predictWith(features), mesh(), markDirty(), active() -> whether the Analysis tab is open, onDetailOpen()
export function createAnalysis(deps) {
  const { $ } = deps;
  const readouts = new Map();            // sub -> Promise<readout>
  let key = null, model = null, avg = null, vmax = 1, changed = true, token = 0;
  let flat = null, flatLoading = null, flatImg = null;

  const readoutFor = (sub) => {
    if (!readouts.has(sub)) readouts.set(sub, loadReadout(deps.get, sub).catch((err) => { readouts.delete(sub); throw err; }));
    return readouts.get(sub);
  };

  // ------------------------------------------------------------ scoring

  async function rescore(force = false) {
    const run = deps.run(), bundle = deps.bundle(), sub = deps.sub();
    if (!bundle) return;
    const k = run ? `${run.id}|${sub}|${run.roomChangedSincePlay}|${!!run.feats}|${!!run.l1}` : `none|${sub}`;
    if (!force && k === key) return;
    key = k;
    const my = ++token;
    syncSelect();
    let ro;
    try { ro = await readoutFor(sub); } catch (err) {
      if (my !== token) return;
      model = null; avg = null;
      render({ error: `No readout is exported for listener ${sub} (${err.message}).` });
      return;
    }
    if (my !== token) return;
    if (!run) { model = null; avg = null; render({ ro, empty: true }); return; }
    if (!(run.clipSec >= MIN_CLIP_SEC)) {
      model = analysisModel(ro, null, null, run.snapshot, run.clipSec, { roomChanged: run.roomChangedSincePlay });
      avg = null; render({ ro, run }); return;
    }
    if (!run.feats || !run.l1) { model = null; avg = null; render({ ro, run, waiting: true }); return; }
    const res = readClip({ ...run, readout: ro, bundle });
    model = analysisModel(ro, res.x ?? null, run.l1, run.snapshot, run.clipSec, { clip: res, roomChanged: run.roomChangedSincePlay });
    avg = timeAverage(deps.predictWith(run.feats));
    vmax = p99(avg.values);
    changed = true;
    render({ ro, run });
  }

  // ------------------------------------------------------------ the plane

  const PL = { w: 340, h: 340, l: 44, r: 14, t: 14, b: 40 };
  const [S0, S1] = DEAM_SCALE;
  const px = (v) => PL.l + (Math.min(S1, Math.max(S0, v)) - S0) / (S1 - S0) * (PL.w - PL.l - PL.r);
  const py = (v) => PL.h - PL.b - (Math.min(S1, Math.max(S0, v)) - S0) / (S1 - S0) * (PL.h - PL.t - PL.b);

  function planeSVG(m, showTheory) {
    const ticks = [1, 3, 5, 7, 9];
    let s = `<svg viewBox="0 0 ${PL.w} ${PL.h}" class="aplane-svg" role="img" aria-label="${esc(planeLabel(m))}">`;
    s += `<rect x="${PL.l}" y="${PL.t}" width="${PL.w - PL.l - PL.r}" height="${PL.h - PL.t - PL.b}" class="pl-frame"/>`;
    for (const t of ticks) {
      s += `<line x1="${px(t)}" x2="${px(t)}" y1="${PL.h - PL.b}" y2="${PL.h - PL.b + 4}" class="pl-tick"/><text x="${px(t)}" y="${PL.h - PL.b + 16}" class="pl-num" text-anchor="middle">${t}</text>`;
      s += `<line y1="${py(t)}" y2="${py(t)}" x1="${PL.l - 4}" x2="${PL.l}" class="pl-tick"/><text x="${PL.l - 8}" y="${py(t) + 3.5}" class="pl-num" text-anchor="end">${t}</text>`;
    }
    s += `<text x="${(PL.l + PL.w - PL.r) / 2}" y="${PL.h - 6}" class="pl-axis" text-anchor="middle">valence (DEAM 1–9)</text>`;
    s += `<text transform="translate(12 ${(PL.t + PL.h - PL.b) / 2}) rotate(-90)" class="pl-axis" text-anchor="middle">arousal (DEAM 1–9)</text>`;
    if (m?.intercept) {
      const ix = px(m.intercept.valence), iy = py(m.intercept.arousal);
      s += `<line x1="${ix}" x2="${ix}" y1="${PL.t}" y2="${PL.h - PL.b}" class="pl-mean"/><line y1="${iy}" y2="${iy}" x1="${PL.l}" x2="${PL.w - PL.r}" class="pl-mean"/>`;
      s += `<text x="${PL.w - PL.r - 4}" y="${iy - 5}" class="pl-meanlab" text-anchor="end">DEAM training mean</text>`;
    }
    if (showTheory && m?.theory) {
      const d = m.theory.dot;
      s += `<circle cx="${px(d.valence)}" cy="${py(d.arousal)}" r="6.5" class="pl-theory${m.greyed ? " greyed" : ""}"/>`;
      s += `<text x="${px(d.valence) + 10}" y="${py(d.arousal) + 4}" class="pl-dotlab">theory</text>`;
    }
    if (m?.dot) s += `<circle cx="${px(m.dot.valence)}" cy="${py(m.dot.arousal)}" r="7.5" class="pl-dot${m.greyed ? " greyed" : ""}"/>`;
    return s + "</svg>";
  }

  function planeLabel(m) {
    if (!m?.dot) return "Valence by arousal plane, no prediction shown";
    return `Predicted valence ${one(m.dot.valence)}, arousal ${one(m.dot.arousal)} on the DEAM 1 to 9 scale${m.greyed ? ", greyed: outside the readout's evidence" : ""}`;
  }

  const offNote = (dot) => {
    const parts = RATINGS.filter((r) => dot.offScale[r]).map((r) => `${r} ${one(dot[r])}`);
    return parts.length ? `<p class="caption">Off the 1–9 scale (${parts.join(", ")}): drawn at its edge.</p>` : "";
  };

  // ------------------------------------------------------------ render

  let lastArgs = null;
  function render(args) {
    lastArgs = args;
    const { ro = null, run = null, empty = false, waiting = false, error = null } = args;
    const m = model, detail = $("#a-detail");
    if (error) { $("#a-first").innerHTML = `<p class="caption">${esc(error)}</p>`; $("#a-reasons").innerHTML = ""; detail.hidden = true; return; }
    const held = ro ? `<p class="a-held">${esc(heldoutText(ro.heldout))}</p>
      <p class="a-r">${esc(heldoutRText(ro.heldout))} · listener ${esc(ro.sub)} · ${ro.n_test} test songs, ${ro.n_train} training songs</p>` : "";
    const plain = `<p class="caption">${tag("data")}R² is the share of the variance in DEAM's mean listener ratings that this listener's readout explains on songs it was never fitted to; 0 means no better than always guessing the training mean.</p>`;
    let side;
    if (empty) side = `<p class="a-msg">Play something in the Listen tab. When it stops, its readout for this listener appears here.</p>${held}${plain}`;
    else if (waiting) side = `<p class="a-msg">Scoring the last play: waiting for its ear summary and CAMP features from the Listen tab.</p>${held}`;
    else if (m.status === "too_short") side = `<p class="a-msg">${esc(m.notices[0])} No prediction is shown.</p>${held}`;
    else {
      const nums = RATINGS.map((r) => `<div class="a-num${m.greyed ? " greyed" : ""}"><span class="sublabel">${r}</span><b>${one(m.dot[r])}</b></div>`).join("");
      side = `<div class="a-nums">${nums}</div>${held}${offNote(m.dot)}${plain}`;
    }
    const notes = [];
    if (m?.roomNote) notes.push(`<p class="a-note"><b>${esc(m.roomNote)}</b>: the room changed during playback; this readout is for the room as it was when Play was pressed.</p>`);
    if (m && m.status === "ok" && m.greyed) notes.push(`<div class="a-note"><p>The model has no evidence for this input, so the dot is greyed:</p><ul>${m.notices.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div>`);
    $("#a-first").innerHTML = `<div class="aplane">${planeSVG(m, detail.open)}</div><div class="a-side">${side}${notes.join("")}</div>`;
    $("#a-scope").textContent = run ? `last play · ${run.clipSec.toFixed(1)} s · ${run.sources.length} speaker${run.sources.length === 1 ? "" : "s"} · scored for the room at play start` : "";
    $("#a-reasons").innerHTML = m?.reasons
      ? `<h2>Reasons</h2>${m.reasons.map((r) => `<p class="a-reason${m.greyed ? " greyed" : ""}">${esc(r.text)} ${r.tags.map(tag).join(" ")}</p>`).join("")}
         <p class="caption">A reason names a source only when that source's share is stable: it keeps its rank and sign in at least 90% of 200 bootstrap refits of the readout. Otherwise the sentence says the credit is shared.</p>`
      : "";
    detail.hidden = !(m && m.status === "ok");
    if (!detail.hidden) renderDetail(m);
    deps.markDirty();
  }

  function renderDetail(m) {
    const maxAbs = Math.max(1e-9, ...RATINGS.flatMap((r) => m.bars[r].map((b) => Math.abs(b.value))));
    $("#a-contrib").innerHTML = RATINGS.map((r) => {
      const rows = m.bars[r].map((b) => {
        const w = Math.abs(b.value) / maxAbs * 50, left = b.value >= 0 ? 50 : 50 - w;
        return `<li class="${b.stable ? "" : "shared"}"><span class="cname">${GROUP_NAME[b.group]} ${tag(b.tag)}</span>
          <span class="rbar"><i style="left:${left}%;width:${w}%;background:var(${b.value >= 0 ? "--pos" : "--neg"})"></i></span>
          <span class="cval">${sgn(b.value)}</span><span class="cstab">${b.label} · ${Math.round(b.frac * 100)}%</span></li>`;
      }).join("");
      const total = m.intercept[r] + m.bars[r].reduce((s, b) => s + b.value, 0);
      return `<div class="a-crating"><div class="sublabel">${r}: training mean ${m.intercept[r].toFixed(2)} ${m.bars[r].map((b) => sgn(b.value)).join(" ")} = ${total.toFixed(2)}</div><ul class="clist">${rows}</ul></div>`;
    }).join("");
    const t = m.theory;
    $("#a-theory").innerHTML = t
      ? `<p>${tag("theory")}The hollow dot is a theory-only baseline: valence from ${esc(t.names.valence.join(" and "))}; arousal from ${esc(t.names.arousal.join(", "))}. Each feature is z-scored on the DEAM training songs, summed, and given one fitted slope per rating.</p>
         <div class="a-nums small">${RATINGS.map((r) => `<div class="a-num${m.greyed ? " greyed" : ""}"><span class="sublabel">theory ${r}</span><b>${one(t.dot[r])}</b></div>`).join("")}</div>
         <p class="a-held">${esc(t.heldoutText)}</p><p class="a-r">${esc(t.rText)}</p>`
      : `<p class="caption">No theory baseline in this listener's readout export.</p>`;
    $("#a-mapnote").textContent = avg ? `Mean over scans ${avg.from + 1}–${avg.nTr} of ${avg.nTr} (from ${(avg.from * 1.5).toFixed(1)} s, the window the readout averages), this listener's model.` : "";
  }

  // ------------------------------------------------------------ flat map

  async function ensureFlat() {
    if (flat || flatLoading) return flatLoading;
    const meta = deps.mesh()?.meta;
    if (!meta?.flat) { $("#a-flatnote").textContent = "The flat map is not in this export (run python -m src.export_web --flat)."; return null; }
    flatLoading = Promise.all([deps.get("mesh/flat.f32"), deps.get("mesh/flat_faces.u32")]).then(([a, b]) => {
      const xy = new Float32Array(a), faces = new Uint32Array(b);
      if (xy.length !== meta.n_vertices * 2 || faces.length !== meta.flat.n_faces * 3) throw new Error("flat map size does not match mesh/meta.json");
      flat = { xy, faces, bounds: flatBounds(xy), rgb: new Uint8ClampedArray(meta.n_vertices * 3) };
      changed = true; deps.markDirty();
    }).catch((err) => { $("#a-flatnote").textContent = `The flat map did not load (${err.message}).`; });
    return flatLoading;
  }

  // hemis: [{ off, col: Float32Array (linear RGB per vertex) }], as index.html's paint() left them
  function drawFlat(hemis) {
    const cv = $("#a-flat");
    if (!flat || !$("#a-detail").open || !cv.isConnected) return;
    const W = Math.max(1, Math.round(cv.clientWidth * Math.min(devicePixelRatio, 2)));
    if (W < 4) return;
    const H = flatHeight(flat.bounds, W, 6);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; flatImg = null; }
    flatImg ??= new ImageData(W, H);
    flatImg.data.fill(0);
    for (const h of hemis) linToSrgb8(h.col, flat.rgb, h.off * 3);
    rasterize(flat.xy, flat.faces, flat.rgb, W, H, flatTransform(flat.bounds, W, H, 6), flatImg.data);
    cv.getContext("2d").putImageData(flatImg, 0, 0);
  }

  // ------------------------------------------------------------ listener select

  function syncSelect() {
    const sel = $("#a-sub"), subs = deps.subjects();
    if (sel.options.length !== subs.length) sel.innerHTML = subs.map((s) => `<option value="${esc(s)}">Listener ${esc(s)}</option>`).join("");
    sel.value = deps.sub();
  }

  let bound = false;
  function bind() {
    if (bound) return;
    bound = true;
    $("#a-sub").addEventListener("change", (e) => deps.setListener(e.target.value));
    $("#a-detail").addEventListener("toggle", () => {
      if ($("#a-detail").open) { deps.onDetailOpen?.(); ensureFlat(); }
      if (lastArgs) render(lastArgs);           // the theory dot shows on the plane only with the detail open
      changed = true; deps.markDirty();
    });
  }

  return {
    activate() { bind(); syncSelect(); rescore(); changed = true; },
    onRun() { if (deps.active()) rescore(); },
    onBundle() { if (deps.active()) rescore(true); else key = null; },
    // What the brain shows on this tab: the time-averaged prediction of the last play, for this listener.
    brainFrame() {
      const c = changed;
      changed = false;
      return { frame: avg ? { values: avg.values } : null, vmax, changed: c };
    },
    drawFlat,
    get open() { return $("#a-detail").open; },
  };
}
