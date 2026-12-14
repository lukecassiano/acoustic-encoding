// Listen tab (spec 7.1): the room, the binaural worklet, the live ear readouts and the two-speed brain.
// index.html owns the brain (scene, paint, frameAt) and the CAMP worker; this module owns everything else and
// hands index.html, once per animation frame, what the brain should show: brainFrame().
//
//   Play -> listen.js playStart (the frozen play-start room + CAMP's input)
//        -> worklet: room-worklet.js renders what you hear with the model's own Renderer; its blocks go to
//           ear-worker.js for the live cochlea (env, phon, ITD, ILD, level at display rate)
//        -> ear-worker offline job: the play-start L1 (for the Analysis tab's readout)
//        -> the existing CAMP worker: features + prediction, once, shown at the TR rate under its blood-flow lag
//   Moves and gain update the ear layer live; a preset change makes the CAMP layer stale (listen.js updatePlay).

import { CAL_DB_AT_RMS_0_1, EAR_SR, N_CH, PRESETS, RMS_REF } from "./ear-constants.js";
import { headItdS } from "./ear.js";
import { clipKey, itdText, liveSpecs, playStart, sourceChoices, updatePlay } from "./listen.js";
import { MAX_SPEAKERS, PRESET_COLORS, RoomState, mountRoom } from "./room.js";
import { CONTRA_GAIN, hgAxis, rasToWeb, sensoryWeights } from "./tonotopy.js";

const COCH_FRAMES = 300;                 // 3 s of 10 ms frames
const PRESET_NAMES = { studio: "Studio", laptop: "Laptop", subwoofer: "Sub", horn: "Horn" };
const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const hex = (c) => `#${c.toString(16).padStart(6, "0")}`;
const p99 = (arr) => { const a = Float32Array.from(arr, Math.abs).sort(); return Math.max(a[Math.floor(a.length * 0.99)] || 0, 1e-6); };

// deps (from index.html): $, status(text, kind), probes (PROBES), probeClip(id) -> {name, y22, y44, duration},
//   decodeClip(bytes) -> {y22, y44, duration, fullDuration}, resample(x, from, to) -> Promise<Float32Array>,
//   searchSongs(q) -> hits (throws when Apple cannot be reached), renderHits(listEl, hits), localNote (HTML),
//   analyse(samples) -> {features, prediction, ms}, predictWith(features) -> prediction, mesh(), bundle()
export function createListen(deps) {
  const { $ } = deps;
  const room = new RoomState();
  const sources = {};                    // sourceId -> { name, y22, y44, duration }
  let target = null;                     // speaker id that "load audio" fills
  let view = null;                       // mountRoom handle
  let ac = null, node = null, earWorker = null;
  let play = null, playId = 0, playing = false, startedAt = 0;
  let camp = null;                       // { id, pred, vmax } for the play
  let run = null;                        // readout inputs for the Analysis tab (Task 10)
  let axis = null, sense = null, senseBuf = null, senseMax = 1e-9, envNow = null, senseDirty = true;
  // The CAMP layer fades in behind the sensory layer over one TR (1.5 s) when a prediction appears and when
  // a stale layer becomes current again (spec 7.1). Nothing else is animated.
  const FADE_S = 1.5;
  let fadeFrom = null, wasStale = false;
  const ears = { spl: [NaN, NaN], phon: [NaN, NaN], itd: NaN, ild: NaN };
  const coch = [new Float32Array(COCH_FRAMES * N_CH), new Float32Array(COCH_FRAMES * N_CH)];
  let cochW = 0, cochMax = 1e-9, cochDirty = true;

  // ------------------------------------------------------------ sources

  async function probeSource(id) {
    const key = `probe:${id}`;
    if (!sources[key]) sources[key] = await deps.probeClip(id);
    return key;
  }

  // The source <select> of a card, built with the DOM: clip names never pass through HTML.
  function sourceSelect(i, selected) {
    const sel = document.createElement("select");
    sel.dataset.k = "source";
    sel.setAttribute("aria-label", `Source of speaker ${i + 1}`);
    let group = sel;
    for (const c of sourceChoices(deps.probes, sources)) {
      if (c.group && (group === sel || group.label !== c.group)) { group = document.createElement("optgroup"); group.label = c.group; sel.append(group); }
      const o = document.createElement("option");
      o.value = c.value; o.textContent = c.label;
      (c.group ? group : sel).append(o);
    }
    sel.value = selected ?? "";
    return sel;
  }

  // ------------------------------------------------------------ speaker cards

  const posText = (sp) => {
    const az = Math.round(room.azimuthDeg(sp)), d = room.distanceM(sp).toFixed(2);
    const side = az === 0 ? "ahead" : Math.abs(az) === 180 ? "behind" : `${Math.abs(az)}° ${az > 0 ? "right" : "left"}`;
    return `${side} · ${d} m`;
  };

  function renderSpeakers() {
    const list = $("#spk-list");
    list.innerHTML = room.speakers.map((sp, i) => `
      <li class="spk${sp.id === target ? " target" : ""}" data-id="${sp.id}">
        <div class="spk-head"><i style="background:${hex(PRESET_COLORS[sp.preset])}"></i><b>Speaker ${i + 1}</b>
          <span class="spk-pos">${posText(sp)}</span>
          <button type="button" class="spk-x" data-k="remove" aria-label="Remove speaker ${i + 1}">×</button></div>
        <label class="spk-row"><span>Source</span><span data-slot="source"></span></label>
        <div class="seg" role="radiogroup" aria-label="Type of speaker ${i + 1}">${Object.keys(PRESETS).map((p) => `
          <input type="radio" name="type-${sp.id}" id="type-${sp.id}-${p}" value="${p}" data-k="preset" ${p === sp.preset ? "checked" : ""}><label for="type-${sp.id}-${p}">${PRESET_NAMES[p] ?? p}</label>`).join("")}
        </div>
        <label class="spk-row"><span>Gain</span><input type="range" min="-24" max="12" step="1" value="${sp.gainDb}" data-k="gain" aria-label="Gain of speaker ${i + 1}"><output>${sp.gainDb > 0 ? "+" : ""}${sp.gainDb} dB</output></label>
        <button type="button" class="spk-reset" data-k="reset">reset: front, 1 m, studio, 0 dB</button>
      </li>`).join("");
    list.querySelectorAll("[data-slot=source]").forEach((slot, i) => slot.replaceWith(sourceSelect(i, room.speakers[i].sourceId)));
    $("#spk-add").disabled = room.speakers.length >= MAX_SPEAKERS;
    $("#lsrc-target").textContent = target ? `speaker ${room.speakers.findIndex((s) => s.id === target) + 1}` : "a speaker";
  }

  const spOf = (el) => { const li = el.closest("[data-id]"); return li ? room.speakers.find((s) => s.id === Number(li.dataset.id)) : null; };

  function bindSpeakers() {
    const list = $("#spk-list");
    list.addEventListener("click", (e) => {
      const sp = spOf(e.target);
      if (!sp) return;
      const k = e.target.closest("[data-k]")?.dataset.k;
      if (k === "remove") {
        if (play && play.ids.includes(sp.id)) stop();
        room.remove(sp.id);
        if (target === sp.id) target = room.speakers[0]?.id ?? null;
        changed(true);
        return;
      }
      if (k === "reset") {
        room.move(sp.id, 0, -1); sp.preset = "studio"; sp.gainDb = 0;
        changed(true);
        return;
      }
      if (target !== sp.id) { target = sp.id; renderSpeakers(); }
    });
    list.addEventListener("change", async (e) => {
      const sp = spOf(e.target), k = e.target.dataset.k;
      if (!sp) return;
      if (k === "preset" && e.target.checked && e.target.value in PRESETS) { sp.preset = e.target.value; changed(false); }
      if (k === "source") {
        if (playing) stop();
        const v = e.target.value;
        sp.sourceId = v.startsWith("probe:") ? await probeSource(v.slice(6)) : v || null;
        changed(true);
      }
    });
    list.addEventListener("input", (e) => {
      const sp = spOf(e.target);
      if (!sp || e.target.dataset.k !== "gain") return;
      sp.gainDb = Number(e.target.value);
      e.target.nextElementSibling.textContent = `${sp.gainDb > 0 ? "+" : ""}${sp.gainDb} dB`;
      changed(false);
    });
    $("#spk-add").addEventListener("click", () => {
      if (playing) stop();
      const n = room.speakers.length, ang = [0, 50, -50][n] * Math.PI / 180;
      const sp = room.add({ x: Math.sin(ang) * 1.5, z: -Math.cos(ang) * 1.5 });
      if (sp) { target = sp.id; changed(true); }
    });
  }

  // Any room change. structural: re-render the cards; otherwise only the positions / swatches update.
  function changed(structural) {
    if (structural) renderSpeakers();
    else room.speakers.forEach((sp) => {
      const li = $(`#spk-list [data-id="${sp.id}"]`);
      if (!li) return;
      li.querySelector(".spk-pos").textContent = posText(sp);
      li.querySelector(".spk-head i").style.background = hex(PRESET_COLORS[sp.preset]);
    });
    if (play) {
      play = updatePlay(play, room.snapshot());
      if (playing) {
        const specs = liveSpecs(room, play);
        if (specs) node.port.postMessage({ type: "sources", specs }); else stop();
      }
    }
    updateNotices();
  }

  // ------------------------------------------------------------ loading audio into the target speaker

  async function loadInto(name, bytes) {
    let sp = room.speakers.find((s) => s.id === target);
    if (!sp) { sp = room.speakers[0] ?? room.add({ x: 0, z: -1 }); target = sp?.id ?? null; }
    if (!sp) return;
    if (playing) stop();
    const note = $("#l-load-note");
    note.textContent = `Decoding ${name}`;
    try {
      const clip = await deps.decodeClip(bytes);
      const key = clipKey(sources);
      sources[key] = { name, ...clip };
      sp.sourceId = key;
      note.textContent = `${name} · ${fmt(clip.fullDuration)}${clip.fullDuration > clip.duration ? `, first ${fmt(clip.duration)} used` : ""}`;
      changed(true);
    } catch (err) {
      note.textContent = `This audio could not be decoded (${err.message}). Try an MP3, WAV, M4A or OGG file.`;
    }
  }

  function bindLoading() {
    $("#l-file").addEventListener("change", async (e) => {
      const f = e.target.files[0];
      e.target.value = "";
      if (f) await loadInto(f.name, await f.arrayBuffer());
    });
    const drop = $("#l-drop");
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("over")));
    drop.addEventListener("drop", async (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) await loadInto(f.name, await f.arrayBuffer()); });
    $("#l-search").addEventListener("submit", async (e) => {
      e.preventDefault();
      const q = $("#l-q").value.trim(), note = $("#l-search-note"), list = $("#l-results");
      if (!q) return;
      note.textContent = "Searching";
      let hits;
      try { hits = await deps.searchSongs(q); } catch { note.innerHTML = deps.localNote; list.hidden = true; return; }
      if (!hits.length) { note.textContent = `No previews found for "${q}".`; list.hidden = true; return; }
      note.textContent = "30-second previews from Apple's public iTunes Search API.";
      deps.renderHits(list, hits);
      list.onclick = async (ev) => {
        const b = ev.target.closest("[data-hit]");
        if (!b) return;
        const h = hits[Number(b.dataset.hit)];
        try {
          const r = await fetch(h.previewUrl);
          if (!r.ok) throw new Error(`preview returned ${r.status}`);
          await loadInto(`${h.trackName} · ${h.artistName}`, await r.arrayBuffer());
        } catch (err) { $("#l-load-note").textContent = `The preview could not be loaded (${err.message}).`; }
      };
    });
  }

  // ------------------------------------------------------------ audio graph

  let audioReady = null;
  const ensureAudio = () => (audioReady ??= setupAudio());
  async function setupAudio() {
    ac = new AudioContext({ sampleRate: EAR_SR, latencyHint: "interactive" });
    await ac.audioWorklet.addModule(new URL("./room-worklet.js", import.meta.url));
    node = new AudioWorkletNode(ac, "room-renderer", { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] });
    node.connect(ac.destination);
    earWorker = new Worker(new URL("./ear-worker.js", import.meta.url), { type: "module" });
    const ch = new MessageChannel();
    node.port.postMessage({ type: "port" }, [ch.port1]);
    earWorker.postMessage({ type: "port" }, [ch.port2]);
    node.port.onmessage = (e) => {
      const m = e.data;
      if (m.type === "ended" && m.id === playId) { playing = false; setPlayIcon(); updateNotices(); }
      if (m.type === "error") deps.status(`Playback failed: ${m.message}`, "error");
    };
    earWorker.onmessage = (e) => onEar(e.data);
    earWorker.onerror = (e) => { e.preventDefault(); $("#l-l1").textContent = "The ear worker could not start in this browser."; };
  }

  function onEar(m) {
    if (m.type === "frame" && m.id === playId) {
      for (let e = 0; e < 2; e++) {
        for (let f = 0; f < m.n; f++) {
          coch[e].set(m.env[e].subarray(f * N_CH, (f + 1) * N_CH), ((cochW + f) % COCH_FRAMES) * N_CH);
          for (let c = 0; c < N_CH; c++) cochMax = Math.max(cochMax, m.env[e][f * N_CH + c]);
        }
        if (m.n) ears.phon[e] = m.phon[e][m.n - 1];
      }
      if (m.n) {
        const last = (e) => m.env[e].subarray((m.n - 1) * N_CH, m.n * N_CH);
        envNow = [Float32Array.from(last(0)), Float32Array.from(last(1))];
        senseDirty = true;
      }
      cochW = (cochW + m.n) % COCH_FRAMES; cochDirty = true;
      ears.spl = m.spl; ears.itd = m.itd; ears.ild = m.ild;
      $("#l-ears").dataset.earS = m.t.toFixed(2);   // ear-model time of this frame (s)
      $("#l-lagnote").hidden = !m.dropped;
      if (m.dropped) $("#l-lagnote").textContent = `This device runs the live ear slower than real time, so the readouts skip ahead (${(m.dropped * 1024 / EAR_SR).toFixed(1)} s skipped so far). Display only: the Analysis tab's ear summary is computed in full.`;
      view?.setEarTraces(...normTraces(m.trace));
      updateEars();
    }
    if (m.type === "progress" && m.id === playId) $("#l-l1").textContent = `Ear summary for the Analysis tab: ${Math.round(m.frac * 100)}%`;
    if (m.type === "l1" && m.id === playId) {
      $("#l-l1").textContent = m.l1 ? `Ear summary (66 L1 values) of the play-start room, in ${(m.ms / 1000).toFixed(1)} s.`
                                    : /need more than/.test(m.error) ? "No ear summary: the clip is shorter than the 7.5 s it needs."
                                    : `No ear summary: ${m.error}`;
      if (run && run.id === m.id) { run.l1 = m.l1; announce(); }
    }
  }

  // both ears on one scale, so the nearer ear's larger, earlier arrival reads directly
  function normTraces([l, r]) {
    let mx = 1e-4;
    for (let i = 0; i < l.length; i++) mx = Math.max(mx, Math.abs(l[i]), Math.abs(r[i]));
    return [Float32Array.from(l, (v) => v / mx), Float32Array.from(r, (v) => v / mx)];
  }

  // ------------------------------------------------------------ play / stop

  async function start() {
    try { await ensureAudio(); await ac.resume(); } catch (err) {
      $("#l-state").textContent = `Audio could not start in this browser (${err.message}).`;
      return;
    }
    let p;
    try {
      p = await playStart({ room, sources }, { resample: deps.resample });
    } catch (err) {
      $("#l-state").textContent = /no speaker has a source/.test(err.message) ? "Give a speaker a source first." : err.message;
      return;
    }
    const id = ++playId;
    play = p; playing = true; camp = null;
    run = { id, feats: null, l1: null, clipSec: p.clipSec, sources: p.sources, rawLogRms: p.rawLogRms, snapshot: p.snapshot,
            get roomChangedSincePlay() { return play?.roomChangedSincePlay ?? false; } };
    coch[0].fill(0); coch[1].fill(0); cochMax = 1e-9; senseMax = 1e-9; envNow = null; sense = null;
    node.port.postMessage({ type: "sources", specs: p.sources });
    node.port.postMessage({ type: "signals", id, samples: p.signals });
    startedAt = ac.currentTime;
    earWorker.postMessage({ type: "offline", id, specs: p.sources, signals: p.signals });
    $("#l-l1").textContent = "Ear summary for the Analysis tab: starting";
    setPlayIcon(); updateNotices();
    // the CAMP layer: once per play, through the existing worker; identical input to Encoding when all studio
    try {
      const out = await deps.analyse(p.campInput);
      if (id !== playId) return;
      camp = { id, features: out.features, pred: out.prediction, vmax: p99(out.prediction.vertex) };
      fadeFrom = performance.now();
      run.feats = out.features;
      deps.status(null);
      announce();
    } catch (err) {
      if (id === playId) deps.status(err.message, "error");
    }
    updateNotices();
  }

  function stop() {
    if (!playing) return;
    playing = false;
    node?.port.postMessage({ type: "stop" });
    setPlayIcon(); updateNotices();
  }

  // Task 10 reads the cached inputs: listen.run(), or the "camp:listen-run" event once features and L1 are in.
  function announce() {
    if (run?.feats && run?.l1) document.dispatchEvent(new CustomEvent("camp:listen-run", { detail: run }));
  }

  let frozenT = 0;                       // playhead while stopped
  const now = () => (playing ? Math.max(0, ac.currentTime - startedAt) : frozenT);

  function setPlayIcon() {
    if (!playing && ac && play) frozenT = Math.min(play.clipSec, Math.max(0, ac.currentTime - startedAt));
    $("#l-play-icon").innerHTML = playing ? '<path d="M6 5h12v14H6z"/>' : '<path d="M7 4.5v15l13-7.5z"/>';
    $("#l-play").setAttribute("aria-label", playing ? "Stop" : "Play");
  }

  function updateNotices() {
    const el = $("#l-state");
    if (!play) { el.textContent = "Press play: the brain's CAMP layer is computed for the room at that moment."; return; }
    const parts = [];
    parts.push(playing ? "playing" : "stopped");
    if (!camp) parts.push("CAMP layer: computing");
    if (play.campStale) parts.push("stale: replay to update");
    else if (play.roomChangedSincePlay) parts.push("room changed since play start: the ear layer follows, CAMP and the Analysis tab use the play-start room");
    el.textContent = parts.join(" · ");
    $("#l-stale").hidden = !play.campStale;
  }

  // ------------------------------------------------------------ ear readouts

  const dbTxt = (v) => (Number.isFinite(v) ? v.toFixed(1) : "–");
  function updateEars() {
    for (const [e, k] of [[0, "l"], [1, "r"]]) {
      $(`#ear-${k}-spl`).innerHTML = `${dbTxt(ears.spl[e])}<small> dB SPL</small>`;
      $(`#ear-${k}-phon`).textContent = Number.isFinite(ears.phon[e]) ? `${Math.round(ears.phon[e])} phon` : "– phon";
    }
    $("#ear-itd").textContent = itdText(ears.itd);
    const ild = ears.ild;
    $("#ear-ild").textContent = !Number.isFinite(ild) ? "—" : Math.abs(ild) < 0.05 ? "0.0 dB, balanced"
      : `${ild > 0 ? "left" : "right"} ear louder by ${Math.abs(ild).toFixed(1)} dB`;
  }

  function drawCochleagrams() {
    if (!cochDirty) return;
    cochDirty = false;
    const css = getComputedStyle(document.documentElement);
    const ink = css.getPropertyValue("--ink").trim(), paper = css.getPropertyValue("--paper-2").trim();
    const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const [a, b] = [rgb(paper), rgb(ink)];
    for (const [e, k] of [[0, "l"], [1, "r"]]) {
      const cv = $(`#coch-${k}`);
      if (cv.width !== COCH_FRAMES || cv.height !== N_CH) { cv.width = COCH_FRAMES; cv.height = N_CH; }
      const g = cv.getContext("2d"), img = g.createImageData(COCH_FRAMES, N_CH), px = img.data;
      for (let x = 0; x < COCH_FRAMES; x++) {
        const f = (cochW + x) % COCH_FRAMES;    // oldest on the left
        for (let c = 0; c < N_CH; c++) {
          const t = Math.min(1, (coch[e][f * N_CH + c] / cochMax) ** 2), o = ((N_CH - 1 - c) * COCH_FRAMES + x) * 4;  // low CF at the bottom
          for (let j = 0; j < 3; j++) px[o + j] = a[j] + (b[j] - a[j]) * t;
          px[o + 3] = 255;
        }
      }
      g.putImageData(img, 0, 0);
    }
  }

  // ------------------------------------------------------------ brain

  function onBundle(bundle) {
    const mesh = deps.mesh();
    if (!mesh || !bundle) return;
    $("#l-lag").textContent = bundle.meta.peak_delay_s;
    axis = hgAxis(rasToWeb(mesh.pial), bundle.vertexRegion, mesh.meta.n_left);
    sense = null; senseDirty = true;
    if (camp) { camp.pred = deps.predictWith(camp.features); camp.vmax = p99(camp.pred.vertex); }
  }

  // What the brain shows now: the CAMP layer of the play (at TR rate; index.html's frameAt, "as scanned"
  // timing) and the sensory layer on Heschl's gyrus at display rate, normalised to a slowly decaying peak so
  // the two hemispheres compare. changed: whether anything moved since the last call.
  function brainFrame() {
    drawCochleagrams();
    tickRings();
    $("#l-clock").innerHTML = `${fmt(now())}<small> / ${fmt(play ? play.clipSec : 0)}</small>`;
    let changedNow = playing;
    if (play && wasStale && !play.campStale) fadeFrom = performance.now();
    wasStale = !!play?.campStale;
    const fade = fadeFrom === null ? 1 : Math.min(1, (performance.now() - fadeFrom) / 1000 / FADE_S);
    if (fade < 1) changedNow = true;
    if (senseDirty && axis && envNow) {
      if (senseBuf?.length !== axis.n) senseBuf = new Float32Array(axis.n);
      const w = sensoryWeights(envNow[0], envNow[1], axis, CONTRA_GAIN, senseBuf);
      let mx = 0;
      for (const ax of [axis.left, axis.right]) for (const v of ax.idx) mx = Math.max(mx, w[v]);
      senseMax = Math.max(senseMax * 0.995, mx);
      for (const ax of [axis.left, axis.right]) for (const v of ax.idx) w[v] /= senseMax;
      sense = w; senseDirty = false; changedNow = true;
    }
    return { t: now(), pred: camp?.pred ?? null, vmax: camp?.vmax ?? 1, gain: fade, overlay: sense, changed: changedNow };
  }

  // ring brightness: each play speaker's signal envelope (50 ms RMS at the playhead) times its gain
  function tickRings() {
    if (!view) return;
    const t = now();
    room.speakers.forEach((sp) => {
      let lv = 0;
      const k = play ? play.ids.indexOf(sp.id) : -1;
      if (playing && k >= 0) {
        const s = play.signals[k], i0 = Math.floor(t * EAR_SR), n = 2205;
        let ss = 0, m = 0;
        for (let i = i0; i < Math.min(s.length, i0 + n); i++) { ss += s[i] * s[i]; m++; }
        lv = m ? 3 * Math.sqrt(ss / m) * 10 ** (sp.gainDb / 20) : 0;
      }
      view.setEnvelope(sp.id, lv);
    });
  }

  // ------------------------------------------------------------ mount

  let mounted = false;
  async function activate() {
    view?.resume();
    if (!mounted) {
      mounted = true;
      $("#l-cal").textContent = `${CAL_DB_AT_RMS_0_1} dB SPL at RMS ${RMS_REF}`;
      $("#l-contra").textContent = `${Math.round(CONTRA_GAIN * 100)}%`;
      $("#l-geo").textContent = String(Math.round(Math.abs(headItdS(90)) * 1e6));
      const sp = room.add({ x: 0, z: -1 });            // exactly the readout's trained setup: 0°, 1 m, studio, 0 dB
      sp.sourceId = await probeSource(deps.probes[0].id);
      target = sp.id;
      bindSpeakers(); bindLoading();
      ensureAudio().catch((err) => { $("#l-state").textContent = `Audio could not start in this browser (${err.message}).`; });  // warm up the worklet and ear worker before the first play
      renderSpeakers(); updateEars(); updateNotices();
      $("#l-play").addEventListener("click", toggle);
      view = await mountRoom($("#room"), room, { onChange: () => changed(false) });
      onBundle(deps.bundle());
    }
  }

  function toggle() { return playing ? stop() : start(); }

  // Leaving the tab: stop, stop drawing the room, suspend the 44.1 kHz context (start() resumes it). The ear
  // worker stays alive and idles: it only works on messages.
  function deactivate() {
    stop();
    view?.pause();
    if (ac && ac.state === "running") ac.suspend().catch(() => {});
  }

  return {
    activate, deactivate, toggle, brainFrame, onBundle,
    run: () => run,
    get playing() { return playing; },
    peakDelay: () => deps.bundle()?.meta.peak_delay_s,
  };
}
