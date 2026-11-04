# CAMP Perception Layer — Plan 2: Website (Listen + Analysis tabs) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the CAMP page a simulated listener you can put in a room: a Listen tab (3D room, audible binaural rendering, live ear readouts, a fast sensory layer on Heschl's gyrus under the TR-rate CAMP layer) and an Analysis tab (the per-listener affect readout with its held-out accuracy, template reasons, contributions, theory baseline, and 3D/flat cortical maps).

**Architecture:** A float64 JS port of `src/ear` (`web/ear.js`) is held to the Python reference by a Node parity test, in the existing `features.py` ↔ `features.js` pattern. A stateful block version of the same DSP (`web/ear-stream.js`) drives an AudioWorklet (what you hear) and a worker (what is displayed). The clip-level readout (`web/readout.js`) reproduces `src/perception` on the page from the parity-tested ear and the unchanged `features.js` / `model.js`. `index.html` gains a top-level tab row and wiring only. New logic lives in new modules.

**Tech Stack:** Plain ES modules, three@0.160.0 (existing import map), Web Audio (AudioWorklet), module workers, Node ≥ 20 `.mjs` tests with no npm deps; Python 3.13 `.venv` (numpy, scipy, nibabel) for exports and parity references; pytest.

**Spec:** `docs/superpowers/specs/2026-11-02-perception-layer-design.md` (§2, §6, §7 and §9). Read it first. Plan 1 (`docs/superpowers/plans/2026-11-02-perception-1-reference.md`) and the freeze (`docs/superpowers/specs/2026-11-02-perception-freeze.md`) define everything the page reads.

## Global Constraints

- **Branch:** `perception-2` from `main` (f71040e). Commit per task.
- **Reporting, not selling.** Every affect number on the page sits beside its held-out accuracy. No dashboards, no decorative effects. Waves are only the ones §7.1 lists.
- **Tags:** every claim's source is shown as one of **biology**, **data**, **theory**, or **assumed** (a mechanistic assumption: tonotopy, contralateral bias, per-source colouring).
- **Parity:**
  - JS ear numerics are float64.
  - Continuous outputs are judged by error relative to the stage's max |value|, with `TOL = 1e-6`, as in `tests/parity/parity.mjs`.
  - Discrete outputs (lengths, argmax lags, NaN positions) must match exactly.
  - `node tests/parity/parity.mjs` and `node tests/parity/predict.mjs 001` must still pass unchanged.
- **`features.js` and `model.js` are not modified** (spec §7.1: no streaming rewrite).
- **No npm dependencies.** No new CDN libraries. three stays at 0.160.0.
- **Binary data on the published page:** every new binary goes through `export_web.save` (raw + `.gz.b64.txt`) and is loaded with the page's `get()`.
- **Never published or served:** PMEmo or DEAM audio, rating values, `data/perception/results*`.
- **Resampling differs between the page and the paper.** The page resamples with `OfflineAudioContext`; the paper's pipeline uses librosa. Parity tests therefore feed identical pre-resampled arrays to Python and JS. The page notes state that a song's page prediction can differ slightly from the paper pipeline for this reason alone.
- **Readout constants come from `data/web/sub-XXX/readout.json` only.** These are the exported, fingerprinted Plan-1 fits. The page never refits.
- **Reason sentences are templates over exact contributions.** No LLM text.
- **Room scope:**
  - free field: no reverberation or walls
  - speakers on the floor plane at ear height: azimuth and distance only
  - at most 3 speakers
  - distance clamped to `[MIN_DIST, MAX_DIST]` = [0.1, 20] m
- **Python tests:** `.venv/Scripts/python -m pytest tests -q` must stay green. JS tests are `node tests/<path>.mjs`, each exiting 1 on failure.
- **Style:**
  - Use the existing CSS variables (`--paper`, `--ink`, `--pos`, `--neg`, …).
  - Fonts: Fraunces display, Inter UI, JetBrains Mono data.
  - Panel headings are mono uppercase `h2`s; `.seg` is used for segmented controls.

## Review Focus

1. **Clips shorter than 9 s** (`MIN_DURATION_S`; e.g. a short upload). The readout and Analysis tab say "too short for the readout (needs ≥ 9 s)" and show no dot. They never produce NaN. → Task 5 test `readoutRefusesShortClip`.
2. **A silent or near-silent source.**
   - ITD shows "—" where the Python reference gives NaN.
   - phon is floored at 0, as in the Python reference.
   - The readout is greyed, because L1 falls outside `train_min`/`train_max`.
   - → Task 2 parity fixture `silence`, plus Task 5 test `outOfEvidenceFlagsRange`.
3. **A speaker dragged onto the head or off the floor.**
   - Distance clamps to [0.1, 20] m.
   - Audio stays finite, with no clicks larger than the smoothing ramp.
   - → Task 6 test `clampAndSmooth`.
4. **Switching listener after a play.**
   - L2, the readout and R² are recomputed for the new listener from the cached clip features and the cached L1.
   - The ear is not re-run.
   - → Task 5 test `listenerSwitchReusesL1`.
5. **The room changed during playback** (a move, gain or type change).
   - The Analysis tab scores the configuration at play start and says so.
   - A type change marks the CAMP layer "stale: replay to update".
   - → Task 9 test `playStartSnapshot`.

---

## File structure

| File | Responsibility |
|---|---|
| `src/ear/export_constants.py` (new) | Writes `web/ear-constants.js` from `src/ear/constants.py` (one source of truth) |
| `web/ear-constants.js` (generated, committed) | Every numeric ear constant, as `export const` |
| `web/ear.js` (new) | Offline port of `src/ear`: `renderBinaural`, `cochlea`, `cues`, `hear`, `listen`, `l1Summary` |
| `web/ear-stream.js` (new) | Stateful block DSP: `Renderer` (speaker → propagation → head, with smoothed parameter changes) and `CochleaStream` |
| `web/room-worklet.js` (new) | AudioWorkletProcessor wrapping `Renderer` and posting binaural blocks |
| `web/ear-worker.js` (new) | Module worker: streaming cochlea + cues for display, plus offline `listen` + `l1Summary` at play start |
| `web/readout.js` (new) | Page features, prediction, contributions, bootstrap stability, reasons, theory baseline, out-of-evidence |
| `web/room.js` (new) | 3D room scene: floor, head, draggable speakers, rings/cone, ear traces; and a pure `RoomState` |
| `web/tonotopy.js` (new) | Heschl's-gyrus axis ordering, channel → vertex weights, contralateral gain |
| `web/index.html` (modify) | Tab row (Encoding / Listen / Analysis), Listen and Analysis panels, wiring, tag chips, notes |
| `src/perception/export.py` (modify) | Adds `xbar_train_mean`, `design_names` and `theory` to `readout.json` |
| `src/export_web.py` (modify) | Exports the fsaverage6 flat patch to `mesh/flat.f32` and `mesh/flat_faces.u32` |
| `tests/parity/make_ear_reference.py`, `tests/parity/ear_parity.mjs` (new) | Ear parity |
| `tests/parity/make_readout_reference.py`, `tests/parity/readout_parity.mjs` (new) | End-to-end readout parity |
| `tests/web/*.mjs` (new) | Node unit tests for pure JS (stream equivalence, room state, tonotopy, reasons) |

---

### Task 1: Ear port I — constants, speaker, propagation, head

**Files:**
- Create: `src/ear/export_constants.py`, `web/ear-constants.js`, `web/ear.js`, `tests/parity/make_ear_reference.py`, `tests/parity/ear_parity.mjs`, `tests/ear/test_export_constants.py`

**Interfaces:**
- Consumes: `src/ear/constants.py`, `src/ear/room.py` (`Source`, `speaker_filter`, `directivity`, `head_itd_s`, `render_binaural`).
- Produces:
  - `web/ear-constants.js`: every name in `src/ear/constants.py`, with identical values (PRESETS as nested objects, biquads as `[kind, f0, q, db]`).
  - `web/ear.js` exports:
    - `speakerFilter(x: Float64Array, preset: string, sr: number) -> Float64Array`
    - `directivity(preset, offAxisDeg) -> number`
    - `headItdS(azimuthDeg) -> number`
    - `renderBinaural(sources: {signal: Float64Array, azimuthDeg, distanceM, preset="studio", gainDb=0}[], sr=EAR_SR) -> {left: Float64Array, right: Float64Array}`
  - Reference format: `data/parity/ear/manifest.json` = `[{name, kind, n}]`; per-fixture `<name>.json` plus float64 LE `.f64` arrays.

- [ ] **Step 1: Write the failing tests.**
  - `test_export_constants.py::test_generated_file_in_sync`: running `export_constants.render()` equals the committed `web/ear-constants.js` byte for byte.
  - `ear_parity.mjs` checks for `renderBinaural`. Reference fixtures from `make_ear_reference.py`, all at 44.1 kHz:
    - `noise_front` (seeded broadband noise, 0°, 1 m, studio)
    - `tone_left` (500 Hz, −90°, 2 m, laptop, −6 dB)
    - `horn_offaxis` (noise, 45°, 1.5 m, horn)
    - `two_sources` (noise at 30° + tone at −60°, studio and subwoofer)
    - `silence` (1 s of zeros)
  - Assert that the left/right lengths are equal (exact) and that the samples agree within TOL.
- [ ] **Step 2: Run.** `.venv/Scripts/python -m pytest tests/ear/test_export_constants.py -q` → FAIL. `.venv/Scripts/python -m tests.parity.make_ear_reference && node tests/parity/ear_parity.mjs` → FAIL (`ear.js` missing).
- [ ] **Step 3: Implement** `export_constants.py` (`render() -> str`, `main()` writes the file) and the room half of `web/ear.js`.
  - RBJ biquads and `lfilter` as a direct-form-I loop.
  - Head shadow and fractional delay exactly as in `room.py`, including `round(d / C_SOUND * sr) / sr`, the linear-interpolation delay and the output length `longest + max_delay` samples.
- [ ] **Step 4: Run both tests.** Expected: PASS, with the max relative error printed per fixture.
- [ ] **Step 5: Commit** `feat(web): ear port I — constants, speaker, propagation, spherical head (parity)`.

### Task 2: Ear port II — cochlea, loudness, brainstem cues

**Files:**
- Modify: `web/ear.js`, `tests/parity/make_ear_reference.py`, `tests/parity/ear_parity.mjs`

**Interfaces:**
- Consumes: Task 1.
- Produces (`web/ear.js`):
  - `erbSpace(n=N_CH, lo=F_LO, hi=F_HI) -> Float64Array`
  - `cochlea(x, sr=EAR_SR) -> {cfs, bm: Float64Array[N_CH], hc: Float64Array[N_CH], env: Float64Array[N_CH] (10 ms frames), loud: {sone, phon, specific: Float64Array[N_CH]}}`
  - `cues(left, right, sr) -> {itdS, ildDb, prominence}`: each `Float64Array[N_CH]` over windows, with ITD NaN exactly where Python is NaN
  - `hear(left, right, sr) -> {left, right, cues, splDb: [l, r]}`
  - `listen(sources) -> hear(...renderBinaural(sources))`

- [ ] **Step 1: Extend the reference and parity checks** to cover, for each Task 1 fixture plus `tone_1k_40db` (the `test_one_sone_at_40db_1khz` tone):
  - stages `cfs`, `iso226` weights, `bm`, `hc`, `env`, `sone`, `phon`, `specific`, `itd_s` (with the NaN mask compared exactly), `ild_db`, `prominence` and `spl_db`
  - for `silence`: all ITD values NaN and phon 0
- [ ] **Step 2: Run.** Expected: FAIL on the new stages.
- [ ] **Step 3: Implement**, mirroring `cochlea.py` and `brainstem.py` line for line.
  - `butter(2, HC_LP_HZ)` coefficients: compute them in JS with the bilinear transform and prewarping, as scipy does. Add the coefficients themselves as a parity stage (`hc_ba`).
  - The gammatone cascade uses complex one-pole stages on separate real and imaginary arrays.
- [ ] **Step 4: Run.** Expected: PASS. Also print the JS time for 45 s of noise through `listen` (an informational line, not a gate).
- [ ] **Step 5: Commit** `feat(web): ear port II — cochlea, loudness, brainstem cues (parity)`.

### Task 3: L1 summary in JS (with scipy-exact `sosfiltfilt`)

**Files:**
- Modify: `web/ear.js`, `tests/parity/make_ear_reference.py`, `tests/parity/ear_parity.mjs`

**Interfaces:**
- Consumes: Task 2; `src/perception/levels.py` (`l1`, `_modulation_depth`, `L1_START_S`, `MOD_*`, `MOD_FLOOR`, `L1_NAMES`).
- Produces (`web/ear.js`):
  - `butterBandSos(order, lo, hi, fs) -> Float64Array[]`
  - `sosfiltfilt(sos, x) -> Float64Array`, matching scipy's defaults: `padtype="odd"`, `padlen = 3 * (2 * len(sos) + 1 - min((sos[:,2]==0).sum(), (sos[:,5]==0).sum()))`, initial conditions from `sosfilt_zi`
  - `l1Summary(earOut) -> Float64Array(66)`, in `L1_NAMES` order: per-ear env means over frames ≥ `round(L1_START_S / FRAME_S)`, modulation depth, phon mean and p95 (numpy's default linear percentile), then the mean of the two ears
  - `L1_NAMES` (66 strings, identical to Python's)

- [ ] **Step 1: Extend the reference and parity checks.**
  - Add the stages `mod_sos`, `sosfiltfilt` on a fixed random matrix, and `l1` (66 values) for every fixture longer than 9 s.
  - Add the fixture `excerpt_like`: 20 s of seeded pink noise with a 2 Hz amplitude modulation at 0°, 1 m, studio. This is the readout's own configuration.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS, with `l1` max relative error ≤ 1e-6.
- [ ] **Step 5: Commit** `feat(web): L1 summary with scipy-exact sosfiltfilt (parity)`.

### Task 4: Readout export extension (Python)

**Files:**
- Modify: `src/perception/export.py`, `tests/perception/test_export.py`

**Interfaces:**
- Consumes: Plan 1's `export.py`, `run.py` (`merge_ratings`, `deam_split`, `page_features`), `readout.theory_baseline`, `levels` (`L0_NAMES`, `xbar` column layout).
- Produces: new `readout.json` keys. Existing keys and values are unchanged, and `check_against_results` must still pass.
  - `xbar_train_mean`: `[340]`, the training-split mean of `xbar`. It makes contributions attributable to design columns (Task 5).
  - `design_names`: `[340]`, `"<feature>@<delay>"` in design-column order, from `meta.bands` names × `meta.delays`, matching `designRows`.
  - `theory`: `{arousal: {names: ["phon_mean","onset_rate","tempo"], mean: [3], std: [3], s_mean, slope, y_mean}, valence: {names: ["mode","key_clarity"], …}}`. These are the exact training-split constants `theory_baseline` uses, so that `y_mean + slope * (Σ z − s_mean)` reproduces its test predictions.
  - `l0_names`: `L0_NAMES` (69).
  - `theory.<rating>.heldout`: `{r2, r}` on the DEAM test split. These must equal `results.json` `models.theory.<rating>` r2 and r.

- [ ] **Step 1: Write the failing tests.**
  - `test_theory_constants_reproduce_baseline`: on the fixture, applying the exported `theory` constants to the test L0 and L1 reproduces `theory_baseline` test predictions to 1e-10.
  - `test_xbar_mean_attribution_exact`: for 5 fixture songs, the structural-pathway contribution in standardized space equals `Σ_f (xbar_f − xbar_train_mean_f) · Σ_r coef_r W[f, r] / std_r` over the structural columns, to 1e-9. Same for acoustic.
  - `test_existing_fields_unchanged`: every key the Plan-1 export wrote is byte-identical in value.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest tests/perception/test_export.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Factor the theory constants out of `readout.theory_baseline` only if its outputs stay bit-identical; otherwise compute them alongside it in `export.py`.
- [ ] **Step 4: Run**, then re-run the real export: `.venv/Scripts/python -m src.perception.export`.
  - Confirm `check_against_results` passes.
  - Confirm `readout_boot.f32` is byte-identical to the pre-change copy (save it to the scratchpad first).
- [ ] **Step 5: Commit** `feat(perception): readout.json gains theory constants, design attribution and names`.

### Task 5: `web/readout.js` — page readout, contributions, stability, reasons (end-to-end parity)

**Files:**
- Create: `web/readout.js`, `tests/parity/make_readout_reference.py`, `tests/parity/readout_parity.mjs`, `tests/web/readout_unit.mjs`

**Interfaces:**
- Consumes:
  - `ear.js` `l1Summary`, `L1_NAMES`
  - `features.js` `extract` output
  - `model.js` `designRows(feats, meta)`
  - the `readout.json` keys from Task 4
  - `readout_boot.f32` via `get()`
- Produces (`web/readout.js`):
  - `loadReadout(get, sub) -> Promise<Readout>`, which also decodes the boot array `(200, 2, nKept+1)`
  - `xbarFromDesign(rows: Float64Array[], trStart=5) -> Float64Array(340)`
  - `l0FromFeatures(feats, rawLogRms) -> Float64Array(69)`
  - `pageFeatures(l1: Float64Array(66), xbar, wRegion, R) -> Float64Array(66+2R)`, ordered as `run.page_features`
  - `predict(readout, x) -> {valence, arousal}`
  - `contributions(readout, x) -> {valence: {ear, acoustic, structural}, arousal: …}`, with `c_g = Σ_{j∈g, kept} coef_j z_j`
  - `stability(readout, x) -> {valence: {ear: {rankStable, signStable, frac}, …}, …}`. This is spec §7.3: the same rank position (largest or second-largest |c_g|) and the same sign in ≥ 90% of the 200 boot rows.
  - `topFeatures(readout, x, group, k=2) -> [{name, value, contrib}]`:
    - ear features are named from `L1_NAMES`
    - L2 pathways are attributed to design columns with `xbar_train_mean` and `W`, then summed over delays per feature name
  - `reasons(readout, x, l1) -> {rating: {text, tags: ["biology"|"data"|"theory"], stable: bool}}`. Template-filled. A group that is not stable yields the shared sentence ("carried jointly by …").
  - `theoryPredict(readout, l0, l1) -> {valence, arousal}`
  - `outOfEvidence(readout, x, config, clipSec) -> string[]` (empty means in evidence). It returns a reason for each of:
    - a config that is not `{azimuth 0, distance 1, preset studio, gain 0}` or that uses more than 1 speaker
    - any kept feature outside `[train_min, train_max]`
    - `clipSec < 9`

- [ ] **Step 1: Write the failing tests.**
  - **End-to-end parity.** `make_readout_reference.py` writes, for listeners 001 and 003 and 4 clips: two from `data/parity` genre clips (resampled in Python to both 22.05 and 44.1 kHz and stored as `.f64`), plus `excerpt_like` and a 30 s probe-style synthetic. For each clip it writes Python's L1, xbar, page features, predictions, contributions, the per-boot-row group contributions and the theory prediction.
    - `readout_parity.mjs` feeds the same arrays into `extract` → `designRows` → `xbarFromDesign` and into `listen` → `l1Summary`, then asserts every stage within TOL. Stability fractions must match exactly.
  - **Unit tests** (`tests/web/readout_unit.mjs`):
    - `readoutRefusesShortClip`: an 8 s clip makes `outOfEvidence` include the short-clip reason. `predict` stays finite (no NaN). Task 10's `analysisModel` uses this reason to suppress the dot.
    - `outOfEvidenceFlagsRange`: an L1 vector from silence triggers the range reason.
    - `sharedWhenUnstable`: a synthetic readout with sign-flipping boot rows produces the shared sentence.
    - `listenerSwitchReusesL1`: switching readout or bundle calls `pageFeatures` with the same L1 object and a new xbar, with no `listen` call (spy).
- [ ] **Step 2: Run** `.venv/Scripts/python -m tests.parity.make_readout_reference && node tests/parity/readout_parity.mjs && node tests/web/readout_unit.mjs`. Expected: FAIL.
- [ ] **Step 3: Implement.** Reason templates (exact copy, filled from the stable top group and its top features):
  - `"Predicted {high|low} {rating}, mostly from {group phrase}: {feature 1} and {feature 2}."`
  - Group phrases: ear → "the ear (loudness, modulation)" (tag biology); acoustic → "the acoustic pathway" (tag data); structural → "the structural pathway" (tag data).
  - "high" or "low" is set relative to the training mean of the rating, given by the intercept in standardized space.
  - Shared sentence: `"Predicted {high|low} {rating}; the credit is shared between {groups}."`
  - Feature labels come from a fixed map in `readout.js` (e.g. `phon_mean` → "loudness at the ear ({v} phon)", `mode` → "mode", `key_clarity` → "key clarity"). An unmapped name falls back to its raw name.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(web): page readout — prediction, contributions, stability, reasons (parity)`.

### Task 6: `web/ear-stream.js` — block DSP for live use

**Files:**
- Create: `web/ear-stream.js`, `tests/web/stream_equivalence.mjs`

**Interfaces:**
- Consumes: Tasks 1–2 (`ear.js` internals: biquad coefficients, shadow coefficients, gammatone poles; import them rather than duplicating).
- Produces:
  - `class Renderer { constructor(sr); setSources(specs); process(inputs: Float32Array[] (per source), outL, outR) }`
    - parameter changes (azimuth, distance, gain, preset) ramp linearly over `RAMP_S = 0.02` s
    - delay is read with linear interpolation from a ring buffer sized `MAX_DIST / C_SOUND + max head delay`
  - `class CochleaStream { constructor(sr); push(left: Float32Array, right: Float32Array) -> {env: Float64Array[N_CH] per ear (new 10 ms frames), phon: number[] per ear, itdS, ildDb: per channel for each completed CUE window, splDb: [l, r]} }`

- [ ] **Step 1: Write the failing tests** (`tests/web/stream_equivalence.mjs`).
  - `staticConfigEqualsOffline`: with a static configuration, `Renderer` fed the Task 1 fixtures in 128-sample blocks equals `renderBinaural` over the first `longest` samples to 1e-9. `CochleaStream` env, phon and cues equal `cochlea`/`cues` on the same signal to 1e-9.
  - `clampAndSmooth`: moving a source from 1 m to 0 m (clamped to 0.1) and to 50 m (clamped to 20) mid-stream gives finite output, and every sample-to-sample jump stays at or below the jump of a 0.02 s linear ramp between the two steady-state levels.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(web): streaming renderer and cochlea (offline-equivalent at static config)`.

### Task 7: Room scene and state (`web/room.js`)

**Files:**
- Create: `web/room.js`, `tests/web/room_state.mjs`

**Interfaces:**
- Consumes: three (import map), `ear-constants.js`.
- Produces:
  - `class RoomState`: a pure model with no three dependency.
    - Members: `speakers: [{id, x, z, preset, gainDb, sourceId}]` (max 3; `add()` returns `null` when full); `toSources(signals) -> renderBinaural specs`; `azimuthDeg(sp)`, with 0° straight ahead (−z), positive to the listener's right (+x), in degrees, wrapped to (−180, 180]; `distanceM(sp)`, clamped to [0.1, 20].
    - `snapshot()` returns a frozen deep copy. `equals(a, b)`.
  - `mountRoom(canvas, state, {onChange}) -> {setEnvelope(id, level), setEarTraces(l: Float32Array, r: Float32Array), dispose()}`. It draws:
    - a floor grid, a head with a nose marking the front, and one cube per speaker in its preset's colour
    - drag on the floor plane by raycast, and orbit controls
    - rings expanding at `C_SOUND` scaled for display (one ring per 0.25 s of envelope), with brightness given by the envelope level × 1/distance
    - a cone for horn speakers only
    - two small ear-trace polylines above the head
- [ ] **Step 1: Write the failing tests:**
  - `azimuthConvention`: a speaker at (1, 0, 0) is at +90° and one at (0, 0, −1) is at 0°.
  - `maxThreeSpeakers`.
  - `distanceClamp`.
  - `snapshotIsImmutable`.
  - `toSourcesMatchesPython`: the azimuth sign agrees with `src.ear` (Python's +90° is the right ear leading, as checked by `headItdS` sign; check `src/ear/room.py::_ear_theta`).
- [ ] **Step 2: Run** `node tests/web/room_state.mjs`. Expected: FAIL.
- [ ] **Step 3: Implement** `RoomState`, then `mountRoom`.
- [ ] **Step 4: Run.** Expected: PASS. Visual check: run `.venv/Scripts/python -m src.serve_web`, load a scratch page that mounts the room, drag a speaker and confirm the rings and cone appear.
- [ ] **Step 5: Commit** `feat(web): 3D room scene and pure room state`.

### Task 8: Tonotopic sensory layer (`web/tonotopy.js`)

**Files:**
- Create: `web/tonotopy.js`, `tests/web/tonotopy.mjs`

**Interfaces:**
- Consumes: the mesh pial coordinates (`hemiData` layout: x right, y up, z posterior), `vertex_region.u8` (Heschl's = region index 0), `N_CH`.
- Produces:
  - `hgAxis(pial: Float32Array, vertexRegion: Uint8Array, nLeft) -> {left: {idx: Uint32Array, pos: Float32Array (0..1)}, right: …}`
    - Positions are the projection on the first principal axis of each hemisphere's Heschl's vertices.
    - The axis is oriented so that 0 is anterolateral and 1 is posteromedial, giving low → high frequency (Formisano et al. 2003, *Neuron* 40:859). Tag: assumed.
  - `sensoryWeights(envL: Float64Array(N_CH), envR, axis, contraGain=CONTRA_GAIN) -> Float32Array(nVertices)`
    - Channel c drives vertices with Gaussian weight in `|pos − c/(N_CH−1)|`, σ = 0.08.
    - The left ear drives the right hemisphere with gain `contraGain` and the left hemisphere with `1 − contraGain`, and the right ear mirrors this.
  - `CONTRA_GAIN`: a constant with its citation in a comment. The implementer finds a source giving a contralateral/ipsilateral response ratio for monaural stimulation (e.g. an fMRI study of monaural sound), converts it to a gain and cites it. If no source states a magnitude, use 0.6 and label it "assumed, no fitted value" in code and on the page.

- [ ] **Step 1: Write the failing tests:**
  - `axisOrientation`, on a synthetic mesh where the anterolateral end is known.
  - `contralateralDominance`: left-ear-only input lights the right Heschl's gyrus more.
  - `lowFreqAnterolateral`: energy in channel 0 peaks at pos ≈ 0.
  - `nonHgVerticesZero`.
- [ ] **Step 2: Run** `node tests/web/tonotopy.mjs`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(web): tonotopic Heschl's gyrus sensory layer (assumed, cited)`.

### Task 9: Listen tab — audio, worker, wiring

**Files:**
- Create: `web/room-worklet.js`, `web/ear-worker.js`, `tests/web/listen_logic.mjs`
- Modify: `web/index.html`

**Interfaces:**
- Consumes: Tasks 5–8; the existing `loadAudio`, `PROBES`, search, worker plumbing (`setStimulus`, `usePrediction`), `paint` and `frameAt`.
- Produces:
  - **Tab row.** `nav.tabs[role=tablist]`, with Encoding (the existing page, unchanged and the default), Listen and Analysis. The existing CAMP/MERT/TRIBE model tabs stay inside Encoding.
  - **Audio decode.** `loadAudio` additionally keeps a 44.1 kHz mono copy (`OfflineAudioContext` at `EAR_SR`), capped at `MAX_SEC`.
  - **Worklet protocol** (`room-worklet.js`):
    - in: `{type:"sources", specs}` and `{type:"signals", id, samples}`
    - out: binaural audio to the destination, and `{type:"block", l, r}` every 1024 samples to a `MessagePort` that the main thread hands to `ear-worker.js`
  - **Ear-worker protocol** (`ear-worker.js`):
    - in: `{type:"port"}` and `{type:"offline", id, specs, signals}`
    - out: `{type:"frame", env, phon, itd, ild, spl}` at display rate, and `{type:"l1", id, l1, ms}` after the offline `listen` + `l1Summary` of the play-start configuration
  - **`playStart(state) -> {snapshot, campInput: Float32Array (22.05 kHz)}`** (pure, in `web/readout.js` or a small `web/listen.js`).
    - CAMP input is the mono mix of speaker-filtered sources before the head (spec §2).
    - When every speaker is studio, the existing 22.05 kHz decode of each source is mixed directly, so the Encoding and Listen tabs give identical predictions for the same clip.
    - Otherwise, the speaker filters run on the 44.1 kHz copies, and the mix is resampled to 22.05 kHz with `OfflineAudioContext`.
    - The CAMP prediction is computed once per play through the existing worker.
    - A later preset change sets `campStale = true`. Moves and gain changes do not.
  - **Listen panel:**
    - per speaker: source (upload / search / probe), gain and type
    - **ear readouts row**: per-ear level (dB SPL), ITD (µs; "—" for NaN), ILD (dB), a compact cochleagram per ear (N_CH × last 3 s), and loudness (phon)
    - the brain: the sensory layer (`sensoryWeights`) at display rate, under the CAMP layer at the TR rate
    - notes saying CAMP is slower because it was fitted to blood-flow signal; that location and level never reach CAMP; and the calibration constant `CAL_DB_AT_RMS_0_1` (70 dB SPL at RMS 0.1)
  - **Tag chips** `.tag[data-kind=biology|data|theory|assumed]`, in `--font-mono`, one shared CSS rule.

- [ ] **Step 1: Write the failing tests** (`tests/web/listen_logic.mjs`, testing `playStart` and the stale logic as pure functions):
  - `playStartSnapshot`: a move after play start leaves `snapshot` unchanged and sets `roomChangedSincePlay`.
  - `typeChangeMarksStale`.
  - `gainChangeNotStale`.
  - `studioCampInputIsRaw`: one studio speaker gives a CAMP input identical (===) to that source's existing 22.05 kHz decode.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** the pure logic, then the worklet, the worker and the index.html wiring.
- [ ] **Step 4: Run the tests.** Expected: PASS. Then do a browser check with `.venv/Scripts/python -m src.serve_web` (Chrome):
  - Load a probe in one speaker at 0°, 1 m and play. Confirm audio, a moving cochleagram, ITD ≈ 0 and the HG layer under the CAMP layer.
  - Drag the speaker to +90°. Confirm ITD ≈ +650 µs, the near ear louder, and the opposite hemisphere brighter.
  - Change the type. Confirm the "stale: replay to update" notice.
  - `node tests/parity/parity.mjs` and `predict.mjs 001` still pass.
- [ ] **Step 5: Commit** `feat(web): Listen tab — binaural worklet, live ear readouts, sensory layer`.

### Task 10: Analysis tab and flat map

**Files:**
- Modify: `src/export_web.py`, `tests/test_export_web.py`, `web/index.html`

**Interfaces:**
- Consumes: Task 5 `readout.js`; the Task 9 snapshot and `{type:"l1"}` message; the existing prediction for time-averaged maps; `nilearn` fsaverage6 `flat_left/right.gii.gz` (in `data/nilearn/fsaverage6/`).
- Produces:
  - `export_web.export_flat()` writes:
    - `mesh/flat.f32`: (81924 × 2) x, y; the left hemisphere is offset to the left of the right one by a fixed gap; vertices absent from the patch are NaN
    - `mesh/flat_faces.u32`: the patch's own cut faces, with right indices offset by `n_left`
    - each with its `.gz.b64.txt` twin; `mesh/meta.json` gains `flat: {n_faces}`
  - **Analysis panel** (after a Listen play stops):
    1. **First seen:** one dot on an arousal × valence plane (axes on the DEAM 1–9 scale) for the selected listener, with "held-out R² valence 0.49 · arousal 0.46 (DEAM test songs)" beside it, read from `readout.heldout`.
    2. **Reasons:** the `reasons()` sentences with their tag chips.
    3. **"Show detail"**, one click deeper:
       - contribution bars per group, marked "shared" where they are not stable
       - the theory baseline's dot, with its own held-out R²
       - the time-averaged predicted response on the 3D brain, and on the flat map in a 2D canvas, using the existing colour maps
  - **Out-of-evidence:** when `outOfEvidence` is non-empty, the dot is greyed and the reasons are listed ("the model has no evidence for …"). If the room changed during playback, the panel shows "scored at play start".
- [ ] **Step 1: Write the failing tests:**
  - `test_export_web.py::test_flat_export_shapes`: 81924 × 2 finite-or-NaN values; faces index only non-NaN vertices; left and right do not overlap in x.
  - `tests/web/readout_unit.mjs::analysisGreyedOutOfEvidence`: the view-model function `analysisModel(readout, x, l1, snapshot, clipSec)` returns `{greyed: true, notices: [...]}` for a 45° speaker.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `export_flat`, `analysisModel` in `readout.js`, and the panel.
- [ ] **Step 4: Run** the tests, then `.venv/Scripts/python -m src.export_web --sub 001`.
  - Confirm `readout.json` survives (PRESERVE) and that `export.check_against_results` still passes.
  - Browser check: play a probe at the default configuration. The dot appears with R² beside it, the reasons are tagged, the detail view opens, and the flat map renders without holes outside the medial wall.
  - Move the speaker and replay. The panel greys out with its notice.
- [ ] **Step 5: Commit** `feat(web): Analysis tab — readout dot, reasons, contributions, theory, 3D and flat maps`.

### Task 11: Page notes, CLAUDE.md and the publish file list

**Files:**
- Modify: `web/index.html` (notes footer)
- Create: `docs/publish-files.md`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - **Notes footer entries:**
    - ear model sources: Brown & Duda 1998; ISO 226:2003; Glasberg & Moore ERB; the simplified loudness, stated as not ISO 532
    - the tonotopy and contralateral assumptions, with their citations
    - the readout's evidence: DEAM, 1,185 / 558 songs, with the held-out R² and r per listener
    - the PMEmo generalisation as a data note (r per rating from `results.md`; no PMEmo audio)
    - the spatial-information caveat: CAMP has no direction or level information
  - **`docs/publish-files.md`:** the artifact files map, listing every web module and every new `.gz.b64.txt`, so Luke can republish by hand.

- [ ] **Step 1:** Write the notes, and add one check to `tests/web/readout_unit.mjs` (`notesNumbersMatchReadout`): parse the R² values printed in the notes and assert they equal `readout.json` `heldout` for all five listeners.
- [ ] **Step 2: Run** all tests:
  - `node tests/parity/parity.mjs`
  - `node tests/parity/predict.mjs 001`
  - `node tests/parity/ear_parity.mjs`
  - `node tests/parity/readout_parity.mjs`
  - `for f in tests/web/*.mjs; do node $f; done`
  - `.venv/Scripts/python -m pytest tests -q`

  Expected: all pass.
- [ ] **Step 3: Commit** `docs(web): perception notes and publish file list`. Update the local CLAUDE.md status (it is excluded from git).
