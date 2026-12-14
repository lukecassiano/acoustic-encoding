// Listen-tab room: pure RoomState (Node-testable) + a three.js scene (mountRoom).
// Azimuth convention here: 0 deg = straight ahead (-z), positive = listener's right (+x).
// src/ear/room.py uses the opposite sign (+90 = left ear leading, head_itd_s(+90) > 0),
// so toSources() negates the azimuth.
import { C_SOUND, MIN_DIST, MAX_DIST, PRESETS } from "./ear-constants.js";

export const MAX_SPEAKERS = 3;
export const PRESET_COLORS = { studio: 0xD2466A, laptop: 0x4C61B5, subwoofer: 0x8E7BD8, horn: 0xC9902E };
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const freeze = (o) => Object.freeze(o);

export class RoomState {
  constructor() { this.speakers = []; this._next = 1; }

  add({ x = 0, z = -1, preset = "studio", gainDb = 0, sourceId = null } = {}) {
    if (this.speakers.length >= MAX_SPEAKERS) return null;
    if (!(preset in PRESETS)) throw new Error("unknown preset " + preset);
    const sp = { id: this._next++, x, z, preset, gainDb, sourceId };
    this.speakers.push(sp);
    return sp;
  }

  remove(id) { this.speakers = this.speakers.filter((s) => s.id !== id); }

  // Move a speaker on the floor plane; the distance from the head is clamped to [MIN_DIST, MAX_DIST]
  // along the same ray (no direction at the origin: straight ahead). Returns the speaker, or null.
  move(id, x, z) {
    if (!Number.isFinite(x) || !Number.isFinite(z)) throw new Error("RoomState.move: non-finite position");
    const sp = this.speakers.find((s) => s.id === id);
    if (!sp) return null;
    const d = Math.hypot(x, z);
    if (d === 0) { sp.x = 0; sp.z = -MIN_DIST; return sp; }
    const k = d < MIN_DIST ? MIN_DIST / d : d > MAX_DIST ? MAX_DIST / d : 1;
    sp.x = x * k; sp.z = z * k;
    return sp;
  }

  azimuthDeg(sp) {
    let a = Math.atan2(sp.x, -sp.z) * 180 / Math.PI;   // 0 ahead, +90 at +x
    if (a <= -180) a += 360;
    return a === 0 ? 0 : a;                              // no -0
  }

  distanceM(sp) { return clamp(Math.hypot(sp.x, sp.z), MIN_DIST, MAX_DIST); }

  // signals: {sourceId: Float64Array}. Speakers without a signal are skipped.
  toSources(signals) {
    const out = [];
    for (const sp of this.speakers) {
      const signal = signals[sp.sourceId];
      if (!signal) continue;
      let py = -this.azimuthDeg(sp);                     // Python: +90 = left
      if (py <= -180) py += 360;
      out.push({ signal, azimuthDeg: py === 0 ? 0 : py, distanceM: this.distanceM(sp),
                 preset: sp.preset, gainDb: sp.gainDb });
    }
    return out;
  }

  snapshot() {
    return freeze({ speakers: freeze(this.speakers.map((s) => freeze({ ...s }))) });
  }

  static equals(a, b) { return JSON.stringify(a.speakers) === JSON.stringify(b.speakers); }
  equals(a, b) { return RoomState.equals(a, b); }
}

// ------------------------------------------------------------------ scene

const RING_PERIOD_S = 0.25;      // one ring per 0.25 s of envelope
const DISPLAY_SLOW = 1 / 60;     // C_SOUND scaled for display: ~5.7 m/s on screen
const RING_MAX_R = 14;
const TRACE_N = 160;

export async function mountRoom(canvas, state, { onChange = () => {} } = {}) {
  const THREE = await import("three");
  const { OrbitControls } = await import("three/addons/controls/OrbitControls.js");

  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue("--ink").trim() || "#221D18";
  const rule = css.getPropertyValue("--rule").trim() || "#DDD3C3";
  const ink3 = css.getPropertyValue("--ink-3").trim() || "#8C8376";

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  camera.position.set(0, 7, 9);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true; controls.enablePan = false;
  controls.maxPolarAngle = Math.PI / 2 - 0.05; controls.minDistance = 3; controls.maxDistance = 30;
  controls.target.set(0, 0.5, -1);
  scene.add(new THREE.HemisphereLight(0xfffaf2, 0x6f665c, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.2); key.position.set(3, 8, 4); scene.add(key);

  const grid = new THREE.GridHelper(40, 40, new THREE.Color(ink3), new THREE.Color(rule));
  grid.material.transparent = true; grid.material.opacity = 0.7;
  scene.add(grid);

  // head: sphere with a nose cone toward -z
  const head = new THREE.Group();
  head.add(new THREE.Mesh(new THREE.SphereGeometry(0.18, 24, 16), new THREE.MeshStandardMaterial({ color: new THREE.Color(ink), roughness: 0.7 })));
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.12, 12), new THREE.MeshStandardMaterial({ color: 0xD2466A }));
  nose.rotation.x = -Math.PI / 2; nose.position.set(0, 0, -0.22);
  head.add(nose);
  head.position.y = 0.3;
  scene.add(head);

  // ear traces above the head (left at -x, right at +x)
  function makeTrace(x) {
    const pos = new Float32Array(TRACE_N * 3);
    for (let i = 0; i < TRACE_N; i++) pos[i * 3] = -0.2 + 0.4 * i / (TRACE_N - 1);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const line = new THREE.Line(g, new THREE.LineBasicMaterial({ color: new THREE.Color(ink) }));
    line.position.set(x, 0.45, 0); line.frustumCulled = false;
    head.add(line);
    return { pos, g };
  }
  const traceL = makeTrace(-0.25), traceR = makeTrace(0.25);
  function setEarTraces(l, r) {
    for (const [t, a] of [[traceL, l], [traceR, r]]) {
      if (!a || !a.length) continue;
      for (let i = 0; i < TRACE_N; i++) {
        const j = Math.min(a.length - 1, Math.floor(i * a.length / TRACE_N));
        t.pos[i * 3 + 1] = clamp(a[j], -1, 1) * 0.12;
      }
      t.g.attributes.position.needsUpdate = true;
    }
  }

  // speakers
  const views = new Map();   // id -> {group, mesh, cone, level, acc, rings[]}
  const pending = new Map();
  const coneGeo = new THREE.ConeGeometry(1, 1, 24, 1, true);
  const shared = new Set([coneGeo]);   // geometries owned by the scene, disposed once in dispose()
  // dispose a speaker's (or any object's) own geometries and materials; shared geometries are kept
  function disposeTree(obj) {
    obj.traverse((o) => {
      if (o.geometry && !shared.has(o.geometry)) o.geometry.dispose();
      if (o.material) [].concat(o.material).forEach((m) => m.dispose());
    });
  }
  function ensureView(sp) {
    let v = views.get(sp.id);
    if (v && v.preset === sp.preset) return v;
    if (v) { scene.remove(v.group); disposeTree(v.group); }
    const color = PRESET_COLORS[sp.preset] ?? 0x888888;
    const group = new THREE.Group();
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.5, 0.4), new THREE.MeshStandardMaterial({ color, roughness: 0.55 }));
    mesh.position.y = 0.25; mesh.userData.speakerId = sp.id;
    group.add(mesh);
    let cone = null;
    if (sp.preset === "horn") {
      // directivity g(phi)=(1-b)+b cos(phi): the forward lobe, half-angle ~50 deg, apex at the speaker
      cone = new THREE.Mesh(coneGeo, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
      group.add(cone);
    }
    scene.add(group);
    v = { group, mesh, cone, preset: sp.preset, color, level: v?.level ?? 0, acc: v?.acc ?? 0, rings: v?.rings ?? [] };
    views.set(sp.id, v);
    return v;
  }

  const ringGeo = new THREE.RingGeometry(0.985, 1, 96);
  ringGeo.rotateX(-Math.PI / 2);
  shared.add(ringGeo);
  function spawnRing(sp, v) {
    const mat = new THREE.MeshBasicMaterial({ color: v.color, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false });
    const mesh = new THREE.Mesh(ringGeo, mat);
    mesh.position.set(sp.x, 0.02, sp.z);
    scene.add(mesh);
    v.rings.push({ mesh, r: 0.2, amp: v.level / Math.max(1, state.distanceM(sp)) });
  }

  function setEnvelope(id, level) {
    const v = views.get(id);
    if (v) v.level = clamp(level, 0, 1); else pending.set(id, clamp(level, 0, 1));
  }

  // drag on the floor plane
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const floor = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  let dragging = null;
  function setRay(e) {
    const b = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
  }
  const hitP = new THREE.Vector3();
  const onDown = (e) => {
    setRay(e);
    const hit = ray.intersectObjects([...views.values()].map((v) => v.mesh))[0];
    if (hit) { dragging = hit.object.userData.speakerId; controls.enabled = false; canvas.setPointerCapture(e.pointerId); }
  };
  const onMove = (e) => {
    if (dragging == null) return;
    setRay(e);
    if (!ray.ray.intersectPlane(floor, hitP)) return;
    if (state.move(dragging, hitP.x, hitP.z)) onChange(state.snapshot());   // the model clamps the distance
  };
  const endDrag = () => { dragging = null; controls.enabled = true; };
  const listeners = [["pointerdown", onDown], ["pointermove", onMove], ["pointerup", endDrag], ["pointercancel", endDrag]];
  for (const [t, f] of listeners) canvas.addEventListener(t, f);

  function resize() {
    const w = canvas.clientWidth || 640, h = canvas.clientHeight || 360;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(resize); ro.observe(canvas); resize();

  let raf = 0, last = performance.now(), alive = true;
  const up = new THREE.Vector3(0, 1, 0);
  function frame(now) {
    if (!alive) return;
    raf = requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    for (const sp of state.speakers) {
      const v = ensureView(sp);
      if (pending.has(sp.id)) { v.level = pending.get(sp.id); pending.delete(sp.id); }
      v.group.position.set(sp.x, 0, sp.z);
      v.mesh.lookAt(0, 0.25, 0);
      if (v.cone) {                      // horn: cone opens toward the head from the speaker
        const dist = state.distanceM(sp), len = Math.min(dist, 3);
        const dir = new THREE.Vector3(-sp.x, 0, -sp.z).normalize();
        const w = len * Math.tan(0.87);
        v.cone.scale.set(w, len, w);
        v.cone.position.copy(dir).multiplyScalar(len / 2).setY(0.25);
        v.cone.quaternion.setFromUnitVectors(up, dir.clone().negate());   // ConeGeometry apex is +y
      }
      v.acc += dt;
      if (v.level > 0.02) { if (v.acc >= RING_PERIOD_S) { v.acc = 0; spawnRing(sp, v); } }
      else v.acc = RING_PERIOD_S;
    }
    for (const [id, v] of views) {
      if (!state.speakers.some((s) => s.id === id)) {
        scene.remove(v.group); disposeTree(v.group);
        v.rings.forEach((r) => { scene.remove(r.mesh); r.mesh.material.dispose(); });
        views.delete(id); continue;
      }
      for (let i = v.rings.length - 1; i >= 0; i--) {
        const r = v.rings[i];
        r.r += C_SOUND * DISPLAY_SLOW * dt;
        r.mesh.scale.set(r.r, 1, r.r);
        r.mesh.material.opacity = 0.55 * clamp(r.amp, 0, 1) * (1 - r.r / RING_MAX_R);
        if (r.r >= RING_MAX_R) { scene.remove(r.mesh); r.mesh.material.dispose(); v.rings.splice(i, 1); }
      }
    }
    controls.update();
    renderer.render(scene, camera);
  }
  raf = requestAnimationFrame(frame);

  function dispose() {
    alive = false; cancelAnimationFrame(raf); ro.disconnect(); controls.dispose();
    for (const [t, f] of listeners) canvas.removeEventListener(t, f);
    disposeTree(scene);                     // speakers, rings, head, traces, grid: own geometries and materials
    for (const g of shared) g.dispose();
    views.clear(); pending.clear();
    renderer.dispose();
  }
  // Hidden (another tab open): stop rendering; resume() picks up where it left off.
  let paused = false;
  function pause() { if (!paused) { paused = true; cancelAnimationFrame(raf); } }
  function resume() {
    if (!paused || !alive) return;
    paused = false; last = performance.now(); raf = requestAnimationFrame(frame);
  }
  return { setEnvelope, setEarTraces, pause, resume, dispose };
}
