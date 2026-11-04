// Pure RoomState tests: node tests/web/room_state.mjs
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { RoomState } from "../../web/room.js";

const tests = {
  azimuthConvention() {
    const r = new RoomState();
    const right = r.add({ x: 1, z: 0 }), front = r.add({ x: 0, z: -1 });
    const left = r.add({ x: -1, z: 0 });
    assert.equal(r.azimuthDeg(right), 90);
    assert.equal(r.azimuthDeg(front), 0);
    assert.equal(r.azimuthDeg(left), -90);
    const back = new RoomState().add({ x: 0, z: 1 });
    assert.equal(Math.abs(new RoomState().azimuthDeg({ x: 0, z: 1 })), 180);
    assert.equal(new RoomState().azimuthDeg({ x: 0, z: 1 }), 180); // (-180, 180]
    assert.ok(back);
  },
  maxThreeSpeakers() {
    const r = new RoomState();
    for (let i = 0; i < 3; i++) assert.ok(r.add({ x: i, z: -1 }));
    assert.equal(r.add({ x: 5, z: 5 }), null);
    assert.equal(r.speakers.length, 3);
    assert.equal(new Set(r.speakers.map((s) => s.id)).size, 3);
  },
  distanceClamp() {
    const r = new RoomState();
    assert.equal(r.distanceM({ x: 0, z: 0 }), 0.1);
    assert.equal(r.distanceM({ x: 100, z: 0 }), 20);
    assert.ok(Math.abs(r.distanceM({ x: 3, z: -4 }) - 5) < 1e-12);
  },
  snapshotIsImmutable() {
    const r = new RoomState();
    r.add({ x: 1, z: -1, preset: "horn" });
    const a = r.snapshot();
    assert.ok(Object.isFrozen(a) && Object.isFrozen(a.speakers) && Object.isFrozen(a.speakers[0]));
    assert.throws(() => { "use strict"; a.speakers[0].x = 9; });
    r.speakers[0].x = 2;
    assert.equal(a.speakers[0].x, 1);
    assert.equal(RoomState.equals(a, a), true);
    assert.equal(RoomState.equals(a, r.snapshot()), false);
    assert.equal(RoomState.equals(a, JSON.parse(JSON.stringify(a))), true);
  },
  moveClampsThroughTheModel() {
    const r = new RoomState();
    const sp = r.add({ x: 0, z: -1 });
    assert.equal(r.move(sp.id, 3, -4), sp);
    assert.equal(sp.x, 3); assert.equal(sp.z, -4);
    r.move(sp.id, 30, -40);                                  // 50 m -> clamped to MAX_DIST along the same ray
    assert.ok(Math.abs(Math.hypot(sp.x, sp.z) - 20) < 1e-12 && Math.abs(sp.x / sp.z - 30 / -40) < 1e-12);
    r.move(sp.id, 0.03, 0.04);                               // 5 cm -> MIN_DIST
    assert.ok(Math.abs(Math.hypot(sp.x, sp.z) - 0.1) < 1e-12 && sp.x > 0 && sp.z > 0);
    r.move(sp.id, 0, 0);                                     // no direction: straight ahead at MIN_DIST
    assert.equal(sp.x, 0); assert.equal(sp.z, -0.1);
    assert.equal(r.move(999, 1, 1), null);
    assert.throws(() => r.move(sp.id, NaN, 1));
    // the stored position is the clamped one, so distanceM never has to clamp for a moved speaker
    assert.equal(r.distanceM(sp), Math.hypot(sp.x, sp.z));
  },
  toSourcesMatchesPython() {
    // Python azimuth: +90 is the LEFT ear leading (head_itd_s(+90) > 0, _ear_theta(left axis=+90)).
    // The room's +x (listener's right, +90 in azimuthDeg) must therefore map to Python -90.
    const r = new RoomState();
    const sp = r.add({ x: 2, z: 0, preset: "horn", gainDb: -3, sourceId: "a" });
    const sig = new Float64Array(4);
    const [s] = r.toSources({ a: sig });
    assert.equal(s.azimuthDeg, -90);
    assert.equal(s.distanceM, 2);
    assert.equal(s.preset, "horn");
    assert.equal(s.gainDb, -3);
    assert.equal(s.signal, sig);
    const py = spawnSync(".venv/Scripts/python", ["-c",
      "from src.ear.room import head_itd_s; print(head_itd_s(%d))".replace("%d", s.azimuthDeg)], { encoding: "utf8" });
    if (py.status === 0) assert.ok(parseFloat(py.stdout) < 0, "right speaker must lead at the right ear (itd<0)");
    else console.log("  (python unavailable; sign pinned from room.py source only)");
    // front speaker: no sign flip, no -0
    const f = new RoomState(); const q = f.add({ x: 0, z: -1, sourceId: "a" });
    assert.ok(Object.is(f.toSources({ a: sig })[0].azimuthDeg, 0));
    assert.ok(q);
  },
};

let fail = 0;
for (const [name, fn] of Object.entries(tests)) {
  try { fn(); console.log("ok   " + name); } catch (e) { fail++; console.log("FAIL " + name + "\n" + e.stack); }
}
process.exit(fail ? 1 : 0);
