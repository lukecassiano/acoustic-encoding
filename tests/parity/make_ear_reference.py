"""Reference outputs for the browser port of the ear (web/ear.js, from src/ear/room.py, cochlea.py, brainstem.py).

Two fixture kinds, both stored as float64 LE .f64 files plus a JSON per fixture:

  render_binaural  sources (signals inline as .f64) -> expected left/right ear signals
  hear             left/right ear signals given directly (no room)

Every fixture's left/right ear signals are then run through hear(), and each stage is stored:
per ear bm, hc (N_CH, n), env, specific (N_CH, n_frames), sone, phon (n_frames,); binaural itd_s
(NaN where Python is NaN), ild_db, prominence (N_CH, n_win); spl_db in the JSON. Shared stages:
cfs, iso226 power weights, hc_ba (butter(2, HC_LP_HZ) at EAR_SR) and head_itd_s at a few azimuths.

Usage:
  python -m tests.parity.make_ear_reference      # -> data/parity/ear/  (~0.4 GB, gitignored)
  node tests/parity/ear_parity.mjs
"""

import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.perception.levels import MOD_HI_HZ, MOD_LO_HZ, MOD_ORDER, l1
from src.ear.brainstem import hear
from src.ear.cochlea import erb_space, iso226_contour
from src.ear.constants import CAL_DB_AT_RMS_0_1, EAR_SR, FRAME_S, HC_LP_HZ, ISO226_PHON_REF
from src.ear.room import Source, head_itd_s, render_binaural

OUT = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "parity" / "ear"
HEAD_ITD_AZIMUTHS = [0.0, 45.0, 90.0, 135.0, 180.0, -90.0]


def noise(seed, n=EAR_SR, rms=0.1):
    x = np.random.default_rng(seed).standard_normal(n)
    return x * rms / np.sqrt(np.mean(x ** 2))


def tone(f, n=EAR_SR, amp=0.2):
    return amp * np.sin(2 * np.pi * f * np.arange(n) / EAR_SR)


def tone_db(f, db, dur=1.0):
    """tests/ear/conftest.py tone(): sine at level db (70 dB <-> RMS 0.1)."""
    t = np.arange(int(dur * EAR_SR)) / EAR_SR
    return np.sqrt(2) * 0.1 * 10 ** ((db - CAL_DB_AT_RMS_0_1) / 20) * np.sin(2 * np.pi * f * t)


def excerpt_like(seed=7, dur=20.0, rms=0.1, am_hz=2.0, depth=0.5):
    """The readout's own configuration: seeded pink noise (1/f power) with a 2 Hz amplitude modulation."""
    n = int(dur * EAR_SR)
    spec = np.fft.rfft(np.random.default_rng(seed).standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / EAR_SR)
    f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), n)
    x *= 1 + depth * np.sin(2 * np.pi * am_hz * np.arange(n) / EAR_SR)
    return x * rms / np.sqrt(np.mean(x ** 2))


LITE = {"excerpt_like"}  # long fixtures: only the ear signals, env, phon and l1 are stored (bm/hc would be ~1 GB)


def fixtures():
    yield "noise_front", [Source(noise(1), 0.0, 1.0, "studio")]
    yield "tone_left", [Source(tone(500), -90.0, 2.0, "laptop", -6.0)]
    yield "horn_offaxis", [Source(noise(2), 45.0, 1.5, "horn")]
    yield "two_sources", [Source(noise(3), 30.0, 1.0, "studio"),
                          Source(tone(180, n=EAR_SR // 2), -60.0, 3.0, "subwoofer")]
    yield "silence", [Source(np.zeros(EAR_SR), 20.0, 1.0, "studio")]
    yield "rear_close", [Source(noise(4), 170.0, 0.05, "studio")]  # rear azimuth wrap + MIN_DIST clamp
    t = tone_db(1000, 40)  # test_one_sone_at_40db_1khz
    yield "tone_1k_40db", (t, t.copy())
    # 0.2 s of exact silence then noise: early windows NaN in every channel, later ones not (mixed NaN mask)
    burst = np.concatenate([np.zeros(EAR_SR // 5), noise(5, n=EAR_SR * 3 // 10)])
    yield "gap_burst", (burst, 0.5 * np.concatenate([np.zeros(10), burst[:-10]]))
    yield "excerpt_like", [Source(excerpt_like(), 0.0, 1.0, "studio")]


def save(name, a):
    np.ascontiguousarray(a, "<f8").tofile(OUT / name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, spec in fixtures():
        meta = {}
        if isinstance(spec, tuple):
            kind, (L, R) = "hear", spec
        else:
            kind, L, R = "render_binaural", *render_binaural(spec)
            meta["sources"] = []
            for i, s in enumerate(spec):
                save(f"{name}.src{i}.f64", s.signal)
                meta["sources"].append({"azimuth_deg": s.azimuth_deg, "distance_m": s.distance_m,
                                        "preset": s.preset, "gain_db": s.gain_db, "n": len(s.signal)})
        save(f"{name}.left.f64", L)
        save(f"{name}.right.f64", R)

        lite = name in LITE
        out = hear(L, R)
        for ear, co in (("left", out.left), ("right", out.right)):
            for stage in ("env",) if lite else ("bm", "hc", "env"):
                save(f"{name}.{ear}.{stage}.f64", getattr(co, stage))
            for stage in ("phon",) if lite else ("sone", "phon", "specific"):
                save(f"{name}.{ear}.{stage}.f64", co.loud[stage])
        if not lite:
            for stage in ("itd_s", "ild_db", "prominence"):
                save(f"{name}.{stage}.f64", out.cues[stage])
        n_frames = out.left.env.shape[1]
        n_win = out.cues["itd_s"].shape[1]
        meta.update(n_out=len(L), n_frames=n_frames, n_win=n_win, spl_db=list(out.spl_db), lite=lite)
        if len(L) / EAR_SR > 9.0:  # L1 summary (66 values) of the same render, as the readout computes it
            save(f"{name}.l1.f64", l1(spec[0].signal))  # CONFIG = 0 deg, 1 m, studio: the fixture's own
        with open(OUT / f"{name}.json", "w") as f:
            json.dump(meta, f)
        manifest.append({"name": name, "kind": kind, "n": len(L)})
        print(f"{name:14s} {kind:15s} n {len(L)}  frames {n_frames}  windows {n_win}  "
              f"itd NaN {int(np.isnan(out.cues['itd_s']).sum())}")

    cfs = erb_space()
    save("cfs.f64", cfs)
    save("iso226_w.f64", 10 ** (-(iso226_contour(ISO226_PHON_REF, cfs) - ISO226_PHON_REF) / 10))
    b, a = butter(2, HC_LP_HZ / (EAR_SR / 2))
    sos = butter(MOD_ORDER, [MOD_LO_HZ, MOD_HI_HZ], btype="band", fs=1 / FRAME_S, output="sos")
    rng = np.random.default_rng(11)
    mat = rng.standard_normal((4, 800)).cumsum(axis=1) + 3.0  # drifting, non-zero start: exercises odd padding and zi
    save("sosfiltfilt.in.f64", mat)
    save("sosfiltfilt.out.f64", sosfiltfilt(sos, mat, axis=1))
    shared = {"mod_sos": sos.tolist(), "sosfiltfilt_shape": list(mat.shape), "hc_ba": {"sr": EAR_SR, "b": b.tolist(), "a": a.tolist()},
              "head_itd": [{"azimuth_deg": az, "itd_s": head_itd_s(az)} for az in HEAD_ITD_AZIMUTHS]}
    with open(OUT / "shared.json", "w") as f:
        json.dump(shared, f, indent=1)
    with open(OUT / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
