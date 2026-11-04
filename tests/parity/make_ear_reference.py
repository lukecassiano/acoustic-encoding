"""Reference outputs for the browser port of the ear's room stage (web/ear.js, from src/ear/room.py).

Each fixture is a render_binaural() call; the JSON holds its sources (signals are stored inline
as float64 .f64 files) and the expected left/right arrays are float64 LE .f64 files.

Usage:
  python -m tests.parity.make_ear_reference      # -> data/parity/ear/
  node tests/parity/ear_parity.mjs
"""

import json

import numpy as np

from src.ear.constants import EAR_SR
from src.ear.room import Source, render_binaural

OUT = __import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "parity" / "ear"


def noise(seed, n=EAR_SR, rms=0.1):
    x = np.random.default_rng(seed).standard_normal(n)
    return x * rms / np.sqrt(np.mean(x ** 2))


def tone(f, n=EAR_SR, amp=0.2):
    return amp * np.sin(2 * np.pi * f * np.arange(n) / EAR_SR)


def fixtures():
    yield "noise_front", [Source(noise(1), 0.0, 1.0, "studio")]
    yield "tone_left", [Source(tone(500), -90.0, 2.0, "laptop", -6.0)]
    yield "horn_offaxis", [Source(noise(2), 45.0, 1.5, "horn")]
    yield "two_sources", [Source(noise(3), 30.0, 1.0, "studio"),
                          Source(tone(180, n=EAR_SR // 2), -60.0, 3.0, "subwoofer")]
    yield "silence", [Source(np.zeros(EAR_SR), 20.0, 1.0, "studio")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, sources in fixtures():
        L, R = render_binaural(sources)
        meta = []
        for i, s in enumerate(sources):
            s.signal.astype("<f8").tofile(OUT / f"{name}.src{i}.f64")
            meta.append({"azimuth_deg": s.azimuth_deg, "distance_m": s.distance_m, "preset": s.preset,
                         "gain_db": s.gain_db, "n": len(s.signal)})
        L.astype("<f8").tofile(OUT / f"{name}.left.f64")
        R.astype("<f8").tofile(OUT / f"{name}.right.f64")
        with open(OUT / f"{name}.json", "w") as f:
            json.dump({"sources": meta, "n_out": len(L)}, f)
        manifest.append({"name": name, "kind": "render_binaural", "n": len(L)})
        print(f"{name:14s} {len(sources)} source(s)  n_out {len(L)}")
    with open(OUT / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)


if __name__ == "__main__":
    main()
