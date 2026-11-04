"""Reference outputs for the page readout (web/readout.js), end to end, for listeners 001 and 003.

Clips (each stored as the 22.05 kHz mono signal `.y22.f64` that features.js sees and the 44.1 kHz
signal `.y44.f64` that the ear sees, both float64 LE; the pair is one resampling of the other with
scipy.signal.resample_poly by a factor 2):
  jazz, metal      the data/parity genre clips (15 s, 22.05 kHz) upsampled to 44.1 kHz
  excerpt_like     the ear parity fixture (20 s seeded pink noise, 2 Hz AM) downsampled to 22.05 kHz
  probe30          a 30 s synthetic chord sequence (probe-style), upsampled to 44.1 kHz

Per clip a JSON with the Python numbers of every stage (src.perception.levels.l0 / l1 / xbar,
run.page_features, the exported coefficient convention of src/perception/export.py applied to
readout.json + readout_boot.f32, readout.theory_baseline fitted on the DEAM training split):
  l0 (69), l1 (66), xbar (340) and, per listener: x, pred, contrib, boot_contrib (200 x 2 x 3, groups in
  order ear/acoustic/structural), stability fractions, theory prediction.
Stability (matched by readout.js): main rank = position of |c_g| among the three groups (descending,
ties by group order); rankFrac = share of boot rows with the same rank, signFrac = share with the same
sign, frac = share with both.

Usage:
  python -m tests.parity.make_readout_reference      # -> data/parity/readout/
  node tests/parity/readout_parity.mjs
"""

import json

import numpy as np
from scipy.signal import resample_poly

from src import features as F
from src.deam import load_ratings
from src.perception import levels, readout
from src.perception.export import FREEZE
from src.perception.levels import L0_NAMES, L1_NAMES, l0, l1, xbar
from src.perception.run import deam_split, merge_ratings, page_features
from tests.parity.make_ear_reference import excerpt_like
from tests.parity.make_reference import synth_chords

OUT = F.DATA / "parity" / "readout"
SUBS = ["001", "003"]
RATINGS = ["valence", "arousal"]
GROUPS = ["ear", "acoustic", "structural"]


def genre(name):
    return np.fromfile(F.DATA / "parity" / f"{name}.f64", "<f8")


def clips():
    for g in ("jazz", "metal"):
        y22 = genre(g)
        yield g, y22, resample_poly(y22, 2, 1)
    y44 = excerpt_like()
    yield "excerpt_like", resample_poly(y44, 1, 2), y44
    y22 = synth_chords([(60, 64, 67), (65, 69, 72), (67, 71, 74), (60, 64, 67), (62, 65, 69)], total=30.0,
                       jitter=0.2, seed=3)
    yield "probe30", y22, resample_poly(y22, 2, 1)


def sgn(v):
    return np.sign(v)


def group_slices(R):
    return {"ear": slice(0, 66), "acoustic": slice(66, 66 + R), "structural": slice(66 + R, 66 + 2 * R)}


def group_contrib(coef_full, z_full, R):
    """coef_full, z_full over the kept columns scattered back to the full width (dropped = 0)."""
    return np.array([float(coef_full[s] @ z_full[s]) for s in group_slices(R).values()])


def listener_reference(sub, l1v, xb, l0v, theory_tr):
    doc = json.loads((levels.WEB / f"sub-{sub}" / "readout.json").read_text())
    bundle = levels.load_bundle(sub)
    R = bundle["W_region"].shape[1]
    x = page_features(l1v[None], xb[None], bundle)[0]
    keep = np.array(doc["keep"])
    nk = len(keep)
    z = np.zeros(len(x))
    z[keep] = (x[keep] - np.array(doc["scaler_mean"])) / np.array(doc["scaler_std"])
    boot = np.fromfile(levels.WEB / f"sub-{sub}" / "readout_boot.f32", "<f4").reshape(doc["n_boot"], 2, nk + 1)
    res = dict(R=R, x=x.tolist(), pred={}, contrib={}, stability={}, theory={})
    bc = np.zeros((doc["n_boot"], 2, 3))
    for r, rating in enumerate(RATINGS):
        c = np.zeros(len(x))
        c[keep] = doc["coef"][rating]
        res["pred"][rating] = float(c @ z + doc["intercept"][rating])
        main = group_contrib(c, z, R)
        res["contrib"][rating] = dict(zip(GROUPS, main.tolist()))
        for b in range(doc["n_boot"]):
            cb = np.zeros(len(x))
            cb[keep] = boot[b, r, :-1].astype(float)
            bc[b, r] = group_contrib(cb, z, R)
        rank = lambda v: np.argsort(np.argsort(-np.abs(v), kind="stable"), kind="stable")
        rm = rank(main)
        rb = np.array([rank(v) for v in bc[:, r]])
        same_rank = rb == rm
        same_sign = sgn(bc[:, r]) == sgn(main)
        res["stability"][rating] = {
            g: dict(rankFrac=float(same_rank[:, i].mean()), signFrac=float(same_sign[:, i].mean()),
                    frac=float((same_rank[:, i] & same_sign[:, i]).mean()), rank=int(rm[i]))
            for i, g in enumerate(GROUPS)}
    res["boot_contrib"] = bc.tolist()
    th = readout.theory_baseline(*theory_tr[:2], l0v[None], l1v[None], theory_tr[2])
    res["theory"] = {k: float(v[0]) for k, v in th.items()}
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # theory baseline: fitted on the DEAM training split exactly as export.theory_export does
    z = np.load(levels.OUT / "levels.npz")
    merged = merge_ratings(z["song_id"].astype(int), load_ratings(FREEZE))
    tr, _ = deam_split(z["group"].astype(str), merged["rated"])
    theory_tr = (z["L0"].astype(float)[tr], z["L1"].astype(float)[tr], {k: merged[k][tr] for k in RATINGS})
    stats = levels._stats_001()
    manifest = []
    for name, y22, y44 in clips():
        y22.astype("<f8").tofile(OUT / f"{name}.y22.f64")
        y44.astype("<f8").tofile(OUT / f"{name}.y44.f64")
        l0v, l1v, xb = l0(y22), l1(y44), xbar(y22, stats)
        doc = dict(name=name, clip_sec=len(y22) / F.SR, l0=l0v.tolist(), l1=l1v.tolist(), xbar=xb.tolist(),
                   listeners={s: listener_reference(s, l1v, xb, l0v, theory_tr) for s in SUBS})
        (OUT / f"{name}.json").write_text(json.dumps(doc, allow_nan=False))
        manifest.append(dict(name=name, n22=len(y22), n44=len(y44)))
        print(f"{name:14s} {len(y22) / F.SR:5.1f} s", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(clips=manifest, subs=SUBS, l1_names=L1_NAMES,
                                                       l0_names=L0_NAMES), indent=1))


if __name__ == "__main__":
    main()
