"""CAMP's 68 hand-built features against MERT, a learned music representation.

Rules fixed in advance: docs/mert-test-plan.md. Everything but the features is CAMP's:
clips, delays, standardization, clip-boundary nuisance, penalties, cross-validation. The five
listeners heard the clips in one order, so their voxels are fitted together, each voxel with its
own penalty.

Writes data/derivatives/mert/
  scores.npz      per voxel: listener, region, ceiling, CV score and held-out R2 and r of every model
  comparison.csv  mean held-out R2, model minus model, per listener and averaged, 95% clip intervals
  layers.csv      mean held-out R2 and CV score of every MERT layer, per listener and region

Usage (after src.mert_features):
  python -m src.mert_benchmark
"""

import time

import numpy as np
import pandas as pd

from . import encoding as E
from . import feature_split as S
from . import features as F
from .validate import paths

OUT = F.DATA / "derivatives" / "mert"
CEILING = 0.3
AUDITORY = S.REGIONS["Heschl's"] + S.REGIONS["all non-primary"]
REGIONS = {"auditory cortex": AUDITORY, "Heschl's": S.REGIONS["Heschl's"], "STG": S.REGIONS["STG"]}
N_LAYERS = 13


def mert_cache(cache, shuffle=False):
    """CAMP's clip cache with MERT layers in place of its bands: {"layer/clip_id": (10, 768)}."""
    z = np.load(F.CACHE / "mert.npz")
    ids, x = list(z["clip_id"]), z["x"].astype(np.float32)
    if shuffle:
        x = x[np.random.default_rng(0).permutation(len(x))]
    return {f"{k}/{c}": x[i, k] for i, c in enumerate(ids) for k in range(N_LAYERS)}


def design(cache, bands):
    """E.build_design for any bands, not only CAMP's two."""
    saved, F.BANDS = F.BANDS, list(bands)
    try:
        return E.build_design("001", cache)[:3]
    finally:
        F.BANDS = saved


def responses():
    """All listeners' auditory voxels side by side: training, test (clip order of S.SUBS[0]), table."""
    Ytr, Yte, info = [], [], []
    order = E.test_blocks("001")[0]
    for sub in S.SUBS:
        assert E.test_blocks(sub)[0] == order
        d, out = paths(sub)
        z = np.load(out / "stage2.npz")
        labels = S.region_labels(pd.read_csv(d / "voxels.csv"))
        v = np.flatnonzero(np.isin(labels, AUDITORY) & (np.nan_to_num(z["ceiling"]) > CEILING))
        N_train, N_test = E.nuisance_design(sub)
        beta = np.load(out / "nuisance_beta.npy")[:, v]
        Ytr.append(np.load(d / "Resp_Training.npy", mmap_mode="r")[:, v].astype(np.float32) - N_train @ beta)
        Yte.append(np.load(d / "Resp_Test_Mean.npy", mmap_mode="r")[:, v].astype(np.float32) - N_test @ beta)
        info.append(pd.DataFrame(dict(sub=sub, voxel=v, region=labels[v], ceiling=z["ceiling"][v],
                                      stored_acoustic=z["r2_acoustic"][v], stored_joint=z["r2_joint"][v])))
    return np.hstack(Ytr), np.hstack(Yte), pd.concat(info, ignore_index=True)


def camp_prediction(cache, info):
    """The joint model already reported, from its stored weights."""
    X = np.hstack([x for x in E.build_design("001", cache)[1].values()])
    return np.hstack([X @ np.load(paths(s)[1] / "weights_joint.npy", mmap_mode="r")[:, i.voxel.values]
                      for s, i in info.groupby("sub", sort=False)])


def sse(Y, pred):
    """Squared error and total, summed within each of the 60 clips."""
    by_clip = lambda a: a.reshape(60, -1, a.shape[1]).sum(1)
    return by_clip((Y - pred) ** 2), by_clip((Y - Y.mean(0)) ** 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, draws, t0 = dict(np.load(F.CACHE / "clips.npz")), S.clip_draws(), time.time()
    Ytr, Yte, info = responses()
    print(f"{len(info)} voxels with ceiling > {CEILING}", flush=True)
    r2, r, cv, err = {}, {}, {}, {}

    def record(name, pred, score=None):
        r[name], r2[name] = E.score(Yte, pred)
        err[name], cv[name] = sse(Yte, pred)[0], score
        print(f"{name:18s} R2 {r2[name].mean():.4f}  r {r[name].mean():.3f}"
              + ("" if score is None else f"  CV {score.mean():.4f}") + f"  [{(time.time() - t0) / 60:.1f} min]", flush=True)

    record("CAMP", camp_prediction(cache, info))
    print(f"  stored joint R2 reproduced within {np.abs(r2['CAMP'] - info.stored_joint).max():.1e}", flush=True)
    Xtr, Xte, folds = design(cache, F.FEATURE_NAMES)
    model, pred = E.fit(Xtr, Ytr, Xte, folds, ("acoustic",))
    record("acoustic refit", pred, np.asarray(model.cv_scores_).reshape(-1))
    print(f"  stored acoustic R2 reproduced within {np.abs(r2['acoustic refit'] - info.stored_acoustic).max():.1e}", flush=True)

    layers = [str(k) for k in range(N_LAYERS)]
    Mtr, Mte, _ = design(mert_cache(cache), layers)
    for k in layers:
        model, pred = E.fit(Mtr, Ytr, Mte, folds, (k,))
        record(f"MERT {k}", pred, np.asarray(model.cv_scores_).reshape(-1))

    # one layer per listener, by training-run cross-validation
    chosen = {s: max(layers, key=lambda k: cv[f"MERT {k}"][info["sub"] == s].mean()) for s in S.SUBS}
    print("layer chosen on training runs:", chosen, flush=True)
    pick = lambda d: np.concatenate([d[f"MERT {chosen[s]}"][..., info["sub"] == s] for s in S.SUBS], -1)
    for d in (r2, r, err):
        d["MERT"] = pick(d)

    # shuffled clips, then CAMP and MERT together (one penalty each)
    k = max(set(chosen.values()), key=list(chosen.values()).count)
    _, pred = E.fit(*(lambda a, b, f: ({"m": a[k]}, Ytr, {"m": b[k]}, f))(*design(mert_cache(cache, True), [k])), ("m",))
    record("MERT shuffled", pred)
    pred = np.empty_like(Yte)
    for k in sorted(set(chosen.values())):
        v = np.flatnonzero(info["sub"].map(chosen) == k)
        both = lambda camp, mert: {"camp": np.hstack(list(camp.values())), "mert": mert[k]}
        pred[:, v] = E.fit(both(Xtr, Mtr), Ytr[:, v], both(Xte, Mte), folds, ("camp", "mert"))[1]
    record("CAMP + MERT", pred)

    np.savez(OUT / "scores.npz", **{c: info[c].values.astype(str if c in ("sub", "region") else float) for c in info},
             chosen=[chosen[s] for s in S.SUBS], **{f"r2|{n}": x for n, x in r2.items()}, **{f"r|{n}": x for n, x in r.items()},
             **{f"cv|{n}": x for n, x in cv.items() if x is not None})

    total, rows = draws @ sse(Yte, Yte)[1], []
    for region, names in REGIONS.items():
        means = {}
        for s in S.SUBS:
            m = (info["sub"] == s).values & info.region.isin(names).values
            for n in ("CAMP", "MERT", "CAMP + MERT"):
                means[n, s] = (1 - draws @ err[n][:, m] / total[:, m]).mean(1)
        for n in ("CAMP", "MERT", "CAMP + MERT"):
            means[n, "mean"] = np.mean([means[n, s] for s in S.SUBS], 0)
        for s in (*S.SUBS, "mean"):
            for name, a, b in (("CAMP", "CAMP", None), ("MERT", "MERT", None), ("CAMP + MERT", "CAMP + MERT", None),
                               ("MERT - CAMP", "MERT", "CAMP"), ("added by MERT", "CAMP + MERT", "CAMP"),
                               ("added by CAMP", "CAMP + MERT", "MERT")):
                rows.append((region, name, s, *S.interval(means[a, s] - (means[b, s] if b else 0))))
    table = pd.DataFrame(rows, columns=["region", "measure", "sub", "r2", "lo", "hi"])
    table.to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame([(region, s, int(k), r2[f"MERT {k}"][m].mean(), cv[f"MERT {k}"][m].mean(), m.sum())
                  for region, names in REGIONS.items() for s in S.SUBS for k in layers
                  for m in [(info["sub"] == s).values & info.region.isin(names).values]],
                 columns=["region", "sub", "layer", "r2", "cv", "n_voxels"]).to_csv(OUT / "layers.csv", index=False)
    print(table[table["sub"] == "mean"].round(4).to_string(index=False))
    print(table[table.measure == "MERT - CAMP"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
