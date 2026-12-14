"""Does the primary -> non-primary feature shift survive without credit-splitting?

src.feature_split divides one fitted model's R2 between feature groups. When two
groups overlap (brightness is ~93% linear in the mel spectrum) that division
depends on the ridge penalty, not only on the brain. This check refits ridge models
on chosen groups and compares whole-model held-out accuracy instead:

  alone   R2 of a model given only group g, as % of the acoustic model's R2
  needed  R2 lost when group g is removed from the acoustic model, as % of the same

Each model picks its own penalty per voxel by leave-one-run-out CV on training runs.
Voxels: those the joint model predicts, then every voxel of the regions.

Controls, because a two-number model could look better wherever signal is weaker:
  - two numbers that are not brightness: the mel spectrum's first two principal
    components, and N_RANDOM random pairs of its linear combinations
  - "alone: brightness" again with the two regions' voxels matched on the acoustic
    model's R2, or on the noise ceiling (point estimates)

Writes to data/derivatives/feature_split/
  refit_levels.csv   every measure per listener and region
  refit.csv          region minus Heschl's, mean of the listeners, 95% clip intervals
  refit_matched.csv  the matched-voxel control
  refit_voxels.npz   per-voxel R2 of every model ("sub|model"), voxel ids ("sub|voxel")

Usage:
  python -m src.feature_refit      (about 20 min)
"""

import numpy as np
import pandas as pd

from . import encoding as E
from . import feature_split as S
from . import features as F
from .validate import paths

ACOUSTIC = list(dict.fromkeys(S.BAND_GROUPS["acoustic"]))
SPECTRAL = ["spectrum", "timbre", "brightness"]  # three descriptions of one short-time spectrum
ALONE = {"spectrum": ["spectrum"], "brightness": ["brightness"], "timbre": ["timbre"], "chroma": ["chroma"],
         "spectral (all three)": SPECTRAL, "structural band": S.STRUCTURAL}
NEEDED = {"spectrum": ["spectrum"], "brightness": ["brightness"], "timbre": ["timbre"], "chroma": ["chroma"],
          "spectral (all three)": SPECTRAL}


N_RANDOM = 20
RANDOM = [f"random pair {i + 1}" for i in range(N_RANDOM)]
TWO_NUMBERS = ["spectrum PC 1-2"] + RANDOM
N_BINS = 8  # voxel-matching bins


def designs(X_train, X_test):
    """(model name, training design, test design), one ridge model each."""
    Xtr, Xte = (np.hstack([x[b] for b in F.BANDS]) for x in (X_train, X_test))
    groups = {"acoustic": ACOUSTIC, **{f"alone: {k}": g for k, g in ALONE.items()},
              **{f"without: {k}": [a for a in ACOUSTIC if a not in g] for k, g in NEEDED.items()}}
    for name, g in groups.items():
        cols = np.isin(S.COLUMNS, g)
        yield name, Xtr[:, cols], Xte[:, cols]
    n_f = len(F.FEATURE_NAMES["acoustic"])
    mel = np.array([g == "spectrum" for g in S.BAND_GROUPS["acoustic"]])
    lag = lambda x, i: x["acoustic"][:, i * n_f:(i + 1) * n_f][:, mel]
    rng = np.random.default_rng(S.SEED)
    bases = [np.linalg.svd(lag(X_train, 0), full_matrices=False)[2][:2].T]
    bases += [np.linalg.qr(rng.standard_normal((mel.sum(), 2)))[0] for _ in RANDOM]
    for name, Q in zip(TWO_NUMBERS, bases):  # the same two combinations at every delay
        project = lambda x: np.hstack([lag(x, i) @ Q.astype(np.float32) for i in range(len(E.DELAYS))])
        yield f"alone: {name}", project(X_train), project(X_test)


def matched(x, part, full, a, b):
    """part / full (%) in voxel sets a and b after giving both the same histogram of x."""
    edges = np.quantile(x[np.r_[a, b]], np.linspace(0, 1, N_BINS + 1))[1:-1]
    bins, sums = [np.digitize(x[i], edges) for i in (a, b)], np.zeros((2, 2))
    for q in range(N_BINS):
        members = [i[k == q] for i, k in zip((a, b), bins)]
        w = min(map(len, members))
        if w >= 3:
            sums += [[w * part[m].mean(), w * full[m].mean()] for m in members]
    return 100 * sums[:, 0] / sums[:, 1]


def sse_by_clip(Y, pred):
    Y = Y - Y.mean(0)
    by_clip = lambda a: a.reshape(60, -1, a.shape[1]).sum(1)
    return by_clip((Y - pred) ** 2), by_clip(Y ** 2)


def run():
    cache, draws = dict(np.load(F.CACHE / "clips.npz")), S.clip_draws()
    keep = sum(S.REGIONS.values(), [])
    r2, clips, saved, match = {}, None, {}, []
    for sub in S.SUBS:
        X_train, X_test, folds, _ = E.build_design(sub, cache)
        _, _, Y, labels, sig = S.load(sub, cache)
        v = np.flatnonzero(np.isin(labels, keep))
        Y, labels, sig = Y[:, v], labels[v], sig[v]
        d, out = paths(sub)
        Y_train = np.load(d / "Resp_Training.npy", mmap_mode="r")[:, v].astype(np.float32)
        Y_train -= E.nuisance_design(sub)[0] @ np.load(out / "nuisance_beta.npy")[:, v]
        order, _ = E.test_blocks(sub)
        clips = clips or sorted(order)
        rows = [order.index(c) for c in clips]
        saved[f"{sub}|voxel"] = v
        for name, Xtr, Xte in designs(X_train, X_test):
            _, pred = E.fit({"x": Xtr}, Y_train, {"x": Xte}, folds, ("x",))
            sse, syy = sse_by_clip(Y, pred)
            saved[f"{sub}|{name}"] = 1 - sse.sum(0) / syy.sum(0)
            for region, names in S.REGIONS.items():
                for voxels in ("significant", "all"):
                    m = np.isin(labels, names) & (sig if voxels == "significant" else True)
                    t = draws @ syy[rows][:, m]
                    r2[sub, name, region, voxels] = (1 - draws @ sse[rows][:, m] / t).sum(1)
        full, part = saved[f"{sub}|acoustic"], saved[f"{sub}|alone: brightness"]
        ceiling = np.nan_to_num(np.load(out / "stage2.npz")["ceiling"][v])
        hg, stg = (np.flatnonzero(np.isin(labels, S.REGIONS[r]) & sig) for r in ("Heschl's", "STG"))
        for on, x in (("acoustic R2", full), ("noise ceiling", ceiling)):
            match.append((sub, on, *matched(x, part, full, hg, stg)))
        print(f"sub-{sub} done ({len(v)} voxels)", flush=True)
    np.savez(S.OUT / "refit_voxels.npz", **saved)
    match = pd.DataFrame(match, columns=["sub", "matched_on", "heschl", "stg"])
    match.to_csv(S.OUT / "refit_matched.csv", index=False)

    out, levels = [], []
    for voxels in ("significant", "all"):
        for measure, sets in (("alone", list(ALONE) + TWO_NUMBERS), ("needed", list(NEEDED))):
            for g in sets:
                def pct(sub, region):
                    full = r2[sub, "acoustic", region, voxels]
                    if measure == "alone":
                        return 100 * r2[sub, f"alone: {g}", region, voxels] / full
                    return 100 * (full - r2[sub, f"without: {g}", region, voxels]) / full
                for region in S.REGIONS:
                    levels += [(voxels, measure, g, region, s, *S.interval(pct(s, region))) for s in S.SUBS]
                for region in list(S.REGIONS)[1:]:
                    diff = np.stack([pct(s, region) - pct(s, "Heschl's") for s in S.SUBS])
                    est, lo, hi = S.interval(diff.mean(0))
                    out.append((voxels, measure, g, region, np.mean([pct(s, "Heschl's")[0] for s in S.SUBS]),
                                np.mean([pct(s, region)[0] for s in S.SUBS]), est, lo, hi,
                                int((diff[:, 0] > 0).sum()), *diff[:, 0]))
    out = pd.DataFrame(out, columns=["voxels", "measure", "features", "region", "heschl", "there", "change", "lo",
                                     "hi", "n_listeners_up", *S.SUBS])
    out.to_csv(S.OUT / "refit.csv", index=False)
    pd.DataFrame(levels, columns=["voxels", "measure", "features", "region", "sub", "percent", "lo", "hi"]).to_csv(
        S.OUT / "refit_levels.csv", index=False)
    print(out[out.region.isin(["STG", "all non-primary"])].round(1).to_string(index=False))
    print(match.round(1).to_string(index=False))


if __name__ == "__main__":
    run()
