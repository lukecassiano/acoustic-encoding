"""Which musical features carry the joint model's held-out accuracy, and how that
changes from primary (Heschl's gyrus) to non-primary auditory cortex.

The joint prediction is a sum of one part per feature group, yhat = sum_g yhat_g,
so held-out R2 splits exactly into one share per group (the product measure,
as in himalaya's r2_score_split):

    R2_g = sum_t (2 y yhat_g - yhat yhat_g) / sum_t y^2,     sum_g R2_g = R2

A share is R2_g / R2 summed over the voxels of a region. It is a share of what the
model explains, not of brain activity. It can be negative: that group's part makes
held-out prediction worse.

Intervals resample the 60 test clips (the same draws for every listener), so they
generalise over clips, not over people. Exploratory: no correction is made across
feature groups. Voxels are those the joint model predicts (sig_joint), which were
chosen on the same test clips; voxels="all" repeats the analysis on every voxel of
each region, with no selection.

Nothing is fitted here. Needs src.encoding and src.validate outputs. Writes
data/derivatives/feature_split/
  shares.csv          share per listener x region x feature set
  contrasts.csv       region minus Heschl's, per listener and averaged, in points
  sub-XXX_voxels.npz  per-voxel R2 of every group, for the brain maps

Usage:
  python -m src.feature_split
"""

import numpy as np
import pandas as pd

from . import encoding as E
from . import features as F
from .validate import paths, region_labels

OUT = F.DATA / "derivatives" / "feature_split"
SUBS = ("001", "002", "003", "004", "005")
N_BOOT = 4000
SEED = 0


def group_of(name):
    for prefix, group in (("mel", "spectrum"), ("mfcc", "timbre"), ("chroma", "chroma")):
        if name.startswith(prefix):
            return group
    return "brightness" if name in ("centroid", "bandwidth") else name


BAND_GROUPS = {b: [group_of(n) for n in F.FEATURE_NAMES[b]] for b in F.BANDS}
GROUPS = list(dict.fromkeys(sum(BAND_GROUPS.values(), [])))
# one entry per design-matrix column: each band is stacked over the delays in turn
COLUMNS = np.array(sum((BAND_GROUPS[b] * len(E.DELAYS) for b in F.BANDS), []))
STRUCTURAL = list(dict.fromkeys(BAND_GROUPS["structural"]))
SETS = {"structural band": STRUCTURAL, "structural + chroma": STRUCTURAL + ["chroma"],
        **{g: [g] for g in GROUPS}}

HESCHL = "Heschl's Gyrus (includes H1 and H2)"
STG = ["Superior Temporal Gyrus, anterior division", "Superior Temporal Gyrus, posterior division"]
REGIONS = {"Heschl's": [HESCHL], "STG": STG, "STG anterior": STG[:1], "STG posterior": STG[1:],
           "all non-primary": ["Planum Temporale", "Planum Polare"] + STG}


def split(X, W, Y, columns=COLUMNS, groups=GROUPS, n_clip=60):
    """Numerators of R2_g and the shared denominator, summed within clips:
    ({group: (clips, voxels)}, (clips, voxels)). Summing over clips and dividing
    gives R2_g; resampling the clip axis gives the bootstrap."""
    Y = Y - Y.mean(0)
    parts = {g: X[:, columns == g] @ W[columns == g] for g in groups}
    total = sum(parts.values())
    by_clip = lambda a: a.reshape(n_clip, -1, a.shape[1]).sum(1)
    return {g: by_clip(2 * Y * p - total * p) for g, p in parts.items()}, by_clip(Y ** 2)


def load(sub, cache):
    """Design, joint weights, cleaned test responses, region labels, significance."""
    d, out = paths(sub)
    _, X_test, _, _ = E.build_design(sub, cache)
    Y = np.load(d / "Resp_Test_Mean.npy").astype(np.float32)
    Y -= E.nuisance_design(sub)[1] @ np.load(out / "nuisance_beta.npy")
    return (np.hstack([X_test[b] for b in F.BANDS]), np.load(out / "weights_joint.npy", mmap_mode="r"), Y,
            region_labels(pd.read_csv(d / "voxels.csv")), np.load(out / "stats.npz")["sig_joint"])


def clip_draws(n_clip=60):
    """Row 0 is the data as observed; the rest are bootstrap clip counts."""
    rng = np.random.default_rng(SEED)
    return np.vstack([np.ones(n_clip)] + [np.bincount(rng.integers(0, n_clip, n_clip), minlength=n_clip)
                                          for _ in range(N_BOOT)]).astype(float)


def region_r2(num, den, draws):
    """{group: (draws,)} R2_g summed over voxels, under each draw of clips."""
    t = draws @ den
    return {g: (draws @ n / t).sum(1) for g, n in num.items()}


def share(r2, members):
    return 100 * sum(r2[g] for g in members) / sum(r2.values())


def interval(x):
    """Observed value and 95% percentile interval of one row of draws."""
    return (x[0], *np.percentile(x[1:], [2.5, 97.5]))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = dict(np.load(F.CACHE / "clips.npz"))
    draws, r2, n_vox, clips = clip_draws(), {}, {}, None
    for sub in SUBS:
        X, W, Y, labels, sig = load(sub, cache)
        order, _ = E.test_blocks(sub)
        clips = clips or sorted(order)
        rows = [order.index(c) for c in clips]  # one clip order for all, so draws line up

        idx = np.flatnonzero(sig)
        num, den = split(X, np.asarray(W[:, idx]), Y[:, idx])
        np.savez(OUT / f"sub-{sub}_voxels.npz", voxel=idx, groups=GROUPS,
                 r2=np.stack([num[g].sum(0) / den.sum(0) for g in GROUPS]).astype(np.float32))

        for region, names in REGIONS.items():
            for voxels in ("significant", "all"):
                v = np.flatnonzero(np.isin(labels, names) & (sig if voxels == "significant" else True))
                num, den = split(X, np.asarray(W[:, v]), Y[:, v])
                r2[sub, region, voxels] = region_r2({g: n[rows] for g, n in num.items()}, den[rows], draws)
                n_vox[sub, region, voxels] = len(v)
        print(f"sub-{sub} done", flush=True)

    shares, contrasts = [], []
    for voxels in ("significant", "all"):
        for name, members in SETS.items():
            for region in REGIONS:
                s = {sub: share(r2[sub, region, voxels], members) for sub in SUBS}
                for sub in SUBS:
                    est, lo, hi = interval(s[sub])
                    shares.append((voxels, name, region, sub, n_vox[sub, region, voxels],
                                   sum(r2[sub, region, voxels].values())[0] / n_vox[sub, region, voxels], est, lo, hi))
                if region == "Heschl's":
                    base = s
                    continue
                diff = {sub: s[sub] - base[sub] for sub in SUBS}
                diff["mean"] = np.mean([diff[sub] for sub in SUBS], axis=0)
                up = sum(diff[sub][0] > 0 for sub in SUBS)
                contrasts += [(voxels, name, region, sub, *interval(x), up) for sub, x in diff.items()]
    shares = pd.DataFrame(shares, columns=["voxels", "features", "region", "sub", "n_voxels", "mean_r2",
                                           "share", "lo", "hi"])
    contrasts = pd.DataFrame(contrasts, columns=["voxels", "features", "region", "sub", "change", "lo", "hi",
                                                 "n_listeners_up"])
    shares.to_csv(OUT / "shares.csv", index=False)
    contrasts.to_csv(OUT / "contrasts.csv", index=False)
    view = contrasts[(contrasts["sub"] == "mean") & (contrasts.region == "STG")].drop(columns=["sub", "region"])
    print("\nSTG minus Heschl's, share of explained variance in percentage points, mean of five listeners")
    print(view.round(1).to_string(index=False))


if __name__ == "__main__":
    run()
