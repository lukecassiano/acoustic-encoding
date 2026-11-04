"""Page readout export: the L1 + L2 ridge readout of each listener, as numbers the browser can apply.

Per listener (sub-001..005) writes data/web/sub-XXX/readout.json, readout_boot.f32 (+ .gz.b64.txt).

Page features, in this order (matching readout.json "groups"):
    x = [L1 (66, "ear") | L2 acoustic (R) | L2 structural (R)]      no L0 (spec 7.3, option c)
Split and rated mask: src.perception.run.deam_split / merge_ratings (one shared definition with the
Task 8 run): readout.split(DEAM groups from levels.npz, SEED), then songs without a rating are dropped.

Coefficient-space convention (the page applies it exactly as written):
    xk = x[keep]                              keep = int indices of non-constant training columns
    z  = (xk - scaler_mean) / scaler_std      training-split statistics, kept columns only
    y_hat = z @ coef[rating] + intercept[rating]
so coef is the Ridge coefficient on standardized features (not in raw feature units).

readout_boot.f32: float32 little-endian, shape (n_boot, 2, n_kept + 1); axis 1 is
(valence, arousal) as in readout.json "ratings"; the last entry on the last axis is the intercept.
Each row is a refit (fit_readout, alpha re-chosen by CV) on a bootstrap resample of the TRAINING
songs drawn BY GROUP (groups with replacement, all their songs). The refit has its own scaler, so
it is re-expressed in the main scaler's space: with refit mean m_b, std s_b, coefficient c_b,
    coef_j = c_b,j * s_j / s_b,j ;  intercept = b_b + sum_j c_b,j * (m_j - m_b,j) / s_b,j
(columns constant in the resample get coef 0). Applying a row with the formula above reproduces
that refit's predictions exactly, so the page can recompute contributions per bootstrap (spec 7.3).

Order: src.export_web (writes the bundle: meta.json, w_region.f32, ...) -> src.perception.levels ->
src.perception.run -> this module. export_web leaves readout.json / readout_boot.f32(.gz.b64.txt) in
place, but they are stale after it re-runs: re-run this module (and run.py) after any export_web run.
Provenance: readout.json "bundle_fingerprint" is levels.bundle_fingerprint(sub) at export time. When
data/perception/results.json exists, every listener's fingerprint and the levels.npz sha256 must match
the ones recorded there, else nothing is exported (RuntimeError); the levels sidecar is checked too.
"""

import json

import numpy as np

from src import features as F
from src.deam import load_ratings
from src.export_web import save
from src.perception import levels, readout
from src.perception.levels import CONFIG, L0_NAMES, L1_NAMES, SUBS, bundle_fingerprint, file_sha256, load_bundle
from src.perception.run import RATINGS, deam_split, merge_ratings, page_features

FREEZE = F.DATA.parent / "docs" / "superpowers" / "specs" / "2026-11-02-perception-freeze.md"
N_BOOT = 200


def request_seed(sub):
    return [readout.SEED, int(sub)]


def _in_main_space(model_b, mean, std, keep):
    """Express a bootstrap refit in the main scaler/keep space. Returns (coef, intercept)."""
    sc, rd = model_b.named_steps["scale"], model_b.named_steps["ridge"]
    pos = {j: i for i, j in enumerate(np.flatnonzero(model_b.keep_))}
    coef = np.zeros(len(keep))
    icpt = float(rd.intercept_)
    for k, j in enumerate(keep):
        if j in pos:
            i = pos[j]
            coef[k] = rd.coef_[i] * std[k] / sc.scale_[i]
            icpt += rd.coef_[i] * (mean[k] - sc.mean_[i]) / sc.scale_[i]
    return coef, icpt


def bootstrap(X_tr, Y_tr, g_tr, mean, std, keep, n_boot, seed, label=""):
    """(n_boot, 2, n_kept + 1) refits on group-resampled training songs."""
    ug = np.unique(g_tr)
    rows_of = {g: np.flatnonzero(g_tr == g) for g in ug}
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(RATINGS), len(keep) + 1))
    for b in range(n_boot):
        drawn = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([rows_of[g] for g in drawn])
        for r in range(len(RATINGS)):
            m = readout.fit_readout(X_tr[idx], Y_tr[idx, r], g_tr[idx])
            c, i0 = _in_main_space(m, mean, std, keep)
            out[b, r, :-1], out[b, r, -1] = c, i0
        if (b + 1) % 20 == 0 or b + 1 == n_boot:
            print(f"sub-{label} bootstrap {b + 1}/{n_boot}", flush=True)
    return out


def check_against_results(fingerprints, levels_path, results_path=None):
    """fingerprints: {sub: bundle_fingerprint(sub)} now. If results.json exists, each must equal the
    one recorded there, and so must the levels file's sha256; raise RuntimeError otherwise."""
    results_path = levels.OUT / "results.json" if results_path is None else results_path
    if not results_path.exists():
        print(f"WARNING: {results_path} missing; readouts are not checked against a results run",
              flush=True)
        return
    meta = json.loads(results_path.read_text(encoding="utf-8"))["meta"]
    if "bundle_fingerprints" not in meta:
        raise RuntimeError(f"{results_path} records no bundle fingerprints; re-run src.perception.run first")
    bad = [s for s, fp in fingerprints.items() if meta["bundle_fingerprints"].get(s) != fp]
    if bad:
        raise RuntimeError(f"bundle of sub-{', sub-'.join(bad)} differs from the one {results_path} was "
                           "computed on; re-run src.perception.run (and levels if sub-001 changed)")
    if meta.get("levels_sha256") != file_sha256(levels_path):
        raise RuntimeError(f"{levels_path} differs from the levels file {results_path} was computed on")


THEORY_FEATURES = {"arousal": ["phon_mean", "onset_rate", "tempo"], "valence": ["mode", "key_clarity"]}


def design_names(meta):
    """Design-column names "<feature>@<delay>" in column order: bands in meta order, within a band
    delay-major (column = i * F + f), as src.encoding.delayed / web designRows lay them out."""
    return [f"{nm}@{d}" for band in meta["bands"].values() for d in meta["delays"] for nm in band["names"]]


def theory_constants(L0, L1, y, tr, te):
    """Training-split constants of readout.theory_baseline (same arithmetic, same order), so that
    y_mean + slope * (sum_j (x_j - mean_j) / std_j - s_mean) reproduces its predictions. std is the
    divisor actually used (1.0 for a constant training column). Adds held-out r2 / r on the test split."""
    out = {}
    for key, names in THEORY_FEATURES.items():
        cols = [L1[:, L1_NAMES.index(n)] if n in L1_NAMES else L0[:, L0_NAMES.index(n)] for n in names]
        mean = [float(c[tr].mean()) for c in cols]
        std = [float(c[tr].std()) if c[tr].std() > 0 else 1.0 for c in cols]
        s_tr = np.zeros(len(tr))
        s_te = np.zeros(len(te))
        for c, m, sd in zip(cols, mean, std):
            s_te += (c[te] - m) / sd
            s_tr += (c[tr] - m) / sd
        yt = np.asarray(y[key][tr], float)
        sc = s_tr - s_tr.mean()
        denom = sc @ sc
        slope = float(sc @ (yt - yt.mean()) / denom) if denom > 0 else 0.0
        pred = yt.mean() + slope * (s_te - s_tr.mean())
        yte = np.asarray(y[key][te], float)
        out[key] = dict(names=list(names), mean=mean, std=std, s_mean=float(s_tr.mean()), slope=slope,
                        y_mean=float(yt.mean()),
                        heldout=dict(r2=float(readout._r2(yte, pred)), r=readout._corr(yte, pred)))
    return out


def export_listener(sub, lv, ratings, bundle, out_dir, n_boot=N_BOOT, fingerprint=None, design_names=None):
    """lv: dict-like with song_id, group, L1, xbar (and L0, for the theory constants). ratings:
    DataFrame(song_id, valence, arousal). fingerprint: levels.bundle_fingerprint(sub), recorded in
    readout.json when given. design_names: the 340 "<feature>@<delay>" names (see design_names())."""
    sid = np.asarray(lv["song_id"])
    groups = np.asarray(lv["group"])
    merged = merge_ratings(sid, ratings)
    tr, te = deam_split(groups, merged["rated"])
    X = page_features(np.asarray(lv["L1"], float), np.asarray(lv["xbar"], float), bundle)
    Y = np.column_stack([merged[k] for k in RATINGS])
    models = [readout.fit_readout(X[tr], Y[tr, r], groups[tr]) for r in range(2)]
    keep = np.flatnonzero(models[0].keep_)  # variance mask depends on X_train only
    sc = models[0].named_steps["scale"]
    mean, std = sc.mean_, sc.scale_
    names = bundle["region_names"]
    held = {k: readout.heldout(m, X[te], Y[te, r]) for r, (k, m) in enumerate(zip(RATINGS, models))}
    doc = dict(
        groups=dict(ear=list(L1_NAMES), acoustic=list(names), structural=list(names)),
        ratings=list(RATINGS),
        scaler_mean=mean.tolist(), scaler_std=std.tolist(), keep=keep.tolist(),
        coef={k: m.named_steps["ridge"].coef_.tolist() for k, m in zip(RATINGS, models)},
        intercept={k: float(m.named_steps["ridge"].intercept_) for k, m in zip(RATINGS, models)},
        alpha={k: float(m.named_steps["ridge"].alpha) for k, m in zip(RATINGS, models)},
        heldout={k: dict(r2=h["r2"], r=h["r"]) for k, h in held.items()},
        n_train=int(len(tr)), n_test=int(len(te)),
        train_min=X[tr].min(0).tolist(), train_max=X[tr].max(0).tolist(),
        config=CONFIG, n_boot=int(n_boot))
    if fingerprint is not None:
        doc["bundle_fingerprint"] = fingerprint
    # attribution / theory additions (new keys only; nothing above is touched)
    doc["xbar_train_mean"] = np.asarray(lv["xbar"], float)[tr].mean(0).tolist()
    if design_names is not None:
        doc["design_names"] = list(design_names)
    if "L0" in lv:
        doc["l0_names"] = list(L0_NAMES)
        doc["theory"] = theory_constants(np.asarray(lv["L0"], float), np.asarray(lv["L1"], float),
                                         {k: merged[k] for k in RATINGS}, tr, te)
    boot = bootstrap(X[tr], Y[tr], groups[tr], mean, std, keep, n_boot,
                request_seed(sub), label=sub)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "readout.json").write_text(json.dumps(doc, allow_nan=False))
    save(out_dir, "readout_boot.f32", boot.astype("<f4"))
    return doc


def _run_one(args):
    sub, fingerprint = args
    z = np.load(levels.OUT / "levels.npz")
    lv = {k: z[k] for k in ("song_id", "group", "L0", "L1", "xbar")}
    print(f"sub-{sub} start", flush=True)
    doc = export_listener(sub, lv, load_ratings(FREEZE), load_bundle(sub), levels.WEB / f"sub-{sub}",
                          fingerprint=fingerprint, design_names=design_names(levels._read_meta(sub)))
    print(f"sub-{sub} done: n_train {doc['n_train']} n_test {doc['n_test']} "
          f"R2 {({k: round(v['r2'], 3) for k, v in doc['heldout'].items()})}", flush=True)


def main(argv=None):
    """Listeners run in parallel processes; each listener's seeding is independent of scheduling."""
    from multiprocessing import Pool
    lv_path = levels.OUT / "levels.npz"
    levels.check_provenance(lv_path)
    fps = {s: bundle_fingerprint(s) for s in SUBS}
    check_against_results(fps, lv_path)
    with Pool(len(SUBS)) as pool:
        pool.map(_run_one, [(s, fps[s]) for s in SUBS])


if __name__ == "__main__":
    main()
