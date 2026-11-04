import json

import numpy as np
import pandas as pd

from src.perception import export, readout
from src.perception.levels import L0_NAMES, L1_NAMES


def fixture(n=90, R=4, seed=0):
    rng = np.random.default_rng(seed)
    L1 = rng.normal(size=(n, len(L1_NAMES)))
    L1[:, 3] = 1.0  # a constant column, to exercise keep
    xbar = rng.normal(size=(n, 340))
    W = rng.normal(size=(340, R)) * 0.1
    bundle = dict(W_region=W, region_names=[f"r{i}" for i in range(R)],
                  acoustic_cols=slice(0, 300), structural_cols=slice(300, 340))
    X = export.page_features(L1, xbar, bundle)
    y = X[:, 0] - 0.5 * X[:, 70] + 0.3 * rng.normal(size=n)
    ratings = pd.DataFrame(dict(song_id=np.arange(n), valence=y, arousal=-y + rng.normal(size=n)))
    ratings = ratings[ratings.song_id != 7]  # one unrated song is dropped
    L0 = rng.normal(size=(n, len(L0_NAMES)))
    lv = dict(song_id=np.arange(n), group=np.array([f"a{i // 3}" for i in range(n)]), L0=L0, L1=L1, xbar=xbar)
    return lv, ratings, bundle, X


def apply(doc, x, rating):
    z = (x[doc["keep"]] - np.array(doc["scaler_mean"])) / np.array(doc["scaler_std"])
    return z @ np.array(doc["coef"][rating]) + doc["intercept"][rating]


def test_export_roundtrip(tmp_path):
    lv, ratings, bundle, X = fixture()
    n_boot = 5
    fp = {"w_region_sha256": "w", "bands_sha256": "b"}
    export.export_listener("001", lv, ratings, bundle, tmp_path, n_boot=n_boot, fingerprint=fp)
    doc = json.loads((tmp_path / "readout.json").read_text())
    assert doc["bundle_fingerprint"] == fp
    boot = np.fromfile(tmp_path / "readout_boot.f32", dtype="<f4")
    assert (tmp_path / "readout_boot.f32.gz.b64.txt").exists()
    k = len(doc["keep"])
    assert 3 not in doc["keep"] and k == X.shape[1] - 1
    boot = boot.reshape(n_boot, 2, k + 1)
    assert doc["n_boot"] == n_boot and doc["config"]["preset"] == "studio"
    assert doc["n_train"] + doc["n_test"] == len(ratings)
    assert len(doc["train_min"]) == X.shape[1]

    # refit independently, then recompute predictions from the exported numbers alone
    tr, te = readout.split(lv["group"], readout.SEED)
    rated = ratings.set_index("song_id")
    tr = np.array([i for i in tr if i in rated.index])
    for rating in export.RATINGS:
        y = rated.loc[tr, rating].to_numpy()
        model = readout.fit_readout(X[tr], y, lv["group"][tr])
        for i in tr[:5]:
            assert abs(apply(doc, X[i], rating) - model.predict(X[i:i + 1])[0]) < 1e-5
    for rating in export.RATINGS:  # held-out rows too
        for i in te[np.isin(te, rated.index.values)][:5]:
            assert abs(apply(doc, X[i], rating) - readout.fit_readout(
                X[tr], rated.loc[tr, rating].to_numpy(), lv["group"][tr]).predict(X[i:i + 1])[0]) < 1e-5
    zb = (X[0][doc["keep"]] - np.array(doc["scaler_mean"])) / np.array(doc["scaler_std"])
    assert np.isfinite(boot[:, 0, :-1] @ zb + boot[:, 0, -1]).all()


def test_bootstrap_row_reproduces_refit():
    lv, ratings, bundle, X = fixture(seed=1)
    tr, _ = readout.split(lv["group"], readout.SEED)
    tr = np.array([i for i in tr if i != 7])
    y = ratings.set_index("song_id").loc[tr, "valence"].to_numpy()
    m = readout.fit_readout(X[tr], y, lv["group"][tr])
    sc = m.named_steps["scale"]
    keep = np.flatnonzero(m.keep_)
    idx = np.random.default_rng(0).choice(len(tr), len(tr))
    mb = readout.fit_readout(X[tr][idx], y[idx], lv["group"][tr][idx])
    c, i0 = export._in_main_space(mb, sc.mean_, sc.scale_, keep)
    z = (X[:, keep] - sc.mean_) / sc.scale_
    assert np.allclose(z @ c + i0, mb.predict(X), atol=1e-8)


def test_export_deterministic_and_train_groups_only(tmp_path, monkeypatch):
    lv, ratings, bundle, X = fixture(n=60, seed=2)
    seen = []
    real = readout.fit_readout

    def spy(Xa, y, g):
        seen.append(set(np.asarray(g)))
        return real(Xa, y, g)

    monkeypatch.setattr(readout, "fit_readout", spy)
    export.export_listener("002", lv, ratings, bundle, tmp_path / "a", n_boot=3)
    export.export_listener("002", lv, ratings, bundle, tmp_path / "b", n_boot=3)
    assert (tmp_path / "a" / "readout_boot.f32").read_bytes() == (tmp_path / "b" / "readout_boot.f32").read_bytes()
    tr, _ = readout.split(lv["group"], readout.SEED)
    rated = set(ratings.song_id)
    train_groups = {lv["group"][i] for i in tr if i in rated}
    assert seen and all(s <= train_groups for s in seen)


def test_zero_variance_in_resample_is_dropped():
    lv, ratings, bundle, X = fixture(n=150, seed=3)
    tr, _ = readout.split(lv["group"], readout.SEED)
    tr = np.array([i for i in tr if i != 7])
    g = lv["group"]
    ug = np.unique(g[tr])
    rare = set(ug[:2])  # a rare binary column confined to two training groups
    L1 = lv["L1"].copy()
    L1[:, 5] = np.isin(g, list(rare)).astype(float)
    X = export.page_features(L1, lv["xbar"], bundle)
    y = ratings.set_index("song_id").loc[tr, "valence"].to_numpy()
    m = readout.fit_readout(X[tr], y, g[tr])
    assert m.keep_[5]
    sc, keep = m.named_steps["scale"], np.flatnonzero(m.keep_)
    rows_of = {u: np.flatnonzero(g[tr] == u) for u in ug}
    for seed in range(200):
        drawn = np.random.default_rng(seed).choice(ug, size=len(ug), replace=True)
        if not rare & set(drawn):
            break
    else:
        raise AssertionError("no resample drops the rare groups")
    idx = np.concatenate([rows_of[u] for u in drawn])
    mb = readout.fit_readout(X[tr][idx], y[idx], g[tr][idx])
    assert not mb.keep_[5]
    c, i0 = export._in_main_space(mb, sc.mean_, sc.scale_, keep)
    assert c[list(keep).index(5)] == 0.0
    z = (X[:, keep] - sc.mean_) / sc.scale_
    assert np.allclose(z @ c + i0, mb.predict(X), atol=1e-8)


def test_export_checks_fingerprints_against_results(tmp_path):
    import pytest
    from src.perception.levels import file_sha256
    lv = tmp_path / "levels.npz"
    lv.write_bytes(b"levels")
    fps = {"001": {"w_region_sha256": "w1", "bands_sha256": "b"}, "002": {"w_region_sha256": "w2", "bands_sha256": "b"}}
    res = tmp_path / "results.json"
    export.check_against_results(fps, lv, res)  # no results.json yet: warn only
    res.write_text(json.dumps({"meta": {"seed": 0}}))
    with pytest.raises(RuntimeError, match="no bundle fingerprints"):
        export.check_against_results(fps, lv, res)
    meta = {"bundle_fingerprints": fps, "levels_sha256": file_sha256(lv)}
    res.write_text(json.dumps({"meta": meta}))
    export.check_against_results(fps, lv, res)  # matching: passes
    with pytest.raises(RuntimeError, match="sub-002"):
        export.check_against_results({**fps, "002": {"w_region_sha256": "other", "bands_sha256": "b"}}, lv, res)
    lv.write_bytes(b"rebuilt levels")
    with pytest.raises(RuntimeError, match="differs from the levels file"):
        export.check_against_results(fps, lv, res)


DESIGN_NAMES = [f"f{f}@{d}" for d in (1, 2, 3, 4, 5) for f in range(68)]  # 340, delay-major


def _export(tmp_path, seed=0, **kw):
    lv, ratings, bundle, X = fixture(seed=seed)
    export.export_listener("001", lv, ratings, bundle, tmp_path, n_boot=2, **kw)
    return lv, ratings, bundle, X, json.loads((tmp_path / "readout.json").read_text())


def _old_theory_baseline(L0_tr, L1_tr, L0_te, L1_te, y_tr, l0_names=L0_NAMES, l1_names=L1_NAMES):
    """Verbatim copy of readout.theory_baseline before the constants were factored out."""
    def _z(tr, te):
        sd = tr.std()
        return (te - tr.mean()) / (sd if sd > 0 else 1.0), (tr - tr.mean()) / (sd if sd > 0 else 1.0)

    def col(L0, L1, name):
        if name in l1_names:
            return np.asarray(L1)[:, l1_names.index(name)]
        return np.asarray(L0)[:, l0_names.index(name)]

    def score(names):
        s_tr = np.zeros(len(L0_tr))
        s_te = np.zeros(len(L0_te))
        for nm in names:
            tr = col(L0_tr, L1_tr, nm).astype(float)
            te = col(L0_te, L1_te, nm).astype(float)
            z_te, z_tr = _z(tr, te)
            s_tr += z_tr
            s_te += z_te
        return s_tr, s_te

    out = {}
    for key, names in (("arousal", ["phon_mean", "onset_rate", "tempo"]),
                       ("valence", ["mode", "key_clarity"])):
        s_tr, s_te = score(names)
        y = np.asarray(y_tr[key], float)
        sc = s_tr - s_tr.mean()
        denom = sc @ sc
        slope = (sc @ (y - y.mean()) / denom) if denom > 0 else 0.0
        out[key] = y.mean() + slope * (s_te - s_tr.mean())
    return out


def test_theory_baseline_bit_identical_to_old_with_constant_column():
    rng = np.random.default_rng(5)
    n = 80
    L0, L1 = rng.normal(size=(n, len(L0_NAMES))), rng.normal(size=(n, len(L1_NAMES)))
    tr, te = np.arange(60), np.arange(60, n)
    L0[tr, L0_NAMES.index("mode")] = 1.0  # constant on train: the sd == 0 branch
    L0[te, L0_NAMES.index("mode")] = rng.normal(size=len(te))
    y = {k: rng.normal(size=n) for k in export.RATINGS}
    assert readout.theory_constants(L0[tr], L1[tr], y_tr={k: v[tr] for k, v in y.items()})["valence"]["std"][0] == 1.0
    new = readout.theory_baseline(L0[tr], L1[tr], L0[te], L1[te], {k: v[tr] for k, v in y.items()})
    old = _old_theory_baseline(L0[tr], L1[tr], L0[te], L1[te], {k: v[tr] for k, v in y.items()})
    for k in export.RATINGS:
        assert np.array_equal(new[k], old[k])


def test_theory_constants_reproduce_baseline(tmp_path):
    lv, ratings, bundle, X, doc = _export(tmp_path, design_names=DESIGN_NAMES)
    merged = export.merge_ratings(lv["song_id"], ratings)
    tr, te = export.deam_split(lv["group"], merged["rated"])
    ref = _old_theory_baseline(lv["L0"][tr], lv["L1"][tr], lv["L0"][te], lv["L1"][te],
                               {k: merged[k][tr] for k in export.RATINGS})
    assert doc["l0_names"] == L0_NAMES
    for k in export.RATINGS:
        t = doc["theory"][k]
        assert t["names"] == readout.THEORY_FEATURES[k]
        z = 0.0
        for nm, m, sd in zip(t["names"], t["mean"], t["std"]):
            col = lv["L1"][te, L1_NAMES.index(nm)] if nm in L1_NAMES else lv["L0"][te, L0_NAMES.index(nm)]
            z = z + (col - m) / sd
        pred = t["y_mean"] + t["slope"] * (z - t["s_mean"])
        assert np.abs(pred - ref[k]).max() < 1e-10
        y = merged[k][te]
        assert abs(t["heldout"]["r2"] - readout._r2(y, ref[k])) < 1e-12
        assert abs(t["heldout"]["r"] - readout._corr(y, ref[k])) < 1e-12


def test_design_names_order():
    meta = dict(delays=[1, 2, 3],
                bands=dict(structural=dict(names=["s0"]), acoustic=dict(names=["a0", "a1"])))
    got = export.design_names(meta)
    assert got == ["a0@1", "a1@1", "a0@2", "a1@2", "a0@3", "a1@3", "s0@1", "s0@2", "s0@3"]
    F, i, f = 2, 2, 1
    assert got[i * F + f] == "a1@3"  # column i*F+f: delay index i, feature f


def test_xbar_mean_attribution_exact(tmp_path):
    lv, ratings, bundle, X, doc = _export(tmp_path, design_names=DESIGN_NAMES)
    assert len(doc["design_names"]) == 340 and doc["design_names"] == DESIGN_NAMES
    merged = export.merge_ratings(lv["song_id"], ratings)
    tr, _ = export.deam_split(lv["group"], merged["rated"])
    xm = np.array(doc["xbar_train_mean"])
    assert np.allclose(xm, lv["xbar"][tr].mean(0), atol=1e-12)
    keep, mean, std = np.array(doc["keep"]), np.array(doc["scaler_mean"]), np.array(doc["scaler_std"])
    W, R, n1 = bundle["W_region"], bundle["W_region"].shape[1], len(L1_NAMES)
    blocks = {"ear": (slice(0, n1), None), "acoustic": (slice(n1, n1 + R), bundle["acoustic_cols"]),
              "structural": (slice(n1 + R, n1 + 2 * R), bundle["structural_cols"])}
    pos = {int(j): k for k, j in enumerate(keep)}  # page column -> index in kept space
    for rating in export.RATINGS:
        coef = np.array(doc["coef"][rating])
        for i in (0, 10, 33, 50, 80):
            total = doc["intercept"][rating]
            for name, (sl, cols) in blocks.items():
                idx = [j for j in range(sl.start, sl.stop) if j in pos]
                k = np.array([pos[j] for j in idx])
                z = (X[i, idx] - mean[k]) / std[k]
                contrib = float(z @ coef[k])
                total += contrib
                if cols is not None:
                    # (a) the page columns are the block products of xbar with the region weights
                    assert np.allclose(X[i, sl], lv["xbar"][i, cols] @ W[cols], atol=1e-12)
                    # (b) exact attribution to design columns, centred on the training mean of xbar
                    w = np.zeros(R)
                    w[[j - sl.start for j in idx]] = coef[k] / std[k]
                    direct = (lv["xbar"][i, cols] - xm[cols]) @ (W[cols] @ w)
                    assert abs(contrib - direct) < 1e-9
                    # the mean-centring term of the standardizer equals xm @ W (linearity)
                    assert np.allclose(mean[k], (xm[cols] @ W[cols])[[j - sl.start for j in idx]], atol=1e-9)
            # (c) pathways + intercept reproduce the exported model's prediction
            assert abs(total - apply(doc, X[i], rating)) < 1e-9


def test_existing_fields_unchanged(tmp_path):
    lv, ratings, bundle, X, new = _export(tmp_path / "new", design_names=DESIGN_NAMES)
    lv0 = {k: v for k, v in lv.items() if k != "L0"}  # the Plan-1 path: no theory, no names
    export.export_listener("001", lv0, ratings, bundle, tmp_path / "old", n_boot=2)
    old = json.loads((tmp_path / "old" / "readout.json").read_text())
    assert {"theory", "design_names", "l0_names"}.isdisjoint(old)
    for k, v in old.items():
        assert json.dumps(new[k]) == json.dumps(v), k
    assert (tmp_path / "old" / "readout_boot.f32").read_bytes() == (tmp_path / "new" / "readout_boot.f32").read_bytes()
