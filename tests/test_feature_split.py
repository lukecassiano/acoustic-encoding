"""feature_split: the per-group split must be exact, and must credit the right group."""

import numpy as np

from src import features as F
from src import feature_split as S


def toy(seed=0, n_clip=60, trs=10, v=7):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_clip * trs, len(S.COLUMNS))).astype(np.float64)
    W = rng.standard_normal((len(S.COLUMNS), v)) * 0.05
    return X, W, X @ W + rng.standard_normal((n_clip * trs, v)), rng


def test_columns_match_the_design():
    assert len(S.COLUMNS) == 5 * sum(len(F.FEATURE_NAMES[b]) for b in F.BANDS) == 340
    n = {g: int((S.COLUMNS == g).sum()) // 5 for g in S.GROUPS}
    assert (n["spectrum"], n["timbre"], n["brightness"], n["chroma"], n["rms"]) == (32, 13, 2, 12, 1)
    assert len(S.STRUCTURAL) == 8 and len(S.GROUPS) == 13
    # delays are stacked within a band: every structural column comes after every acoustic one
    assert set(S.COLUMNS[300:]) == set(S.STRUCTURAL)


def test_shares_sum_to_joint_r2():
    X, W, Y, _ = toy()
    num, den = S.split(X, W, Y)
    Yc = Y - Y.mean(0)
    r2 = 1 - ((Yc - X @ W) ** 2).sum(0) / (Yc ** 2).sum(0)
    np.testing.assert_allclose(sum(n.sum(0) for n in num.values()) / den.sum(0), r2, atol=1e-12)


def test_matches_himalaya_split():
    from himalaya.scoring import r2_score_split
    X, W, Y, _ = toy(1)
    num, den = S.split(X, W, Y)
    Yc = Y - Y.mean(0)
    parts = np.stack([X[:, S.COLUMNS == g] @ W[S.COLUMNS == g] for g in S.GROUPS])
    ours = np.stack([num[g].sum(0) / den.sum(0) for g in S.GROUPS])
    np.testing.assert_allclose(ours, r2_score_split(Yc, parts), atol=1e-6)


def test_group_without_weight_gets_nothing():
    X, W, _, rng = toy(2)
    W[S.COLUMNS != "chroma"] = 0
    num, den = S.split(X, W, X @ W + rng.standard_normal((600, 7)))
    r2 = S.region_r2(num, den, np.ones((1, 60)))
    np.testing.assert_allclose(S.share(r2, ["chroma"])[0], 100)
    assert S.share(r2, S.STRUCTURAL)[0] == 0


def test_first_draw_is_the_data():
    d = S.clip_draws()
    assert d.shape == (S.N_BOOT + 1, 60) and (d[0] == 1).all() and (d.sum(1) == 60).all()


def test_matching_equalises_the_matched_variable():
    from src.feature_refit import matched
    rng = np.random.default_rng(3)
    full = np.r_[rng.uniform(0.02, 0.10, 4000), rng.uniform(0.05, 0.20, 4000)]
    a, b = np.arange(4000), np.arange(4000, 8000)
    # the ratio depends on x only, so unmatched sets differ and matched ones must not
    part = full * full * 5
    raw = [100 * part[i].mean() / full[i].mean() for i in (a, b)]
    assert raw[1] - raw[0] > 20
    m = matched(full, part, full, a, b)
    assert abs(m[1] - m[0]) < 4


def test_two_number_controls_are_two_numbers():
    from src import feature_refit as R
    rng = np.random.default_rng(4)
    x = {"acoustic": rng.standard_normal((50, 300)).astype(np.float32),
         "structural": rng.standard_normal((50, 40)).astype(np.float32)}
    shapes = {n: a.shape[1] for n, a, _ in R.designs(x, x)}
    assert shapes["acoustic"] == 300 and shapes["alone: brightness"] == 10 and shapes["without: spectrum"] == 140
    assert all(shapes[f"alone: {n}"] == 10 for n in R.TWO_NUMBERS) and len(R.RANDOM) == R.N_RANDOM
