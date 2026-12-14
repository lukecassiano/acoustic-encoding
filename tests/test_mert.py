"""MERT benchmark: frames must land in the right 1.5 s bin, and clip errors must sum to R2."""

import numpy as np

from src import mert_benchmark as M
from src import mert_features as MF


def test_frames_go_to_the_bin_holding_their_centre():
    n = 1124  # what MERT returns for 15 s: one frame short of 75 per second
    t = (np.arange(n) + 0.5) / MF.RATE
    out = MF.to_trs(np.broadcast_to(t[None, :, None], (2, n, 3)))
    assert out.shape == (2, 10, 3)
    np.testing.assert_allclose(out[0, :, 0], np.arange(10) * 1.5 + 0.75, atol=0.01)


def test_clip_errors_sum_to_r2():
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((600, 5))
    pred = 0.4 * Y + 0.2 * rng.standard_normal(Y.shape)
    err, total = M.sse(Y, pred)
    assert err.shape == (60, 5)
    np.testing.assert_allclose(1 - err.sum(0) / total.sum(0), M.E.score(Y, pred)[1], atol=1e-9)
