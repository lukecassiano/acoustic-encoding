"""export_web's per-subject cleanup must leave the perception readout (written by
src.perception.export into the same folder) in place. tmp dirs only."""

from src import export_web


def test_cleanup_preserves_readout_files(tmp_path):
    sd = tmp_path / "sub-001"
    sd.mkdir()
    own = ["meta.json", "w_region.f32", "w_region.f32.gz.b64.txt", "check.json", "stale_old_file.bin"]
    readout = ["readout.json", "readout_boot.f32", "readout_boot.f32.gz.b64.txt"]
    for n in own + readout:
        (sd / n).write_bytes(n.encode())
    kept = export_web.clear_subject_dir(sd)
    assert kept == sorted(readout)
    assert sorted(p.name for p in sd.iterdir()) == sorted(readout)
    assert all((sd / n).read_bytes() == n.encode() for n in readout)
    assert export_web.PRESERVE == frozenset(readout)


def test_cleanup_without_readout(tmp_path):
    sd = tmp_path / "sub-002"
    sd.mkdir()
    (sd / "meta.json").write_text("{}")
    assert export_web.clear_subject_dir(sd) == []
    assert list(sd.iterdir()) == []


def test_flat_export_shapes(tmp_path):
    """mesh/flat.f32 (81924 x 2, NaN off the patch) and mesh/flat_faces.u32 from the nilearn
    fsaverage6 flat patches; left hemisphere entirely to the left of the right one."""
    import json

    import numpy as np
    import pytest

    if not (export_web.F.DATA / "nilearn" / "fsaverage6" / "flat_left.gii.gz").exists():
        pytest.skip("nilearn fsaverage6 flat patches not downloaded")
    (tmp_path / "meta.json").write_text(json.dumps({"name": "fsaverage6", "n_vertices": 81924, "n_left": 40962}))
    export_web.export_flat(d=tmp_path)
    xy = np.fromfile(tmp_path / "flat.f32", "<f4").reshape(-1, 2)
    faces = np.fromfile(tmp_path / "flat_faces.u32", "<u4").reshape(-1, 3)
    assert xy.shape == (81924, 2)
    assert np.all(np.isfinite(xy) | np.isnan(xy)), "finite or NaN, never inf"
    nan = np.isnan(xy)
    assert np.array_equal(nan[:, 0], nan[:, 1]), "a vertex is absent in both coordinates or neither"
    off = nan[:, 0]
    assert 1000 < off[:40962].sum() < 6000 and 1000 < off[40962:].sum() < 6000, "about 3k medial-wall vertices per hemisphere"
    assert faces.max() < 81924 and not off[faces].any(), "faces index only vertices on the patch"
    assert set(np.unique(faces)) == set(np.flatnonzero(~off)), "every patch vertex is in a face"
    left_faces = faces[(faces < 40962).all(1)]
    assert len(left_faces) + int((faces >= 40962).all(1).sum()) == len(faces), "no face spans both hemispheres"
    xl, xr = xy[:40962][~off[:40962], 0], xy[40962:][~off[40962:], 0]
    assert xl.max() < xr.min(), "left and right do not overlap in x"
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["flat"] == {"n_faces": len(faces)} and meta["n_left"] == 40962, "meta keeps its keys and gains flat"
    for n in ("flat.f32", "flat_faces.u32"):
        assert (tmp_path / f"{n}.gz.b64.txt").exists()
