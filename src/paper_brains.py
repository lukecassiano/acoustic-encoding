"""Brain figures for the course paper. Nothing is fitted here.

  fig2_accuracy    one listener: held-out r of the joint model in the voxels it
                   predicts (FDR q < 0.05), on native axial slices and on the cortical
                   surface. The slices are the measured voxels; on the surface each
                   vertex is the mean of the significant voxels under it (no smoothing).
  fig4_listeners   five listeners: structural share of the joint model's held-out R2
                   (src.feature_split), on the surface.

Fig 4 smoothing: a single voxel's share is an unstable ratio, so the structural R2 and
the joint R2 are each averaged over mesh neighbours (SMOOTH_STEPS passes of vertex +
neighbours, lit vertices only, nothing spreads outside them) and divided afterwards. The
percentage printed under each listener is unsmoothed: summed over all significant voxels.

The surface is the fsaverage6 template with its folds, shaded by the template's sulci: an
average brain, not the listener's own. Folded, the side view hides Heschl's gyrus inside the
Sylvian fissure, so it is also drawn as a cutaway: the temporal lobe alone (Harvard-Oxford
labels), seen from above and to the side, with the rest of the hemisphere taken off.

Usage:
  python -m src.paper_brains      -> figures/paper/{fig2_accuracy,fig4_listeners}.png
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.ndimage import binary_fill_holes
from scipy.sparse import coo_matrix, diags, identity, load_npz, save_npz
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import export_web as X
from . import feature_split as S
from .figures import BLUE, BLUES, INK, ORANGE, SECONDARY, Anatomy
from .validate import paths

FIGURES = S.F.ROOT / "figures" / "paper"
WEB = S.F.DATA / "web"
SHOWN = "001"  # the listener in fig 2
SMOOTH_STEPS = 6
SIDE, ABOVE = 10, 60  # degrees the camera sits above the lateral view: whole brain, cutaway
R_MAX = 0.6
SLICE_STEP = 2  # voxels between the slices shown (2 mm voxels)
SHARE = LinearSegmentedColormap.from_list("share", ["#174f94", BLUE, "#a9cbee", "#f7f3ea", "#f6bd9f", ORANGE,
                                                    "#a83c10"])


# ------------------------------------------------------------------- surface

class Surface:
    """fsaverage6, left hemisphere first, as written by export_web."""

    def __init__(self):
        d = WEB / "mesh"
        self.n_left = json.loads((d / "meta.json").read_text())["n_left"]
        self.xyz = np.fromfile(d / "pial.f32", "<f4").reshape(-1, 3)
        self.faces = np.fromfile(d / "faces.u32", "<u4").reshape(-1, 3).astype(int)
        self.sulc = np.fromfile(d / "sulc.f32", "<f4")
        e = np.concatenate([self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]]])
        n = len(self.xyz)
        A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        self.adjacent = ((A + A.T) > 0).astype(float)
        self.temporal = self.tidy(temporal_lobe())

    def tidy(self, m):
        """A few majority votes among neighbours, then the largest patch per hemisphere."""
        A = self.adjacent + identity(len(m))
        n = np.asarray(A.sum(1)).ravel()
        for _ in range(4):
            m = A @ m.astype(float) / n > 0.5
        on = np.flatnonzero(m)
        _, patch = connected_components(self.adjacent[on][:, on], directed=False)
        out = np.zeros(len(m), bool)
        for side in (on < self.n_left, on >= self.n_left):
            out[on[side & (patch == np.bincount(patch[side]).argmax())]] = True
        return out

    def smooth(self, values, steps=SMOOTH_STEPS):
        """Average over vertex + neighbours, repeatedly, ignoring NaN vertices."""
        lit = np.flatnonzero(np.isfinite(values))
        A = self.adjacent[lit][:, lit] + identity(len(lit))
        A = diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        x = values[lit]
        for _ in range(steps):
            x = A @ x
        out = np.full(len(values), np.nan)
        out[lit] = x
        return out

    def view(self, hemi, tilt, cut):
        """(screen xy, faces back to front, their unit normals' light) of one hemisphere from its
        lateral side, the camera raised by tilt degrees; cut keeps the temporal lobe only."""
        s = -1 if hemi == "left" else 1
        t = np.radians(tilt)
        toward = np.array([s * np.cos(t), 0, np.sin(t)])  # brain -> camera
        right = np.array([0, s, 0])                       # front of the brain points outward
        up = np.array([-s * np.sin(t), 0, np.cos(t)])
        f = self.faces[(self.faces[:, 0] < self.n_left) == (hemi == "left")]
        if cut:
            f = f[self.temporal[f].all(1)]
        p = self.xyz[f]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
        facing = normal @ toward
        order = np.argsort((p.mean(1) @ toward))
        order = order[facing[order] > 0]
        xy = np.column_stack([self.xyz @ right, self.xyz @ up])
        return xy, f[order], facing[order]


def temporal_lobe():
    """Vertices whose nearest Harvard-Oxford cortical voxel (mid-ribbon) is on the temporal lobe's
    upper or outer side."""
    from nilearn import datasets
    mesh = X.load_mesh()
    mid = np.concatenate([(mesh[f"white_{h}"][0] + mesh[f"pial_{h}"][0]) / 2 for h in ("left", "right")])
    ho = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", data_dir=str(S.F.DATA / "nilearn"))
    code = np.asarray(ho.maps.get_fdata()).astype(int)
    ijk = np.argwhere(code > 0)
    _, nearest = cKDTree(ijk @ ho.maps.affine[:3, :3].T + ho.maps.affine[:3, 3]).query(mid)
    names = np.array(ho.labels)[code[tuple(ijk[nearest].T)]]
    return np.isin(names, [n for n in ho.labels if n.startswith(("Temporal Pole", "Planum", "Heschl"))
                           or "Temporal Gyrus" in n])


def draw(ax, surf, hemi, values, cmap, norm, outlines=(), tilt=SIDE, cut=False):
    """Values (NaN = unlit) over sulcal grey. A face is coloured only if all three corners are lit."""
    xy, faces, facing = surf.view(hemi, tilt, cut)
    grey = np.where(surf.sulc[faces].mean(1) > 0, 0.74, 0.86)  # sulci darker than gyri
    rgb = np.repeat(grey[:, None], 3, 1)
    v = values[faces].mean(1)
    lit = np.isfinite(v)
    rgb[lit] = cmap(norm(v[lit]))[:, :3]
    # shape shading on the anatomy; kept weak on data so the colour still reads off the scale
    shade = 0.62 + 0.38 * facing ** 0.6
    rgb *= np.where(lit, 0.94 + 0.06 * facing, shade)[:, None]
    ax.add_collection(PolyCollection(xy[faces], facecolors=rgb, edgecolors=rgb, linewidths=0.15, rasterized=True))
    used_v = np.zeros(len(xy), bool)
    used_v[faces] = True
    for member, color in outlines:
        m = member[surf.faces]
        edges = []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # edge a-b lies inside, corner c outside
            e = surf.faces[m[:, a] & m[:, b] & ~m[:, c]][:, [a, b]]
            edges.append(xy[e[used_v[e].all(1)]])
        ax.add_collection(LineCollection(np.concatenate(edges), colors=color, linewidths=0.9, capstyle="round"))
    used = xy[np.unique(faces)]
    lo, hi = used.min(0), used.max(0)
    ax.set(xlim=(lo[0] - 1, hi[0] + 1), ylim=(lo[1] - 1, hi[1] + 1))
    ax.set_aspect("equal")
    ax.set_axis_off()
    return xy


def regions(sub, surf):
    """Boolean vertex masks of Heschl's gyrus and the superior temporal gyrus, tidied for drawing only."""
    code = np.fromfile(WEB / f"sub-{sub}" / "vertex_region.u8", np.uint8)
    of = lambda names: surf.tidy(np.isin(code, [i for i, (_, label) in enumerate(X.REGIONS) if label in names]))
    return {"Heschl's gyrus": of([S.HESCHL]), "STG": of(S.STG)}


def colorbar(fig, rect, cmap, norm, ticks, labels, text):
    cax = fig.add_axes(rect)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks(ticks, labels=labels)
    bar.ax.tick_params(labelsize=7.5, colors=SECONDARY, length=0, pad=2)
    cax.set_title(text, fontsize=8, color=INK, pad=4)


# --------------------------------------------------------------- fig 2: accuracy

def fig_accuracy(surf):
    import nibabel as nib
    d, out = paths(SHOWN)
    r, sig = np.load(out / "stage2.npz")["r_joint"], np.load(out / "stats.npz")["sig_joint"]
    norm = Normalize(0, R_MAX)
    anat = Anatomy(SHOWN)
    vol = anat.volume(r, sig)
    # slices through the auditory regions, evenly spaced, inferior to superior
    labels = S.region_labels(pd.read_csv(d / "voxels.csv"))
    aud = sig & np.isin(labels, S.REGIONS["all non-primary"] + [S.HESCHL])
    z = np.argwhere(np.isfinite(anat.volume(r, aud)))[:, 2]
    cuts = int(np.median(z)) + np.arange(-2, 3) * SLICE_STEP

    t1 = np.where(np.isnan(anat.t1) & binary_fill_holes(np.isfinite(anat.t1)), 0, anat.t1)  # ventricle holes -> dark

    HEIGHT = 6.1
    fig = plt.figure(figsize=(6.5, HEIGHT), facecolor="white")
    bx, by = anat.box[0], anat.box[1]
    w, gap = 0.184, 0.012
    x0 = (1 - 5 * w - 4 * gap) / 2
    aspect = (by.stop - by.start) / (bx.stop - bx.start)
    h = w * 6.5 * aspect / HEIGHT
    top = 0.955
    for i, k in enumerate(cuts):
        ax = fig.add_axes([x0 + i * (w + gap), top - h, w, h])
        ax.imshow(t1[bx, by, k].T, origin="lower", cmap="gray", vmin=-0.15, vmax=1.35, interpolation="bilinear")
        ax.imshow(vol[bx, by, k].T, origin="lower", cmap=BLUES, norm=norm, interpolation="nearest")
        ax.set_axis_off()
        ax.text(0.5, -0.02, f"{2 * (k - cuts[0]):+d} mm" if i else "lowest slice", transform=ax.transAxes, fontsize=7,
                color=SECONDARY, ha="center", va="top")
        if i == 0:
            ax.text(0.02, 0.97, "L", transform=ax.transAxes, fontsize=8, color=INK, va="top")
            ax.text(0.98, 0.97, "R", transform=ax.transAxes, fontsize=8, color=INK, va="top", ha="right")
    fig.text(x0, 0.985, "a", fontsize=10, weight="bold", color=INK, va="center")

    values = np.full(len(surf.xyz), np.nan)
    idx = np.fromfile(WEB / f"sub-{SHOWN}" / "vertex_index.u32", "<u4")
    values[idx] = np.fromfile(WEB / f"sub-{SHOWN}" / "vertex_r.f32", "<f4")
    masks = regions(SHOWN, surf)
    colors = {"Heschl's gyrus": INK, "STG": "#b9471b"}
    both = [(masks[n], colors[n]) for n in masks]
    rows = [("b", 0.372, 0.298, dict(tilt=SIDE), both[1:]),
            ("c", 0.105, 0.225, dict(tilt=ABOVE, cut=True), both)]
    for letter, bottom, height, view, lines in rows:
        for i, hemi in enumerate(("left", "right")):
            ax = fig.add_axes([0.03 + i * 0.49, bottom, 0.45, height])
            draw(ax, surf, hemi, values, BLUES, norm, lines, **view)
            if letter == "b":
                fig.text(0.255 + i * 0.49, bottom + height + 0.012, f"{hemi} hemisphere", fontsize=8, color=SECONDARY,
                         ha="center", va="center")
        if letter == "c":
            fig.text(0.5, bottom + height + 0.022, "temporal lobe from above, overlying lobes removed", fontsize=8, color=SECONDARY, ha="center", va="center")
        fig.text(x0, bottom + height + (0.012 if letter == "b" else 0.022), letter, fontsize=10, weight="bold",
                 color=INK, va="center")
    for x, name in ((0.04, "Heschl's gyrus"), (0.185, "STG")):
        fig.add_artist(plt.Line2D([x, x + 0.022], [0.04, 0.04], color=colors[name], linewidth=1.4))
        fig.text(x + 0.028, 0.04, {"STG": "superior temporal gyrus"}.get(name, name), fontsize=7.5, color=SECONDARY,
                 va="center")
    colorbar(fig, [0.62, 0.032, 0.33, 0.016], BLUES, norm, [0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"],
             "held-out prediction accuracy (r)")
    fig.savefig(FIGURES / "fig2_accuracy.png", dpi=300, facecolor="white")
    plt.close(fig)

    meta = json.loads((WEB / f"sub-{SHOWN}" / "meta.json").read_text())
    shown = np.isfinite(vol)
    assert shown.sum() == sig.sum() == meta["n_lit_voxels"] and len(idx) == meta["n_lit_vertices"]
    assert np.isclose(np.nanmax(vol), r[sig].max()) and np.isclose(np.nanmedian(vol), np.median(r[sig]))
    print(f"fig2: {sig.sum()} voxels, r median {np.nanmedian(vol):.3f} (meta {meta['median_lit_r']:.3f}), "
          f"max {np.nanmax(vol):.3f} (meta {meta['max_lit_r']:.3f}), above colour scale: {(r[sig] > R_MAX).sum()}, "
          f"below 0: {(r[sig] < 0).sum()}; {len(idx)} vertices, max {np.nanmax(values):.3f}; "
          f"{shown[:, :, cuts].sum()} voxels in the 5 slices (RAS k = {cuts.tolist()})")


# -------------------------------------------------------------- fig 4: listeners

def voxel_to_vertex(sub, mesh):
    """export_web's averaging matrix (vertices x voxels), cached."""
    f = S.OUT / f"sub-{sub}_vertex_map.npz"
    if not f.exists():
        d, out = paths(sub)
        ijk = pd.read_csv(d / "voxels.csv")[["i", "j", "k"]].values
        M, verts = X.vertex_map(mesh or X.load_mesh(), X.voxel_mni(sub, ijk), np.load(out / "stats.npz")["sig_joint"])
        full = coo_matrix(M)
        save_npz(f, coo_matrix((full.data, (verts[full.row], full.col)), shape=(2 * X_VERTS, len(ijk))))
    return load_npz(f).tocsr()


X_VERTS = 40962  # fsaverage6 vertices per hemisphere


def structural_share(sub, surf):
    """(smoothed share per vertex, whole-model share, vertices lit, vertices outside 0-100%)."""
    z = np.load(S.OUT / f"sub-{sub}_voxels.npz")
    structural = np.isin(z["groups"], S.STRUCTURAL)
    M = voxel_to_vertex(sub, None)
    r2 = np.zeros((2, M.shape[1]))
    r2[0, z["voxel"]], r2[1, z["voxel"]] = z["r2"][structural].sum(0), z["r2"].sum(0)
    lit = np.asarray(M.sum(1)).ravel() > 0
    num, den = (surf.smooth(np.where(lit, M @ x, np.nan)) for x in r2)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(den > 0, 100 * num / den, np.nan)
    return s, 100 * r2[0].sum() / r2[1].sum(), lit


def kernel_width(surf):
    """FWHM (mm, on the template's pial surface) of the neighbour averaging, around Heschl's gyrus."""
    hg = np.flatnonzero(regions(SHOWN, surf)["Heschl's gyrus"])[::40]
    A = surf.adjacent + identity(len(surf.xyz))
    A = (diags(1 / np.asarray(A.sum(1)).ravel()) @ A).tocsr()
    K = A[hg]
    for _ in range(SMOOTH_STEPS - 1):
        K = K @ A
    K = K.tocoo()
    d2 = ((surf.xyz[K.col] - surf.xyz[hg[K.row]]) ** 2).sum(1)
    var = np.bincount(K.row, K.data * d2) / 2  # per axis, two axes on the surface
    return 2.355 * np.sqrt(np.median(var))


def fig_listeners(surf):
    norm = Normalize(0, 100)
    fig = plt.figure(figsize=(6.5, 3.0), facecolor="white")
    w, gap, x0 = 0.186, 0.006, 0.045
    for i, sub in enumerate(S.SUBS):
        s, total, lit = structural_share(sub, surf)
        meta = json.loads((WEB / f"sub-{sub}" / "meta.json").read_text())
        idx = np.fromfile(WEB / f"sub-{sub}" / "vertex_index.u32", "<u4")
        assert np.array_equal(np.flatnonzero(lit), idx) and len(idx) == meta["n_lit_vertices"]
        print(f"fig4 {sub}: share {total:.1f}%; {lit.sum()} vertices; smoothed share median {np.nanmedian(s):.0f}%, "
              f"outside 0-100: {np.mean((s[lit] < 0) | (s[lit] > 100)):.1%}, undefined: {np.isnan(s[lit]).sum()}")
        heschl = regions(sub, surf)["Heschl's gyrus"]
        for row, hemi in enumerate(("left", "right")):
            ax = fig.add_axes([x0 + i * (w + gap), 0.605 - row * 0.315, w, 0.31])
            draw(ax, surf, hemi, s, SHARE, norm, [(heschl, INK)], tilt=ABOVE, cut=True)
            if i == 0:
                fig.text(0.022, 0.605 - row * 0.315 + 0.155, hemi, fontsize=8, color=SECONDARY, rotation=90, ha="center",
                         va="center")
        fig.text(x0 + i * (w + gap) + w / 2, 0.935, f"listener {i + 1}", fontsize=8.5, color=INK, ha="center")
        fig.text(x0 + i * (w + gap) + w / 2, 0.21, f"{total:.0f}%", fontsize=11, color=INK, ha="center")
    fig.add_artist(plt.Line2D([0.05, 0.072], [0.085, 0.085], color=INK, linewidth=1.2))
    fig.text(0.078, 0.085, "Heschl's gyrus", fontsize=7.5, color=SECONDARY, va="center")
    colorbar(fig, [0.33, 0.065, 0.40, 0.028], SHARE, norm, [0, 50, 100], ["all acoustic", "50%", "all structural"],
             "structural share of explained variance")
    fig.savefig(FIGURES / "fig4_listeners.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"fig4 smoothing: {SMOOTH_STEPS} passes, about {kernel_width(surf):.1f} mm FWHM on the pial template")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    surf = Surface()
    fig_accuracy(surf)
    fig_listeners(surf)


if __name__ == "__main__":
    main()
