"""Charts for the Music 108 paper (the brain figures are in src.paper_brains).

  fig1_pipeline   one held-out clip through the model: audio, features, weights, and
                  predicted against measured response in a single voxel
  fig3_shift      Heschl's gyrus against the superior temporal gyrus, per listener:
                  structural share, brightness alone, random two-number summaries,
                  and what the 32-band spectrum adds
  fig5_mert       CAMP against MERT, a learned music model, and every MERT layer

Everything plotted is read from saved outputs (src.encoding, src.feature_split,
src.feature_refit, src.mert_benchmark); nothing is fitted. Sized for a 6.5 in text column. Captions are
written in the paper, so the images carry no figure numbers.

Usage:
  python -m src.paper_figures            -> figures/paper/*.png
  python -m src.paper_figures --fig 3    only that one; needs just the result tables
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import feature_split as S
from . import features as F
from .figures import AXIS, BLUE, BLUES, FIGURES, GRID, INK, MUTED, ORANGE, ORANGES, SECONDARY

OUT = FIGURES / "paper"
LISTENER = "#b5b3aa"
VIOLET = "#4a3aa7"  # MERT
SUB = "001"  # the listener Figure 1 illustrates
N_CLIPS_SHOWN = 6


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"figures/paper/{name}.png", flush=True)


def clean(ax, keep=("left", "bottom")):
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)
        spine.set_color(AXIS)
    ax.tick_params(colors=SECONDARY, labelsize=7, length=0)


# ------------------------------------------------------------------ figure 1

def pipeline():
    cache = dict(np.load(F.CACHE / "clips.npz"))
    X, W, Y, _, sig = S.load(SUB, cache)
    order, _ = S.E.test_blocks(SUB)
    res = np.load(S.paths(SUB)[1] / "stage2.npz")
    voxel = int(np.argmax(np.where(sig, np.nan_to_num(res["r_joint"]), -1)))
    pred, meas = X @ np.asarray(W[:, voxel]), Y[:, voxel]
    r = np.corrcoef(pred, meas)[0, 1]
    assert np.isclose(r, res["r_joint"][voxel], atol=1e-3)

    event = F.all_events(SUB).drop_duplicates("clip_id").set_index("clip_id").loc[order[0]]
    audio = F.clip_audio(event.genre, event.track, event.start)
    z = {b: (cache[f"{b}/{order[0]}"] - res[f"feat_mean_{b}"]) / res[f"feat_std_{b}"] for b in F.BANDS}

    fig = plt.figure(figsize=(6.5, 3.75))
    title = lambda x, y, text: fig.text(x, y, text, fontsize=8.5, color=INK, weight="semibold")
    note = lambda x, y, text: fig.text(x, y, text, fontsize=7, color=SECONDARY, va="top", linespacing=1.35)

    title(0.03, 0.945, "Audio")
    ax = fig.add_axes([0.03, 0.66, 0.20, 0.22])
    t = np.arange(len(audio)) / F.SR
    edges = np.linspace(0, len(audio), 301).astype(int)
    lo, hi = (np.array([f(audio[a:b]) for a, b in zip(edges[:-1], edges[1:])]) for f in (np.min, np.max))
    ax.fill_between(t[edges[:-1]], lo, hi, color=INK, linewidth=0)
    ax.set(xlim=(0, F.CLIP_SEC), yticks=[], xticks=[0, 15], xticklabels=["0", "15 s"])
    clean(ax, ())
    note(0.03, 0.565, "540 clips, 10 genres\n480 to fit, 60 held out")

    title(0.33, 0.945, "68 features every 1.5 s")
    h = 0.40
    for band, cmap, y0, height, text in (("acoustic", BLUES, 0.555, 0.325, "60 acoustic\nspectrum, timbre,\nbrightness, pitch\nclass, loudness"),
                                         ("structural", ORANGES, 0.455, 0.075, "8 structural\nrhythm, key, roughness,\nharmonic change")):
        ax = fig.add_axes([0.33, y0, 0.135, height])
        ax.imshow(z[band].T, aspect="auto", origin="lower", cmap=cmap, vmin=-2, vmax=2, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        clean(ax, ())
        fig.text(0.475, y0 + height, text, fontsize=7, color=SECONDARY, va="top", linespacing=1.35)

    title(0.725, 0.945, "Regression weights")
    box = FancyBboxPatch((0.725, 0.66), 0.25, 0.22, boxstyle="round,pad=0,rounding_size=0.012", linewidth=0.8,
                         edgecolor=AXIS, facecolor="#f6f5f1", transform=fig.transFigure)
    fig.add_artist(box)
    fig.text(0.85, 0.77, "response = Σ weight × feature\nat 5 delays, 1.5 to 7.5 s", fontsize=7, color=INK,
             ha="center", va="center", linespacing=1.6)
    note(0.725, 0.635, "One set per voxel and listener.\nSeparate penalties for the\nacoustic and structural groups.")

    for a, b in (((0.245, 0.77), (0.315, 0.77)), ((0.655, 0.77), (0.71, 0.77))):
        fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9,
                                       color=SECONDARY, linewidth=1))

    n = N_CLIPS_SHOWN * S.E.TRS_PER_CLIP
    fig.text(0.03, 0.365, "Predicted and measured response to held-out clips", fontsize=8.5, color=INK,
             weight="semibold")
    ax = fig.add_axes([0.075, 0.115, 0.90, 0.215])
    time = np.arange(n) * F.TR
    for k in range(1, N_CLIPS_SHOWN):
        ax.axvline(k * F.CLIP_SEC - F.TR / 2, color=GRID, linewidth=0.8)
    ax.plot(time, meas[:n], color=MUTED, linewidth=1.2, label="measured fMRI")
    ax.plot(time, pred[:n], color=BLUE, linewidth=1.8, label="predicted")
    ax.set(xlim=(-F.TR / 2, n * F.TR - F.TR / 2), xticks=np.arange(0, n * F.TR + 1, 15))
    ax.set_xlabel(f"seconds (first {N_CLIPS_SHOWN} held-out clips)", fontsize=7, color=SECONDARY, labelpad=2)
    ax.set_ylabel("response (z)", fontsize=7, color=SECONDARY, labelpad=2)
    clean(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="center right", bbox_to_anchor=(0.985, 0.375), ncol=2,
               frameon=False, fontsize=7, labelcolor=SECONDARY, handlelength=1.5, columnspacing=1.2)
    save(fig, "fig1_pipeline")
    print(f"  listener {SUB}, best voxel ({voxel}): r = {r:.3f} over all 60 held-out clips; clip shown: {order[0]}")


# ------------------------------------------------------------------ figure 3

def shift():
    shares, change = pd.read_csv(S.OUT / "shares.csv", dtype={"sub": str}), pd.read_csv(S.OUT / "contrasts.csv")
    levels, refit = pd.read_csv(S.OUT / "refit_levels.csv", dtype={"sub": str}), pd.read_csv(S.OUT / "refit.csv")
    shares, change = (d[d.voxels == "significant"] for d in (shares, change))
    levels, refit = (d[d.voxels == "significant"] for d in (levels, refit))
    ends = ["Heschl's", "STG"]

    def from_refit(measure, features):
        lev = levels[(levels.measure == measure) & (levels.features == features)]
        row = refit[(refit.measure == measure) & (refit.features == features) & (refit.region == "STG")].iloc[0]
        return lev.pivot(index="sub", columns="region", values="percent")[ends], (row.change, row.lo, row.hi)

    s = shares[shares.features == "structural band"].pivot(index="sub", columns="region", values="share")[ends]
    c = change[(change.features == "structural band") & (change.region == "STG") & (change["sub"] == "mean")].iloc[0]
    pairs = levels[levels.features.str.startswith("random pair")]
    random = pairs.groupby(["sub", "region"]).percent.mean().unstack()[ends]
    each = refit[refit.features.str.startswith("random pair") & (refit.region == "STG")].change
    bright, bright_ci = from_refit("alone", "brightness")
    mel, mel_ci = from_refit("needed", "spectrum")
    beat = int((each >= bright_ci[0]).sum())

    panels = [("Musical structure", "share of explained\nvariance (%)", s, (c.change, c.lo, c.hi), ORANGE, (-5, 100)),
              ("Brightness alone", "% of acoustic model's\naccuracy reached", bright, bright_ci, BLUE, (-5, 130)),
              ("Random pair (control)", "% of acoustic model's\naccuracy reached", random, None, BLUE, (-5, 130)),
              ("32-band spectrum", "% of accuracy lost\nwhen it is removed", mel, mel_ci, BLUE, (-45, 50))]
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.7))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.295, wspace=0.78)
    for ax, (name, ylabel, d, ci, color, ylim) in zip(axes, panels):
        for sub in d.index:
            ax.plot([0, 1], d.loc[sub], color=LISTENER, linewidth=1, marker="o", markersize=3, zorder=2)
        m = d.mean()
        ax.plot([0, 1], m, color=color, linewidth=2.2, marker="o", markersize=6.5, markeredgecolor="white",
                markeredgewidth=1, zorder=3)
        if ylim[0] < 0:
            ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        for x, v, ha in ((-0.13, m.iloc[0], "right"), (1.13, m.iloc[1], "left")):
            ax.text(x, v, f"{v:.0f}".replace("-", "−"), fontsize=8, color=INK, weight="semibold", ha=ha, va="center")
        ax.set(xlim=(-0.48, 1.48), ylim=ylim, xticks=[0, 1], xticklabels=["Heschl's", "STG"])
        ax.set_ylabel(ylabel, fontsize=7, color=SECONDARY, labelpad=2, linespacing=1.25)
        ax.set_title(name, loc="left", x=-0.02, fontsize=8, color=INK, weight="semibold", pad=10)
        clean(ax, ("bottom",))
        ax.tick_params(axis="x", pad=4)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        up = int((d.iloc[:, 1] > d.iloc[:, 0]).sum())
        way = f"up in {up} of 5" if m.iloc[1] > m.iloc[0] else f"down in {5 - up} of 5"
        delta = ci[0] if ci else each.mean()
        second = f"[{ci[1]:+.1f}, {ci[2]:+.1f}]" if ci else f"{beat} of {len(each)} pairs match\nbrightness's change"
        text = f"{delta:+.1f} points\n{second}" + (f"\n{way}" if ci else "")
        ax.text(0.5, -0.19, text.replace("-", "−"), transform=ax.transAxes, fontsize=7, color=SECONDARY, ha="center",
                va="top", linespacing=1.35)
    save(fig, "fig3_shift")
    for (name, _, d, ci, *_), in zip(panels):
        print(f"  {name}: {d.mean().round(1).tolist()}  change {np.round(ci, 1).tolist() if ci else round(each.mean(), 1)}")
    print(f"  random pairs: change {each.min():.1f} to {each.max():.1f}; {beat} of {len(each)} reach brightness's")


# ------------------------------------------------------------------ figure 5

def mert():
    scores = pd.read_csv(F.DATA / "derivatives" / "mert" / "comparison.csv", dtype={"sub": str})
    layers = pd.read_csv(F.DATA / "derivatives" / "mert" / "layers.csv")
    cell = lambda region, measure: scores[(scores.region == region) & (scores.measure == measure)].set_index("sub")
    percent = lambda v, sign="": f"{100 * v:{sign}.1f}".replace("-", "−")

    fig = plt.figure(figsize=(6.5, 2.75))
    ax = fig.add_axes([0.075, 0.30, 0.415, 0.56])
    names = [("auditory cortex", "All auditory cortex"), ("Heschl's", "Heschl's"), ("STG", "STG")]
    for k, (region, label) in enumerate(names):
        a, b, d = (cell(region, m) for m in ("CAMP", "MERT", "MERT - CAMP"))
        x = np.array([0, 1]) + 2.2 * k
        for sub in a.index.drop("mean"):
            ax.plot(x, [100 * a.r2[sub], 100 * b.r2[sub]], color=LISTENER, linewidth=1, marker="o", markersize=3, zorder=2)
        m = [100 * a.r2["mean"], 100 * b.r2["mean"]]
        ax.plot(x, m, color=SECONDARY, linewidth=1.6, zorder=3)
        for xi, v, color, ha, dx in ((x[0], m[0], BLUE, "right", -0.16), (x[1], m[1], VIOLET, "left", 0.16)):
            ax.plot(xi, v, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1, zorder=4)
            ax.text(xi + dx, v, f"{v:.1f}", fontsize=8, color=INK, weight="semibold", ha=ha, va="center")
        up = int((d.r2.drop("mean") > 0).sum())
        ax.text(x.mean(), -0.16, label, transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK,
                weight="semibold", ha="center", va="top")
        ax.text(x.mean(), -0.265, f"{percent(d.r2['mean'], '+')} points\n[{percent(d.lo['mean'], '+')}, "
                f"{percent(d.hi['mean'], '+')}]\nup in {up} of 5", transform=ax.get_xaxis_transform(), fontsize=7,
                color=SECONDARY, ha="center", va="top", linespacing=1.35)
    ax.set(xlim=(-0.75, 6.15), ylim=(0, 18), xticks=[x + 2.2 * k for k in range(3) for x in (0, 1)],
           xticklabels=["CAMP", "MERT"] * 3)
    ax.set_ylabel("variance explained in\nheld-out responses (%)", fontsize=7, color=SECONDARY, labelpad=2, linespacing=1.25)
    ax.set_title("Hand-built against learned features", loc="left", fontsize=8, color=INK, weight="semibold", pad=8)
    clean(ax, ("bottom",))
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    for left, region in ((0.565, "Heschl's"), (0.79, "STG")):
        ax = fig.add_axes([left, 0.30, 0.195, 0.56])
        table = 100 * layers[layers.region == region].pivot(index="sub", columns="layer", values="r2")
        for sub in table.index:
            ax.plot(table.columns, table.loc[sub], color=LISTENER, linewidth=1, zorder=2)
        ax.plot(table.columns, table.mean(), color=VIOLET, linewidth=2, marker="o", markersize=4,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        base = 100 * cell(region, "CAMP").r2["mean"]
        ax.axhline(base, color=BLUE, linewidth=1.5, linestyle=(0, (4, 2)), zorder=1)
        ax.text(6, base - 0.45, "CAMP", fontsize=7, color=SECONDARY, ha="center", va="top")
        ax.set(xlim=(-0.6, 12.6), ylim=(0, 18), xticks=[0, 3, 6, 9, 12])
        ax.set_title(f"MERT by layer, {region}", loc="left", fontsize=8, color=INK, weight="semibold", pad=8)
        ax.set_xlabel("MERT layer", fontsize=7, color=SECONDARY, labelpad=3)
        clean(ax, ("bottom",))
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
    save(fig, "fig5_mert")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", type=int, choices=[1, 3, 5], help="draw only this figure")
    fig = ap.parse_args().fig
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    for n, draw in ((1, pipeline), (3, shift), (5, mert)):
        if fig in (None, n):
            draw()


if __name__ == "__main__":
    main()
