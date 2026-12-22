"""Worst errors of the held-out temporal models: big false-seagrass blobs and missed meadows, side by side.

Usage:  python scripts/error_gallery.py --runs w365_temporal2_d7 w365_temporal3_d7 [--years 2019 2020]
Output: datapack/error_gallery.png + datapack/error_gallery.json
Map per run = mean seagrass_prob over the rolling dates in --years (labels are 2017-2020 field truth).
False blob: connected p>=0.5 area (in the FIRST run) with no labelled meadow within 100 m; ranked by hectares.
Missed meadow: labelled meadow (meadow_id) with the lowest share of pixels at p>=0.5 in the first run.
"""
import argparse, glob, json, os
import numpy as np
import rasterio
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "datapack"


def mean_prob(run, area, years, suffix="seagrass_prob"):
    fs = [f for f in sorted(glob.glob(f"{R}/timeseries_rolling/{run}/{area}/*_{suffix}.tif"))
          if os.path.basename(f)[:4] in years]
    if not fs:
        return None
    st = np.stack([rasterio.open(f).read(1).astype(np.float32) for f in fs])
    st[st == 255] = np.nan                       # uint8 p*254, 255 = not seen
    with np.errstate(all="ignore"):
        m = np.nanmean(st, 0) / 254
    return np.nan_to_num(m, nan=0.0)


def rgb(area, years):
    acc, n = None, None
    for f in sorted(glob.glob(f"{R}/clean/{area}/*.npz")):
        b = os.path.basename(f)
        if b[:4] not in years or not ("05" <= b[4:6] <= "09"):
            continue
        d = np.load(f)
        ok = d["q"] == 0
        if ok.mean() < 0.3:
            continue
        x = d["x"][[3, 2, 1]].astype(np.float32) / 1e4
        if acc is None:
            acc, n = np.zeros_like(x), np.zeros(ok.shape, np.float32)
        acc += x * ok; n += ok
    im = acc / np.maximum(n, 1)
    lo, hi = np.percentile(im[:, n > 0], 2), np.percentile(im[:, n > 0], 98) * 0.6   # water-friendly stretch
    return np.clip((im - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["w365_temporal2_d7", "w365_temporal3_d7"])
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    ap.add_argument("--years", nargs="+", default=["2019", "2020"])
    ap.add_argument("--n_fp", type=int, default=2)
    ap.add_argument("--n_miss", type=int, default=1)
    a = ap.parse_args()
    cases, report = [], []
    for area in a.areas:
        lab = f"{R}/labels_{area}"
        rd = lambda n: rasterio.open(f"{lab}/{n}").read(1)
        L, water, depth, mid = rd("labels.tif"), rd("water.tif").astype(bool), rd("depth.tif"), rd("meadow_id.tif")
        P = {r: mean_prob(r, area, a.years) for r in a.runs}
        rock = mean_prob(a.runs[-1], area, a.years, "rock")
        img = rgb(area, a.years)
        sg = L == 2
        near = ndimage.binary_dilation(sg, iterations=10)
        p0 = P[a.runs[0]]
        comp, n = ndimage.label((p0 >= 0.5) & water)
        stats = []
        for i, sl in enumerate(ndimage.find_objects(comp), 1):
            m = comp[sl] == i
            if near[sl][m].any():
                continue
            ha = m.sum() * 0.01
            dep = depth[sl][m]
            stats.append(dict(kind="false seagrass", area=area, ha=round(ha, 1), sl=sl,
                              depth_med=round(float(np.nanmedian(dep)), 1),
                              on_sand_label=int((L[sl][m] == 1).sum()), unlabelled=round(float((L[sl][m] == 255).mean()), 2),
                              **{f"p_{r}": round(float(P[r][sl][m].mean()), 2) for r in a.runs if P[r] is not None},
                              **({"rock_p_last": round(float(rock[sl][m].mean()), 2)} if rock is not None else {})))
        stats.sort(key=lambda s: -s["ha"])
        tot = sum(s["ha"] for s in stats)
        report.append(dict(area=area, false_blobs=len(stats), false_ha=round(tot, 1),
                           meadow_ha=round(sg.sum() * 0.01, 1)))
        cases += stats[:a.n_fp]
        misses = []
        for k in np.unique(mid[mid > 0]):
            m = mid == k
            if m.sum() < 30:
                continue
            rec = float((p0[m] >= 0.5).mean())
            ys, xs = np.where(m)
            sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
            misses.append(dict(kind="missed meadow", area=area, ha=round(m.sum() * 0.01, 1), sl=sl, meadow=int(k),
                               found_share=round(rec, 2), depth_med=round(float(np.nanmedian(depth[m])), 1),
                               **{f"p_{r}": round(float(P[r][m].mean()), 2) for r in a.runs if P[r] is not None}))
        misses.sort(key=lambda s: s["found_share"] - 0.002 * s["ha"])
        cases += misses[:a.n_miss]
        for c in cases:
            if c["area"] == area and "_ctx" not in c:
                c["_ctx"] = (img, P, sg, water, rock)

    fig, axes = plt.subplots(len(cases), 1 + len(a.runs), figsize=(4.2 * (1 + len(a.runs)), 4.0 * len(cases)))
    for row, c in zip(np.atleast_2d(axes), cases):
        img, P, sg, water, rock = c.pop("_ctx")
        sl = c.pop("sl")
        cy, cx = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
        h = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) // 2 + 40
        h = min(max(h, 60), 200)
        y0, y1 = max(cy - h, 0), min(cy + h, img.shape[0]); x0, x1 = max(cx - h, 0), min(cx + h, img.shape[1])
        w = (slice(y0, y1), slice(x0, x1))
        km = (x1 - x0) * 10 / 1000
        row[0].imshow(img[w]); row[0].contour(sg[w], [0.5], colors="yellow", linewidths=1.2)
        row[0].set_title(f"{c['area']}: {c['kind']} {c['ha']} ha\nsatellite, yellow = mapped meadow ({km:.1f} km wide)", fontsize=9)
        for ax, r in zip(row[1:], a.runs):
            p = np.ma.masked_where(~water[w], P[r][w])
            ax.imshow(img[w]); ax.imshow(p, cmap="Greens", vmin=0, vmax=1, alpha=0.75)
            ax.contour(sg[w], [0.5], colors="yellow", linewidths=1.2)
            if r == a.runs[-1] and rock is not None:
                ax.contour(rock[w] >= 0.5, [0.5], colors="saddlebrown", linewidths=1)
            ax.set_title(f"{r.replace('w365_temporal', 'v').replace('_d7', ' + depth cap')}  mean p {c.get('p_' + r, '-')}", fontsize=9)
        for ax in row:
            ax.set_xticks([]); ax.set_yticks([])
        report.append({k: v for k, v in c.items()})
    plt.tight_layout()
    plt.savefig(f"{R}/error_gallery.png", dpi=80)
    json.dump(report, open(f"{R}/error_gallery.json", "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
