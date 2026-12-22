"""Known-meadow prior: lenient near the mapped (ground-truth) meadows, strict everywhere else.

Usage:  python scripts/prior_map.py --run w365_temporalF_all_d7 [--areas ...] [--png burgas]
Input:  datapack/timeseries_rolling/<run>/<area>/<YYYYMMDD>_seagrass_prob.tif   (uint8 p*254, 255 = not seen)
        datapack/labels_<area>/labels.tif (2 = seagrass), meadow_id.tif (mapped meadows, Berov et al. 2022)
Output: datapack/timeseries_rolling/<run>_prior/<area>/<YYYYMMDD>_seagrass_prob.tif   decision-calibrated probability
        .../<YYYYMMDD>_candidate.tif   1 = candidate NEW meadow (far from the mapped ones, passed every test)
        datapack/prior_<area>.png      before / after (with --png)

The model output is not changed; only how much evidence we demand depends on where the pixel is:
  threshold t(d) = 0.5 within NEAR m of a mapped meadow (its edge may grow or shrink freely, so real change shows),
                   rising linearly to T_FAR at FAR m and beyond.
  A pixel far from the mapped meadows (d > NEAR) only counts as seagrass when it belongs to a blob that
    - is >= MIN_HA hectares,
    - passed its threshold in PERSIST consecutive windows (centred, clamped at the ends),
    - has mean probability >= T_FAR.
  Such blobs are "candidate new meadows", written to *_candidate.tif.
The written probability is rescaled so that t(d) maps to 0.5 (p < t -> 0.5 p/t, p >= t -> 0.5 + 0.5 (p-t)/(1-t)),
and rejected far pixels are capped at 0.39, so meadow_objects.py / build_tiles.py work on it unchanged.
"""
import argparse, glob, os, sys
import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402

NEAR, FAR, T_NEAR, T_FAR, MIN_HA, PERSIST = 200.0, 500.0, 0.5, 0.85, 1.0, 3


def thresholds(area, shape):
    p = os.path.join(ROOT, f"labels_{area}", "meadow_id.tif")
    known = rd(area, "labels.tif") == 2
    if os.path.exists(p):
        known |= rd(area, "meadow_id.tif") > 0
    d = ndimage.distance_transform_edt(~known) * 10 if known.any() else np.full(shape, 1e9)
    t = T_NEAR + (T_FAR - T_NEAR) * np.clip((d - NEAR) / (FAR - NEAR), 0, 1)
    return t, d > NEAR


def rescale(p, t):
    return np.where(p < t, 0.5 * p / t, 0.5 + 0.5 * (p - t) / (1 - t))


def apply(area, run, out_run):
    src = os.path.join(ROOT, "timeseries_rolling", run, area)
    fs = sorted(glob.glob(os.path.join(src, "2*_seagrass_prob.tif")))
    if not fs:
        return None
    prof = rasterio.open(fs[0]).profile
    raw = np.stack([rasterio.open(f).read(1) for f in fs])
    seen = (raw != 255) & rd(area, "water.tif").astype(bool)[None]    # no-go water (lakes, ports) added after predict
    P = np.where(seen, raw / 254.0, 0.0).astype(np.float32)
    t, far = thresholds(area, P.shape[1:])
    hit = P >= t
    od = os.path.join(ROOT, "timeseries_rolling", out_run, area); os.makedirs(od, exist_ok=True)
    stats = []
    for k, f in enumerate(fs):
        lo, hi = max(0, k - PERSIST // 2), min(len(fs), k - PERSIST // 2 + PERSIST)
        lo = max(0, hi - PERSIST)
        pers = hit[lo:hi].all(0)                                   # passed in PERSIST consecutive windows
        lab, n = ndimage.label(pers & far & hit[k])
        cand = np.zeros_like(pers)
        if n:
            idx = np.arange(1, n + 1)
            size = ndimage.sum(np.ones_like(lab), lab, idx) * 0.01
            mp = ndimage.mean(P[k], lab, idx)
            ok = np.zeros(n + 1, bool); ok[1:] = (size >= MIN_HA) & (mp >= T_FAR)
            cand = ok[lab]
        q = rescale(P[k], t)
        q[far & ~cand] = np.minimum(q[far & ~cand], 0.39)
        o = np.round(q * 254).astype(np.uint8); o[~seen[k]] = 255
        key = os.path.basename(f)[:8]
        with rasterio.open(os.path.join(od, f"{key}_seagrass_prob.tif"), "w", **prof) as g:
            g.write(o, 1)
        c = cand.astype(np.uint8); c[~seen[k]] = 255
        with rasterio.open(os.path.join(od, f"{key}_candidate.tif"), "w", **prof) as g:
            g.write(c, 1)
        stats.append(((P[k] >= 0.5) & seen[k]).sum() * 0.01 - ((q >= 0.5) & seen[k]).sum() * 0.01)
    print(f"{area}: {len(fs)} windows, removed {np.mean(stats):.0f} ha per window on average", flush=True)
    return fs


def png(area, run, out_run, years=("2019", "2020")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from error_gallery import mean_prob, rgb
    before, after = mean_prob(run, area, years), mean_prob(out_run, area, years)
    cand = mean_prob(out_run, area, years, "candidate") * 254
    img = rgb(area, years)
    known = rd(area, "labels.tif") == 2
    mp = os.path.join(ROOT, f"labels_{area}", "meadow_id.tif")
    if os.path.exists(mp):
        known |= rd(area, "meadow_id.tif") > 0
    edge = known & ~ndimage.binary_erosion(known, iterations=2)
    t, far = thresholds(area, known.shape)
    ring = far & ~ndimage.binary_erosion(far, iterations=2)
    fig, ax = plt.subplots(1, 2, figsize=(16, 8.5))
    for a, m, ttl in ((ax[0], before, "before: model, threshold 0.5 everywhere"),
                      (ax[1], after, "after: known-meadow prior (strict away from mapped meadows)")):
        a.imshow(img if img is not None else np.zeros(known.shape))
        ov = np.zeros(known.shape + (4,))
        ov[m >= 0.5] = (0.1, 0.9, 0.2, 0.6)
        if m is after:
            ov[(cand >= 0.5)] = (1.0, 0.6, 0.0, 0.8)
            ov[ring] = (1, 1, 1, 0.35)
        ov[edge] = (1, 0.1, 0.8, 1)
        a.imshow(ov)
        ha = (m >= 0.5).sum() * 0.01
        out = ((m >= 0.5) & ~ndimage.binary_dilation(known, iterations=5)).sum() * 0.01
        a.set_title(f"{ttl}\n{area} 2019-2020 mean: seagrass {ha:.0f} ha, of which {out:.0f} ha > 50 m from mapped meadows")
        a.axis("off")
    fig.text(0.5, 0.02, "green = seagrass (p>=0.5)   magenta = mapped meadows (ground truth)   "
             f"white = {NEAR:.0f} m lenient zone edge   orange = candidate new meadow", ha="center")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    p = os.path.join(ROOT, f"prior_{area}.png"); plt.savefig(p, dpi=110); print("wrote", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="w365_temporalF_all_d7")
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    ap.add_argument("--png", nargs="*", default=[])
    a = ap.parse_args()
    out_run = a.run + "_prior"
    for area in a.areas:
        apply(area, a.run, out_run)
    for area in a.png:
        png(area, a.run, out_run)


if __name__ == "__main__":
    main()
