"""Full-grid multi-date composite images (the Random Forest features, but for every pixel) -> U-Net input.

Usage:  python scripts/composites.py [area ...] [--years 2017 2020]      (needs CUDA for fast quantiles)
Output: datapack/composites/<area>_<y0>_<y1>.npz   X float16 (C, H, W) normalised per area, names (C,)

Per pixel over its clear dates: median / p20 / p80 of raw coastal, blue, green, red, rededge1, nir, swir16;
sun-glint-corrected coastal/blue/green/red (Hedley, deep-water regression on NIR per date); log band ratios
with the deep-water signal removed; summer / winter medians of corrected blue and green; number of clear dates.
Normalisation: per area, (x - median) / IQR over water at 0..-15 m (no labels used), NaN -> 0.
Depth is NOT an input.
"""
import argparse, glob, os, sys, time
import numpy as np
import rasterio
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402

ROOT = "datapack"
INVALID = (0, 1, 3, 8, 9, 10)
RAW = ["coastal", "blue", "green", "red", "rededge1", "nir", "swir16"]
VIS = ["coastal", "blue", "green", "red"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def rd(area, name):
    return rasterio.open(os.path.join(ROOT, f"labels_{area}", name)).read(1)


def nanq(a, qs, chunk=300_000):
    """a: (T, N) float16 numpy with NaN -> list of (N,) float32 quantiles, on the GPU in pixel chunks."""
    out = [np.empty(a.shape[1], np.float32) for _ in qs]
    q = torch.tensor(qs, device=DEV, dtype=torch.float32)
    for s in range(0, a.shape[1], chunk):
        t = torch.from_numpy(a[:, s:s + chunk]).to(DEV).float()
        r = torch.nanquantile(t, q, dim=0).cpu().numpy()
        for k in range(len(qs)):
            out[k][s:s + chunk] = r[k]
    return out


def build(area, years, files=None, out=None):
    """files / out: optional explicit date files and output path (scripts/rolling_composites.py)."""
    depth, water = rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
    H, W = depth.shape
    rng = np.random.default_rng(0)
    ref_all = np.flatnonzero((water & (depth < -20)).ravel())
    ref = rng.choice(ref_all, min(5000, len(ref_all)), replace=False)
    packs = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(ROOT, f"{area}_*", "meta.txt")))
    bands = open(os.path.join(packs[0], "meta.txt")).read().split("bands=")[1].split()[0].split(",")
    files = files or sorted(f for p in packs for f in glob.glob(os.path.join(p, "*.npz"))
                   if years[0] <= int(os.path.basename(f)[:4]) <= years[1])
    T, N = len(files), H * W
    raw = {b: np.full((T, N), np.nan, np.float16) for b in RAW}
    cor = {b: np.full((T, N), np.nan, np.float16) for b in VIS}
    lgd = {b: np.full((T, N), np.nan, np.float16) for b in VIS}
    months = np.zeros(T, int)
    t0 = time.time()
    for t, f in enumerate(files):
        d = np.load(f)
        x, scl, off = d["x"], d["scl"].ravel(), int(d["offset"])
        months[t] = int(str(d["date"])[5:7])
        ok = ~np.isin(scl, INVALID)
        okr = ok[ref] & (scl[ref] == 6)
        R = {b: (x[bands.index(b)].ravel().astype(np.float32) + off) / 1e4 for b in RAW}
        for b in RAW:
            raw[b][t, ok] = R[b][ok]
        if okr.sum() < 200:
            continue
        nr = R["nir"][ref][okr]; nmin = np.percentile(nr, 2)
        for b in VIS:
            vr = R[b][ref][okr]
            k = np.cov(vr, nr)[0, 1] / max(np.var(nr), 1e-12)
            c = R[b] - k * (R["nir"] - nmin)
            deep_sig = np.median(vr - k * (nr - nmin))
            cor[b][t, ok] = c[ok]
            lgd[b][t, ok] = np.log(np.maximum(c - deep_sig, 1e-4))[ok]
        if t % 25 == 0:
            print(f"  {area}: date {t + 1}/{T}  {time.time() - t0:.0f}s", flush=True)

    feats, names = [], []
    def add(a, n):
        feats.append(a.astype(np.float32)); names.append(n)
    for b in RAW:
        p20, p50, p80 = nanq(raw[b], [0.2, 0.5, 0.8])
        add(p50, f"raw_{b}_med"); add(p20, f"raw_{b}_p20"); add(p80, f"raw_{b}_p80")
    for b in VIS:
        p20, p50, p80 = nanq(cor[b], [0.2, 0.5, 0.8])
        add(p50, f"cor_{b}_med"); add(p20, f"cor_{b}_p20"); add(p80, f"cor_{b}_p80")
    for i, j in [("coastal", "green"), ("blue", "green"), ("green", "red"), ("blue", "red")]:
        diff = (lgd[i].astype(np.float32) - lgd[j].astype(np.float32)).astype(np.float16)
        add(nanq(diff, [0.5])[0], f"lnratio_{i}_{j}")
    summer, winter = np.isin(months, [5, 6, 7, 8, 9]), np.isin(months, [11, 12, 1, 2, 3])
    for b in ["blue", "green"]:
        s = nanq(cor[b][summer], [0.5])[0] if summer.any() else np.full(N, np.nan, np.float32)
        w = nanq(cor[b][winter], [0.5])[0] if winter.any() else np.full(N, np.nan, np.float32)
        add(s, f"cor_{b}_summer"); add(w, f"cor_{b}_winter"); add(s - w, f"cor_{b}_summer_minus_winter")
    add((~np.isnan(raw["green"])).sum(0).astype(np.float32), "n_clear")
    X = np.stack(feats).reshape(len(feats), H, W)
    zone = water & (depth >= -15) & (depth <= 0)
    for c in range(len(X)):                                 # per-area robust normalisation, no labels used
        v = X[c][zone]; v = v[~np.isnan(v)]
        med = np.median(v); iqr = np.percentile(v, 75) - np.percentile(v, 25)
        X[c] = (X[c] - med) / (iqr if iqr > 0 else 1)
    X = np.nan_to_num(np.clip(X, -20, 20)).astype(np.float16)
    out = out or os.path.join(ROOT, "composites", f"{area}_{years[0]}_{years[1]}.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, X=X, names=np.array(names))
    print(f"  {area}: {X.shape} from {T} dates ({time.time() - t0:.0f}s) -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    ap.add_argument("--years", type=int, nargs=2, default=[2017, 2020])
    a = ap.parse_args()
    for area in a.areas or AREAS:
        if not os.path.exists(os.path.join(ROOT, f"labels_{area}", "labels.tif")):
            print(f"{area}: no labels, skipped"); continue
        build(area, a.years)


if __name__ == "__main__":
    main()
