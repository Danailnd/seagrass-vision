"""Synthetic change test: does a time-series method SEE change, and how fast? (a model that only memorised where
seagrass was would fail it)

Usage:  python scripts/synth_change.py [--areas sozopol nesebar] [--t0 2019-07-01]
Output: datapack/synthetic/<area>/packs/<pack>/<YYYYMMDD>.npz   raw dates >= t0 with the change painted in
        datapack/synthetic/<area>/clean/<YYYYMMDD>.npz           same for the cleaned per-date input (preprocess.py)
        datapack/synthetic/<area>/regions.tif + regions.json     1 loss_full, 2 loss_half, 3 gain, 4 control meadow

From --t0 on (and for every later date, so the change persists):
  loss_full  the 2nd-largest labelled meadow is ERASED: each clear pixel gets the full spectrum of a random clear
             other_shallow (sand) pixel of the SAME date and the same 1 m depth bin
  loss_half  the eastern half of the 3rd-largest meadow is erased the same way (smaller change)
  gain       labelled other_shallow blobs of about the loss_full size at the meadows' depths become seagrass: each
             pixel gets the spectrum of a random clear seagrass pixel (outside the changed meadows) of the same date/depth
  control    all other labelled meadows: unchanged (false-change check)
Donor pixels come from the same date, so haze, glint and season stay real; only the seabed changes.
The test area is never in the training set of the model that maps it (leave-one-area-out).
"""
import argparse, glob, json, os, sys
import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402

INVALID = (0, 1, 3, 8, 9, 10)


def regions(area):
    L, depth, water = rd(area, "labels.tif"), rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
    mid = rd(area, "meadow_id.tif")
    ids, cnt = np.unique(mid[(L == 2) & (mid > 0)], return_counts=True)
    order = ids[np.argsort(-cnt)]
    R = np.zeros(L.shape, np.uint8)
    full = (mid == order[1]) & (L == 2)
    R[full] = 1
    half = (mid == order[2]) & (L == 2)
    cols = np.nonzero(half)[1]; half &= np.arange(L.shape[1])[None, :] >= np.median(cols)
    R[half] = 2
    for i in order[3:].tolist() + [order[0]]:
        R[(mid == i) & (L == 2)] = 4
    d_lo, d_hi = np.percentile(depth[L == 2], [10, 90])
    cand = (L == 1) & water & (depth >= d_lo) & (depth <= d_hi)
    lab, n = ndimage.label(cand)
    sizes = ndimage.sum(cand, lab, range(1, n + 1))
    target, got = full.sum(), 0
    for k in np.argsort(-sizes):
        if got >= target:
            break
        R[(lab == k + 1) & (R == 0)] = 3; got += int(sizes[k])
    names = {1: "loss_full", 2: "loss_half", 3: "gain", 4: "control"}
    info = dict(meadow_full=int(order[1]), meadow_half=int(order[2]), control_meadows=[int(i) for i in order if i not in order[1:3]],
                px={names[k]: int((R == k).sum()) for k in names}, depth_range=[float(d_lo), float(d_hi)])
    return R, info


def paint(x, ok, R, L, dbin, rng):
    """x (B, H, W): copy donor spectra into the changed regions, per 1 m depth bin, same date. ok = clear pixel."""
    x = x.copy()
    for reg, donor_cls in ((1, 1), (2, 1), (3, 2)):
        tgt = (R == reg) & ok
        donor = (L == donor_cls) & ok & (R == 0 if donor_cls == 1 else (R == 4) | (R == 0))
        for b in np.unique(dbin[tgt]):
            t = np.flatnonzero((tgt & (dbin == b)).ravel())
            dpool = np.flatnonzero((donor & (np.abs(dbin - b) <= 1)).ravel())
            if len(dpool) < 20:
                dpool = np.flatnonzero(donor.ravel())
            if len(dpool) == 0:
                continue
            src = rng.choice(dpool, len(t))
            xf = x.reshape(x.shape[0], -1)
            xf[:, t] = xf[:, src]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar"])
    ap.add_argument("--t0", default="2019-07-01")
    a = ap.parse_args()
    t0 = a.t0.replace("-", "")
    for area in a.areas:
        od = os.path.join(ROOT, "synthetic", area)
        R, info = regions(area)
        L, depth = rd(area, "labels.tif"), rd(area, "depth.tif")
        dbin = np.floor(np.nan_to_num(depth, nan=-99)).astype(np.int32)
        with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
            prof = src.profile
        os.makedirs(od, exist_ok=True)
        with rasterio.open(os.path.join(od, "regions.tif"), "w", **(prof | dict(nodata=0))) as f:
            f.write(R, 1)
        info["t0"] = a.t0
        json.dump(info, open(os.path.join(od, "regions.json"), "w"), indent=1)
        print(area, info, flush=True)
        rng = np.random.default_rng(0)
        n = 0
        for f in sorted(glob.glob(os.path.join(ROOT, f"{area}_*", "*.npz"))):
            key = os.path.basename(f)[:-4]
            if key < t0:
                continue
            z = dict(np.load(f))
            z["x"] = paint(z["x"], ~np.isin(z["scl"], INVALID), R, L, dbin, rng)
            o = os.path.join(od, "packs", os.path.basename(os.path.dirname(f))); os.makedirs(o, exist_ok=True)
            np.savez(os.path.join(o, key + ".npz"), **z); n += 1
        m = 0
        for f in sorted(glob.glob(os.path.join(ROOT, "clean", area, "*.npz"))):
            key = os.path.basename(f)[:-4]
            if key < t0:
                continue
            z = dict(np.load(f))
            z["x"] = paint(z["x"], z["q"] == 0, R, L, dbin, rng)
            o = os.path.join(od, "clean"); os.makedirs(o, exist_ok=True)
            np.savez(os.path.join(o, key + ".npz"), **z); m += 1
        print(f"  {area}: painted {n} raw dates, {m} clean dates from {a.t0}", flush=True)


if __name__ == "__main__":
    main()
