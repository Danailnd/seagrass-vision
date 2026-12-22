"""Preprocessing layer: raw data pack -> cleaned images + a per-pixel quality code for every date.

Downstream rule (model training AND prediction): use a pixel only where q == 0, and only on dates with usable == true.

Usage:  python scripts/preprocess.py                 # every area that has packs + labels
        python scripts/preprocess.py sozopol         # one area
Output: datapack/clean/<area>/<YYYYMMDD>.npz   x  int16 (C,H,W) reflectance x 1e4, glint-corrected visible bands
                                               q  uint8 (H,W) quality code (below)
        datapack/clean/<area>/dates.json       per date: usable, usable % of the seagrass zone, glint, turbidity, ...

Quality codes (first matching rule wins):
  0 good
  1 no data            (outside the satellite swath)
  2 cloud              (SCL: cloud medium/high, cirrus, cloud shadow, saturated)
  3 near cloud         (within 100 m of a cloud or shadow; cloud edges and haze are often missed by SCL)
  4 sun glint          (SWIR more than 0.025 above this pixel's own median over all its clear dates. SWIR cannot
                        see under water at all, so a TEMPORARY rise can only be the surface: glint, foam, wakes.
                        Permanent effects (mixed land/water pixels at the shore) cancel against the pixel's median.
                        NIR is not used: seagrass leaves near the surface reflect NIR in summer.)
  5 turbid date        (the whole date: clear deep water is much brighter than usual for this area -> sediment
                        or plankton hides the seabed; all water pixels of that date)
  6 not water          (land, by the multi-date water mask)
Date usable = at least 30 % of the seagrass zone (water, 0 to -15 m) is q == 0.

Corrections on good pixels (APPLY_GLINT_CORRECTION, currently OFF: values stay as delivered):
  sun glint (Hedley et al. 2005 with SWIR, as Kay et al. 2009 recommend for shallow water): per date, regress each
  visible band on SWIR over clear deep water, then subtract slope x (SWIR - this pixel's median SWIR).
  Bands kept: coastal, blue, green, red, rededge1 (corrected), nir, swir16 (as is).
"""
import glob, json, os, sys, time
import numpy as np
import rasterio
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402

ROOT = "datapack"
OUT_BANDS = ["coastal", "blue", "green", "red", "rededge1", "nir", "swir16"]
CORRECT = ["coastal", "blue", "green", "red", "rededge1"]
APPLY_GLINT_CORRECTION = False   # off: on 2018-07-07 it washed out real seabed contrast (checked visually); masking only
CLOUD = (1, 3, 8, 9, 10)
GLINT_MAX = 0.025
CLOUD_BUFFER_PX = 10          # 100 m
TURBID_FACTOR = 1.6           # deep-water green brighter than 1.6 x this area's typical -> turbid date
MIN_USABLE = 0.30
QCODES = {0: "good", 1: "no data", 2: "cloud", 3: "near cloud", 4: "sun glint", 5: "turbid date", 6: "not water"}


def rd(area, name):
    return rasterio.open(os.path.join(ROOT, f"labels_{area}", name)).read(1)


def process_area(area):
    packs = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(ROOT, f"{area}_*", "meta.txt")))
    bands = open(os.path.join(packs[0], "meta.txt")).read().split("bands=")[1].split()[0].split(",")
    water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
    zone = water & (depth >= -15)
    rng = np.random.default_rng(0)
    deep_all = np.flatnonzero((water & (depth < -20)).ravel())
    if len(deep_all) < 2000:                 # no deep water in the box (e.g. Tendra Bay): use its deepest 10 % instead
        ok = water & np.isfinite(depth)
        cut = np.percentile(depth[ok], 10)
        deep_all = np.flatnonzero((ok & (depth <= cut)).ravel())
        print(f"  {area}: no water below -20 m, glint/turbidity reference = deepest 10 % (<= {cut:.1f} m)", flush=True)
    ref = rng.choice(deep_all, min(20000, len(deep_all)), replace=False)
    od = os.path.join(ROOT, "clean", area); os.makedirs(od, exist_ok=True)
    files = sorted(f for p in packs for f in glob.glob(os.path.join(p, "*.npz")))
    info, t0 = [], time.time()
    # pass 1: each pixel's own median SWIR over its clear dates (reference for "temporary" surface effects)
    sw = np.full((len(files),) + water.shape, np.nan, np.float16)
    for n, f in enumerate(files):
        d = np.load(f)
        v = (d["x"][bands.index("swir16")].astype(np.float32) + int(d["offset"])) / 1e4
        v[np.isin(d["scl"], (0,) + CLOUD)] = np.nan
        sw[n] = v
    swir_med = np.empty(water.shape, np.float32)
    for r0 in range(0, water.shape[0], 64):
        swir_med[r0:r0 + 64] = np.nanmedian(sw[:, r0:r0 + 64].astype(np.float32), 0)
    del sw
    swir_med = np.nan_to_num(swir_med, nan=float(np.nanmedian(swir_med)))
    print(f"  {area}: SWIR reference from {len(files)} dates ({time.time() - t0:.0f}s)", flush=True)
    for n, f in enumerate(files):
        d = np.load(f)
        x, scl, off = d["x"], d["scl"], int(d["offset"])
        key = os.path.basename(f)[:-4]
        R = {b: (x[bands.index(b)].astype(np.float32) + off) / 1e4 for b in OUT_BANDS}
        q = np.zeros(scl.shape, np.uint8)
        cloud = np.isin(scl, CLOUD)
        near = binary_dilation(cloud, iterations=CLOUD_BUFFER_PX) & ~cloud
        # glint reference: clear deep water this date
        rs = scl.ravel()[ref]; okr = (rs == 6) & ~near.ravel()[ref]
        rec = dict(key=key, date=str(d["date"]), pack=os.path.basename(os.path.dirname(f)))
        excess = R["swir16"] - swir_med                      # temporary surface brightening
        if okr.sum() >= 200:
            ex_r = excess.ravel()[ref][okr]
            slopes = {}
            for b in CORRECT:
                v = R[b].ravel()[ref][okr]
                k = float(np.clip(np.cov(v, ex_r)[0, 1] / max(np.var(ex_r), 1e-12), 0, 3))
                slopes[b] = round(k, 3)
                if APPLY_GLINT_CORRECTION:
                    R[b] = R[b] - k * excess
            rec.update(slopes=slopes,
                       deep_green=round(float(np.median(R["green"].ravel()[ref][okr])), 4),
                       glint_median=round(float(np.median(ex_r)), 4))
            glint = water & (excess > GLINT_MAX)
        else:                                    # no clear deep water: can't correct or judge glint
            rec.update(slopes=None, deep_green=None, glint_median=None)
            glint = water.copy()
        # order matters: later assignments win, so assign lowest priority first
        q[glint] = 4
        q[near] = 3
        q[cloud] = 2
        q[scl == 0] = 1
        q[~water & (q == 0)] = 6
        xo = np.stack([np.clip(np.round(R[b] * 1e4), -32000, 32000) for b in OUT_BANDS]).astype(np.int16)
        rec["_x"], rec["_q"] = xo, q
        info.append(rec)
        # keep memory flat: write now, fix turbid dates after all dates are seen
        np.savez_compressed(os.path.join(od, key + ".npz"), x=xo, q=q, bands=np.array(OUT_BANDS))
        del rec["_x"], rec["_q"]
        if n % 25 == 0:
            print(f"  {area}: {n + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)

    # turbid dates: clear deep water much brighter than this area's typical
    dg = [r["deep_green"] for r in info if r["deep_green"] is not None]
    base = float(np.median(dg)) if dg else None
    for r in info:
        r["turbid"] = bool(base is not None and r["deep_green"] is not None and r["deep_green"] > TURBID_FACTOR * base)
        p = os.path.join(od, r["key"] + ".npz")
        z = np.load(p); q = z["q"]
        if r["turbid"]:
            q = q.copy(); q[(q == 0) | (q == 4)] = 5
            q[~water & (q == 5)] = 6
            np.savez_compressed(p, x=z["x"], q=q, bands=z["bands"])
        counts = np.bincount(q[zone], minlength=7)
        r["zone_codes"] = {QCODES[c]: round(float(counts[c] / max(zone.sum(), 1)), 3) for c in range(7) if counts[c]}
        r["usable_frac"] = round(float(counts[0] / max(zone.sum(), 1)), 3)
        r["usable"] = r["usable_frac"] >= MIN_USABLE
    summary = dict(area=area, bands=OUT_BANDS, scale=1e4, qcodes=QCODES, min_usable=MIN_USABLE,
                   glint_max=GLINT_MAX, cloud_buffer_m=CLOUD_BUFFER_PX * 10, turbid_factor=TURBID_FACTOR,
                   deep_green_typical=base, zone="water, depth 0 to -15 m", dates=info)
    json.dump(summary, open(os.path.join(od, "dates.json"), "w"), indent=1)
    u = sum(r["usable"] for r in info)
    print(f"{area}: {len(info)} dates, {u} usable, {sum(r['turbid'] for r in info)} turbid, "
          f"mean usable zone {np.mean([r['usable_frac'] for r in info]):.0%} ({time.time() - t0:.0f}s)")


def main():
    want = sys.argv[1:] or [a for a in AREAS if glob.glob(os.path.join(ROOT, f"{a}_*", "meta.txt"))
                            and os.path.exists(os.path.join(ROOT, f"labels_{a}", "water.tif"))]
    for a in want:
        process_area(a)


if __name__ == "__main__":
    main()
