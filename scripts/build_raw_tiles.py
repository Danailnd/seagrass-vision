"""The two image layers of the app, both ONE real acquisition date per month (dates are never blended):

  raw    'Normal': the Sentinel-2 photo as Copernicus delivers it (clouds, glare, haze and all), true colour like the
         Copernicus Browser (2.5 x reflectance of red, green, blue). Whole boxes, land and sea.
  model  'Model view': the same photo as the seagrass model gets it. Only pixels the model may use keep their colour
         (quality code 0 on a usable date, scripts/preprocess.py); everything it ignores is black: clouds and cloud
         edges, sun glint, land, and the whole box on a date that is too murky / cloudy to use. The kept water is
         haze-corrected and brightened per date (same stretch as build_tiles.py) so the seabed is visible.

Per month the date shown is the one clearest over the most areas (sum of each area's clear share of its seagrass
zone), so neighbouring boxes show the same day; an area without that date uses its own clearest date of the month.

Native tiles go to zoom 13 here; zoom 14 (full 10 m detail) is cut on demand by scripts/serve.py from the same
dates, using tiles/raw/meta.json.

Usage:  python scripts/build_raw_tiles.py [area ...] [--months 2024-08 ...] [--skip_existing]
        (area order = overlap priority: the first-listed area wins where boxes overlap)
Output: datapack/viewer/tiles/{raw,model}/<YYYY-MM>/<z>/<x>/<y>.webp
        tiles/raw/dates.json  {month: date shown}            (for the app's caption)
        tiles/raw/meta.json   {order, months: {month: {area: {npz, date, usable, lo, ref}}}}   (for zoom 14)
"""
import argparse, json, math, os, sys
from collections import defaultdict
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402
from build_tiles import ROOT, OUT, ZMAX, R_EARTH, GAMMA, TARGET, merc, write_tiles  # noqa: E402

GAIN = 2.5                                   # Copernicus Browser "True color"


def raw_rgba(rgb, q):
    """Copernicus true colour; transparent only outside the satellite swath (q 1)."""
    v = (np.clip(rgb * GAIN, 0, 1) * 255).astype(np.uint8)
    a = ((q != 1) & (rgb.max(-1) > 0)).astype(np.uint8) * 255
    return np.dstack([v, a])


def model_rgba(rgb, q, usable, lo, ref):
    """What the model may use in colour (brightened), everything it ignores black; outside the swath transparent."""
    good = (q == 0) if usable else np.zeros(q.shape, bool)
    out = np.zeros(q.shape + (4,), np.uint8)
    out[..., 3] = ((q != 1) & (rgb.max(-1) > 0)).astype(np.uint8) * 255
    if good.any() and lo is not None:
        x = (rgb[good] - np.array(lo, np.float32)) / np.array(ref, np.float32) * TARGET
        out[..., :3][good] = (np.clip(x, 0, 1) ** GAMMA * 255).astype(np.uint8)
    return out


def stretch(rgb, q, zone, usable):
    """Per-date haze offset and colour scale (as build_tiles.Area.load): lo = darkest water, ref = typical shallow water."""
    good = q == 0
    if not usable or good.sum() < 200:
        return None, None
    lo = np.percentile(rgb[good], 1, axis=0) * 0.9
    z = good & zone
    ref = np.median(rgb[z] - lo, axis=0) if z.sum() > 500 else np.median(rgb[good] - lo, axis=0)
    return [round(float(v), 6) for v in lo], [round(float(max(v, 1e-4)), 6) for v in ref]


def load_npz(path):
    z = np.load(path)
    cb = list(z["bands"])
    rgb = np.stack([z["x"][cb.index(b)] for b in ("red", "green", "blue")], -1).astype(np.float32) / 1e4
    return rgb, z["q"]


class Area:
    def __init__(self, name):
        self.name = name
        lab = os.path.join(ROOT, f"labels_{name}")
        r = rasterio.open(os.path.join(lab, "water.tif"))
        self.transform, self.crs, self.shape = r.transform, r.crs, r.shape
        dp = rasterio.open(os.path.join(lab, "depth.tif")).read(1)
        self.zone = (r.read(1) > 0) & (dp < -2) & (dp > -15)
        cdir = os.path.join(ROOT, "clean", name)
        self.dates = {d["date"]: dict(npz=os.path.join("clean", name, d["key"] + ".npz"), clear=d.get("usable_frac") or 0.0,
                                      usable=bool(d.get("usable")))
                      for d in json.load(open(os.path.join(cdir, "dates.json")))["dates"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    ap.add_argument("--months", nargs="*")
    ap.add_argument("--skip_existing", action="store_true", help="don't redo a layer's month that already has tiles")
    a = ap.parse_args()
    names = a.areas or [n for n in AREAS if os.path.exists(os.path.join(ROOT, "clean", n, "dates.json"))]
    areas = [Area(n) for n in names]

    res = 2 * math.pi * R_EARTH / 256 / 2 ** ZMAX
    org = -math.pi * R_EARTH
    bb = [transform_bounds(ar.crs, "EPSG:4326", *rasterio.transform.array_bounds(*ar.shape, ar.transform)) for ar in areas]
    lon0, lat0, lon1, lat1 = min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)
    (x0, y0), (x1, y1) = merc(lon0, lat0), merc(lon1, lat1)
    tx0, tx1 = int((x0 - org) / res // 256), int((x1 - org) / res // 256)
    ty0, ty1 = int((-org - y1) / res // 256), int((-org - y0) / res // 256)
    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    dst_tr = from_origin(org + tx0 * 256 * res, -org - ty0 * 256 * res, res, res)
    print(f"canvas {W}x{H} px at z{ZMAX}", flush=True)

    def to_canvas(img, src, ar):
        on = np.zeros((H, W), np.uint8)
        reproject(src[..., 3], on, src_transform=ar.transform, src_crs=ar.crs, dst_transform=dst_tr,
                  dst_crs="EPSG:3857", resampling=Resampling.nearest)
        on = on > 0
        for c in range(3):
            ch = np.zeros((H, W), np.uint8)
            reproject(src[..., c], ch, src_transform=ar.transform, src_crs=ar.crs, dst_transform=dst_tr,
                      dst_crs="EPSG:3857", resampling=Resampling.bilinear)
            img[..., c][on] = ch[on]
        img[..., 3][on] = 255

    by_month = defaultdict(set)
    for ar in areas:
        for d in ar.dates:
            by_month[d[:7]].add(d)
    months = sorted(m for m in by_month if not a.months or m in a.months)
    rdir = os.path.join(OUT, "raw")
    os.makedirs(rdir, exist_ok=True)
    dp, mp = os.path.join(rdir, "dates.json"), os.path.join(rdir, "meta.json")
    shown = json.load(open(dp)) if os.path.exists(dp) else {}
    meta = json.load(open(mp)) if os.path.exists(mp) else {}
    meta = dict(order=names, months=meta.get("months", {}) if meta.get("order") == names else {})
    for m in tqdm(months, desc="months"):
        todo = [k for k in ("raw", "model") if not (a.skip_existing and os.path.isdir(os.path.join(OUT, k, m)))]
        if not todo and m in meta["months"]:
            continue
        total = {d: sum(ar.dates[d]["clear"] for ar in areas if d in ar.dates) for d in by_month[m]}
        imgs = {k: np.zeros((H, W, 4), np.uint8) for k in todo}
        used, mm = defaultdict(int), {}
        for ar in reversed(areas):                      # first-listed area is drawn last = wins overlaps
            mine = [d for d in ar.dates if d[:7] == m]
            if not mine:
                continue
            d = max(mine, key=lambda d: (total[d], ar.dates[d]["clear"]))
            used[d] += 1
            info = ar.dates[d]
            rgb, q = load_npz(os.path.join(ROOT, info["npz"]))
            lo, ref = stretch(rgb, q, ar.zone, info["usable"])
            mm[ar.name] = dict(npz=info["npz"], date=d, usable=info["usable"], lo=lo, ref=ref)
            if "raw" in imgs:
                to_canvas(imgs["raw"], raw_rgba(rgb, q), ar)
            if "model" in imgs:
                to_canvas(imgs["model"], model_rgba(rgb, q, info["usable"], lo, ref), ar)
        for k, img in imgs.items():
            write_tiles(img, os.path.join(OUT, k, m), tx0, ty0, "webp")
        shown[m] = max(used, key=used.get)
        meta["months"][m] = mm
        json.dump(dict(sorted(shown.items())), open(dp, "w"))
        json.dump(meta, open(mp, "w"))
    print(f"{len(months)} months -> {OUT}/raw, {OUT}/model")


if __name__ == "__main__":
    main()
