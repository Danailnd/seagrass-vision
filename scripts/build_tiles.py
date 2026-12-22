"""One seamless, monthly map of the coast for the demo app: map tiles, not per-area boxes.

For every month that has data anywhere (2017-2020, 2023-2025):
  - sea image: every water pixel shows its latest clear observation up to the end of that month (gap-filled; the
    start is seeded with the long-term median), so the sea is always complete and every area shows the same month.
    Each date is haze-corrected (darkest water per channel subtracted), then colour-balanced so its median 2-15 m
    water has the same colour on every date and in every area (seabed differences stay, haze/glint tints go).
  - seagrass: per area the latest per-date map (timeseries/, smoothed) up to the end of the month.
Only water from the shore down to MAX_DEPTH is drawn (no land, no deep sea). Areas are merged into one Web-Mercator
mosaic (the area listed first in areas.py wins where boxes overlap) and cut into XYZ tiles.

Usage:  python scripts/build_tiles.py [area ...]          (default: every area with datapack/clean/<area>)
        python scripts/build_tiles.py --sg_src timeseries_rolling/w365_temporal2_all --sg_only
            only redo the seagrass layer from another model run, into tiles/sg_<run>/ (sea images and months kept);
            steps.js then points the app at that folder
Output: datapack/viewer/tiles/img/<YYYY-MM>/<z>/<x>/<y>.webp, tiles/sg/<YYYY-MM>/<z>/<x>/<y>.png,
        datapack/viewer/tiles/steps.js   (window.TILES: months, bounds, zoom range, seagrass dots per month)
"""
import argparse, glob, json, math, os, sys, warnings
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)
ROOT = "datapack"
OUT = os.path.join(ROOT, "viewer", "tiles")
ZMAX, ZMIN = 13, 8                 # native tile zooms (z13 ~ 14 m/px here); the app over-zooms beyond ZMAX
MAX_DEPTH = -30                    # draw water from the shore down to this depth (m)
BASE = np.array([0.04, 0.07, 0.08], np.float32)   # colour balance of the raw view
GAMMA = 0.7
TARGET = np.array([0.30, 0.50, 0.52], np.float32)   # every date's median 2-15 m water is mapped to this colour
SEED_DATES = 40                    # dates used for the median that seeds the gap-fill
SG_RGBA = (47, 220, 90, 255)
R_EARTH = 6378137.0


def merc(lon, lat):
    return lon * math.pi / 180 * R_EARTH, math.log(math.tan(math.pi / 4 + lat * math.pi / 360)) * R_EARTH


class Area:
    """One area: its grid, water mask and running (gap-filled) state."""

    def __init__(self, name, sg_src="timeseries"):
        self.name = name
        lab = os.path.join(ROOT, f"labels_{name}")
        r = rasterio.open(os.path.join(lab, "water.tif"))
        self.transform, self.crs, self.shape = r.transform, r.crs, r.shape
        dp = rasterio.open(os.path.join(lab, "depth.tif")).read(1)
        comp, _ = ndimage.label(r.read(1) > 0)
        size = np.bincount(comp.ravel()); size[0] = 0
        self.water = (comp == size.argmax()) & (dp > MAX_DEPTH)     # open sea only: lakes are separate water bodies
        self.zone = self.water & (dp < -2) & (dp > -15)
        cdir = os.path.join(ROOT, "clean", name)
        qa = json.load(open(os.path.join(cdir, "dates.json")))["dates"]
        self.dates = [(d["date"], os.path.join(cdir, d["key"] + ".npz")) for d in qa if d.get("usable")]
        ts = os.path.join(ROOT, sg_src, name)
        self.sg = sorted((f"{os.path.basename(f)[:4]}-{os.path.basename(f)[4:6]}-{os.path.basename(f)[6:8]}", f)
                         for f in glob.glob(os.path.join(ts, "*_seagrass_prob.tif")))
        self.state, self.i, self.sg_i = None, 0, -1

    def load(self, path):
        """One date, haze-corrected and scaled; NaN where not good water."""
        z = np.load(path)
        cb = list(z["bands"])
        rgb = np.stack([z["x"][cb.index(b)] for b in ("red", "green", "blue")], -1).astype(np.float32) / 1e4 / BASE
        good = (z["q"] == 0) & self.water
        if good.sum() < 200:
            return None
        lo = np.percentile(rgb[good], 1, axis=0) * 0.9
        zone = good & self.zone
        ref = np.median(rgb[zone] - lo, axis=0) if zone.sum() > 500 else np.median(rgb[good] - lo, axis=0)
        x = (rgb - lo) / np.maximum(ref, 1e-4) * TARGET
        x[~good] = np.nan
        return x

    def seed(self):
        step = max(1, len(self.dates) // SEED_DATES)
        stack = [x for x in (self.load(p) for _, p in tqdm(self.dates[::step], desc=f"{self.name} seed", leave=False)) if x is not None]
        if not stack:                                  # nothing usable: start empty, the first clear date fills it
            print(f"{self.name}: no usable seed date", flush=True)
            self.state = np.full(self.shape + (3,), np.nan, np.float32)
            return
        self.state = np.nanmedian(np.stack(stack).astype(np.float16), axis=0).astype(np.float32)

    def advance(self, end, images=True):
        """Apply every date up to `end` (inclusive) to the running state."""
        while images and self.i < len(self.dates) and self.dates[self.i][0] <= end:
            x = self.load(self.dates[self.i][1])
            if x is not None:
                ok = ~np.isnan(x[..., 0])
                self.state[ok] = x[ok]
            self.i += 1
        while self.sg_i + 1 < len(self.sg) and self.sg[self.sg_i + 1][0] <= end:
            self.sg_i += 1

    def rgba(self):
        v = np.clip(np.nan_to_num(self.state), 0, 1) ** GAMMA
        a = (self.water & ~np.isnan(self.state[..., 0])).astype(np.uint8) * 255
        return np.dstack([(v * 255).astype(np.uint8), a])

    def seagrass(self):
        if self.sg_i < 0:
            return None
        p = rasterio.open(self.sg[self.sg_i][1]).read(1)
        return np.where((p != 255) & self.water, p / 254.0, 0).astype(np.float32)     # probability 0-1


def months(areas):
    have = sorted({d[:7] for a in areas for d, _ in a.dates})
    out = []
    for m in have:
        y, mo = map(int, m.split("-"))
        nxt = f"{y + (mo == 12)}-{mo % 12 + 1:02d}-01"
        end = (np.datetime64(nxt) - np.timedelta64(1, "D")).astype(str)
        out.append((m, end))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    ap.add_argument("--months", nargs="*", help="only these YYYY-MM (for a quick look)")
    ap.add_argument("--sg_src", default="timeseries", help="seagrass maps: datapack/<sg_src>/<area>/<YYYYMMDD>_seagrass_prob.tif")
    ap.add_argument("--sg_only", action="store_true", help="only rebuild the seagrass layer, into tiles/sg_<run>/")
    a = ap.parse_args()
    names = a.areas or [n for n in AREAS if os.path.exists(os.path.join(ROOT, "clean", n, "dates.json"))]
    areas = [Area(n, a.sg_src) for n in names]
    sg_dir = "sg_" + os.path.basename(a.sg_src.rstrip("/\\")) if a.sg_only else "sg"
    if not a.sg_only:
        for ar in areas:
            ar.seed()

    # one Web-Mercator canvas at ZMAX covering every area, aligned to the tile grid
    res = 2 * math.pi * R_EARTH / 256 / 2 ** ZMAX
    org = -math.pi * R_EARTH
    bb = [transform_bounds(ar.crs, "EPSG:4326", *rasterio.transform.array_bounds(*ar.shape, ar.transform)) for ar in areas]
    lon0, lat0, lon1, lat1 = min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)
    (x0, y0), (x1, y1) = merc(lon0, lat0), merc(lon1, lat1)
    tx0, tx1 = int((x0 - org) / res // 256), int((x1 - org) / res // 256)
    ty0, ty1 = int((-org - y1) / res // 256), int((-org - y0) / res // 256)
    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    dst_tr = from_origin(org + tx0 * 256 * res, -org - ty0 * 256 * res, res, res)
    px_area_ha = (res * math.cos(math.radians((lat0 + lat1) / 2))) ** 2 / 1e4
    print(f"canvas {W}x{H} px at z{ZMAX}, tiles x {tx0}-{tx1}, y {ty0}-{ty1}")

    def to_canvas(arr, nodata, nearest):
        out = np.full((H, W), nodata, arr.dtype)
        reproject(arr, out, src_transform=ar.transform, src_crs=ar.crs, dst_transform=dst_tr, dst_crs="EPSG:3857",
                  src_nodata=nodata, dst_nodata=nodata, resampling=Resampling.nearest if nearest else Resampling.bilinear)
        return out

    steps = months(areas)
    if a.sg_only:                                      # keep the months the sea images were built for
        prev = json.loads(open(os.path.join(OUT, "steps.js")).read()[len("window.TILES = "):].rstrip().rstrip(";"))
        steps = [(m["month"], m["end"]) for m in prev["months"]]
    if a.months:
        steps = [s for s in steps if s[0] in a.months or any(s[0] < m for m in a.months)]   # earlier ones advance the state
    meta = []
    for key, end in tqdm(steps, desc="months"):
        img = np.zeros((H, W, 4), np.uint8)
        sg = np.zeros((H, W), np.float32)               # seagrass probability
        for ar in reversed(areas):                       # first-listed area is drawn last = wins overlaps
            ar.advance(end, images=not a.sg_only)
            if a.months and key not in a.months:
                continue
            if a.sg_only:
                on = to_canvas(ar.water.astype(np.uint8), 0, True) > 0
            else:
                rgba = ar.rgba()
                on = to_canvas(rgba[..., 3], 0, True) > 0
                for c in range(3):
                    img[..., c][on] = to_canvas(rgba[..., c], 0, False)[on]
                img[..., 3][on] = 255
            s = ar.seagrass()
            if s is not None:
                sg[on] = to_canvas(s, 0, False)[on]
        if a.months and key not in a.months:
            continue
        if not a.sg_only:
            write_tiles(img, os.path.join(OUT, "img", key), tx0, ty0, "webp")
        # drawn like the demo viewer: opacity follows the probability (0.25 -> clear, 0.75+ -> solid)
        sgi = np.zeros((H, W, 4), np.uint8); sgi[..., :3] = SG_RGBA[:3]
        sgi[..., 3] = (np.clip((sg - 0.25) / 0.5, 0, 1) * 230).astype(np.uint8)
        sg = sg >= 0.5                                    # hectares and dots: probability >= 0.5
        write_tiles(sgi, os.path.join(OUT, sg_dir, key), tx0, ty0, "png")
        lab, n = ndimage.label(sg)                       # dots: one per seagrass patch >= 0.5 ha
        dots = []
        if n:
            cnt = np.bincount(lab.ravel())[1:]
            cy, cx = np.array(ndimage.center_of_mass(sg, lab, range(1, n + 1))).T
            for k in np.nonzero(cnt * px_area_ha >= 0.5)[0]:
                mx, my = dst_tr * (cx[k] + 0.5, cy[k] + 0.5)
                lon = mx / R_EARTH * 180 / math.pi
                lat = (2 * math.atan(math.exp(my / R_EARTH)) - math.pi / 2) * 180 / math.pi
                dots.append([round(lat, 5), round(lon, 5), round(float(cnt[k] * px_area_ha), 1)])
        meta.append(dict(month=key, end=end, seagrass_ha=round(float(sg.sum() * px_area_ha), 1), dots=dots))

    old = {}
    sp = os.path.join(OUT, "steps.js")
    if (a.months or a.sg_only) and os.path.exists(sp):
        old = {m["month"]: m for m in json.loads(open(sp).read()[len("window.TILES = "):].rstrip().rstrip(";"))["months"]}
    old.update({m["month"]: m for m in meta})
    info = dict(months=[old[k] for k in sorted(old)], bounds=[[lat0, lon0], [lat1, lon1]], zmin=ZMIN, zmax=ZMAX,
                areas=names, max_depth=MAX_DEPTH, sg=sg_dir, sg_src=a.sg_src,
                built=int(__import__("time").time()))     # the app adds it to tile URLs: no stale cached tiles
    from coast_boxes import load as load_coast       # coastal strip: the app loads basemap tiles only here
    info["coast"] = [v["bbox"] for v in load_coast().values()]
    with open(sp, "w") as fh:
        fh.write("window.TILES = " + json.dumps(info, separators=(",", ":")) + ";\n")
    print(f"{len(meta)} months -> {OUT}")


def write_tiles(rgba, out, tx0, ty0, fmt):
    """Cut the ZMAX canvas into 256 px tiles, then halve it down to ZMIN. Empty tiles are not written."""
    im, z, x0, y0 = rgba, ZMAX, tx0, ty0
    while z >= ZMIN:
        h, w = im.shape[:2]
        for j in range(h // 256):
            for i in range(w // 256):
                t = im[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256]
                if not t[..., 3].any():
                    continue
                d = os.path.join(out, str(z), str(x0 + i))
                os.makedirs(d, exist_ok=True)
                p = os.path.join(d, f"{y0 + j}.{fmt}")
                if fmt == "webp":
                    Image.fromarray(t, "RGBA").save(p, quality=80, method=4)
                else:
                    Image.fromarray(t, "RGBA").save(p, optimize=True)
        if z == ZMIN:
            break
        # next zoom: pad to even tile counts aligned to the parent grid, then 2x2 average (alpha-weighted)
        px, py = x0 % 2, y0 % 2
        nw, nh = w + px * 256, h + py * 256
        nw += (nw // 256) % 2 * 256; nh += (nh // 256) % 2 * 256
        big = np.zeros((nh, nw, 4), np.float32)
        big[py * 256:py * 256 + h, px * 256:px * 256 + w] = im
        a = big[..., 3:4] / 255
        s = lambda v: v.reshape(nh // 2, 2, nw // 2, 2, -1).sum((1, 3))
        aw = s(a)
        rgb = s(big[..., :3] * a) / np.maximum(aw, 1e-6)
        im = np.dstack([rgb, (aw / 4 > 0.25) * 255.0]).astype(np.uint8)
        z, x0, y0 = z - 1, (x0 - px) // 2, (y0 - py) // 2


if __name__ == "__main__":
    main()
