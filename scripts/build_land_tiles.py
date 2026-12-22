"""Land mask for the app's 'Land' switch: every pixel of the coast boxes that is not water (multi-date water mask,
labels_<area>/water.tif) painted in the app's background colour. With Land off the app hides the satellite map and
lays this on top of the month photo, so only the sea is left. One set of tiles, not per month.

Usage:  python scripts/build_land_tiles.py [area ...]      (same area list / order as scripts/build_raw_tiles.py)
Output: datapack/viewer/tiles/land/<z>/<x>/<y>.png
"""
import argparse, math, os, sys
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402
from build_tiles import ROOT, OUT, ZMAX, R_EARTH, merc, write_tiles  # noqa: E402

BG = (13, 27, 42)                            # #0d1b2a, the app's background


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    a = ap.parse_args()
    names = a.areas or [n for n in AREAS if os.path.exists(os.path.join(ROOT, f"labels_{n}", "water.tif"))]
    grids = []
    for n in names:
        with rasterio.open(os.path.join(ROOT, f"labels_{n}", "water.tif")) as r:
            grids.append((r.transform, r.crs, r.read(1)))
    res = 2 * math.pi * R_EARTH / 256 / 2 ** ZMAX
    org = -math.pi * R_EARTH
    bb = [transform_bounds(crs, "EPSG:4326", *rasterio.transform.array_bounds(*w.shape, tr)) for tr, crs, w in grids]
    lon0, lat0, lon1, lat1 = min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)
    (x0, y0), (x1, y1) = merc(lon0, lat0), merc(lon1, lat1)
    tx0, tx1 = int((x0 - org) / res // 256), int((x1 - org) / res // 256)
    ty0, ty1 = int((-org - y1) / res // 256), int((-org - y0) / res // 256)
    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    dst_tr = from_origin(org + tx0 * 256 * res, -org - ty0 * 256 * res, res, res)
    land = np.zeros((H, W), np.uint8)
    for tr, crs, w in reversed(grids):              # first-listed area is drawn last = wins overlaps
        src = np.where(w > 0, 1, 2).astype(np.uint8)   # 1 water, 2 land, 0 outside the box
        out = np.zeros((H, W), np.uint8)
        reproject(src, out, src_transform=tr, src_crs=crs, dst_transform=dst_tr, dst_crs="EPSG:3857",
                  src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
        land[out > 0] = out[out > 0]
    img = np.zeros((H, W, 4), np.uint8)
    img[land == 2] = BG + (255,)
    write_tiles(img, os.path.join(OUT, "land"), tx0, ty0, "png")
    print(f"land mask: {(land == 2).mean():.0%} of the canvas -> {os.path.join(OUT, 'land')}")


if __name__ == "__main__":
    main()
