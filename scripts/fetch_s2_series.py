"""Fetch a Sentinel-2 L2A time series into the Sat-JEPA data format (sat/data.py: S2Series).

Adapted from the teammate's jepa_cls/sat/fetch_s2.py (AWS Earth Search, no account). Changes:
  - mosaics ALL MGRS tiles per date (the Sozopol box straddles 35TNG and 35TNH; one tile leaves half of it empty)
  - 11 bands: the teammate's 8 in the SAME order first (so their RGB = x[[2,1,0]] still works), then coastal, rededge3, swir22
  - skips dates whose box is < --min_valid clear (SCL), so the GPU-resident series stays small

Output: <out>/<aoi>/<YYYYMMDD>.npz  x uint16 (C,H,W), scl uint8 (H,W), offset int, date str
        <out>/<aoi>/meta.txt        epsg, bounds_utm, res, bands
Run with a Python that has pystac-client, pyproj, rasterio, tqdm:
  python scripts/fetch_s2_series.py --aoi sozopol_2017_2020 --dates 2017-01-01/2020-12-31
"""
import argparse, os, time, concurrent.futures as cf
from collections import defaultdict
import numpy as np, rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from pyproj import Transformer
from pystac_client import Client
from tqdm import tqdm

BANDS = ["blue", "green", "red", "rededge1", "rededge2", "nir", "nir08", "swir16",   # teammate's 8, same order
         "coastal", "rededge3", "swir22"]
INVALID_SCL = (0, 1, 3, 8, 9, 10)  # no-data, saturated, cloud shadow, cloud medium/high, cirrus (same as data.py)


def read_band(href, bounds_utm, shape, nearest=False):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES",
                      GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES"):
        with rasterio.open(href) as src:
            w = from_bounds(*bounds_utm, transform=src.transform)
            return src.read(1, window=w, out_shape=shape, boundless=True, fill_value=0,
                            resampling=Resampling.nearest if nearest else Resampling.bilinear)


def item_offset(it):
    applied = it.properties.get("earthsearch:boa_offset_applied", False)
    pb = float(it.properties.get("s2:processing_baseline", "0") or 0)
    return 0 if (applied or pb < 4.0) else -1000


def offsets_val(offsets):
    return next(iter(offsets))


def fetch_date(day, items, bounds_utm, shape, out, min_valid):
    if os.path.exists(out):
        return "exists"
    offsets = {item_offset(it) for it in items}
    if len(offsets) > 1:
        return "skip: tiles disagree on BOA offset"
    x = np.zeros((len(BANDS),) + shape, np.uint16)
    scl = np.zeros(shape, np.uint8)
    # tile covering most of the box goes first; others only fill what it lacks (tiles differ slightly in
    # brightness because L2A atmospheric correction is per tile, so keep the seam as small as possible)
    scls = [read_band(it.assets["scl"].href, bounds_utm, shape, nearest=True).astype(np.uint8) for it in items]
    for k in sorted(range(len(items)), key=lambda k: -(scls[k] != 0).sum()):
        it, si = items[k], scls[k]
        empty = (scl == 0) & (si != 0)
        if not empty.any():
            continue
        xi = np.stack([read_band(it.assets[b].href, bounds_utm, shape) for b in BANDS]).astype(np.uint16)
        x[:, empty] = xi[:, empty]
        scl[empty] = si[empty]
    valid = (~np.isin(scl, INVALID_SCL)).mean()
    if valid < min_valid:
        return f"skip: only {valid:.0%} clear"
    water = scl == 6
    if water.any() and np.median(x[BANDS.index("green")][water].astype(np.int32)) + offsets_val(offsets) < 0:
        return "skip: negative water reflectance (BOA offset metadata suspect)"
    np.savez_compressed(out, x=x, scl=scl, offset=offsets.pop(), date=str(day))
    return f"ok {valid:.0%} clear"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aoi", required=True)
    p.add_argument("--bbox", type=float, nargs=4, default=[27.60, 42.38, 27.76, 42.46])  # Sozopol Bay, all meadows
    p.add_argument("--dates", required=True)
    p.add_argument("--max_cloud", type=float, default=30, help="tile-level cloud %%; min over the date's tiles")
    p.add_argument("--min_valid", type=float, default=0.5, help="min clear fraction of the box to keep a date")
    p.add_argument("--out", default="datapack")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--epsg", type=int, default=32635, help="output UTM zone (Bulgaria 32635; Baltic 32632)")
    p.add_argument("--bounds_utm", type=float, nargs=4, default=None,
                   help="exact output box x0 y0 x1 y1 in --epsg metres (overrides the box from --bbox; --bbox still "
                        "selects the satellite scenes)")
    a = p.parse_args()

    items = Client.open("https://earth-search.aws.element84.com/v1").search(
        collections=["sentinel-2-l2a"], bbox=a.bbox, datetime=a.dates).item_collection()
    latest = {}  # (date, tile) -> latest processing
    for it in sorted(items, key=lambda i: i.id):
        latest[(it.datetime.date(), it.properties.get("grid:code", it.id.split("_")[1]))] = it
    by_date = defaultdict(list)
    for (d, _), it in latest.items():
        by_date[d].append(it)
    days = sorted(d for d, its in by_date.items() if min(i.properties["eo:cloud_cover"] for i in its) < a.max_cloud)

    epsg = a.epsg  # default UTM 35N (Bulgaria: both tiles share it)
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    x0, y0 = tr.transform(a.bbox[0], a.bbox[1]); x1, y1 = tr.transform(a.bbox[2], a.bbox[3])
    if a.bounds_utm:
        x0, y0, x1, y1 = a.bounds_utm
    x0, y0, x1, y1 = [round(v / 10) * 10 for v in (x0, y0, x1, y1)]
    shape = (int((y1 - y0) / 10), int((x1 - x0) / 10))
    od = os.path.join(a.out, a.aoi); os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "meta.txt"), "w") as f:
        f.write(f"epsg={epsg}\nbounds_utm={x0},{y0},{x1},{y1}\nres=10\nbands={','.join(BANDS)}\n")
    print(f"{len(days)} candidate dates (tile cloud < {a.max_cloud}%), grid {shape} @10m, EPSG:{epsg}", flush=True)

    t0, stats = time.time(), defaultdict(int)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_date, d, by_date[d], (x0, y0, x1, y1), shape,
                          os.path.join(od, d.strftime("%Y%m%d") + ".npz"), a.min_valid): d for d in days}
        for f in tqdm(cf.as_completed(futs), total=len(futs), desc="dates", dynamic_ncols=True):
            try:
                r = f.result()
            except Exception as e:
                r = f"FAIL {e}"
            stats[r.split(" ")[0]] += 1
            if not r.startswith(("ok", "exists")):
                tqdm.write(f"{futs[f]} {r}")
    print(f"done in {time.time() - t0:.0f}s: {dict(stats)}")
    print("FETCH_DONE")


if __name__ == "__main__":
    main()
