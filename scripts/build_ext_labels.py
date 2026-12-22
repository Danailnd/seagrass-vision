"""Layers for TEST-ONLY areas outside Bulgaria (no training labels): Tendra Bay and Odesa Bay, Ukraine.

Usage:  python scripts/build_ext_labels.py [tendra odesa]
Input:  datapack/<area>_*/ (scripts/fetch_s2_series.py --epsg 32636), external/emodnet_eov/blacksea_polygons.geojson
Output: datapack/labels_<area>/ with the same files as scripts/build_labels.py, so preprocess.py and the models read
        them unchanged:
  labels.tif     0 deep (EMODnet < -15 m), 255 everything else (no seagrass labels here: never trained or scored on)
  water.tif      SCL water on > 50 % of clear dates;  depth.tif  EMODnet DTM mean (fetched once, WCS 2.0.1)
  meadow_id.tif / surf.tif all 0, split.tif 0
  outline.tif    1 inside the UNEP-WCMC Zostera outline (EMODnet seagrass EOV 2025, coarse regional polygon), 0 outside
The outline is only a rough "meadows are somewhere in here" mark, used by scripts/ext_eval.py as a sanity check.
"""
import glob, json, os, sys, urllib.request
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_geom

ROOT = "datapack"
EXT = {"tendra": (31.90, 46.08, 32.25, 46.30),       # Tendra Bay + south Yahorlyk Bay: inside the UNEP-WCMC outline
       "odesa": (30.70, 46.38, 30.95, 46.62)}        # Odesa Bay: no outline (BlueC reports meadows; unpublished)
EPSG = 32636
DTM = "data/raw/emodnet_bathymetry/nw_blacksea_dtm_mean.tif"
WCS = ("https://ows.emodnet-bathymetry.eu/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet__mean"
       "&subset=Lat(45.90,46.80)&subset=Long(30.40,32.60)&format=image/tiff")
POLY = "external/emodnet_eov/blacksea_polygons.geojson"


def read_meta(root):
    return dict(l.strip().split("=", 1) for l in open(os.path.join(root, "meta.txt")) if "=" in l)


def main():
    areas = sys.argv[1:] or list(EXT)
    if not os.path.exists(DTM):
        os.makedirs(os.path.dirname(DTM), exist_ok=True)
        urllib.request.urlretrieve(WCS, DTM)
        with open(os.path.join(os.path.dirname(DTM), "SOURCE.txt"), "a") as f:
            f.write("\nnw_blacksea_dtm_mean.tif: EMODnet DTM mean, Lat 45.90-46.80 Long 30.40-32.60 (Odesa / Tendra, Ukraine), "
                    "WCS 2.0.1, for the test-only areas outside Bulgaria.\n")
    polys = [f["geometry"] for f in json.load(open(POLY))["features"]]
    for area in areas:
        packs = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(ROOT, f"{area}_*", "meta.txt")))
        meta = read_meta(packs[0])
        epsg = int(meta["epsg"]); x0, y0, x1, y1 = map(float, meta["bounds_utm"].split(","))
        W, H = int(round((x1 - x0) / 10)), int(round((y1 - y0) / 10))
        T = from_bounds(x0, y0, x1, y1, W, H)
        files = sorted(f for p in packs for f in glob.glob(os.path.join(p, "*.npz")))
        wat = np.zeros((H, W), np.int32); obs = np.zeros((H, W), np.int32)
        for f in files:
            scl = np.load(f)["scl"]
            wat += (scl == 6); obs += ~np.isin(scl, (0, 1, 3, 8, 9, 10))
        water = wat > 0.5 * np.maximum(obs, 1)
        depth = np.full((H, W), np.nan, np.float32)
        with rasterio.open(DTM) as src:
            reproject(rasterio.band(src, 1), depth, dst_transform=T, dst_crs=f"EPSG:{epsg}", resampling=Resampling.bilinear)
        depth[depth > 50] = np.nan
        labels = np.full((H, W), 255, np.uint8)
        labels[water & (depth < -15)] = 0
        geoms = [transform_geom("EPSG:4326", f"EPSG:{epsg}", g) for g in polys]
        outline = rasterize([(g, 1) for g in geoms], (H, W), transform=T, dtype="uint8")
        od = os.path.join(ROOT, f"labels_{area}"); os.makedirs(od, exist_ok=True)
        prof = dict(driver="GTiff", width=W, height=H, count=1, crs=f"EPSG:{epsg}", transform=T, compress="deflate")
        zero = np.zeros((H, W), np.uint8)
        for name, arr in (("labels", labels), ("water", water.astype(np.uint8)), ("meadow_id", zero), ("surf", zero),
                          ("split", zero), ("outline", outline)):
            with rasterio.open(os.path.join(od, f"{name}.tif"), "w", dtype="uint8", **prof) as d:
                d.write(arr, 1)
        with rasterio.open(os.path.join(od, "depth.tif"), "w", dtype="float32", nodata=np.nan, **prof) as d:
            d.write(depth, 1)
        json.dump(dict(area=area, packs=[os.path.basename(p) for p in packs], split="test only (outside Bulgaria)",
                       grid=dict(epsg=epsg, bounds_utm=[x0, y0, x1, y1], res=10, H=H, W=W),
                       classes=["deep", "other_shallow", "seagrass"], meadows=[], source="UNEP-WCMC outline (EMODnet EOV 2025)"),
                  open(os.path.join(od, "meadows.json"), "w"), indent=1)
        sh = water & (depth >= -7)
        print(f"{area}: {len(files)} dates, {W}x{H}, water {water.mean():.0%}, 0..-7 m {sh.sum() * 0.01:.0f} ha, "
              f"of it inside outline {(sh & (outline > 0)).sum() * 0.01:.0f} ha", flush=True)


if __name__ == "__main__":
    main()
