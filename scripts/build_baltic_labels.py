"""Labels for the Baltic EXTRA training areas (baltic1, baltic2) from the Kuhwald et al. 2022 points.

Usage:  python scripts/build_baltic_labels.py [baltic1 baltic2]
Input:  datapack/<area>_2017_2020/ (scripts/fetch_s2_series.py --epsg 32632), external/groundtruth/baltic_kuhwald_points.geojson
        (scripts from the label-app session; Kuhwald et al. 2022, doi:10.1002/rse2.246, Zenodo 5212257, CC-BY 4.0)
Output: datapack/labels_<area>/ with the same files as scripts/build_labels.py, so preprocess.py and the models read
        them unchanged:
  labels.tif     2 seagrass (grid_code 1, 2), 1 other_shallow (sand, grid_code 3, 4) at the labelled S2 pixels,
                 0 deep (water deeper than 15 m by EMODnet), 255 everything else (sparse labels: loss ignores 255)
  water.tif      SCL water on > 50 % of clear dates;  depth.tif  EMODnet DTM mean (fetched here once, WCS 2.0.1)
  meadow_id.tif / surf.tif all 0, split.tif 1 (train), meadows.json (empty meadow list)
The labels were made on the 2017-08-23 image; our Baltic packs start in 2018 (no earlier L2A for these tiles),
meadows change slowly, so they are used for 2018-2020 windows as extra TRAINING data only, never for scores.
"""
import glob, json, os, sys, urllib.request
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from pyproj import Transformer

ROOT = "datapack"
PTS = "external/groundtruth/baltic_kuhwald_points.geojson"
DTM = "data/raw/emodnet_bathymetry/baltic_dtm_mean.tif"
WCS = ("https://ows.emodnet-bathymetry.eu/wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet__mean"
       "&subset=Lat(54.30,54.95)&subset=Long(9.45,10.45)&format=image/tiff")


def read_meta(root):
    return dict(l.strip().split("=", 1) for l in open(os.path.join(root, "meta.txt")) if "=" in l)


def main():
    areas = sys.argv[1:] or ["baltic1", "baltic2"]
    if not os.path.exists(DTM):
        os.makedirs(os.path.dirname(DTM), exist_ok=True)
        urllib.request.urlretrieve(WCS, DTM)
        with open(os.path.join(os.path.dirname(DTM), "SOURCE.txt"), "a") as f:
            f.write(f"\nbaltic_dtm_mean.tif: EMODnet DTM mean, Lat 54.30-54.95 Long 9.45-10.45 (western Baltic), WCS 2.0.1, for the Baltic extra training areas.\n")
    feats = json.load(open(PTS))["features"]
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
        tr = Transformer.from_crs(4326, epsg, always_xy=True)
        n = {1: 0, 2: 0}
        for ft in feats:
            c = ft["properties"]["class"]
            if c not in ("seagrass", "sand"):
                continue
            x, y = tr.transform(*ft["geometry"]["coordinates"])
            col, row = int((x - x0) // 10), int((y1 - y) // 10)
            if 0 <= row < H and 0 <= col < W:
                labels[row, col] = 2 if c == "seagrass" else 1; n[labels[row, col]] += 1
        od = os.path.join(ROOT, f"labels_{area}"); os.makedirs(od, exist_ok=True)
        prof = dict(driver="GTiff", width=W, height=H, count=1, crs=f"EPSG:{epsg}", transform=T, compress="deflate")
        zero = np.zeros((H, W), np.uint8)
        for name, arr in (("labels", labels), ("water", water.astype(np.uint8)), ("meadow_id", zero), ("surf", zero),
                          ("split", np.ones((H, W), np.uint8))):
            with rasterio.open(os.path.join(od, f"{name}.tif"), "w", dtype="uint8", **prof) as d:
                d.write(arr, 1)
        with rasterio.open(os.path.join(od, "depth.tif"), "w", dtype="float32", nodata=np.nan, **prof) as d:
            d.write(depth, 1)
        json.dump(dict(area=area, packs=[os.path.basename(p) for p in packs], split="train (extra, Baltic)",
                       grid=dict(epsg=epsg, bounds_utm=[x0, y0, x1, y1], res=10, H=H, W=W),
                       classes=["deep", "other_shallow", "seagrass"], meadows=[], source="Kuhwald et al. 2022 points",
                       pixels=dict(seagrass=n[2], other_shallow=n[1], deep=int((labels == 0).sum()))),
                  open(os.path.join(od, "meadows.json"), "w"), indent=1)
        d_ok = np.isfinite(depth) & water
        print(f"{area}: {len(files)} dates, {W}x{H}, water {water.mean():.0%}, seagrass px {n[2]}, sand px {n[1]}, "
              f"deep px {(labels == 0).sum()}, water<-20 m px {(d_ok & (depth < -20)).sum()}", flush=True)


if __name__ == "__main__":
    main()
