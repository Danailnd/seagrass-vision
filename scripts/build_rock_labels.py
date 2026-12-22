"""Rock labels for the Bulgarian areas: a 4th training class, so the model learns shore stones are not seagrass.

Usage:  python scripts/build_rock_labels.py [sozopol nesebar burgas]
Input:  data/raw/euseamap/<area>.geojson (EUSeaMap 2025, field `substrate`; same file scripts/rock_check.py uses)
Output: datapack/labels_<area>/rock.tif  uint8 1 = training rock pixel, 0 otherwise
Rule:   EUSeaMap "Rock or other hard substrata", water, depth 0 to -10 m, NOT a mapped meadow and at least 100 m away from
        one (EUSeaMap is coarse and partly modelled; the dive-verified meadows lie 95-100 % on sand/mud, so rock far from
        them is a safe "not seagrass"). Used by scripts/temporal_train.py --rock as class 3.
"""
import json, os, sys
import numpy as np
import rasterio
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as stransform
from scipy.ndimage import binary_dilation

ROOT = "datapack"


def main():
    for area in sys.argv[1:] or ["sozopol", "nesebar", "burgas"]:
        gj = f"data/raw/euseamap/{area}.geojson"
        lab = os.path.join(ROOT, f"labels_{area}")
        with rasterio.open(os.path.join(lab, "labels.tif")) as s:
            L, T, crs, prof = s.read(1), s.transform, s.crs, s.profile
        rd = lambda n: rasterio.open(os.path.join(lab, n)).read(1)
        depth, water = rd("depth.tif"), rd("water.tif").astype(bool)
        tr = Transformer.from_crs(4326, crs.to_epsg(), always_xy=True).transform
        feats = json.load(open(gj, encoding="utf-8"))["features"]
        geoms = [stransform(tr, shape(f["geometry"])) for f in feats if f["properties"]["substrate"] == "Rock or other hard substrata"]
        rock = rasterize([(g, 1) for g in geoms], L.shape, transform=T, dtype="uint8").astype(bool) if geoms else np.zeros(L.shape, bool)
        near = binary_dilation(L == 2, iterations=10)
        out = rock & water & (depth <= 0) & (depth >= -10) & ~near & (L != 2)
        with rasterio.open(os.path.join(lab, "rock.tif"), "w", **(prof | dict(dtype="uint8", nodata=None))) as d:
            d.write(out.astype(np.uint8), 1)
        print(f"{area}: {out.sum()} rock training px ({out.sum() * 0.01:.0f} ha); EUSeaMap rock in water {(rock & water).sum()} px", flush=True)


if __name__ == "__main__":
    main()
