"""Surf-zone negatives (plan step 3): the strip of water right along SANDY beaches is labelled "not seagrass".

Why: all models call this strip seagrass (waves, foam, stirred-up sand make it look dark/patchy), and the old labels
never covered it, so no model ever saw an example. Divers' meadows here start well offshore of the swash zone.

Usage:  python scripts/build_surf.py [areas...]          (default: sozopol burgas nesebar)
Output: datapack/labels_<area>/surf.tif   uint8 1 = surf-zone negative, 0 = not
        datapack/labels_<area>/surf.png   quick look
labels.tif is NOT changed: old scores stay comparable. Trainers merge surf as class 1 (other_shallow) with --surf,
seg_eval.py reports "surf -> seagrass" as a separate false-alarm rate.

Rule (all must hold):
  - sea pixel (water connected to deep water: lakes and salt pans excluded) within SHORE_M of land (by the multi-date water mask)
  - EMODnet depth >= -3 m (or no depth)
  - nearest EUSeaMap substrate is sand / mud (EUSeaMap stops short of the shoreline, so the nearest polygon decides)
  - more than KEEP_OFF_M from ANY seagrass polygon (verified or not), not already labelled, not owned by an earlier area
"""
import json, os, sys
import numpy as np
import rasterio
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as stransform, unary_union
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402
from build_labels import BEROV, EMOD  # noqa: E402

ROOT = "datapack"
SHORE_M = 60
MIN_DEPTH = -3.0
KEEP_OFF_M = 150
SAND = ["Sand", "Muddy sand", "Sandy mud", "Fine mud", "Mud"]
ROCKY = ["Rock or other hard substrata", "Coarse substrate", "Mixed sediment"]


def build(area, owned_before):
    od = os.path.join(ROOT, f"labels_{area}")
    with rasterio.open(os.path.join(od, "labels.tif")) as s:
        L, T, crs, (H, W), prof = s.read(1), s.transform, s.crs, s.shape, s.profile
    water = rasterio.open(os.path.join(od, "water.tif")).read(1).astype(bool)
    depth = rasterio.open(os.path.join(od, "depth.tif")).read(1)
    tr = Transformer.from_crs(4326, crs.to_epsg(), always_xy=True).transform
    R = lambda geoms: rasterize([(g, 1) for g in geoms], (H, W), transform=T, dtype="uint8").astype(bool) \
        if geoms else np.zeros((H, W), bool)

    # substrate: 1 sand/mud, 2 rocky/coarse, 0 unknown -> filled with the nearest known class
    feats = json.load(open(f"data/raw/euseamap/{area}.geojson", encoding="utf-8"))["features"]
    sub = np.zeros((H, W), np.uint8)
    sub[R([stransform(tr, shape(f["geometry"])) for f in feats if f["properties"]["substrate"] in ROCKY])] = 2
    sand = R([stransform(tr, shape(f["geometry"])) for f in feats if f["properties"]["substrate"] in SAND])
    sub[sand & (sub == 0)] = 1
    _, (iy, ix) = distance_transform_edt(sub == 0, return_indices=True)
    sub = sub[iy, ix]

    shore_dist = distance_transform_edt(water) * 10                     # m to the nearest non-water pixel
    # sea = water connected to deep water; canals (< ~80 m wide) are cut first so lagoons / salt pans drop out
    core = binary_erosion(water, iterations=4)
    comp, _ = label(core)
    sea_ids = np.unique(comp[core & (depth < -15)])
    sea = binary_dilation(np.isin(comp, sea_ids[sea_ids > 0]), iterations=8) & water
    polys = [stransform(tr, shape(f["geometry"])) for p in (BEROV, EMOD)
             for f in json.load(open(p, encoding="utf-8"))["features"]]
    frame = stransform(tr, box(*AREAS[area]["bbox"])).buffer(1000)
    near_meadow = R([unary_union([g for g in polys if g.intersects(frame)]).buffer(KEEP_OFF_M)])
    owned = R([stransform(tr, box(*b)) for b in owned_before])

    surf = (sea & (shore_dist <= SHORE_M) & (np.isnan(depth) | (depth >= MIN_DEPTH)) & (sub == 1)
            & ~near_meadow & (L == 255) & ~owned)
    p = dict(prof, dtype="uint8", nodata=None)
    with rasterio.open(os.path.join(od, "surf.tif"), "w", **p) as d:
        d.write(surf.astype(np.uint8), 1)
    img = np.full((H, W, 3), 235, np.uint8); img[water] = (40, 70, 110)
    img[L == 2] = (0, 200, 0); img[L == 1] = (90, 160, 255); img[surf] = (255, 140, 0)
    Image.fromarray(img).save(os.path.join(od, "surf.png"))
    print(f"{area}: surf-zone negatives {int(surf.sum())} px ({surf.sum() / 100:.0f} ha); "
          f"other_shallow {int((L == 1).sum())} px, seagrass {int((L == 2).sum())} px")


def merged_labels(area):
    """labels.tif with surf-zone negatives added as class 1 (other_shallow). For training only."""
    L = rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")).read(1).copy()
    s = rasterio.open(os.path.join(ROOT, f"labels_{area}", "surf.tif")).read(1).astype(bool)
    L[s & (L == 255)] = 1
    return L


def main():
    want = sys.argv[1:] or ["sozopol", "burgas", "nesebar"]
    owned = []
    for area in AREAS:                                    # same ownership order as build_labels.py
        if area in want:
            build(area, owned)
        owned.append(AREAS[area]["bbox"])


if __name__ == "__main__":
    main()
