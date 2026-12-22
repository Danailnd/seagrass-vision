"""Candidate unmapped meadows (plan step 3, demo point): seagrass that models predict where no diver has mapped.

Usage:  python scripts/candidates.py unet_surf unet_perdate_surf [--min_ha 2] [--min_votes 2]
A pixel is a candidate when ALL of:
  - at least --min_votes of the given models call it seagrass (each model never trained on this area)
  - it is unlabelled (not a dive-verified meadow, not its checked ring, not a surf-zone negative)
  - 2-10 m deep (EMODnet), on EUSeaMap sand/mud (rock and coarse ground are excluded: Zostera needs soft sediment)
Clusters smaller than --min_ha are dropped.
Output: datapack/candidates/candidates.geojson (WGS84; area_ha, votes, depth, distance to the nearest known meadow)
        datapack/candidates/candidates.md   table
        datapack/candidates/<area>.png      picture: known meadows green, candidates magenta
These are hypotheses for a dive or drop-camera check, NOT detections: sand-bar troughs look similar from space.
"""
import argparse, json, os
import numpy as np
import rasterio
from rasterio.features import rasterize, shapes
from pyproj import Transformer
from shapely.geometry import shape, mapping
from shapely.ops import transform as stransform, unary_union
from scipy.ndimage import label, distance_transform_edt
from PIL import Image, ImageDraw, ImageFont

ROOT = "datapack"
SAND = ["Sand", "Muddy sand", "Sandy mud", "Fine mud", "Mud"]
AREAS = ["sozopol", "nesebar", "burgas"]


def rgb(area):
    import glob
    fs = sorted(glob.glob(os.path.join(ROOT, f"{area}_2023_2025", "*.npz")))[::4][:20]
    st = []
    for f in fs:
        with np.load(f) as d:
            x = d["x"][[2, 1, 0]].astype(np.float32) - float(d["offset"])
            x[:, np.isin(d["scl"], [0, 1, 3, 8, 9, 10])] = np.nan
        st.append(x)
    m = np.nanmedian(np.stack(st), 0)
    lo, hi = np.nanpercentile(m, 2), np.nanpercentile(m, 98)
    return (np.nan_to_num(np.clip((m - lo) / (hi - lo), 0, 1) ** 0.7).transpose(1, 2, 0) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--min_ha", type=float, default=2.0)
    ap.add_argument("--min_votes", type=int, default=None, help="default: all models")
    a = ap.parse_args()
    votes_needed = a.min_votes or len(a.models)
    od = os.path.join(ROOT, "candidates"); os.makedirs(od, exist_ok=True)
    feats, rows = [], []
    for area in AREAS:
        r = lambda n: rasterio.open(os.path.join(ROOT, f"labels_{area}", n)).read(1)
        with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as s:
            L, T, crs, (H, W) = s.read(1), s.transform, s.crs, s.shape
        depth, surf = r("depth.tif"), r("surf.tif").astype(bool)
        votes = sum((rasterio.open(os.path.join(ROOT, f"model_{m}", f"{area}_pred.tif")).read(1) == 2).astype(np.uint8)
                    for m in a.models)
        tr = Transformer.from_crs(4326, crs.to_epsg(), always_xy=True).transform
        eu = json.load(open(f"data/raw/euseamap/{area}.geojson", encoding="utf-8"))["features"]
        sand = rasterize([(stransform(tr, shape(f["geometry"])), 1) for f in eu if f["properties"]["substrate"] in SAND],
                         (H, W), transform=T, dtype="uint8").astype(bool)
        cand = (votes >= votes_needed) & (L == 255) & ~surf & (depth <= -2) & (depth >= -10) & sand
        lab, n = label(cand)
        sizes = np.bincount(lab.ravel())
        keep = np.flatnonzero(sizes >= a.min_ha * 100); keep = keep[keep > 0]
        cand = np.isin(lab, keep)
        dist_known = distance_transform_edt(L != 2) * 10
        back = Transformer.from_crs(crs.to_epsg(), 4326, always_xy=True).transform
        lab2, _ = label(cand)
        for k in range(1, lab2.max() + 1):
            m = lab2 == k
            g = unary_union([shape(p) for p, _ in shapes(m.astype(np.uint8), mask=m, transform=T)])
            row = dict(area=area, id=f"{area}_{k}", area_ha=round(m.sum() / 100, 1),
                       depth_m=round(float(np.nanmedian(depth[m])), 1),
                       mean_votes=round(float(votes[m].mean()), 2),
                       km_to_known_meadow=round(float(dist_known[m].min()) / 1000, 2))
            c = stransform(back, g.centroid); row["lon"], row["lat"] = round(c.x, 5), round(c.y, 5)
            rows.append(row)
            feats.append(dict(type="Feature", properties=row, geometry=mapping(stransform(back, g.simplify(10)))))
        # picture
        base = rgb(area); img = base.copy()
        img[L == 2] = (0.3 * img[L == 2] + 0.7 * np.array([0, 220, 0])).astype(np.uint8)
        img[cand] = (0.2 * img[cand] + 0.8 * np.array([255, 0, 255])).astype(np.uint8)
        im = Image.fromarray(img); dr = ImageDraw.Draw(im)
        try: fnt = ImageFont.truetype("arialbd.ttf", 22)
        except OSError: fnt = ImageFont.load_default()
        dr.rectangle([0, 0, W, 34], fill=(0, 0, 0))
        dr.text((8, 5), f"{area}: green = dive-verified meadow, magenta = candidate unmapped meadow "
                        f"({len(keep)} clusters >= {a.min_ha:g} ha, {votes_needed}/{len(a.models)} models agree)", fill="white", font=fnt)
        im.save(os.path.join(od, f"{area}.png"))
    json.dump(dict(type="FeatureCollection", features=feats), open(os.path.join(od, "candidates.geojson"), "w"))
    rows.sort(key=lambda r: -r["area_ha"])
    lines = [f"# Candidate unmapped seagrass meadows ({', '.join(a.models)}; {votes_needed} must agree; >= {a.min_ha:g} ha)", "",
             "Hypotheses for a dive / drop-camera check, not detections. Sand-bar troughs can look the same from space.", "",
             "| id | area ha | median depth m | km to nearest known meadow | lat | lon |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['area_ha']} | {r['depth_m']} | {r['km_to_known_meadow']} | {r['lat']} | {r['lon']} |" for r in rows]
    open(os.path.join(od, "candidates.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
