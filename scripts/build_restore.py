"""Restoration candidates for the combined app: places where seagrass USED to be.

A pixel is 'lost' when the model mapped seagrass (probability >= 0.5) in at least half of its 12-month windows ending
2018-04 .. 2021-01 (data 2017-2020) and in at most 15 % of the windows ending 2024-01 .. 2026-01 (data 2023-2025),
with at least 3 valid windows in each period. Lost pixels are cleaned (1 px opening), joined into patches and kept
from 0.3 ha. Each patch gets its size, depth (EMODnet DTM), how sure the 'before' and 'after' are, and the seabed type
from EUSeaMap where we have it. The app scores each patch for replanting with the health engine (water quality of the
nearest monitored site minus boat pressure and seabed penalties).

Usage:  SEAGRASS_COAST=1 python scripts/build_restore.py [area ...] [--run timeseries_rolling/<run>]
        (default run: the one the app shows, from datapack/viewer/tiles/steps.js; default areas: as build_raw_tiles)
Output: datapack/viewer/restore.js   window.RESTORE = GeoJSON FeatureCollection (lon/lat)
"""
import argparse, glob, json, os, sys
import numpy as np
import rasterio
from rasterio import features
from rasterio.warp import transform_bounds, transform_geom
from scipy import ndimage
from shapely.geometry import box, shape, mapping, Point

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402

ROOT = "datapack"
EARLY = ("20180401", "20210101")
RECENT = ("20240101", "20260101")
MIN_PX = 30                                   # 0.3 ha at 10 m


def euseamap():
    out = []
    for f in glob.glob(os.path.join("data", "raw", "euseamap", "*.geojson")):
        for ft in json.load(open(f, encoding="utf-8"))["features"]:
            out.append((shape(ft["geometry"]), ft["properties"].get("substrate")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    ap.add_argument("--run")
    a = ap.parse_args()
    if not a.run:
        s = open(os.path.join(ROOT, "viewer", "tiles", "steps.js")).read()
        a.run = json.loads(s[s.index("{"):s.rindex("}") + 1])["sg_src"]
    names = a.areas or [n for n in AREAS if os.path.isdir(os.path.join(ROOT, a.run, n))]
    seabed = euseamap()
    done_boxes, feats = [], []
    for name in names:
        files = sorted(glob.glob(os.path.join(ROOT, a.run, name, "*_seagrass_prob.tif")))
        key = lambda f: os.path.basename(f)[:8]
        early = [f for f in files if EARLY[0] <= key(f) <= EARLY[1]]
        recent = [f for f in files if RECENT[0] <= key(f) <= RECENT[1]]
        if len(early) < 3 or len(recent) < 3:
            print(f"{name}: not enough windows ({len(early)} early, {len(recent)} recent)")
            continue

        def share(fs):
            n = sg = None
            for f in fs:
                p = rasterio.open(f).read(1)
                v = p != 255
                n = v.astype(np.int16) if n is None else n + v
                sg = (v & (p >= 127)).astype(np.int16) if sg is None else sg + (v & (p >= 127))
            return n, sg / np.maximum(n, 1)
        en, es = share(early)
        rn, rs = share(recent)
        lost = (en >= 3) & (rn >= 3) & (es >= 0.5) & (rs <= 0.15)
        lost = ndimage.binary_opening(lost)
        with rasterio.open(early[0]) as r:
            tr, crs = r.transform, r.crs
        dp = os.path.join(ROOT, f"labels_{name}", "depth.tif")
        depth = rasterio.open(dp).read(1) if os.path.exists(dp) else None
        lab, n = ndimage.label(lost)
        sizes = np.bincount(lab.ravel())
        mybox = box(*transform_bounds(crs, "EPSG:4326", *rasterio.transform.array_bounds(*lost.shape, tr)))
        kept = 0
        for geom, v in features.shapes(lab.astype(np.int32), mask=lost, transform=tr):
            k = int(v)
            if sizes[k] < MIN_PX:
                continue
            g = shape(transform_geom(crs, "EPSG:4326", geom)).simplify(0.00004, preserve_topology=True)
            c = g.centroid
            if any(b.contains(c) for b in done_boxes):          # an earlier-listed area already covers this spot
                continue
            m = lab == k
            sub = next((s for poly, s in seabed if poly.contains(Point(c.x, c.y))), None)
            feats.append(dict(type="Feature", geometry=mapping(g), properties=dict(
                id=f"{name}_{k}", area=name, ha=round(sizes[k] * 0.01, 2),
                before=round(float(es[m].mean()), 2), after=round(float(rs[m].mean()), 2),
                depth=round(float(np.nanmean(depth[m])), 1) if depth is not None else None,
                substrate=sub, lat=round(c.y, 5), lon=round(c.x, 5))))
            kept += 1
        done_boxes.append(mybox)
        print(f"{name}: {kept} lost patches, {sum(f['properties']['ha'] for f in feats if f['properties']['area'] == name):.1f} ha", flush=True)
    od = os.path.join(ROOT, "viewer")
    os.makedirs(od, exist_ok=True)
    fc = dict(type="FeatureCollection", run=a.run, early="2017-2020", recent="2023-2025", features=feats)
    with open(os.path.join(od, "restore.js"), "w") as f:
        f.write("window.RESTORE = " + json.dumps(fc, separators=(",", ":")) + ";\n")
    print(f"{len(feats)} patches, {sum(f['properties']['ha'] for f in feats):.0f} ha -> {od}/restore.js")


if __name__ == "__main__":
    main()
