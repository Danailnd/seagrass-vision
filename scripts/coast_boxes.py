"""Boxes covering the whole Bulgarian Black Sea coast (Rezovo to Durankulak) for the whole-coast map.

One box per 0.1 deg latitude band (~11 km), from ~1.2 km inland to ~1 km past the -25 m depth line (EMODnet DTM;
only the open sea counts, so lakes don't widen a box). The DTM stops at 42.10-43.50 N; the bands south and north of it
use hand-set longitudes. Boxes go to scripts/coast_boxes.json, which fetch_all.py reads (--coast).

Usage:  python scripts/coast_boxes.py            # rebuild coast_boxes.json and print the boxes
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "coast_boxes.json")
LAT0, LAT1, STEP = 41.98, 43.78, 0.10
MAX_DEPTH = -25                  # seaward edge: the -25 m line (seagrass lives above ~-15 m)
LAND, SEA = 0.015, 0.012         # margins in degrees (~1.2 km inland, ~1 km past -25 m)
MANUAL = [                       # outside the DTM: (lat0, lat1, lon0, lon1)
    (41.98, 42.10, 27.93, 28.08),     # Rezovo - Sinemorets - Ahtopol
    (43.40, 43.50, 28.13, 28.62),     # Balchik - Kavarna - Kamen bryag (DTM ends at 28.45 E)
    (43.50, 43.60, 28.42, 28.66),     # Kamen bryag - Shabla
    (43.60, 43.78, 28.50, 28.66),     # Shabla - Krapets - Durankulak
]


def build():
    import numpy as np, rasterio
    from scipy import ndimage
    r = rasterio.open(os.path.join(HERE, "..", "data", "raw", "emodnet_bathymetry", "bg_coast_dtm_mean.tif"))
    z = r.read(1).astype(np.float32)
    comp, _ = ndimage.label(z < 0)
    size = np.bincount(comp.ravel()); size[0] = 0
    sea = comp == size.argmax()
    zone = sea & (z > MAX_DEPTH)
    rows, cols = np.nonzero(zone)
    lons, lats = r.xy(rows, cols)
    lons, lats = np.array(lons), np.array(lats)
    boxes = {}
    lat = round(max(LAT0, r.bounds.bottom), 2)
    while lat < min(LAT1, r.bounds.top) - 1e-6:
        m = (lats >= lat) & (lats < lat + STEP)
        if m.any():
            boxes[lat] = (round(float(lons[m].min()) - LAND, 3), round(lat, 3), round(float(lons[m].max()) + SEA, 3), round(lat + STEP, 3))
        lat = round(lat + STEP, 2)
    for a, b, l0, l1 in MANUAL:
        boxes[a] = (l0, a, l1, b)
    out = {f"coast{i + 1:02d}": dict(bbox=list(boxes[k]), split=0) for i, k in enumerate(sorted(boxes))}
    json.dump(out, open(OUT, "w"), indent=1)
    return out


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


if __name__ == "__main__":
    from pyproj import Geod
    g, tot = Geod(ellps="WGS84"), 0
    for k, v in build().items():
        x0, y0, x1, y1 = v["bbox"]
        km2 = abs(g.polygon_area_perimeter([x0, x1, x1, x0], [y0, y0, y1, y1])[0]) / 1e6
        tot += km2
        print(f"{k}  {x0:.3f} {y0:.3f} {x1:.3f} {y1:.3f}  {km2:6.0f} km2")
    print(f"total {tot:.0f} km2 in {len(load())} boxes -> {OUT}")
