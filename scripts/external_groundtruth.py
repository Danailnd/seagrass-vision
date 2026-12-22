"""Turn the downloaded external ground truth into simple point files for the training pipeline.

Usage (requires NumPy, pyproj and Python with sqlite3):
    python scripts/external_groundtruth.py external

Inputs  (see notes/2026-11-21-extra-training-data.md)
  <ext>/kuhwald_baltic/extracted/habitat_calval/habitat_calval_points_AC.gpkg   Kuhwald et al. 2022, CC-BY 4.0
  <ext>/emodnet_eov/blacksea_points.geojson                                       EMODnet seagrass EOV 2025 (IO-BAS points)
Outputs (in <ext>/groundtruth/)
  baltic_kuhwald_points.geojson   WGS84 points, one per labelled Sentinel-2 pixel (2017-08-23 grid, EPSG:25832 centres)
      class        seagrass | sand | other         (pipeline label: seagrass -> 2, sand -> 1 other_shallow, other -> 255)
      grid_code    original: 1 dense seagrass, 2 seagrass dominated, 3 sand dominated, 4 bare sand, 5/6 not in paper
      x25832, y25832  original pixel centre
  baltic_areas.json               compact lon/lat boxes covering the point clusters (for fetch_s2_series.py), UTM 32N
  bg_extra_points.geojson         Bulgarian IO-BAS seagrass survey points outside our areas (Varna Bay, Balchik): check only
"""
import collections, json, os, sqlite3, struct, sys

import numpy as np
from pyproj import Transformer

EXT = sys.argv[1] if len(sys.argv) > 1 else "external"
OUT = os.path.join(EXT, "groundtruth")
CLS = {1: "seagrass", 2: "seagrass", 3: "sand", 4: "sand"}
CELL = 2000          # m, clustering grid for the download boxes
PAD = 500            # m around each cluster


def gpkg_points(path, table):
    c = sqlite3.connect(path)
    rows = []
    for fid, g, code in c.execute(f'select fid, geom, grid_code from "{table}"'):
        flags = g[3]
        env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
        w = g[8 + env:]
        bo = "<" if w[0] == 1 else ">"
        x, y = struct.unpack(bo + "2d", w[5:21])
        rows.append((fid, x, y, int(code)))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    pts = gpkg_points(os.path.join(EXT, "kuhwald_baltic", "extracted", "habitat_calval", "habitat_calval_points_AC.gpkg"),
                      "habitat_calval_points_AC")
    to_ll = Transformer.from_crs(25832, 4326, always_xy=True)
    xs = np.array([p[1] for p in pts]); ys = np.array([p[2] for p in pts])
    lon, lat = to_ll.transform(xs, ys)
    feats = []
    for (fid, x, y, code), lo, la in zip(pts, lon, lat):
        if code == 0:
            continue
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(float(lo), 7), round(float(la), 7)]},
                      "properties": {"class": CLS.get(code, "other"), "grid_code": code, "x25832": x, "y25832": y,
                                     "source": "Kuhwald et al. 2022 (doi:10.1002/rse2.246), Zenodo 5212257, CC-BY 4.0",
                                     "date": "2017-08-23"}})
    json.dump({"type": "FeatureCollection", "name": "baltic_kuhwald_points", "features": feats},
              open(os.path.join(OUT, "baltic_kuhwald_points.geojson"), "w"))
    print("points", collections.Counter(f["properties"]["class"] for f in feats))
    print("pixel-centre check: x mod 10 =", collections.Counter(int(round(v)) % 10 for v in xs[:2000]).most_common(2))

    # clusters of 2 km cells (8-connected) -> padded boxes
    keep = np.array([p[3] in CLS for p in pts])
    cx = (xs[keep] // CELL).astype(int); cy = (ys[keep] // CELL).astype(int)
    cells = set(zip(cx.tolist(), cy.tolist()))
    seen, boxes = set(), []
    for c0 in sorted(cells):
        if c0 in seen:
            continue
        stack, comp = [c0], []
        seen.add(c0)
        while stack:
            a, b = stack.pop(); comp.append((a, b))
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    n = (a + da, b + db)
                    if n in cells and n not in seen:
                        seen.add(n); stack.append(n)
        sel = np.isin(cx * 100000 + cy, [a * 100000 + b for a, b in comp])
        x0, x1 = xs[keep][sel].min() - PAD, xs[keep][sel].max() + PAD
        y0, y1 = ys[keep][sel].min() - PAD, ys[keep][sel].max() + PAD
        n = int(sel.sum())
        if n < 200:
            continue
        l, b = to_ll.transform(x0, y0); r, t = to_ll.transform(x1, y1)
        codes = collections.Counter(np.array([p[3] for p in pts])[keep][sel].tolist())
        boxes.append(dict(bbox=[round(l, 4), round(b, 4), round(r, 4), round(t, 4)], n_points=n,
                          km=[round((x1 - x0) / 1e3, 1), round((y1 - y0) / 1e3, 1)],
                          seagrass=codes[1] + codes[2], sand=codes[3] + codes[4]))
    boxes.sort(key=lambda b: -b["n_points"])
    areas = {f"baltic{i + 1}": dict(**b, epsg=32632, split=1) for i, b in enumerate(boxes)}
    json.dump(areas, open(os.path.join(OUT, "baltic_areas.json"), "w"), indent=1)
    for k, v in areas.items():
        print(k, v)

    points_path = os.path.join(EXT, "emodnet_eov", "blacksea_points.geojson")
    if not os.path.isfile(points_path):
        return  # the EMODnet spot check is optional for Baltic training
    bg = json.load(open(points_path, encoding="utf-8"))["features"]
    extra, seen = [], set()
    for f in bg:
        lo, la = f["geometry"]["coordinates"]
        if la < 43.0 or (round(lo, 3), round(la, 3)) in seen:   # keep the northern sites (Varna, Balchik)
            continue
        seen.add((round(lo, 3), round(la, 3)))
        p = f["properties"]
        extra.append({"type": "Feature", "geometry": f["geometry"],
                      "properties": {"class": "seagrass", "dataset": p.get("datasetid"), "date": (p.get("eventdate") or "")[:10],
                                     "depth": f"{p.get('mindepth')}-{p.get('maxdepth')}",
                                     "source": "EMODnet Seabed Habitats seagrass EOV 2025 (IO-BAS survey point)"}})
    json.dump({"type": "FeatureCollection", "name": "bg_extra_points", "features": extra},
              open(os.path.join(OUT, "bg_extra_points.geojson"), "w"), indent=1)
    print("bg extra points", len(extra))


if __name__ == "__main__":
    main()
