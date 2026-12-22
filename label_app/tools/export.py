"""Export label-app submissions.

    python tools/export.py            (Python with numpy, e.g. Python311 on the laptop)

Reads  label_app/labels/<area>.jsonl  (append-only; later submissions win)
Writes review/manual_<area>.geojson   (WGS84 polygons, property `class`, plus task_type, nickname, timestamp)
       label_app/exports/manual_<area>.npz
         labels   uint8 HxW on the area grid: 0 none, 1 sand, 2 seagrass, 3 rock, 4 not_seagrass, 5 unsure
         transform (6 floats, rasterio/affine order a,b,c,d,e,f), crs, codes (json)
         empty    int32 Nx5: r0,c0,h,w,code of windows submitted with nothing painted ("looked, saw none")
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
CODES = {"sand": 1, "seagrass": 2, "rock": 3, "not_seagrass": 4, "unsure": 5}


# ---------- UTM (north) -> WGS84, Snyder/USGS inverse transverse Mercator ----------
def utm_to_lonlat(x, y, zone):
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    x = np.asarray(x, float) - 500000.0
    y = np.asarray(y, float)
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
          + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
          + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    s, c, t = np.sin(p1), np.cos(p1), np.tan(p1)
    n1 = a / np.sqrt(1 - e2 * s ** 2)
    t1 = t ** 2
    c1 = ep2 * c ** 2
    r1 = a * (1 - e2) / (1 - e2 * s ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = p1 - (n1 * t / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6
           + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / c
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    return np.degrees(lon + lon0), np.degrees(lat)


# ---------- pixel mask -> polygons (4-connected, with holes) ----------
def mask_to_rings(mask):
    """Return list of (outer_ring, [hole_rings]) in grid corner coords (col, row)."""
    m = np.pad(mask.astype(bool), 1)
    nxt = {}
    rr, cc = np.nonzero(m[1:-1, 1:-1])
    for r, c in zip(rr.tolist(), cc.tolist()):
        R, C = r + 1, c + 1
        if not m[R - 1, C]:
            nxt.setdefault((c, r), []).append((c + 1, r))
        if not m[R, C + 1]:
            nxt.setdefault((c + 1, r), []).append((c + 1, r + 1))
        if not m[R + 1, C]:
            nxt.setdefault((c + 1, r + 1), []).append((c, r + 1))
        if not m[R, C - 1]:
            nxt.setdefault((c, r + 1), []).append((c, r))
    rings = []
    while nxt:
        start = next(iter(nxt))
        ring = [start]
        cur = start
        prev_dir = None
        while True:
            outs = nxt[cur]
            if len(outs) == 1 or prev_dir is None:
                nx = outs[0]
            else:  # diagonal touch: turn right (towards the interior) to keep 4-connectivity
                right = (-prev_dir[1], prev_dir[0])
                nx = next((o for o in outs if (o[0] - cur[0], o[1] - cur[1]) == right), outs[0])
            outs.remove(nx)
            if not outs:
                del nxt[cur]
            prev_dir = (nx[0] - cur[0], nx[1] - cur[1])
            cur = nx
            if cur == start and (cur not in nxt):
                break
            if cur == start:
                # start vertex still has another outgoing edge: ring closes here anyway
                break
            ring.append(cur)
        rings.append(simplify(ring))
    outers, holes = [], []
    for ring in rings:
        (outers if signed_area(ring) > 0 else holes).append(ring)
    polys = [(o, []) for o in outers]
    for h in holes:
        (x0, y0), (x1, y1) = h[0], h[1]
        # point just inside the filled pixel to the right of the hole's first edge
        dx, dy = x1 - x0, y1 - y0
        px, py = (x0 + x1) / 2 - dy * 0.25, (y0 + y1) / 2 + dx * 0.25
        best = None
        for i, (o, _) in enumerate(polys):
            if point_in_ring(px, py, o) and (best is None or signed_area(o) < signed_area(polys[best][0])):
                best = i
        if best is not None:
            polys[best][1].append(h)
    return polys


def simplify(ring):
    out = []
    n = len(ring)
    for i in range(n):
        a, b, c = ring[i - 1], ring[i], ring[(i + 1) % n]
        if (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]) != 0:
            out.append(b)
    return out


def signed_area(ring):
    s = 0.0
    for i in range(len(ring)):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % len(ring)]
        s += x0 * y1 - x1 * y0
    return s / 2


def point_in_ring(px, py, ring):
    inside = False
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        if (y0 > py) != (y1 > py) and px < x0 + (py - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def to_wgs84(ring, tr, zone):
    a, b, c, d, e, f = tr
    cols = np.array([p[0] for p in ring] + [ring[0][0]], float)
    rows = np.array([p[1] for p in ring] + [ring[0][1]], float)
    x = c + cols * a + rows * b
    y = f + cols * d + rows * e
    lon, lat = utm_to_lonlat(x, y, zone)
    pts = [[round(float(lo), 8), round(float(la), 8)] for lo, la in zip(lon, lat)]
    return pts


def export_area(area, meta):
    path = os.path.join(ROOT, "labels", area + ".jsonl")
    H, W = meta["height"], meta["width"]
    tr = meta["transform"]
    crs = meta["crs"]
    zone = int(crs.split(":")[-1]) - 32600
    assert 1 <= zone <= 60, "expected a UTM north EPSG:326xx grid"
    grid = np.zeros((H, W), np.uint8)
    empty = []
    feats = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            code = CODES[rec["class"]]
            px = np.array(rec.get("pixels") or [], int).reshape(-1, 2)
            if len(px) == 0:
                empty.append(list(rec["window"]) + [code])
                continue
            grid[px[:, 0], px[:, 1]] = code
            r0, c0 = px.min(0)
            r1, c1 = px.max(0) + 1
            sub = np.zeros((r1 - r0, c1 - c0), bool)
            sub[px[:, 0] - r0, px[:, 1] - c0] = True
            polys = []
            for outer, holes in mask_to_rings(sub):
                shift = lambda ring: [(x + c0, y + r0) for x, y in ring]
                # grid rings are clockwise once y points up; RFC 7946 wants CCW outers -> reverse
                polys.append([to_wgs84(shift(outer)[::-1], tr, zone)] +
                             [to_wgs84(shift(h)[::-1], tr, zone) for h in holes])
            geom = ({"type": "Polygon", "coordinates": polys[0]} if len(polys) == 1
                    else {"type": "MultiPolygon", "coordinates": polys})
            feats.append({"type": "Feature", "geometry": geom, "properties": {
                "class": rec["class"], "task_type": rec["task_type"], "nickname": rec["nickname"],
                "timestamp": rec["timestamp"], "task_id": rec["task_id"], "verdict": rec.get("verdict"),
                "n_pixels": int(len(px)), "area_ha": round(len(px) * abs(tr[0] * tr[4]) / 1e4, 3),
                "basemap": rec.get("basemap"), "source": "label_app"}})
    os.makedirs(os.path.join(ROOT, "exports"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "exports", f"manual_{area}.npz"), labels=grid,
                        transform=np.array(tr, float), crs=crs, codes=json.dumps(CODES),
                        empty=np.array(empty, np.int32).reshape(-1, 5))
    out = os.path.join(REPO, "review", f"manual_{area}.geojson")
    kept = []
    if os.path.exists(out):  # keep hand-drawn features (e.g. from geojson.io), replace only ours
        kept = [f for f in json.load(open(out, encoding="utf-8")).get("features", [])
                if (f.get("properties") or {}).get("source") != "label_app"]
    if feats or kept or os.path.exists(out):
        gj = {"type": "FeatureCollection", "name": f"manual_{area}", "features": kept + feats}
        with open(out, "w", encoding="utf-8") as f:
            json.dump(gj, f)
    counts = {k: int((grid == v).sum()) for k, v in CODES.items()}
    print(f"{area}: {len(feats)} polygons (+{len(kept)} hand-drawn kept), {len(empty)} empty submissions, pixels {counts}")


def main():
    areas = sys.argv[1:] or sorted(d for d in os.listdir(os.path.join(ROOT, "data"))
                                   if os.path.exists(os.path.join(ROOT, "data", d, "meta.json")))
    for a in areas:
        export_area(a, json.load(open(os.path.join(ROOT, "data", a, "meta.json"), encoding="utf-8")))


if __name__ == "__main__":
    main()
