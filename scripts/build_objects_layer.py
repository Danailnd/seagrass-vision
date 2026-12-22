"""Meadow blobs for the map app: every area's meadow objects (scripts/meadow_objects.py) merged per window, and named.

The coast boxes overlap, so the same meadow comes out of several areas with slightly different outlines. Per window
all outlines are dissolved into one shape, smoothed (closing: grow then shrink by SMOOTH_M, so gaps narrower than
~2*SMOOTH_M join and pixel steps round off), holes filled, and split back into single blobs from MIN_HA. A blob is
'mapped meadow' when any outline in it was, else a 'candidate'.

Names:
  known meadow   = the ground-truth meadow (Berov et al. 2022 / EMODnet, labels_<area>/meadow_id.tif + meadows.json)
                   it overlaps most (or the nearest within NEAR_M); others it also covers are listed in `also`.
  possible new   = "<nearest coastal place> N<k>": all candidate blobs of all windows are merged into fixed footprints,
                   so a candidate keeps its name from month to month; k = 1 for the biggest footprint near that place.
                   Two blobs of one window on the same footprint get a, b, ... ("Kamchia N2a").

Usage:  python scripts/build_objects_layer.py [--run w365_temporalF3b_all_d7_prior]
Output: datapack/viewer/tiles/objects/<window_end>.json  (GeoJSON FeatureCollection, lon/lat rounded to ~1 m;
                                                           properties: name, also, ha, status, label = [lat, lon])
        datapack/viewer/tiles/objects/index.json        (sorted window keys; the app shows the latest one <= the month)
"""
import argparse, glob, json, os
import numpy as np
import rasterio
from rasterio import features
from pyproj import Transformer
from shapely.geometry import Point, Polygon, mapping, shape
from shapely.ops import transform, unary_union

ROOT = "datapack"
SMOOTH_M, MIN_HA, NEAR_M = 15, 0.5, 100
LETTERS = "abcdefghijklmnopqrstuvwxyz"
TO_M = Transformer.from_crs("EPSG:4326", "EPSG:32635", always_xy=True).transform
TO_LL = Transformer.from_crs("EPSG:32635", "EPSG:4326", always_xy=True).transform
# coastal places for naming new meadows (lat, lon), north to south
PLACES = [("Durankulak", 43.690, 28.531), ("Krapets", 43.630, 28.565), ("Shabla", 43.539, 28.535), ("Tyulenovo", 43.495, 28.585),
          ("Kamen Bryag", 43.452, 28.551), ("Kavarna", 43.433, 28.339), ("Balchik", 43.408, 28.163), ("Kranevo", 43.343, 28.060),
          ("Golden Sands", 43.285, 28.043), ("Sveti Konstantin", 43.230, 28.010), ("Varna", 43.204, 27.910), ("Kamchia", 43.020, 27.880),
          ("Shkorpilovtsi", 42.960, 27.890), ("Byala", 42.875, 27.890), ("Obzor", 42.818, 27.880), ("Sveti Vlas", 42.713, 27.760),
          ("Nesebar", 42.659, 27.736), ("Ravda", 42.642, 27.680), ("Pomorie", 42.556, 27.640), ("Burgas", 42.504, 27.462),
          ("Chernomorets", 42.444, 27.640), ("Sozopol", 42.418, 27.696), ("Primorsko", 42.268, 27.758), ("Kiten", 42.234, 27.775),
          ("Lozenets", 42.210, 27.810), ("Tsarevo", 42.170, 27.851), ("Ahtopol", 42.098, 27.940), ("Sinemorets", 42.063, 27.976),
          ("Rezovo", 41.983, 28.030)]
PLACE_PTS = [(n, Point(TO_M(lon, lat))) for n, lat, lon in PLACES]


def rnd(c):
    return [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 5), round(c[1], 5)]


def pretty(n):
    return n.replace("_", " ")


def ground_truth():
    """meadow name -> polygon (EPSG:32635) from every area's meadow ids."""
    by = {}
    for mj in glob.glob(os.path.join(ROOT, "labels_*", "meadows.json")):
        names = {m["id"]: m["name"] for m in json.load(open(mj))["meadows"]}
        tif = os.path.join(os.path.dirname(mj), "meadow_id.tif")
        if not names or not os.path.exists(tif):
            continue
        with rasterio.open(tif) as r:
            a = r.read(1).astype(np.int32)
            for geom, v in features.shapes(a, mask=a > 0, transform=r.transform):
                if int(v) in names:
                    by.setdefault(names[int(v)], []).append(shape(geom))
    return {n: unary_union(g) for n, g in by.items()}


def blobs(fts):
    geoms = [transform(TO_M, shape(f["geometry"])).buffer(0) for f in fts]
    known = unary_union([g for g, f in zip(geoms, fts) if f["properties"]["status"].startswith("mapped")])
    merged = unary_union(geoms).buffer(SMOOTH_M).buffer(-SMOOTH_M)
    out = []
    for g in getattr(merged, "geoms", [merged]):
        g = Polygon(g.exterior).simplify(3)
        if not g.is_empty and g.area >= MIN_HA * 1e4:
            out.append((g, not known.is_empty and g.intersects(known)))
    return out


def gt_name(g, gt):
    hits = sorted(((g.intersection(p).area, n) for n, p in gt.items() if g.intersects(p)), reverse=True)
    if hits:
        return hits[0][1], [n for _, n in hits[1:]]
    d, n = min((g.distance(p), n) for n, p in gt.items())
    return (n, []) if d <= NEAR_M else (None, [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="w365_temporalF3b_all_d7_prior")
    a = ap.parse_args()
    out = os.path.join(ROOT, "viewer", "tiles", "objects"); os.makedirs(out, exist_ok=True)
    by = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "objects", a.run, "*_objects.geojson"))):
        for ft in json.load(open(f))["features"]:
            by.setdefault(str(ft["properties"]["window_end"]), []).append(ft)
    wins = {k: blobs(fs) for k, fs in by.items()}
    gt = ground_truth()
    print(f"{len(gt)} ground-truth meadows", flush=True)

    # fixed footprints of the candidates over all windows, named after the nearest place, biggest first
    fp = unary_union([g for bl in wins.values() for g, known in bl if not known])
    fps = sorted(getattr(fp, "geoms", [fp]), key=lambda g: -g.area)
    count, fp_name = {}, []
    for g in fps:
        place = min(PLACE_PTS, key=lambda p: g.distance(p[1]))[0]
        count[place] = count.get(place, 0) + 1
        fp_name.append(f"{place} N{count[place]}")

    n_out = 0
    for k, bl in wins.items():
        feats, used = [], {}
        for g, known in sorted(bl, key=lambda b: -b[0].area):
            name, also = gt_name(g, gt) if known else (None, [])
            if name is None:                              # candidate, or 'mapped' but no named meadow close by
                ov = [g.intersection(p).area for p in fps]
                i = int(np.argmax(ov)) if ov and max(ov) > 0 else None
                name = fp_name[i] if i is not None else min(PLACE_PTS, key=lambda p: g.distance(p[1]))[0] + " meadow"
                used[name] = used.get(name, 0) + 1
                name = "\0" + name
            lp = transform(TO_LL, g.representative_point())
            feats.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=rnd(mapping(transform(TO_LL, g))["coordinates"])),
                              properties=dict(name=name, also=[pretty(x) for x in also], ha=round(g.area / 1e4, 1),
                                              status="mapped meadow" if known else "candidate (outside mapped meadows)",
                                              label=[round(lp.y, 5), round(lp.x, 5)])))
        seen = {}
        for f in feats:
            n = f["properties"]["name"]
            if n.startswith("\0"):                        # two blobs of one window on one footprint: Kamchia N2a, N2b
                n = n[1:]
                if used[n] > 1:
                    seen[n] = seen.get(n, 0) + 1
                    n += LETTERS[min(seen[n], 26) - 1]
            f["properties"]["name"] = pretty(n)
        n_out += len(feats)
        json.dump(dict(type="FeatureCollection", features=feats), open(os.path.join(out, f"{k}.json"), "w"), separators=(",", ":"))
    json.dump(dict(run=a.run, windows=sorted(by)), open(os.path.join(out, "index.json"), "w"))
    print(f"{len(by)} windows, {len(fps)} candidate footprints, {n_out} blobs -> {out}")


if __name__ == "__main__":
    main()
