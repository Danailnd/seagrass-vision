"""Meadow OBJECTS from seagrass probability maps: blobs with an id, area, confidence and outline, tracked over time,
and scored as objects against the mapped meadows (Berov et al. 2022).

Usage:  python scripts/meadow_objects.py --run w365_temporal [--areas ...]     time series (timeseries_rolling/<run>/)
        python scripts/meadow_objects.py --best                                 the single best map (datapack/best_map/)
Output: datapack/objects/<run>/<area>_objects.geojson   one feature per object per window (WGS84): track_id,
                                                         window_end, area_ha, mean_prob, core_ha, status
        datapack/objects/<run>/<area>_tracks.csv         area of every tracked meadow per window
        datapack/objects/<run>/metrics.json + README.md  object scores per area and window

Objects: core = probability >= 0.7, object = connected region of probability >= 0.4 that contains core (seeded
  growth, so a meadow is its confident centre plus its less certain edge), holes filled, 1-px closing, < 0.5 ha dropped.
Tracking: an object keeps the track id of the previous window's object it overlaps most (IoU >= 0.2), else a new id.
Object scores (each mapped meadow = one object):
  found      = mapped meadows whose area is >= 50 % covered by predicted objects
  meadow_iou = mean IoU of each mapped meadow with the objects touching it
  outside    = predicted objects with < 10 % of their area within 50 m of a mapped meadow ("candidates": either
               unmapped real meadows or false alarms; the ground truth cannot tell)
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import rasterio
import rasterio.features
from rasterio.warp import transform_geom
from scipy import ndimage
from shapely.geometry import shape, mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402

CORE, EDGE, MIN_PX = 0.7, 0.4, 50


def objects(p, zone):
    p = np.where(np.isnan(p), 0, p) * zone
    edge, core = p >= EDGE, p >= CORE
    lab, n = ndimage.label(edge)
    keep = np.zeros(n + 1, bool); keep[np.unique(lab[core])] = True; keep[0] = False
    m = keep[lab]
    m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=1)) & zone
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    out = np.zeros_like(lab)
    k = 0
    for i, s in enumerate(sizes, 1):
        if s >= MIN_PX:
            k += 1; out[lab == i] = k
    return out, k


def rdp(path):
    a = rasterio.open(path).read(1)
    return np.where(a == 255, np.nan, a / 254.0)


def score(obj, mid, L):
    near = ndimage.binary_dilation(L == 2, iterations=5)
    ids = [int(i) for i in np.unique(mid[(L == 2) & (mid > 0)])]
    pred = obj > 0
    found, ious = 0, []
    for i in ids:
        g = (mid == i) & (L == 2)
        if (pred & g).sum() >= 0.5 * g.sum():
            found += 1
        touch = np.unique(obj[g & pred])
        o = np.isin(obj, touch[touch > 0])
        ious.append((o & g).sum() / max(1, (o | g).sum()))
    outside_n, outside_ha = 0, 0.0
    for j in range(1, obj.max() + 1):
        o = obj == j
        if (o & near).sum() < 0.1 * o.sum():
            outside_n += 1; outside_ha += o.sum() * 0.01
    return dict(mapped_meadows=len(ids), found=found, meadow_iou=round(float(np.mean(ious)), 3), objects=int(obj.max()),
                objects_ha=round(float(pred.sum()) * 0.01, 1), outside_objects=outside_n, outside_ha=round(outside_ha, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    a = ap.parse_args()
    name = "best_map" if a.best else a.run
    od = os.path.join(ROOT, "objects", name); os.makedirs(od, exist_ok=True)
    metrics = {}
    for area in a.areas:
        L, mid = rd(area, "labels.tif"), rd(area, "meadow_id.tif")
        depth, water = rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
        zone = water & (depth >= -15) & (depth <= 0)
        if a.best:
            seq = [("2017_2020", rdp(os.path.join(ROOT, "best_map", f"{area}_seagrass_prob.tif")))]
        else:
            d = os.path.join(ROOT, "timeseries_rolling", a.run, area)
            seq = [(os.path.basename(f)[:8], rdp(f)) for f in sorted(glob.glob(os.path.join(d, "2*_seagrass_prob.tif")))]
        if not seq:
            continue
        ref = rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif"))
        feats, tracks, prev, next_id, m_rows = [], [], None, 1, []
        for key, p in seq:
            obj, n = objects(p, zone)
            tid = {}
            if prev is not None:                                            # match to the previous window's objects
                for j in range(1, n + 1):
                    o = obj == j
                    cand, cnt = np.unique(prev[0][o], return_counts=True)
                    best, biou = None, 0.0
                    for c, _ in zip(cand, cnt):
                        if c == 0:
                            continue
                        q = prev[0] == c
                        iou = (o & q).sum() / (o | q).sum()
                        if iou > biou:
                            best, biou = c, iou
                    if best is not None and biou >= 0.2 and prev[1][best] not in tid.values():
                        tid[j] = prev[1][best]
            for j in range(1, n + 1):
                if j not in tid:
                    tid[j] = next_id; next_id += 1
            m = score(obj, mid, L); m["window_end"] = key; m_rows.append(m)
            near = ndimage.binary_dilation(L == 2, iterations=5)
            for geom, v in rasterio.features.shapes(obj.astype(np.int32), mask=obj > 0, transform=ref.transform):
                j = int(v); o = obj == j
                status = "mapped meadow" if (o & near).sum() >= 0.1 * o.sum() else "candidate (outside mapped meadows)"
                g = shape(geom).simplify(5)
                feats.append(dict(type="Feature", geometry=transform_geom(ref.crs, "EPSG:4326", mapping(g)),
                                  properties=dict(area=area, window_end=key, track_id=f"{area}_{tid[j]}",
                                                  area_ha=round(float(o.sum()) * 0.01, 2), mean_prob=round(float(np.nanmean(p[o])), 3),
                                                  core_ha=round(float((o & (p >= CORE)).sum()) * 0.01, 2), status=status)))
            for j in range(1, n + 1):
                tracks.append(dict(window_end=key, track_id=f"{area}_{tid[j]}", area_ha=round(float((obj == j).sum()) * 0.01, 2)))
            prev = (obj, tid)
        json.dump(dict(type="FeatureCollection", features=feats), open(os.path.join(od, f"{area}_objects.geojson"), "w"))
        with open(os.path.join(od, f"{area}_tracks.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["window_end", "track_id", "area_ha"]); w.writeheader(); w.writerows(tracks)
        metrics[area] = m_rows
        avg = {k: round(float(np.mean([r[k] for r in m_rows])), 2) for k in m_rows[0] if k != "window_end"}
        print(area, "mean over windows:", avg, flush=True)
    json.dump(metrics, open(os.path.join(od, "metrics.json"), "w"), indent=1)
    lines = [f"# Meadow objects: {name}", "", "Built by `scripts/meadow_objects.py` (see its docstring). Mean over windows.", "",
             "| area | mapped meadows | found (>=50% covered) | meadow IoU | objects | objects ha | candidates outside mapped | candidates ha |",
             "|---|---|---|---|---|---|---|---|"]
    for area, rows in metrics.items():
        f = lambda k: round(float(np.mean([r[k] for r in rows])), 1)
        lines.append(f"| {area} | {rows[0]['mapped_meadows']} | {f('found')} | {round(float(np.mean([r['meadow_iou'] for r in rows])), 2)} | "
                     f"{f('objects')} | {f('objects_ha')} | {f('outside_objects')} | {f('outside_ha')} |")
    open(os.path.join(od, "README.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
