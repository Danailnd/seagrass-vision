"""Demo viewer of everything so far: temporal model over time, meadow objects, best map, synthetic change test.

Usage:  python scripts/build_demo_viewer.py [--run w365_temporal2_all]
            [--syn w365_synth_temporal2] [--objects w365_temporal2_all]   (CPU, a few minutes)
Output: datapack/demo_viewer/  index.html + data.json + <area>/*.png|jpg  (open with any static web server:
        python -m http.server -d datapack/demo_viewer 8780)
Layers per area (all warped to Web Mercator for Leaflet):
  win_<key>.jpg      true colour of that 12-month window (median of clear summer dates, else all dates), water-stretched
  tp_<key>.png       temporal model seagrass probability (green, opacity = probability)
  syn_<key>.png      same model on the synthetic-change dates (Sozopol, Nesebar)
  best.png           static best map (3-model union, 2017-2020)
  meadows.png        mapped meadows (Berov et al. 2022) outline; regions.png = synthetic change regions
Objects (track id, area, status) come from objects/w365_temporal/<area>_objects.geojson.
"""
import csv, glob, json, os, sys
from datetime import date
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402

OUT = os.path.join(ROOT, "demo_viewer")
AREAS = ["sozopol", "nesebar", "burgas"]
RUN, SYN, OBJ = "w365_temporal", "w365_synth_temporal", "w365_temporal"


def main():
    import argparse
    global RUN, SYN, OBJ
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN); ap.add_argument("--syn", default=SYN); ap.add_argument("--objects", default=None)
    a = ap.parse_args()
    RUN, SYN, OBJ = a.run, a.syn, a.objects or a.run
    data = dict(areas={}, run=RUN, syn=SYN)
    for area in AREAS:
        od = os.path.join(OUT, area); os.makedirs(od, exist_ok=True)
        src = rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif"))
        sT, scrs, H, W = src.transform, src.crs, src.height, src.width
        b = src.bounds
        dT, dW, dH = calculate_default_transform(scrs, "EPSG:3857", W, H, *b)

        def warp(arr, nodata, nearest=True):
            out = np.full((dH, dW), nodata, arr.dtype)
            reproject(arr, out, src_transform=sT, src_crs=scrs, dst_transform=dT, dst_crs="EPSG:3857",
                      src_nodata=nodata, dst_nodata=nodata, resampling=Resampling.nearest if nearest else Resampling.bilinear)
            return out

        b3857 = (dT.c, dT.f + dT.e * dH, dT.c + dT.a * dW, dT.f)
        w_, s_, e_, n_ = transform_bounds("EPSG:3857", "EPSG:4326", *b3857)
        L, depth, water = rd(area, "labels.tif"), rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
        zone = water & (depth >= -15) & (depth <= 0)

        def prob_png(p, path, rgb=(40, 220, 90)):
            p = np.where(water, p, np.nan)          # no-go areas (lakes, ports: build_exclude.py) and land stay empty
            a = np.where(np.isnan(p), 0, np.clip((p - 0.25) / 0.5, 0, 1)) * 230
            img = np.zeros((H, W, 4), np.uint8); img[..., 0], img[..., 1], img[..., 2] = rgb; img[..., 3] = a.astype(np.uint8)
            Image.fromarray(np.dstack([warp(img[..., k], 0) for k in range(4)])).save(path, optimize=True)

        def rdp(path):
            a = rasterio.open(path).read(1)
            return np.where(a == 255, np.nan, a / 254.0)

        def outline(mask, path, rgb):
            e = mask & ~ndimage.binary_erosion(mask, iterations=1)
            img = np.zeros((H, W, 4), np.uint8); img[e] = (*rgb, 255)
            Image.fromarray(np.dstack([warp(img[..., k], 0) for k in range(4)])).save(path, optimize=True)

        outline(L == 2, os.path.join(od, "meadows.png"), (255, 210, 0))
        prob_png(rdp(os.path.join(ROOT, "best_map", f"{area}_seagrass_prob.tif")), os.path.join(od, "best.png"), (255, 90, 200))
        has_syn = os.path.exists(os.path.join(ROOT, "synthetic", area, "regions.tif"))
        if has_syn:
            R = rasterio.open(os.path.join(ROOT, "synthetic", area, "regions.tif")).read(1)
            img = np.zeros((H, W, 4), np.uint8)
            for code, col in ((1, (255, 60, 60)), (2, (255, 140, 0)), (3, (60, 160, 255)), (4, (255, 255, 255))):
                m = R == code; e = m & ~ndimage.binary_erosion(m, iterations=1); img[e] = (*col, 255)
            Image.fromarray(np.dstack([warp(img[..., k], 0) for k in range(4)])).save(os.path.join(od, "regions.png"), optimize=True)

        # stretch for the true-colour images: fixed per area, from the full-period summer median
        info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
        dates = [d for d in info["dates"] if d["usable"]]
        cache = {}

        def rgb_median(ds):
            stack = []
            for d in ds:
                if d["key"] not in cache:
                    z = np.load(os.path.join(ROOT, "clean", area, d["key"] + ".npz"))
                    x = z["x"][[3, 2, 1]].astype(np.float32) / 1e4; x[:, z["q"] != 0] = np.nan
                    cache[d["key"]] = x.astype(np.float16)
                stack.append(cache[d["key"]])
            return np.nanmedian(np.stack(stack).astype(np.float32), 0)

        summer = [d for d in dates if 5 <= int(d["key"][4:6]) <= 9 and d["key"] < "2021"]
        ref = rgb_median(summer)
        land = ~water
        lo = [np.nanpercentile(ref[c][zone], 1) for c in range(3)]
        hi = [np.nanpercentile(ref[c][zone], 99.5) for c in range(3)]
        lo_l = [np.nanpercentile(ref[c][land], 2) for c in range(3)]
        hi_l = [np.nanpercentile(ref[c][land], 98) for c in range(3)]

        def to_rgb(x):
            img = np.zeros((H, W, 3), np.uint8)
            for c in range(3):
                wv = 0.08 + 0.92 * np.clip((x[c] - lo[c]) / (hi[c] - lo[c]), 0, 1) ** 0.6   # brighter water
                lv = np.clip((x[c] - lo_l[c]) / (hi_l[c] - lo_l[c]), 0, 1)
                img[..., c] = (np.where(water, wv, lv * 0.85) * 255).astype(np.uint8)
            img[np.isnan(x).any(0)] = 0
            return np.dstack([warp(img[..., k], 0) for k in range(3)])

        Image.fromarray(to_rgb(ref)).save(os.path.join(od, "static.jpg"), quality=85)
        keys = sorted(os.path.basename(f)[:8] for f in glob.glob(os.path.join(ROOT, "timeseries_rolling", RUN, area, "2*_seagrass_prob.tif")))
        windows = []
        for k in keys:
            end = date(int(k[:4]), int(k[4:6]), 1).toordinal()
            ds = [d for d in dates if end - 365 <= date(int(d["key"][:4]), int(d["key"][4:6]), int(d["key"][6:8])).toordinal() < end]
            sm = [d for d in ds if 5 <= int(d["key"][4:6]) <= 9] or ds
            Image.fromarray(to_rgb(rgb_median(sm))).save(os.path.join(od, f"win_{k}.jpg"), quality=80)
            p = rdp(os.path.join(ROOT, "timeseries_rolling", RUN, area, f"{k}_seagrass_prob.tif"))
            prob_png(p, os.path.join(od, f"tp_{k}.png"))
            row = dict(key=k, n_dates=len(ds), seagrass_ha=round(float(((p >= 0.5) & zone & water).sum()) * 0.01, 1))
            rk = os.path.join(ROOT, "timeseries_rolling", RUN, area, f"{k}_rock.tif")
            if os.path.exists(rk):                      # 4-class models: rock (shore stones) probability
                pr = rdp(rk); prob_png(pr, os.path.join(od, f"rock_{k}.png"), (205, 120, 55))
                row["rock_ha"] = round(float(((pr >= 0.5) & zone & water).sum()) * 0.01, 1)
            sp = os.path.join(ROOT, "timeseries_rolling", SYN, area, f"{k}_seagrass_prob.tif")
            if os.path.exists(sp):
                ps = rdp(sp); prob_png(ps, os.path.join(od, f"syn_{k}.png"))
                for code, nm in ((1, "erased"), (2, "half_erased"), (3, "added"), (4, "control")):
                    m = R == code
                    row[f"syn_{nm}"] = round(float((ps[m] >= 0.5).mean()), 2)
                    row[f"real_{nm}"] = round(float((p[m] >= 0.5).mean()), 2)
            windows.append(row)
            print(area, row, flush=True)
            cache = {kk: v for kk, v in cache.items() if kk >= ds[0]["key"]} if ds else cache   # keep memory bounded
        # objects + tracks
        og = os.path.join(ROOT, "objects", OBJ, f"{area}_objects.geojson")
        objs = json.load(open(og))["features"] if os.path.exists(og) else []
        for f in objs:
            f["geometry"]["coordinates"] = json.loads(json.dumps(f["geometry"]["coordinates"]),
                                                      parse_float=lambda s: round(float(s), 5))
        tracks = {}
        tp = os.path.join(ROOT, "objects", OBJ, f"{area}_tracks.csv")
        if os.path.exists(tp):
            for r in csv.DictReader(open(tp)):
                tracks.setdefault(r["track_id"], {})[r["window_end"]] = float(r["area_ha"])
        top = sorted(tracks, key=lambda t: -np.mean(list(tracks[t].values())) * len(tracks[t]))[:8]
        data["areas"][area] = dict(bounds=[[s_, w_], [n_, e_]], windows=windows, synthetic=has_syn,
                                   objects=objs, tracks={t: tracks[t] for t in top},
                                   mapped_ha=round(float((L == 2).sum()) * 0.01, 1))
    json.dump(data, open(os.path.join(OUT, "data.json"), "w"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
