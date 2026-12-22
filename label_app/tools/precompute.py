"""Precompute label-app data (CPU only, small outputs).

Run:  python label_app/tools/precompute.py [out_dir]
Reads datapack/ (read-only). Writes <out_dir>/<area>/{rgb,pred,meadows,grid}.png,
<out_dir>/<area>/meta.json and <out_dir>/tasks.json.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys, json, ctypes
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform, transform_geom
from PIL import Image

try:  # be polite to the training jobs
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass

D = str(Path(__file__).resolve().parents[2] / "datapack")
OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "out")
AREAS = ["sozopol", "nesebar", "burgas"]
RNG = np.random.default_rng(20261121)
GAMMA = float(os.environ.get("LABEL_GAMMA", "0.6"))
WIN = 100          # task view, grid px (1 km)
N_SAND, N_SEAGRASS, N_ROCK = 300, 90, 40


def read(path):
    with rasterio.open(path) as s:
        return s.read(1), s.profile


def lonlat(xs, ys, crs):
    lon, lat = warp_transform(crs, "EPSG:4326", list(xs), list(ys))
    return lon, lat


def window_bounds(r0, c0, h, w, tr, crs):
    """WGS84 [[s,w],[n,e]] of a grid window (corner average; error < 0.5 px for ~1 km windows)."""
    xl, xr = tr.c + c0 * tr.a, tr.c + (c0 + w) * tr.a
    yt, yb = tr.f + r0 * tr.e, tr.f + (r0 + h) * tr.e
    lon, lat = lonlat([xl, xr, xl, xr], [yt, yt, yb, yb], crs)
    return [[round((lat[2] + lat[3]) / 2, 7), round((lon[0] + lon[2]) / 2, 7)],
            [round((lat[0] + lat[1]) / 2, 7), round((lon[1] + lon[3]) / 2, 7)]]


def make_window(r, c, H, W, n=WIN):
    r0 = int(min(max(r - n // 2, 0), max(H - n, 0)))
    c0 = int(min(max(c - n // 2, 0), max(W - n, 0)))
    return [r0, c0, min(n, H), min(n, W)]


def rle(mask, r0=0, c0=0):
    out = []
    for r in range(mask.shape[0]):
        row = mask[r]
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            out.append([int(r + r0), int(s + c0), int(e - s)])
    return out


def spaced_points(mask, n, spacing):
    rr, cc = np.nonzero(mask)
    if len(rr) == 0 or n <= 0:
        return []
    order = RNG.permutation(len(rr))
    cells = {}
    pts = []
    for i in order:
        r, c = int(rr[i]), int(cc[i])
        gr, gc = r // spacing, c // spacing
        near = [p for dr in (-1, 0, 1) for dc in (-1, 0, 1) for p in cells.get((gr + dr, gc + dc), ())]
        if any((pr - r) ** 2 + (pc - c) ** 2 < spacing ** 2 for pr, pc in near):
            continue
        pts.append((r, c))
        cells.setdefault((gr, gc), []).append((r, c))
        if len(pts) >= n:
            break
    return pts


def stretch_rgb(rgb, water, d):
    """Shallow-water stretch: black point = dark water (0..-15 m), white point = bright shallows (0..-6 m),
    one common range for all bands (keeps colour balance), gamma, soft knee for land."""
    zl = water & (d <= 0) & (d >= -15)
    zh = water & (d <= 0) & (d >= -6)
    los = [np.nanpercentile(rgb[b][zl], 2) for b in range(3)]
    his = [np.nanpercentile(rgb[b][zh], 99) for b in range(3)]
    rng = max(h - l for h, l in zip(his, los))
    out = np.zeros_like(rgb, dtype=np.float32)
    for b in range(3):
        x = np.clip((rgb[b] - los[b]) / rng, 0, None) ** GAMMA
        knee = 0.85
        x = np.where(x > knee, knee + (1 - knee) * (1 - np.exp(-(x - knee) / (1 - knee))), x)
        out[b] = np.nan_to_num(x, nan=0.0)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def summer_median(area, water):
    cdir = os.path.join(D, "clean", area)
    dj = json.load(open(os.path.join(cdir, "dates.json")))
    keys = [d["key"] for d in dj["dates"]
            if d.get("usable") and 2017 <= int(d["key"][:4]) <= 2020 and 5 <= int(d["key"][4:6]) <= 9
            and os.path.exists(os.path.join(cdir, d["key"] + ".npz"))]
    bands = list(dj["bands"])
    bi = [bands.index("red"), bands.index("green"), bands.index("blue")]
    stack, qs = [], []
    for k in keys:
        z = np.load(os.path.join(cdir, k + ".npz"))
        stack.append(z["x"][bi])
        qs.append(z["q"])
    stack = np.stack(stack)              # T,3,H,W int16
    qs = np.stack(qs)                    # T,H,W
    H, W = qs.shape[1:]
    rgb = np.full((3, H, W), np.nan, np.float32)
    for r0 in range(0, H, 128):
        sl = slice(r0, r0 + 128)
        x = stack[:, :, sl].astype(np.float32) / 1e4
        q = qs[:, sl]
        wat = water[sl][None]
        good = np.where(wat, q == 0, (q == 0) | (q == 6))
        xm = np.where(good[:, None], x, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore")
            med = np.nanmedian(xm, axis=0)
            fb = np.nanmedian(np.where((q != 1)[:, None], x, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, fb)
        rgb[:, sl] = med
    return rgb, len(keys)


def main():
    os.makedirs(OUT, exist_ok=True)
    tasks = []
    elig = {}
    grids = {}
    for area in AREAS:
        od = os.path.join(OUT, area)
        os.makedirs(od, exist_ok=True)
        lab, prof = read(os.path.join(D, f"labels_{area}", "labels.tif"))
        water, _ = read(os.path.join(D, f"labels_{area}", "water.tif"))
        depth, dprof = read(os.path.join(D, f"labels_{area}", "depth.tif"))
        prob, _ = read(os.path.join(D, "best_map", f"{area}_seagrass_prob.tif"))
        cls, _ = read(os.path.join(D, "best_map", f"{area}_class.tif"))
        tr, crs = prof["transform"], prof["crs"]
        H, W = lab.shape
        water = water > 0
        dnod = dprof.get("nodata")
        dvalid = np.isfinite(depth) & ((depth != dnod) if dnod is not None else True)
        d = np.where(dvalid, depth, np.nan)

        cache = os.path.join(OUT, "..", "cache", f"{area}_median.npz")
        if os.path.exists(cache):
            z = np.load(cache); rgb, ndates = z["rgb"], int(z["n"])
        else:
            rgb, ndates = summer_median(area, water)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez_compressed(cache, rgb=rgb, n=ndates)
        img = stretch_rgb(rgb, water, d)
        Image.fromarray(np.moveaxis(img, 0, -1)).save(os.path.join(od, "rgb.png"), optimize=True)

        pred = (prob != 255) & (prob >= 127)   # 127/254 = 0.5
        pa = np.zeros((H, W, 4), np.uint8)
        pa[pred] = (0, 255, 90, 255)
        Image.fromarray(pa).save(os.path.join(od, "pred.png"), optimize=True)

        mead = lab == 2
        edge = mead & ~(np.roll(mead, 1, 0) & np.roll(mead, -1, 0) & np.roll(mead, 1, 1) & np.roll(mead, -1, 1))
        ma = np.zeros((H, W, 4), np.uint8)
        ma[edge] = (255, 220, 0, 255)
        Image.fromarray(ma).save(os.path.join(od, "meadows.png"), optimize=True)

        band = np.zeros((H, W), np.uint8)
        for code, (hi, lo) in enumerate([(1e9, -1), (-1, -3), (-3, -5), (-5, -8), (-8, -15), (-15, -1e9)], start=1):
            band[water & (d <= hi) & (d > lo)] = code
        band[~dvalid] = 0
        flags = water.astype(np.uint8) | ((cls == 2).astype(np.uint8) << 1) | (pred.astype(np.uint8) << 2)
        g = np.stack([lab.astype(np.uint8), band, flags], -1)
        Image.fromarray(g).save(os.path.join(od, "grid.png"), optimize=True)

        lon, lat = lonlat([tr.c, tr.c + W * tr.a], [tr.f + H * tr.e, tr.f], crs)
        meta = dict(area=area, height=H, width=W, crs=str(crs), transform=list(tr)[:6],
                    bounds_wgs84=[[lat[0], lon[0]], [lat[1], lon[1]]], n_summer_dates=ndates,
                    grid_png="R=labels(0 deep,1 other_shallow,2 seagrass,255 unknown); "
                             "G=depth band(0 land/nodata,1 >-1,2 -1..-3,3 -3..-5,4 -5..-8,5 -8..-15,6 <-15 m); "
                             "B=bits(1 water,2 best_map class==2,4 prob>=0.5)")
        json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=1)
        print(area, H, W, "summer dates", ndates, flush=True)

        elig[area] = dict(
            sand=(cls == 2) & (lab != 2) & water,
            seagrass=water & (d <= -1) & (d >= -8),
            rock=water & (lab == 1) & (d <= -0.5) & (d >= -6),
        )
        grids[area] = (tr, crs, H, W)

        # candidate verdict tasks: one per object, big objects split into ~1 km chunks
        gj = json.load(open(os.path.join(D, "objects", "best_map", f"{area}_objects.geojson")))
        cands = [f for f in gj["features"] if f["properties"]["status"].startswith("candidate")]
        cands.sort(key=lambda f: -f["properties"]["area_ha"])
        for rank, f in enumerate(cands):
            gu = transform_geom("EPSG:4326", crs, f["geometry"])
            m = rasterize([(gu, 1)], out_shape=(H, W), transform=tr, dtype="uint8").astype(bool)
            if not m.any():
                continue
            rr, cc = np.nonzero(m)
            rmin, rmax, cmin, cmax = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
            tid = f["properties"].get("track_id") or f"{area}_{rank}"
            if rmax - rmin <= 120 and cmax - cmin <= 120:
                chunks = [(rmin, cmin, rmax - rmin, cmax - cmin)]
            else:
                chunks = [(r, c, min(WIN, rmax - r), min(WIN, cmax - c))
                          for r in range(rmin, rmax, WIN) for c in range(cmin, cmax, WIN)]
            k = 0
            for (r, c, h, w) in chunks:
                sub = np.zeros_like(m)
                sub[r:r + h, c:c + w] = m[r:r + h, c:c + w]
                if sub.sum() < 20:
                    continue
                n = max(WIN, h + 30, w + 30) if len(chunks) == 1 else WIN + 20
                n = min(n, 160)
                win = make_window(r + h // 2, c + w // 2, H, W, n)
                tasks.append(dict(
                    id=f"cand_{tid}" + (f"_{k}" if len(chunks) > 1 else ""), area=area, type="candidate",
                    window=win, bounds=window_bounds(*win, tr, crs),
                    prefill=rle(m[win[0]:win[0] + win[2], win[1]:win[1] + win[3]], win[0], win[1]),
                    geometry=f["geometry"], area_ha=f["properties"]["area_ha"],
                    mean_prob=f["properties"].get("mean_prob"),
                    priority=round(float(f["properties"]["area_ha"]), 3), part=k))
                k += 1

    # sampled point tasks, spread over areas by eligible area
    for typ, total, spacing in [("sand", N_SAND, 25), ("seagrass", N_SEAGRASS, 40), ("rock", N_ROCK, 50)]:
        cnt = {a: int(elig[a][typ].sum()) for a in AREAS}
        s = sum(cnt.values()) or 1
        for a in AREAS:
            tr, crs, H, W = grids[a]
            n = int(round(total * cnt[a] / s))
            for i, (r, c) in enumerate(spaced_points(elig[a][typ], n, spacing)):
                win = make_window(r, c, H, W)
                tasks.append(dict(id=f"{typ}_{a}_{i:03d}", area=a, type=typ, window=win, point=[r, c],
                                  bounds=window_bounds(*win, tr, crs)))
    summary = {}
    for t in tasks:
        summary.setdefault(t["type"], 0)
        summary[t["type"]] += 1
    json.dump(dict(version=1, created="2026-11-21", window_px=WIN, tasks=tasks), open(os.path.join(OUT, "tasks.json"), "w"),
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("tasks", len(tasks), summary)


if __name__ == "__main__":
    main()
