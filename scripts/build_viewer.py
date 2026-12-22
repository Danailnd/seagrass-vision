"""Build a local map viewer for a seagrass data pack: every kept date, our labels, the published ground truth,
the masks/filters, and a seagrass-vs-surrounding-seabed reflectance check.

Usage:  python scripts/build_viewer.py [area ...] [--serve]     (default: every area in scripts/areas.py with a pack)
Output: datapack/viewer/<area>/ + datapack/viewer/index.html, areas.js
        (served on http://localhost:8766 with --serve; pixel reading needs http, not file://)
"""
import argparse, glob, http.server, json, os, re, shutil, sys, webbrowser
from functools import partial
import numpy as np
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from PIL import Image
from tqdm import tqdm

INVALID = (0, 1, 3, 8, 9, 10)
STAT_BANDS = ["coastal", "blue", "green", "red", "rededge1", "nir"]
BEROV = "data/processed/zostera_bulgaria.geojson"
EMOD = "data/processed/emodnet_bg004003.geojson"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from areas import AREAS  # noqa: E402
ROOT = "datapack"
BEST = os.path.join(ROOT, "best_map")       # scripts/build_best_map.py output (club PC): 3-model union, preferred
DEMO = BEST if os.path.exists(os.path.join(BEST, "summary.json")) else os.path.join(ROOT, "demo_map")
TS = os.path.join(ROOT, "timeseries")       # scripts/build_timeseries.py output: smoothed seagrass map for every clean date
KNOWN_MIN = 0.2                             # a predicted meadow is "known" if >= 20 % of it is inside a dive-verified meadow


CON_WIN = 9                                 # seabed contrast: median over this many nearest usable dates
CON_DEPTH = -20                             # ... shown only from the shore down to this depth (m)
CON_SIGMA = 25                              # ... "surroundings" = Gaussian blur, 25 px = 250 m


def _nanblur(a, s):
    from scipy import ndimage
    v = ~np.isnan(a)
    return ndimage.gaussian_filter(np.where(v, a, 0), s) / np.maximum(ndimage.gaussian_filter(v.astype(np.float32), s), 1e-6)


def build_contrast(cdir, keys, DP, warp, out):
    """Seabed contrast per usable date: mean of blue and green on good pixels, median over the CON_WIN nearest
    usable dates (single dates are too noisy), divided by its 250 m surroundings. Meadows are darker than the
    seabed around them at the same depth (blue/green local contrast ~ -0.5 sd; the blue/green ratio was weaker).
    Dark = darker than surroundings = seagrass-like."""
    import warnings; warnings.simplefilter("ignore", RuntimeWarning)
    os.makedirs(out, exist_ok=True)
    done = os.path.join(out, "done.json"); params = dict(win=CON_WIN, depth=CON_DEPTH, sigma=CON_SIGMA, keys=keys)
    if os.path.exists(done) and json.load(open(done)) == params:
        return
    shallow = (DP < 0) & (DP > CON_DEPTH)
    stack = []
    for k in tqdm(keys, desc="contrast load"):
        z = np.load(os.path.join(cdir, k + ".npz"))
        cb = list(z["bands"])
        x = (z["x"][cb.index("blue")].astype(np.float32) + z["x"][cb.index("green")]) / 2
        x[(z["q"] != 0) | ~shallow] = np.nan
        stack.append(x.astype(np.float16))
    stack = np.stack(stack)
    zone = (DP < -1.5) & (DP > -15)                # stretch stats skip the surf line
    h = CON_WIN // 2
    for i, k in enumerate(tqdm(keys, desc="contrast")):
        a = max(0, min(i - h, len(keys) - CON_WIN))
        m = np.nanmedian(stack[a:a + CON_WIN].astype(np.float32), axis=0)
        an = _nanblur(m, 1) / _nanblur(m, CON_SIGMA) - 1
        an[np.isnan(m)] = np.nan
        zv = an[zone & ~np.isnan(an)]
        if zv.size < 100:
            continue
        med = np.median(zv); mad = np.median(np.abs(zv - med)) * 1.4826
        v = warp(np.clip(0.5 + (an - med) / (5 * max(mad, 1e-6)), 0, 1).astype(np.float32), np.nan, nearest=False)
        alpha = (~np.isnan(v)).astype(np.uint8) * 255
        g8 = np.nan_to_num(v * 255).astype(np.uint8)
        Image.fromarray(np.dstack([g8, g8, g8, alpha]), "RGBA").save(os.path.join(out, k + ".webp"), quality=85)
    json.dump(params, open(done, "w"))


FILL_SHOW_MIN = 0.9                         # cleaned view: only dates with >= 90 % of the 0 to -15 m zone good
FILL_MAX_DAYS = 60                          # cloud holes are filled from the last good pixel, if at most this old


def build_fill(cdir, qa, DP, WT, warp, out):
    """Cleaned view per date: good pixels of that date; cloud holes filled with the most recent good pixel of an
    earlier usable date (<= FILL_MAX_DAYS old). Per date: haze removed (darkest water per channel subtracted), then one
    brightness factor for all channels (keeps natural colour) so its 2 to 15 m water fills the range."""
    os.makedirs(out, exist_ok=True)
    keys = sorted(k for k in qa if qa[k].get("usable"))
    show = [k for k in keys if qa[k]["usable_frac"] >= FILL_SHOW_MIN]
    if all(os.path.exists(os.path.join(out, k + ".webp")) for k in show):
        return
    water, zone_all = WT > 0, (DP < -2) & (DP > -15)
    base = np.array([0.04, 0.07, 0.08], np.float32)          # same colour balance as the raw view
    last = when = None
    for k in tqdm(keys, desc="fill"):
        day = int((np.datetime64(qa[k]["date"]) - np.datetime64("1970-01-01")).astype(int))
        z = np.load(os.path.join(cdir, k + ".npz"))
        cb = list(z["bands"])
        rgb = np.stack([z["x"][cb.index(b)] for b in ("red", "green", "blue")], -1).astype(np.float32) / 1e4 / base
        good = (z["q"] == 0) & water
        if last is None:
            last = np.full(rgb.shape, np.nan, np.float32); when = np.full(good.shape, -10 ** 6, np.int32)
        last[good] = rgb[good]; when[good] = day
        path = os.path.join(out, k + ".webp")
        if qa[k]["usable_frac"] < FILL_SHOW_MIN or os.path.exists(path):
            continue
        lo = np.percentile(rgb[good], 1, axis=0) * 0.9
        s = np.percentile((rgb[good & zone_all] - lo).mean(1), 99)
        v = np.clip((last - lo) / max(s, 1e-4), 0, 1) ** 0.7
        v[~(water & (day - when <= FILL_MAX_DAYS))] = np.nan
        ch = [warp(v[..., i].astype(np.float32), np.nan, nearest=False) for i in range(3)]
        alpha = (~np.isnan(ch[0])).astype(np.uint8) * 255
        Image.fromarray(np.dstack([np.nan_to_num(c * 255).astype(np.uint8) for c in ch] + [alpha]), "RGBA").save(path, quality=85)


def build_seagrass_dates(area, warp, out):
    """Per-date seagrass (timeseries/<area>/<key>_seagrass_prob.tif, smoothed over time) -> green overlay per date:
    seagrass (prob >= 0.5) green, the rest transparent. Returns the dates (keys) available."""
    src = os.path.join(TS, area)
    keys = sorted(f[:8] for f in os.listdir(src) if f.endswith("_seagrass_prob.tif")) if os.path.isdir(src) else []
    if keys:
        os.makedirs(out, exist_ok=True)
    for k in tqdm(keys, desc="seagrass per date"):
        path = os.path.join(out, k + ".png")
        if os.path.exists(path):
            continue
        p = warp(rasterio.open(os.path.join(src, k + "_seagrass_prob.tif")).read(1), 255)
        sg = (p != 255) & (p >= 127)
        rgba = np.zeros(p.shape + (4,), np.uint8)
        rgba[sg] = (47, 220, 90, 255)
        Image.fromarray(rgba, "RGBA").save(path, optimize=True)
    return keys


def demo_model():
    """Scores of the demo map (U-Net + Swin-MLP union), in the same shape as model_rf/results.json."""
    s = json.load(open(os.path.join(DEMO, "summary.json")))
    names = [r["area"] for r in s]
    per = {r["area"]: dict(train_areas=[n for n in names if n != r["area"]], seagrass_ha=r["seagrass_ha"],
                           dates=r["dates_2017_2020"], **{k: round(r[k], 2) for k in ("precision", "recall", "f1", "iou")})
           for r in s}
    best = DEMO == BEST
    return dict(name="U-Net + Swin-MLP + JEPA (union)" if best else "U-Net + Swin-MLP (union)", years=[2017, 2020], per_area=per,
                method=("Three models (U-Net and Swin-MLP on multi-date composites, Swin-MLP + JEPA on single dates); "
                        "a pixel is seagrass if any model says so") if best else
                       ("Two deep models (U-Net and Swin-MLP, 3 training runs each) on multi-date Sentinel-2 composites; "
                        "a pixel is seagrass if either model says so"))


def predicted_meadows(area, sT, scrs, shape, L, M, WT, DP, gt, meta):
    """Predicted meadow polygons for this area, sea only, each tagged known / satellite-only match / new candidate."""
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    from scipy import ndimage
    fc = json.load(open(os.path.join(DEMO, "seagrass_union.geojson"), encoding="utf-8"))
    comp, _ = ndimage.label(WT > 0)
    size = np.bincount(comp.ravel()); size[0] = 0
    sea = comp == size.argmax()                  # the sea is the largest connected water body; lakes are not
    sat = [transform_geom("EPSG:4326", scrs, f["geometry"]) for f in gt
           if f["properties"]["_src"] == "berov" and f["properties"].get("groundtrth") != "yes"]
    sat = rasterize([(g, 1) for g in sat], out_shape=shape, transform=sT, dtype="uint8").astype(bool) if sat else np.zeros(shape, bool)
    names = {m["id"]: m["name"] for m in meta}
    feats, inland = [], 0
    for f in fc["features"]:
        p = f["properties"]
        if p["area"] != area:
            continue
        mk = rasterize([(transform_geom("EPSG:4326", scrs, f["geometry"]), 1)], out_shape=shape, transform=sT,
                       dtype="uint8").astype(bool)
        n = int(mk.sum())
        if not n or (mk & sea).sum() < 0.5 * n:
            inland += 1; continue
        known, satf = float((mk & (L == 2)).sum()) / n, float((mk & sat).sum()) / n
        ids = M[mk & (L == 2)]
        z = -DP[mk & sea]; z = z[z > 0]
        status = "known" if known >= KNOWN_MIN else "satellite" if satf >= KNOWN_MIN else "candidate"
        feats.append(dict(type="Feature", geometry=f["geometry"], properties=dict(
            id=p["id"], area_ha=p["area_ha"], mean_prob=p["mean_prob"], status=status,
            known_frac=round(known, 3), sat_frac=round(satf, 3),
            meadow=names.get(int(np.bincount(ids).argmax())) if ids.size else None,
            depth=[round(float(v), 1) for v in np.percentile(z, [10, 90])] if z.size else None)))
    feats.sort(key=lambda f: -f["properties"]["area_ha"])
    return dict(type="FeatureCollection", features=feats, inland_dropped=inland)


def read_meta(root):
    return dict(l.strip().split("=", 1) for l in open(os.path.join(root, "meta.txt")) if "=" in l)


def build_area(area, packs, od):
    meta = read_meta(packs[0])
    epsg = int(meta["epsg"]); x0, y0, x1, y1 = map(float, meta["bounds_utm"].split(","))
    bands = meta["bands"].split(",")
    W, H = int(round((x1 - x0) / 10)), int(round((y1 - y0) / 10))
    sT, scrs = from_bounds(x0, y0, x1, y1, W, H), f"EPSG:{epsg}"
    dT, dW, dH = calculate_default_transform(scrs, "EPSG:3857", W, H, x0, y0, x1, y1)
    lab_dir = os.path.join(ROOT, f"labels_{area}")
    for sub in ("img", "scl"):
        os.makedirs(os.path.join(od, sub), exist_ok=True)

    def warp(arr, nodata, nearest=True):
        out = np.full((dH, dW), nodata, arr.dtype)
        reproject(arr, out, src_transform=sT, src_crs=scrs, dst_transform=dT, dst_crs="EPSG:3857",
                  src_nodata=nodata, dst_nodata=nodata,
                  resampling=Resampling.nearest if nearest else Resampling.bilinear)
        return out

    # ---- static layers: labels / split / meadow (info.png), depth / water (aux.png)
    rd = lambda n: rasterio.open(os.path.join(lab_dir, n)).read(1)
    L, S, M, WT, DP = rd("labels.tif"), rd("split.tif"), rd("meadow_id.tif"), rd("water.tif"), rd("depth.tif")
    Lw = warp(L, 254)                       # 254 = outside the pack
    info = np.dstack([Lw, warp(S, 0), warp(M, 0)])
    dw = warp(DP.astype(np.float32), np.nan, nearest=False)
    dcode = np.where(np.isnan(dw), 255, np.clip(np.round(-dw * 4), 0, 254)).astype(np.uint8)   # 0.25 m steps
    aux = np.dstack([dcode, warp(WT, 0) * 255, np.zeros_like(dcode)])
    Image.fromarray(info).save(os.path.join(od, "info.png"))
    Image.fromarray(aux).save(os.path.join(od, "aux.png"))
    demo_tif = os.path.join(DEMO, f"{area}_seagrass_prob.tif")      # best map from the club PC, else the RF
    has_demo = os.path.exists(demo_tif)
    model_tif = demo_tif if has_demo else os.path.join(ROOT, "model_rf", f"{area}_seagrass_prob.tif")
    has_model = os.path.exists(model_tif)
    if has_model:                                   # seagrass probability x254, 255 = not mapped
        Image.fromarray(warp(rasterio.open(model_tif).read(1), 255)).save(os.path.join(od, "model.png"))
    meadows = json.load(open(os.path.join(lab_dir, "meadows.json")))

    # ---- per date: image, SCL, stats
    classes = {"seagrass": L == 2, "other_shallow": L == 1, "deep": L == 0}
    mids = [m["id"] for m in meadows["meadows"] if m["verified"]]
    files = sorted(f for p in packs for f in glob.glob(os.path.join(p, "*.npz")))
    dates = []
    cdir = os.path.join(ROOT, "clean", area)
    qa = {r["key"]: r for r in json.load(open(os.path.join(cdir, "dates.json")))["dates"]}         if os.path.exists(os.path.join(cdir, "dates.json")) else {}
    for sub in ("clean", "q"):
        os.makedirs(os.path.join(od, sub), exist_ok=True)
    for f in tqdm(files, desc="dates"):
        try:
            d = np.load(f); x, scl, off, ds = d["x"], d["scl"], int(d["offset"]), str(d["date"])
        except Exception as e:                       # e.g. a file still being written by the fetcher
            tqdm.write(f"skip {f}: {e}"); continue
        key = os.path.basename(f)[:-4]
        refl = lambda b: (x[bands.index(b)].astype(np.float32) + off) / 1e4
        R = {b: refl(b) for b in STAT_BANDS}
        valid = ~np.isin(scl, INVALID)
        st = {}
        for c, m in classes.items():
            v = m & valid; n = int(v.sum())
            st[c] = dict(clear=round(n / max(int(m.sum()), 1), 3))
            if n >= 20:
                st[c].update({b: round(float(R[b][v].mean()), 5) for b in STAT_BANDS})
        mstat = {}
        for mid in mids:
            sg, rg = (M == mid) & (L == 2), (M == mid) & (L == 1)
            sv, rv = sg & valid, rg & valid
            if sv.sum() >= 0.5 * max(sg.sum(), 1) and rv.sum() >= 0.5 * max(rg.sum(), 1) and sv.sum() > 0:
                mstat[mid] = {b: [round(float(R[b][sv].mean()), 5), round(float(R[b][rv].mean()), 5)] for b in STAT_BANDS}
        rec = dict(key=key, date=ds, pack=os.path.basename(os.path.dirname(f)),
                   clear=round(float(valid.mean()), 3), stats=st, meadows=mstat)
        if key in qa:                                # preprocessing layer: quality + cleaned image
            r = qa[key]
            rec["qa"] = {k: r.get(k) for k in ("usable", "usable_frac", "turbid", "glint_median", "deep_green", "zone_codes")}
            cpath, qpath = os.path.join(od, "clean", key + ".webp"), os.path.join(od, "q", key + ".png")
            if not (os.path.exists(cpath) and os.path.exists(qpath)):
                z = np.load(os.path.join(cdir, key + ".npz"))
                cb = list(z["bands"]); cx = z["x"].astype(np.float32) / 1e4; qq = z["q"]
                rgb = np.stack([cx[cb.index("red")], cx[cb.index("green")], cx[cb.index("blue")]], -1)
                v = np.clip(rgb / np.array([0.04, 0.07, 0.08], np.float32), 0, 1) ** 0.6
                v[qq != 0] = np.nan                  # only good pixels are shown
                ch = [warp(v[..., i].astype(np.float32), np.nan, nearest=False) for i in range(3)]
                alpha = (~np.isnan(ch[0])).astype(np.uint8) * 255
                Image.fromarray(np.dstack([np.nan_to_num(c * 255).astype(np.uint8) for c in ch] + [alpha]), "RGBA")                     .save(cpath, quality=85)
                Image.fromarray(warp(qq, 255)).save(qpath)
        dates.append(rec)
        img_path = os.path.join(od, "img", key + ".webp")
        if not os.path.exists(img_path):
            rgb = np.stack([R["red"], R["green"], R["blue"]], -1)
            land = R["nir"] > 0.06                       # B08
            v = np.clip(rgb / np.array([0.04, 0.07, 0.08], np.float32), 0, 1) ** 0.6
            v[land] = np.clip(rgb[land] / 0.3, 0, 1)
            v[scl == 0] = np.nan
            ch = [warp(v[..., i].astype(np.float32), np.nan, nearest=False) for i in range(3)]
            alpha = (~np.isnan(ch[0])).astype(np.uint8) * 255
            rgba = np.dstack([np.nan_to_num(c * 255).astype(np.uint8) for c in ch] + [alpha])
            Image.fromarray(rgba, "RGBA").save(img_path, quality=85)
        raw_path = os.path.join(od, "raw", key + ".webp")   # demo app: raw water only (land comes from its own layer)
        if not os.path.exists(raw_path):
            rgb = np.stack([R["red"], R["green"], R["blue"]], -1)
            v = np.clip(rgb / np.array([0.04, 0.07, 0.08], np.float32), 0, 1) ** 0.6
            v[(scl == 0) | (WT == 0)] = np.nan
            ch = [warp(v[..., i].astype(np.float32), np.nan, nearest=False) for i in range(3)]
            alpha = (~np.isnan(ch[0])).astype(np.uint8) * 255
            os.makedirs(os.path.dirname(raw_path), exist_ok=True)
            Image.fromarray(np.dstack([np.nan_to_num(c * 255).astype(np.uint8) for c in ch] + [alpha]), "RGBA").save(raw_path, quality=85)
        scl_path = os.path.join(od, "scl", key + ".png")
        if not os.path.exists(scl_path):
            Image.fromarray(warp(scl, 0)).save(scl_path)

    if qa:
        build_contrast(cdir, [k for k in sorted(qa) if qa[k].get("usable")], DP, warp, os.path.join(od, "contrast"))
        build_fill(cdir, qa, DP, WT, warp, os.path.join(od, "clear"))
    sg_keys = build_seagrass_dates(area, warp, os.path.join(od, "sg"))

    # ---- dates dropped by the fetcher (from its logs)
    skipped, candidates = [], {}
    for lg in glob.glob(os.path.join(ROOT, f"fetch_{area}_*.log")):
        txt = open(lg, encoding="utf-8", errors="replace").read().replace("\r", "\n")
        m = re.search(r"(\d+) candidate dates", txt)
        if m: candidates[os.path.basename(lg)] = int(m.group(1))
        skipped += [dict(date=a_, reason=b_) for a_, b_ in re.findall(r"^(\d{4}-\d{2}-\d{2}) ((?:skip|FAIL).*)$", txt, re.M)]
    skipped.sort(key=lambda s: s["date"])

    # ---- ground truth polygons (lat/lon), only those touching the box
    lon0, lat0, lon1, lat1 = transform_bounds(scrs, "EPSG:4326", x0, y0, x1, y1)
    def inbox(geom):
        xs, ys = [], []
        def walk(c):
            if isinstance(c[0], (int, float)): xs.append(c[0]); ys.append(c[1])
            else:
                for cc in c: walk(cc)
        walk(geom["coordinates"])
        return min(xs) < lon1 and max(xs) > lon0 and min(ys) < lat1 and max(ys) > lat0
    gt = []
    for path, src in ((BEROV, "berov"), (EMOD, "emodnet")):
        for ft in json.load(open(path, encoding="utf-8"))["features"]:
            if inbox(ft["geometry"]):
                ft["properties"]["_src"] = src
                gt.append(ft)

    l, t = dT.c, dT.f
    b3857 = (l, t + dH * dT.e, l + dW * dT.a, t)
    bw, bs, be, bn = transform_bounds("EPSG:3857", "EPSG:4326", *b3857)
    rf_res = os.path.join(ROOT, "model_rf", "results.json")
    if has_demo:
        model, pred = demo_model(), predicted_meadows(area, sT, scrs, (H, W), L, M, WT, DP, gt, meadows["meadows"])
    else:
        model, pred = (json.load(open(rf_res)) if has_model and os.path.exists(rf_res) else None), None
    qsum = json.load(open(os.path.join(cdir, "dates.json"))) if qa else None
    prep = {k: qsum[k] for k in ("qcodes", "min_usable", "glint_max", "cloud_buffer_m", "turbid_factor",
                                 "deep_green_typical", "zone")} if qsum else None
    data = dict(area=area, split=meadows["split"], model=model, pred=pred, prep=prep, fill_min=FILL_SHOW_MIN, sg_dates=sg_keys, bounds=[[bs, bw], [bn, be]], grid=dict(left=l, top=t, rx=dT.a, ry=-dT.e, W=dW, H=dH),
                dates=sorted(dates, key=lambda d: d["key"]), skipped=skipped, candidates=candidates,
                packs=[os.path.basename(p) for p in packs], meadows=meadows["meadows"], pixels=meadows["pixels"],
                stat_bands=STAT_BANDS, gt=dict(type="FeatureCollection", features=gt))
    with open(os.path.join(od, "data.js"), "w", encoding="utf-8") as fh:
        fh.write("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"{area}: {len(dates)} dates, {len(skipped)} skipped listed, {len(gt)} ground-truth polygons -> {od}")
    return dict(name=area, bounds=data["bounds"], split=meadows["split"], dates=len(dates),
                seagrass_px=sum(meadows["pixels"]["seagrass"].values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("areas", nargs="*")
    ap.add_argument("--out", default=os.path.join(ROOT, "viewer"))
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    for area in a.areas or AREAS:
        packs = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(ROOT, f"{area}_*", "meta.txt")))
        if not packs or not os.path.exists(os.path.join(ROOT, f"labels_{area}", "labels.tif")):
            print(f"{area}: no pack or labels yet, skipped"); continue
        build_area(area, packs, os.path.join(a.out, area))
    built = []                                   # index every area that has a built viewer (incl. earlier runs)
    for area in AREAS:
        f = os.path.join(a.out, area, "data.js")
        if os.path.exists(f):
            d = json.loads(open(f, encoding="utf-8").read()[len("window.DATA = "):].rstrip().rstrip(";"))
            built.append(dict(name=area, bounds=d["bounds"], split=d["split"], dates=len(d["dates"]),
                              seagrass_px=sum(d["pixels"]["seagrass"].values())))
    with open(os.path.join(a.out, "areas.js"), "w", encoding="utf-8") as fh:
        fh.write("window.AREAS = " + json.dumps(built) + ";\n")
    for page in ("index.html", "debug.html"):        # index = clean demo app, debug = full data viewer
        shutil.copy(os.path.join(HERE, "viewer", page), os.path.join(a.out, page))
    shutil.copytree(os.path.join(HERE, "viewer", "health"), os.path.join(a.out, "health"), dirs_exist_ok=True)  # meadow health engine + data
    print(f"viewer index: {[b['name'] for b in built]} -> {a.out}")
    od = a.out

    if a.serve:
        url = f"http://localhost:{a.port}/"
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port),
                                              partial(http.server.SimpleHTTPRequestHandler, directory=od))
        print(f"serving {url}  (Ctrl+C to stop)", flush=True)
        webbrowser.open(url)
        srv.serve_forever()


if __name__ == "__main__":
    main()
