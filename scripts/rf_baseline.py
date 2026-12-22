"""Random Forest baseline: per-pixel multi-date statistics -> deep / other_shallow / seagrass.

Usage:  python scripts/rf_baseline.py                      # features (cached) + train + evaluate + maps
        python scripts/rf_baseline.py --years 2017 2020    # which dates feed the features (default: survey years)
Train on areas with split=train, report on val (sozopol) and test (nesebar), write maps to datapack/model_rf/.

Features per pixel, over its clear dates (SCL not cloud/shadow/cirrus/no-data):
  raw:        median, p20, p80 of coastal, blue, green, red, rededge1, nir, swir16
  corrected:  sun-glint removed (Hedley: per date, regress each visible band on NIR over deep water and
              subtract the NIR-predicted part), then
              - median, p20, p80 of corrected coastal, blue, green, red
              - log band ratios with the deep-water signal removed (Lyzenga / Stumpf style; depth effects
                largely cancel in ln(Li - Ldeep_i) - ln(Lj - Ldeep_j)): c-g, b-g, g-r, b-r
              - summer (May-Sep) vs winter (Nov-Mar) median of corrected blue and green
  n_clear:    number of clear dates
Depth is NOT a feature (it would teach "shallow = seagrass").
"""
import argparse, glob, json, os, sys, time
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402

ROOT = "datapack"
INVALID = (0, 1, 3, 8, 9, 10)
RAW = ["coastal", "blue", "green", "red", "rededge1", "nir", "swir16"]
VIS = ["coastal", "blue", "green", "red"]
CLASSES = ["deep", "other_shallow", "seagrass"]
N_DEEP_EVAL = 30000          # deep pixels sampled per area (there are millions; they are easy)
N_PER_CLASS = 25000          # training pixels per class (balanced)


def rd(area, name):
    return rasterio.open(os.path.join(ROOT, f"labels_{area}", name)).read(1)


def area_features(area, years, cache):
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    L, depth, water = rd(area, "labels.tif"), rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
    rng = np.random.default_rng(0)
    zone = water & (depth >= -15)                          # where seagrass can grow -> mapped
    deep_lab = np.flatnonzero((L == 0).ravel())
    zone.ravel()[rng.choice(deep_lab, min(N_DEEP_EVAL, len(deep_lab)), replace=False)] = True
    idx = np.flatnonzero(zone.ravel())
    ref_all = np.flatnonzero((water & (depth < -20)).ravel())          # deep water for glint / deep signal
    ref = rng.choice(ref_all, min(5000, len(ref_all)), replace=False)

    packs = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(ROOT, f"{area}_*", "meta.txt")))
    bands = open(os.path.join(packs[0], "meta.txt")).read().split("bands=")[1].split()[0].split(",")
    files = sorted(f for p in packs for f in glob.glob(os.path.join(p, "*.npz"))
                   if years[0] <= int(os.path.basename(f)[:4]) <= years[1])
    n, T = len(idx), len(files)
    raw = {b: np.full((T, n), np.nan, np.float16) for b in RAW}
    cor = {b: np.full((T, n), np.nan, np.float16) for b in VIS}
    lgd = {b: np.full((T, n), np.nan, np.float16) for b in VIS}       # ln(corrected - deep)
    months = np.zeros(T, int)
    t0 = time.time()
    for t, f in enumerate(files):
        d = np.load(f)
        x, scl, off = d["x"], d["scl"].ravel(), int(d["offset"])
        months[t] = int(str(d["date"])[5:7])
        ok = ~np.isin(scl[idx], INVALID)
        okr = ~np.isin(scl[ref], INVALID) & (scl[ref] == 6)
        R = {b: (x[bands.index(b)].ravel()[idx].astype(np.float32) + off) / 1e4 for b in RAW}
        Rr = {b: (x[bands.index(b)].ravel()[ref].astype(np.float32) + off) / 1e4 for b in RAW}
        for b in RAW:
            raw[b][t, ok] = R[b][ok]
        if okr.sum() < 200:                                # no clear deep water: no glint correction this date
            continue
        nr = Rr["nir"][okr]; nmin = np.percentile(nr, 2)
        for b in VIS:
            vr = Rr[b][okr]
            k = np.cov(vr, nr)[0, 1] / max(np.var(nr), 1e-12)
            c = R[b] - k * (R["nir"] - nmin)
            deep_sig = np.median(vr - k * (nr - nmin))
            cor[b][t, ok] = c[ok]
            lgd[b][t, ok] = np.log(np.maximum(c - deep_sig, 1e-4))[ok]
        if t % 20 == 0:
            print(f"  {area}: date {t + 1}/{T}  {time.time() - t0:.0f}s", flush=True)

    feats, names = [], []
    def add(arr, name):
        feats.append(arr.astype(np.float32)); names.append(name)
    q = lambda a, p: np.nanpercentile(a.astype(np.float32), p, axis=0)
    for b in RAW:
        p20, p50, p80 = q(raw[b], [20, 50, 80])
        add(p50, f"raw_{b}_med"); add(p20, f"raw_{b}_p20"); add(p80, f"raw_{b}_p80")
    for b in VIS:
        p20, p50, p80 = q(cor[b], [20, 50, 80])
        add(p50, f"cor_{b}_med"); add(p20, f"cor_{b}_p20"); add(p80, f"cor_{b}_p80")
    for i, j in [("coastal", "green"), ("blue", "green"), ("green", "red"), ("blue", "red")]:
        add(np.nanmedian((lgd[i].astype(np.float32) - lgd[j].astype(np.float32)), axis=0), f"lnratio_{i}_{j}")
    summer, winter = np.isin(months, [5, 6, 7, 8, 9]), np.isin(months, [11, 12, 1, 2, 3])
    for b in ["blue", "green"]:
        s = np.nanmedian(cor[b][summer].astype(np.float32), axis=0) if summer.any() else np.full(n, np.nan)
        w = np.nanmedian(cor[b][winter].astype(np.float32), axis=0) if winter.any() else np.full(n, np.nan)
        add(s, f"cor_{b}_summer"); add(w, f"cor_{b}_winter"); add(s - w, f"cor_{b}_summer_minus_winter")
    add((~np.isnan(raw["green"].astype(np.float32))).sum(0).astype(np.float32), "n_clear")
    X = np.stack(feats, 1)
    out = dict(X=X, names=np.array(names), idx=idx, y=L.ravel()[idx], meadow=rd(area, "meadow_id.tif").ravel()[idx],
               shape=np.array(L.shape), n_dates=np.array(T))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **out)
    print(f"  {area}: {n} px x {len(names)} features from {T} dates ({time.time() - t0:.0f}s)")
    return out


def report(name, y, p, meadow, meadows):
    m = y != 255
    y, p, meadow = y[m], p[m], meadow[m]
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    print(f"\n  {name}: confusion (rows = truth, cols = predicted)  {CLASSES}")
    for c, row in zip(CLASSES, cm):
        print(f"    {c:14} {row}")
    tp = cm[2, 2]; prec = tp / max(cm[:, 2].sum(), 1); rec = tp / max(cm[2].sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9); iou = tp / max(cm[:, 2].sum() + cm[2].sum() - tp, 1)
    sh = np.isin(y, [1, 2])
    acc_sh = (p[sh] == y[sh]).mean()
    print(f"    seagrass precision {prec:.2f}  recall {rec:.2f}  F1 {f1:.2f}  IoU {iou:.2f}"
          f"   | seagrass vs other_shallow accuracy {acc_sh:.2f}")
    per = []
    for md in meadows:
        if not md["verified"]:
            continue
        s = (meadow == md["id"]) & (y == 2)
        if s.sum():
            per.append(f"{md['name']} {(p[s] == 2).mean():.0%}")
    print("    seagrass found per meadow: " + ", ".join(per))
    return dict(precision=round(float(prec), 3), recall=round(float(rec), 3), f1=round(float(f1), 3),
                iou=round(float(iou), 3), acc_seagrass_vs_other_shallow=round(float(acc_sh), 3),
                confusion=cm.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs=2, default=[2017, 2020])
    a = ap.parse_args()
    areas = [ar for ar in AREAS if glob.glob(os.path.join(ROOT, f"{ar}_*", "meta.txt"))
             and os.path.exists(os.path.join(ROOT, f"labels_{ar}", "labels.tif"))]
    F = {}
    for ar in areas:
        print(f"features: {ar}")
        F[ar] = area_features(ar, a.years, os.path.join(ROOT, "features", f"{ar}_{a.years[0]}_{a.years[1]}.npz"))
    names = list(F[areas[0]]["names"])
    train = [ar for ar in areas if AREAS[ar]["split"] == 1]
    rng = np.random.default_rng(0)
    Xs, ys = [], []
    for c in range(3):                                   # balanced classes, drawn across all train areas
        pool = [(ar, np.flatnonzero(F[ar]["y"] == c)) for ar in train]
        allp = np.concatenate([np.stack([np.full(len(i), k), i], 1) for k, (ar, i) in enumerate(pool)])
        pick = allp[rng.choice(len(allp), min(N_PER_CLASS, len(allp)), replace=False)]
        for k, (ar, _) in enumerate(pool):
            sel = pick[pick[:, 0] == k, 1]
            Xs.append(F[ar]["X"][sel]); ys.append(np.full(len(sel), c))
    Xtr, ytr = np.nan_to_num(np.concatenate(Xs)), np.concatenate(ys)
    print(f"\ntraining on {train}: {len(ytr)} px, {np.bincount(ytr).tolist()} per class")

    raw_cols = [i for i, n in enumerate(names) if n.startswith("raw_") or n == "n_clear"]
    results = {}
    out_dir = os.path.join(ROOT, "model_rf"); os.makedirs(out_dir, exist_ok=True)
    for setup, cols in [("raw bands only", raw_cols), ("raw + glint/water corrections", list(range(len(names))))]:
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=-1,
                                    class_weight="balanced_subsample", random_state=0)
        rf.fit(Xtr[:, cols], ytr)
        print(f"\n===== {setup} ({len(cols)} features)")
        results[setup] = {}
        for ar in areas:
            sp = {1: "train", 2: "val", 3: "test"}[AREAS[ar]["split"]]
            if sp == "train":
                continue
            p = rf.predict(np.nan_to_num(F[ar]["X"][:, cols]))
            meadows = json.load(open(os.path.join(ROOT, f"labels_{ar}", "meadows.json")))["meadows"]
            results[setup][ar] = report(f"{ar} ({sp})", F[ar]["y"], p, F[ar]["meadow"], meadows)
        imp = sorted(zip(rf.feature_importances_, [names[i] for i in cols]), reverse=True)[:10]
        print("  top features: " + ", ".join(f"{n} {v:.3f}" for v, n in imp))
        results[setup]["top_features"] = [[n, round(float(v), 4)] for v, n in imp]
    # maps from the full model, for every area (train areas included, marked as such in the viewer)
    for ar in areas:
        f = F[ar]; H, W = f["shape"]
        prob = np.full(H * W, 255, np.uint8)
        prob[f["idx"]] = np.round(rf.predict_proba(np.nan_to_num(f["X"]))[:, 2] * 254).astype(np.uint8)
        with rasterio.open(os.path.join(ROOT, f"labels_{ar}", "labels.tif")) as src:
            prof = src.profile
        with rasterio.open(os.path.join(out_dir, f"{ar}_seagrass_prob.tif"), "w", **prof) as d:
            d.write(prob.reshape(H, W), 1)
    json.dump(dict(years=a.years, train_areas=train, n_train=np.bincount(ytr).tolist(), results=results),
              open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    print(f"\nmaps + results.json -> {out_dir}  (seagrass probability x254, 255 = not mapped)")


if __name__ == "__main__":
    main()
