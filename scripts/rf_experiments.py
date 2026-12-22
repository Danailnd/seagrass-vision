"""Quick diagnostics on the cached Random Forest features (datapack/features/*.npz, from rf_baseline.py).

Tests why a model trained on Burgas transfers badly:
  normalisation  none | area (robust z-score per area over the 0..-15 m zone; unsupervised, no labels used)
  local contrast feature minus its neighbourhood mean (250 m and 1 km) -> "darker than surroundings"
  training areas burgas only, or two areas (leave one area out)
"""
import json, os, sys
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

ROOT = "datapack"
AREAS = ["burgas", "sozopol", "nesebar"]
CONTRAST = ["cor_coastal_med", "cor_blue_med", "cor_green_med", "cor_green_p20", "cor_blue_p20",
            "lnratio_blue_green", "lnratio_coastal_green", "raw_green_med", "raw_swir16_p20"]


def load(area):
    z = np.load(os.path.join(ROOT, "features", f"{area}_2017_2020.npz"), allow_pickle=True)
    f = {k: z[k] for k in z.files}
    depth = rasterio.open(os.path.join(ROOT, f"labels_{area}", "depth.tif")).read(1).ravel()
    f["shallow"] = depth[f["idx"]] >= -15
    return f


def variant(f, names, norm, contrast):
    X = np.nan_to_num(f["X"].copy(), nan=np.nan)
    if norm:
        ref = X[f["shallow"]]
        med = np.nanmedian(ref, 0); iqr = np.nanpercentile(ref, 75, 0) - np.nanpercentile(ref, 25, 0)
        X = (X - med) / np.where(iqr > 0, iqr, 1)
    cols = [X]
    if contrast:
        H, W = f["shape"]
        for n in CONTRAST:
            v = np.zeros(H * W, np.float32); m = np.zeros(H * W, np.float32)
            col = X[:, names.index(n)]; ok = ~np.isnan(col) & f["shallow"]
            v[f["idx"][ok]] = col[ok]; m[f["idx"][ok]] = 1
            for size in (25, 101):                       # 250 m, 1 km windows
                s = uniform_filter(v.reshape(H, W), size); c = uniform_filter(m.reshape(H, W), size)
                local = (s / np.maximum(c, 1e-6)).ravel()[f["idx"]]
                cols.append((col - local)[:, None])
    return np.nan_to_num(np.hstack(cols))


def score(y, p):
    m = y != 255; y, p = y[m], p[m]
    cm = confusion_matrix(y, p, labels=[0, 1, 2]); tp = cm[2, 2]
    prec = tp / max(cm[:, 2].sum(), 1); rec = tp / max(cm[2].sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    sh = np.isin(y, [1, 2])
    # balanced accuracy on seagrass vs other_shallow (each class weighs 50 %)
    bacc = 0.5 * ((p[y == 2] == 2).mean() + (p[y == 1] == 1).mean())
    return f"P {prec:.2f} R {rec:.2f} F1 {f1:.2f} | sg-vs-shallow bal.acc {bacc:.2f}"


def main():
    F = {a: load(a) for a in AREAS}
    names = list(F["burgas"]["names"])
    rng = np.random.default_rng(0)
    rows = []
    for norm, contrast in [(False, False), (True, False), (True, True)]:
        V = {a: variant(F[a], names, norm, contrast) for a in AREAS}
        for train, tests in [(["burgas"], ["sozopol", "nesebar"]),
                             (["burgas", "nesebar"], ["sozopol"]),
                             (["burgas", "sozopol"], ["nesebar"]),
                             (["sozopol", "nesebar"], ["burgas"])]:
            Xs, ys = [], []
            for a in train:                              # balanced per area AND class, so Sarafovo can't dominate
                for c in range(3):
                    i = np.flatnonzero(F[a]["y"] == c)
                    i = rng.choice(i, min(10000, len(i)), replace=False)
                    Xs.append(V[a][i]); ys.append(np.full(len(i), c))
            rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt", n_jobs=-1,
                                        class_weight="balanced_subsample", random_state=0)
            rf.fit(np.concatenate(Xs), np.concatenate(ys))
            for t in tests:
                r = score(F[t]["y"], rf.predict(V[t]))
                tag = f"norm={'area' if norm else 'none':4} contrast={'yes' if contrast else 'no ':3} train={'+'.join(train):16} test={t:8}"
                print(tag, r, flush=True); rows.append(tag + " " + r)
    open(os.path.join(ROOT, "model_rf", "experiments.txt"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__" and "--maps" not in sys.argv:
    main()


def maps(surf=False):
    """Leave-one-area-out: each area's map comes from a model trained on the OTHER areas (norm=area, contrast=yes).
    surf=True: surf-zone negatives (build_surf.py) join other_shallow in the TRAINING areas -> model_rf_surf/."""
    F = {a: load(a) for a in AREAS}
    ytrain = {}
    for a in AREAS:
        y = F[a]["y"].copy()
        if surf:
            s = rasterio.open(os.path.join(ROOT, f"labels_{a}", "surf.tif")).read(1).ravel()[F[a]["idx"]] == 1
            y[s & (y == 255)] = 1
        ytrain[a] = y
    names = list(F["burgas"]["names"])
    V = {a: variant(F[a], names, True, True) for a in AREAS}
    rng = np.random.default_rng(0)
    out, per = os.path.join(ROOT, "model_rf_surf" if surf else "model_rf"), {}
    os.makedirs(out, exist_ok=True)
    for a in AREAS:
        train = [b for b in AREAS if b != a]
        Xs, ys = [], []
        for b in train:
            for c in range(3):
                i = np.flatnonzero(ytrain[b] == c); i = rng.choice(i, min(10000, len(i)), replace=False)
                Xs.append(V[b][i]); ys.append(np.full(len(i), c))
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=-1,
                                    class_weight="balanced_subsample", random_state=0)
        rf.fit(np.concatenate(Xs), np.concatenate(ys))
        pr = rf.predict_proba(V[a]); p = pr.argmax(1)
        y = F[a]["y"]; m = y != 255; cm = confusion_matrix(y[m], p[m], labels=[0, 1, 2]); tp = cm[2, 2]
        prec, rec = tp / max(cm[:, 2].sum(), 1), tp / max(cm[2].sum(), 1)
        per[a] = dict(train_areas=train, precision=round(float(prec), 3), recall=round(float(rec), 3),
                      f1=round(float(2 * prec * rec / max(prec + rec, 1e-9)), 3),
                      bal_acc_seagrass_vs_other_shallow=round(float(0.5 * ((p[y == 2] == 2).mean() + (p[y == 1] == 1).mean())), 3),
                      confusion=cm.tolist())
        H, W = F[a]["shape"]
        prob = np.full(H * W, 255, np.uint8); prob[F[a]["idx"]] = np.round(pr[:, 2] * 254).astype(np.uint8)
        with rasterio.open(os.path.join(ROOT, f"labels_{a}", "labels.tif")) as src:
            prof = src.profile
        with rasterio.open(os.path.join(out, f"{a}_seagrass_prob.tif"), "w", **prof) as d:
            d.write(prob.reshape(H, W), 1)
        cls = np.full(H * W, 255, np.uint8); cls[F[a]["idx"]] = p.astype(np.uint8)
        with rasterio.open(os.path.join(out, f"{a}_pred.tif"), "w", **prof) as d:     # for seg_eval.py
            d.write(cls.reshape(H, W), 1)
        print(a, per[a], flush=True)
    json.dump(dict(method="Random Forest, per-area normalised features + local contrast (250 m, 1 km), "
                          "leave-one-area-out", years=[2017, 2020], per_area=per),
              open(os.path.join(out, "results.json"), "w"), indent=1)


if __name__ == "__main__" and "--maps" in sys.argv:
    maps(surf="--surf" in sys.argv)
