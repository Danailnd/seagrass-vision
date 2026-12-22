"""One scorer for every model, so the numbers compare: datapack/model_<name>/<area>_pred.tif (0 deep, 1 other_shallow,
2 seagrass, 255 not mapped), each produced by a model that did NOT train on <area> (leave-one-area-out).

Usage:  python scripts/seg_eval.py            -> table + datapack/model_comparison.md
Scored pixels: labelled other_shallow + seagrass in the 0..-15 m water zone (where seagrass can grow).
  precision / recall / F1 of seagrass, balanced accuracy seagrass vs other_shallow,
  deep_fp = share of labelled deep pixels wrongly called seagrass (sanity check).
  surf_fp = share of surf-zone negatives (labels_<area>/surf.tif, sandy-beach strip) called seagrass; NOT in F1,
            so models trained with and without --surf are scored on identical pixels.
"""
import glob, os, sys
import numpy as np
import rasterio

ROOT = "datapack"


def rd(area, name):
    return rasterio.open(os.path.join(ROOT, f"labels_{area}", name)).read(1)


def score(area, pred):
    L, depth, water = rd(area, "labels.tif"), rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
    zone = water & (depth >= -15) & (depth <= 0)
    m = zone & np.isin(L, [1, 2]) & (pred != 255)
    y, p = L[m] == 2, pred[m] == 2
    tp = (y & p).sum(); prec = tp / max(p.sum(), 1); rec = tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    bacc = 0.5 * (p[y].mean() + (~p[~y]).mean())
    dm = (L == 0) & (pred != 255)
    sp = os.path.join(ROOT, f"labels_{area}", "surf.tif")             # surf-zone negatives (build_surf.py), scored apart
    sm = (rasterio.open(sp).read(1) == 1) & (pred != 255) if os.path.exists(sp) else np.zeros_like(dm)
    return dict(precision=prec, recall=rec, f1=f1, bal_acc=bacc, deep_fp=(pred[dm] == 2).mean() if dm.any() else np.nan,
                surf_fp=(pred[sm] == 2).mean() if sm.any() else np.nan,
                n_seagrass=int(y.sum()), n_other=int((~y).sum()))


def main():
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "model_*"))):
        model = os.path.basename(d)[6:]
        for f in sorted(glob.glob(os.path.join(d, "*_pred.tif"))):
            area = os.path.basename(f)[:-9]
            s = score(area, rasterio.open(f).read(1))
            rows.append((model, area, s))
    lines = ["| model | test area | seagrass precision | recall | **F1** | seagrass vs other_shallow bal. acc | deep→seagrass | surf zone→seagrass |",
             "|---|---|---|---|---|---|---|---|"]
    for model, area, s in rows:
        lines.append(f"| {model} | {area} | {s['precision']:.2f} | {s['recall']:.2f} | **{s['f1']:.2f}** | {s['bal_acc']:.2f} | {s['deep_fp']:.3f} | {s['surf_fp']:.2f} |")
    models = sorted({r[0] for r in rows})
    lines += ["", "| model | mean F1 (sozopol, nesebar) | mean F1 (all areas) |", "|---|---|---|"]
    for mdl in models:
        f = {a: s["f1"] for m, a, s in rows if m == mdl}
        two = [f[a] for a in ("sozopol", "nesebar") if a in f]
        lines.append(f"| {mdl} | {np.mean(two):.2f} | {np.mean(list(f.values())):.2f} |")
    txt = "\n".join(lines)
    print(txt.encode("ascii", "replace").decode() if (sys.stdout.encoding or "").lower() not in ("utf-8", "utf8") else txt)
    open(os.path.join(ROOT, "model_comparison.md"), "w", encoding="utf-8").write(
        "# Model comparison (leave-one-area-out; each area scored by a model that never saw it)\n\n" + txt + "\n")


if __name__ == "__main__":
    main()
