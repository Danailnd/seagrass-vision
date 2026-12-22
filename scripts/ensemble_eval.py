"""Ensemble of two models by averaging their seagrass probability maps (no training, CPU only).

Usage:  python scripts/ensemble_eval.py [--a unet_surf] [--b jepa_plus_v2_surf] [--w 0.5]
Seed k of model A is paired with seed k of model B (model_<m>/ = seed 0, seeds/<m>_s<k>/).
Pixel is seagrass if  w * pA + (1 - w) * pB >= 0.5 ; otherwise it keeps model A's non-seagrass class.
The single models are also scored with the same p >= 0.5 rule, so any gain is not just the rule change.
Threshold and weight are NOT tuned on the test areas (that would leak); 0.5 / 0.5 are fixed defaults.
"""
import argparse, os, sys
import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_eval import score, ROOT  # noqa: E402

AREAS = ["sozopol", "nesebar", "burgas"]


def dirs(m):
    return [os.path.join(ROOT, f"model_{m}")] + [os.path.join(ROOT, "seeds", f"{m}_s{k}") for k in (1, 2)]


def rd(d, area, kind):
    return rasterio.open(os.path.join(d, f"{area}_{kind}.tif")).read(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="unet_surf")
    ap.add_argument("--b", default="jepa_plus_v2_surf")
    ap.add_argument("--w", type=float, default=0.5, help="weight of model A")
    a = ap.parse_args()
    rows = {k: {ar: [] for ar in AREAS} for k in ("A", "B", "ens")}
    for da, db in zip(dirs(a.a), dirs(a.b)):
        if not (os.path.exists(da) and os.path.exists(db)):
            continue
        for ar in AREAS:
            pa, pb = rd(da, ar, "seagrass_prob"), rd(db, ar, "seagrass_prob")
            base = rd(da, ar, "pred")
            out = (pa == 255) | (pb == 255)
            pa, pb = pa.astype(np.float32) / 254, pb.astype(np.float32) / 254
            for k, p in (("A", pa), ("B", pb), ("ens", a.w * pa + (1 - a.w) * pb)):
                pred = np.where(base == 2, 1, base).astype(np.uint8)
                pred[p >= 0.5] = 2
                pred[out] = 255
                rows[k][ar].append(score(ar, pred))
    name = {"A": a.a, "B": a.b, "ens": f"ensemble ({a.w:.1f} / {1 - a.w:.1f})"}
    print(f"| model | seeds | " + " | ".join(f"{x} F1" for x in AREAS) + " | **mean F1** | mean IoU | precision | recall | surf zone→seagrass |")
    print("|---" * 9 + "|")
    for k in ("A", "B", "ens"):
        f = {ar: [s["f1"] for s in rows[k][ar]] for ar in AREAS}
        cell = lambda v: f"{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})"
        mf = np.mean([np.mean(f[ar]) for ar in AREAS])
        miou = np.mean([np.mean([x / (2 - x) for x in f[ar]]) for ar in AREAS])
        allS = [s for ar in AREAS for s in rows[k][ar]]
        print(f"| {name[k]} | {len(f['sozopol'])} | " + " | ".join(cell(f[ar]) for ar in AREAS)
              + f" | **{mf:.2f}** | {miou:.2f} | {np.mean([s['precision'] for s in allS]):.2f} | "
              f"{np.mean([s['recall'] for s in allS]):.2f} | {np.nanmean([s['surf_fp'] for s in allS]):.2f} |")


if __name__ == "__main__":
    main()
