"""Does the known-meadow prior change which model is best? Held-out runs, raw vs with the prior (prior_map.py).

Usage:  python scripts/prior_eval.py --tags 2 3b 4b
Input:  datapack/timeseries_rolling/w365_temporal<tag>_d7/ (held-out predictions); writes <run>_prior/ via prior_map.apply
Output: datapack/prior_eval.json + printed table
F1 as in change_eval.py (labelled pixels in the 0..-15 m zone, windows from 2018-07, mean over windows);
outside_ha = seagrass (p >= 0.5) more than 50 m from any mapped meadow, mean over the same windows.
"""
import argparse, glob, json, os, sys
import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402
import prior_map  # noqa: E402

AREAS = ("sozopol", "nesebar", "burgas")


def score(run, area):
    L, depth, water = rd(area, "labels.tif"), rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
    zone = water & (depth >= -15) & (depth <= 0)
    known = (L == 2) | (rd(area, "meadow_id.tif") > 0)
    near = ndimage.binary_dilation(known, iterations=5)
    lab = zone & ((L == 1) | (L == 2))
    f1s, outs = [], []
    for f in sorted(glob.glob(os.path.join(ROOT, "timeseries_rolling", run, area, "2*_seagrass_prob.tif"))):
        if os.path.basename(f)[:8] < "20180701":
            continue
        a = rasterio.open(f).read(1)
        sg = (a != 255) & (a >= 127) & zone
        tp = (sg & lab & (L == 2)).sum(); fp = (sg & lab & (L == 1)).sum(); fn = (~sg & lab & (L == 2)).sum()
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn)); outs.append((sg & ~near).sum() * 0.01)
    return round(float(np.mean(f1s)), 3), round(float(np.mean(outs)), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=["2", "3b", "4b"])
    a = ap.parse_args()
    rows = []
    for t in a.tags:
        run = f"w365_temporal{t}_d7"
        for area in AREAS:
            prior_map.apply(area, run, run + "_prior")
        for nm, r in (("raw", run), ("prior", run + "_prior")):
            s = {ar: score(r, ar) for ar in AREAS}
            rows.append(dict(tag=t, post=nm, f1={ar: s[ar][0] for ar in AREAS}, outside_ha={ar: s[ar][1] for ar in AREAS},
                             mean_f1=round(float(np.mean([s[ar][0] for ar in AREAS])), 3),
                             total_outside_ha=round(sum(s[ar][1] for ar in AREAS), 1)))
            print(rows[-1], flush=True)
    json.dump(rows, open(os.path.join(ROOT, "prior_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
