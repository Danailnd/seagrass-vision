"""Seagrass map for EVERY clear date: per-date models + recency-weighted vote (newest date leads).

Usage:  python scripts/build_timeseries.py [--areas sozopol nesebar burgas] [--half_life 60] [--years 2017 2025]
Input:  datapack/clean/<area>/ (scripts/preprocess.py), datapack/model_{unet,swinmlp}_perdate_surf/<area>_model.pt
Output: datapack/timeseries/<area>/<YYYYMMDD>_seagrass_prob.tif   smoothed seagrass probability 0-254 (= 0-1), 255 nodata
        datapack/timeseries/<area>/summary.csv                     one row per date (hectares, F1, change)
        datapack/timeseries/summary.json                           per-area stability numbers

How:
  1. every usable date -> U-Net and Swin-MLP per-date models (the fold model that NEVER saw this area, so scores
     are out-of-area; areas without a fold model use the mean of all three) -> mean of the two seagrass probabilities
  2. recency-weighted vote, per pixel: S_T = sum_t w_t * clean_t(px) * p_t(px) / sum_t w_t * clean_t(px),
     w_t = usable_frac_t * 0.5 ** ((T - t) / half_life days), over dates t <= T. Computed as a running sum, so
     the newest date counts most, a hazy date barely moves the map, and a 2-year gap forgets the old state.
  3. seagrass = smoothed prob >= 0.5 inside the 0..-15 m zone; pixels never seen clean = nodata.
Columns: raw_ha / smooth_ha = seagrass hectares on that single date (clean pixels only) / in the smoothed map;
  raw_f1 / smooth_f1 = against the mapped meadows (labels.tif, seagrass vs other shallow, 2017-2020 survey);
  flip_pct = % of zone pixels whose smoothed class changed since the previous date (false-change rate where the
  truth is stable).
"""
import argparse, csv, json, os
from datetime import date
import numpy as np
import rasterio
import torch

from unet_train import UNet, rd, ROOT
from swin_mlp import SwinMLPUNet
import unet_perdate_train as U

DEV = U.DEV = "cuda"
FOLDS = ["burgas", "sozopol", "nesebar"]
MODELS = {"unet": (UNet, "model_unet_perdate_surf"), "swinmlp": (SwinMLPUNet, "model_swinmlp_perdate_surf")}


def load_date(area, d, zone, deep):
    """Same normalisation as unet_perdate_train.DateStack: against the date's own clear water."""
    z = np.load(os.path.join(ROOT, "clean", area, d["key"] + ".npz"))
    x, q = z["x"].astype(np.float32) / 1e4, z["q"]
    ok = q == 0
    ref, zn = ok & deep, ok & zone
    if zn.sum() < 100:
        return None, None
    med = np.array([np.median(b[ref]) for b in x]) if ref.sum() > 500 else np.array([np.median(b[zn]) for b in x])
    spr = np.array([np.subtract(*np.percentile(b[zn], [84, 16])) / 2 for b in x]) + 1e-4
    xn = np.clip((x - med[:, None, None]) / spr[:, None, None], -10, 10)
    xn[:, ~ok] = 0
    X = torch.tensor(np.concatenate([xn, ok[None].astype(np.float32)]), device=DEV)
    return X, torch.tensor(ok, device=DEV)


def load_models(area):
    out = []
    for cls, d in MODELS.values():
        for f in ([area] if area in FOLDS else FOLDS):
            m = cls(8).to(DEV)
            m.load_state_dict(torch.load(os.path.join(ROOT, d, f"{f}_model.pt"), map_location=DEV)); m.eval()
            out.append(m)
    return out


def f1(sg, L, m):
    lab = m & ((L == 1) | (L == 2))
    tp = (sg & lab & (L == 2)).sum(); fp = (sg & lab & (L == 1)).sum(); fn = (~sg & lab & (L == 2)).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def run(area, a):
    info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
    ds = [d for d in info["dates"] if d["usable"] and a.years[0] <= int(d["key"][:4]) <= a.years[1]]
    water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
    zone, deep = water & (depth >= -15) & (depth <= 0), water & (depth < -20)
    L = rd(area, "labels.tif")
    with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
        prof = src.profile
    od = os.path.join(ROOT, "timeseries", area); os.makedirs(od, exist_ok=True)
    models = load_models(area)
    ha = 1e-4 * abs(prof["transform"].a * prof["transform"].e)
    num = torch.zeros(zone.shape, device=DEV); den = torch.zeros(zone.shape, device=DEV)
    prev_day, prev_cls, rows = None, None, []
    print(f"  {area}: {len(ds)} usable dates {ds[0]['key']}..{ds[-1]['key']}, {len(models)} models", flush=True)
    for d in ds:
        X, ok = load_date(area, d, zone, deep)
        if X is None:
            continue
        with torch.no_grad():
            p = torch.stack([U.predict_date(m, X)[2] for m in models]).mean(0)
        day = date.fromisoformat(d["date"]).toordinal()
        if prev_day is not None:
            k = 0.5 ** ((day - prev_day) / a.half_life); num *= k; den *= k
        w = ok.float() * d["usable_frac"]
        num += w * p; den += w
        prev_day = day
        S = (num / den.clamp(min=1e-6)).cpu().numpy(); seen = (den > 1e-3).cpu().numpy() & zone
        okc, pc = ok.cpu().numpy() & zone, p.cpu().numpy()
        cls = (S >= 0.5) & seen
        out = np.round(S * 254).astype(np.uint8); out[~seen] = 255
        with rasterio.open(os.path.join(od, f"{d['key']}_seagrass_prob.tif"), "w", **prof) as f:
            f.write(out, 1)
        flip = np.nan if prev_cls is None else 100 * (cls != prev_cls)[seen].mean()
        prev_cls = cls
        rows.append(dict(date=d["date"], clean_frac=round(okc.sum() / zone.sum(), 3),
                         raw_ha=round(((pc >= 0.5) & okc).sum() * ha, 1), smooth_ha=round(cls.sum() * ha, 1),
                         raw_f1=round(f1(pc >= 0.5, L, okc), 3), smooth_f1=round(f1(cls, L, seen), 3),
                         flip_pct=round(flip, 2)))
        print("   ", rows[-1], flush=True)
    with open(os.path.join(od, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def stats(rs):
        if len(rs) < 3:
            return None
        r, s = np.array([x["raw_ha"] for x in rs]), np.array([x["smooth_ha"] for x in rs])
        return dict(n_dates=len(rs), raw_ha_cv=round(r.std() / max(r.mean(), 1e-6), 3),
                    smooth_ha_cv=round(s.std() / max(s.mean(), 1e-6), 3), smooth_ha_mean=round(s.mean(), 1),
                    raw_f1_mean=round(np.mean([x["raw_f1"] for x in rs]), 3),
                    smooth_f1_mean=round(np.mean([x["smooth_f1"] for x in rs]), 3),
                    flip_pct_median=round(float(np.nanmedian([x["flip_pct"] for x in rs])), 2))
    # 2017-2020 skip the first 90 days (vote still warming up)
    t0 = date(2017, 1, 1).toordinal() + 90
    early = [x for x in rows if x["date"] < "2021" and date.fromisoformat(x["date"]).toordinal() > t0]
    late = [x for x in rows if x["date"] >= "2023"]
    return {"2017_2020": stats(early), "2023_2025": stats(late)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    ap.add_argument("--half_life", type=float, default=60, help="days; weight of a date halves every half_life days")
    ap.add_argument("--years", nargs=2, type=int, default=[2017, 2025])
    a = ap.parse_args()
    res = {area: run(area, a) for area in a.areas}
    res["settings"] = dict(half_life=a.half_life, years=a.years)
    p = os.path.join(ROOT, "timeseries", "summary.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(res); json.dump(old, open(p, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
