"""Rolling composites: the demo-map composite (scripts/composites.py), but from a moving window of dates ending at T.

Usage:  python scripts/rolling_composites.py build   [--areas ...] [--window 365] [--every 3] [--cap N] [--synth]
        python scripts/rolling_composites.py predict [--areas ...] [--window 365] [--cap N] [--synth] [--models ckpt|win]
build:   datapack/composites_rolling/<tag>/<area>_<YYYYMMDD>.npz, one per end date T (1st of every --every months
         where the window [T - window days, T) lies inside the downloaded 2017-2020 or 2023-2025 periods)
         tag = w<window>[c<cap>][_synth]
         --cap N: at most N dates per window, spread evenly in time (thin windows stay as they are), so every
                  window's statistics are equally noisy
         --synth: use datapack/synthetic/<area>/packs/ dates where they exist (scripts/synth_change.py)
predict: composite U-Net + Swin-MLP, the fold model that never saw the area; --models ckpt = model_*_surf_ckpt
         (1 seed, trained on the full composite), win = model_*_surf_win + seeds/*_surf_win_s1,_s2 (seed-averaged,
         trained on full + rolling 2017-2020 composites). Union = max of the two seagrass probabilities >= 0.5.
         -> datapack/timeseries_rolling/<tag>_<models>/<area>/<YYYYMMDD>_{seagrass_prob,unet,swin}.tif + summary.csv,
            and the same models on the full 2017-2020 composite as reference (row "full_2017_2020").
            (the first run, before these options, wrote timeseries_rolling/w365/ = w365_ckpt)
"""
import argparse, csv, glob, os, sys
from datetime import date
import numpy as np
import rasterio
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import composites  # noqa: E402
from unet_train import UNet, predict, rd, ROOT  # noqa: E402
from swin_mlp import SwinMLPUNet  # noqa: E402

FOLDS = ["burgas", "sozopol", "nesebar"]
PERIODS = [(date(2017, 1, 1), date(2026, 11, 22))]   # 2026-11-22: gap years and recent dates fetched
LATEST = date(2026, 11, 24)   # 2026-11-23: one extra window ending here (after the last quarter), so the map reaches today


def end_dates(window, every):
    out = []
    for y in range(2017, 2027):
        for m in range(1, 13, every):
            T = date(y, m, 1)
            if any(a.toordinal() + window <= T.toordinal() <= b.toordinal() for a, b in PERIODS):
                out.append(T)
    if LATEST and out and LATEST > out[-1] and LATEST.toordinal() - window >= PERIODS[0][0].toordinal():
        out.append(LATEST)                    # data up to and including the day before LATEST
    return out


def files_in(area, T, window, cap=None, synth=False):
    fs = sorted(glob.glob(os.path.join(ROOT, f"{area}_*", "*.npz")))
    t1 = T.toordinal(); t0 = t1 - window
    fs = [f for f in fs if t0 <= date(int((b := os.path.basename(f))[:4]), int(b[4:6]), int(b[6:8])).toordinal() < t1]
    if cap and len(fs) > cap:
        fs = [fs[i] for i in np.unique(np.round(np.linspace(0, len(fs) - 1, cap)).astype(int))]
    if synth:
        def sub(f):
            g = os.path.join(ROOT, "synthetic", area, "packs", os.path.basename(os.path.dirname(f)), os.path.basename(f))
            return g if os.path.exists(g) else f
        fs = [sub(f) for f in fs]
    return fs


def tag(a):
    return f"w{a.window}" + (f"c{a.cap}" if a.cap else "") + ("_synth" if a.synth else "")


def build(a):
    od = os.path.join(ROOT, "composites_rolling", tag(a)); os.makedirs(od, exist_ok=True)
    for area in a.areas:
        for T in end_dates(a.window, a.every):
            out = os.path.join(od, f"{area}_{T:%Y%m%d}.npz")
            if os.path.exists(out):
                continue
            fs = files_in(area, T, a.window, a.cap, a.synth)
            print(f"{area} {T}: {len(fs)} dates", flush=True)
            composites.build(area, None, files=fs, out=out)


class A:  # what unet_train.predict needs
    def __init__(self, X):
        self.X = torch.tensor(X, device="cuda"); self.C, self.H, self.W = X.shape


def f1(sg, L, m):
    lab = m & ((L == 1) | (L == 2))
    tp = (sg & lab & (L == 2)).sum(); fp = (sg & lab & (L == 1)).sum(); fn = (~sg & lab & (L == 2)).sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def run_predict(a):
    for area in a.areas:
        water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
        zone = water & (depth >= -15) & (depth <= 0)
        L = rd(area, "labels.tif")
        with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
            prof = src.profile
        ha = 1e-4 * abs(prof["transform"].a * prof["transform"].e)
        C = len(np.load(os.path.join(ROOT, "composites", f"{area}_2017_2020.npz"))["names"])
        folds = [area] if area in FOLDS else FOLDS
        models = []
        for cls, m_ in ((UNet, "unet"), (SwinMLPUNet, "swinmlp")):
            dirs = ([f"model_{m_}_surf_ckpt"] if a.models == "ckpt" else
                    [f"model_{m_}_surf_win"] + [f"seeds/{m_}_surf_win_s{k}" for k in (1, 2)])
            ms = []
            for d in dirs:
                for f in folds:
                    pt = os.path.join(ROOT, d, f"{f}_model.pt")
                    if os.path.exists(pt):
                        m = cls(C).cuda(); m.load_state_dict(torch.load(pt, map_location="cuda")); ms.append(m)
            print(f"  {area}: {m_} x {len(ms)} weights", flush=True)
            models.append(ms)
        od = os.path.join(ROOT, "timeseries_rolling", f"{tag(a)}_{a.models}", area); os.makedirs(od, exist_ok=True)
        jobs = [("full_2017_2020", os.path.join(ROOT, "composites", f"{area}_2017_2020.npz"))]
        jobs += [(os.path.basename(p)[len(area) + 1:-4], p)
                 for p in sorted(glob.glob(os.path.join(ROOT, "composites_rolling", tag(a), f"{area}_*.npz")))]
        rows, prev = [], None
        for key, p in jobs:
            X = np.load(p)["X"]
            Ar = A(X)
            probs = [np.mean([predict(m, Ar)[2] for m in ms], 0) for ms in models]     # per model: mean over folds
            P = np.maximum(*probs)                                                     # union
            sg = (P >= 0.5) & zone
            for nm, arr in (("seagrass_prob", P), ("unet", probs[0]), ("swin", probs[1])):
                out = np.round(arr * 254).astype(np.uint8); out[~zone] = 255
                with rasterio.open(os.path.join(od, f"{key}_{nm}.tif"), "w", **prof) as f:
                    f.write(out, 1)
            flip = "" if (prev is None or key == "full_2017_2020") else round(100 * (sg != prev)[zone].mean(), 2)
            rows.append(dict(end=key, n_dates=len(files_in(area, date(int(key[:4]), int(key[4:6]), 1), a.window, a.cap)) if key[0].isdigit() else "",
                             seagrass_ha=round(sg.sum() * ha, 1), f1=round(f1(sg, L, zone), 3),
                             f1_unet=round(f1((probs[0] >= 0.5) & zone, L, zone), 3),
                             f1_swin=round(f1((probs[1] >= 0.5) & zone, L, zone), 3), flip_pct=flip))
            if key != "full_2017_2020":
                prev = sg
            print(area, rows[-1], flush=True)
        with open(os.path.join(od, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "predict"])
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    ap.add_argument("--window", type=int, default=365, help="days")
    ap.add_argument("--every", type=int, default=3, help="months between end dates")
    ap.add_argument("--cap", type=int, default=None, help="max dates per window, spread evenly in time")
    ap.add_argument("--synth", action="store_true", help="synthetic-change dates (scripts/synth_change.py)")
    ap.add_argument("--models", choices=["ckpt", "win"], default="ckpt")
    a = ap.parse_args()
    build(a) if a.step == "build" else run_predict(a)


if __name__ == "__main__":
    main()
