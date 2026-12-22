"""Change-over-time evaluation: noise when nothing changes vs. detection of a known (synthetic) change.

Usage:  python scripts/change_eval.py [--runs w365_ckpt w365_win w365c30_win] [--areas sozopol nesebar burgas]
Input:  datapack/timeseries_rolling/<run>/<area>/<YYYYMMDD>_{unet,swin}.tif   (scripts/rolling_composites.py predict)
        datapack/timeseries_rolling/<run with _synth>/...                     same on synthetic-change dates
        datapack/perdate_probs/jepa_swin[_synth]/<area>/*.tif                  (scripts/jepa_dates.py), optional
        datapack/synthetic/<area>/regions.tif + regions.json                   (scripts/synth_change.py)
Output: datapack/change_eval.md + change_eval.json

Members: pair = max(U-Net, Swin-MLP) composite union; triple = pair + Swin-MLP+JEPA averaged over the same window
         (the best-model recipe, datapack/best_map/).
Post-processing (all causal: a window only uses itself and EARLIER windows, so it works on a new date as it arrives):
  raw       seagrass = p >= 0.5
  mean2     mean probability of this and the previous window >= 0.5
  hyst      becomes seagrass above 0.6, stops below 0.4, otherwise keeps the previous state
  mean2+hyst
  persist   class only changes when the new class holds for 2 windows in a row
Scores:
  noise (real data): wiggle = std / mean of seagrass hectares within 2018-2020 and within 2024-2025 windows,
         flip = median % of zone pixels changing class between consecutive windows, F1 vs the 2017-2020 meadows
  change (synthetic): share of the region called seagrass before the change (windows ending <= t0) and after it
         is fully inside the window (ending >= t0 + 1 year); lag = days from t0 until a loss region falls below half
         its 'before' level (gain: rises above half its 'after' level); control = change in untouched meadows
"""
import argparse, glob, json, os, sys
from datetime import date
import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402

WINDOW = 365


def rdp(path):
    a = rasterio.open(path).read(1)
    return np.where(a == 255, np.nan, a / 254.0)


def dt(key):
    return date(int(key[:4]), int(key[4:6]), int(key[6:8]))


def jepa_window(area, T, synth, cache):
    """Swin-MLP+JEPA: per-date probabilities averaged over the window [T - 365 d, T), weighted by clear-pixel x date quality."""
    info = cache.setdefault(("info", area), {d["key"]: d["usable_frac"] for d in json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))["dates"] if d["usable"]})
    num = den = None
    for k, uf in info.items():
        if not (T.toordinal() - WINDOW <= dt(k).toordinal() < T.toordinal()):
            continue
        p = os.path.join(ROOT, "perdate_probs", "jepa_swin_synth", area, k + ".tif")
        if not (synth and os.path.exists(p)):
            p = os.path.join(ROOT, "perdate_probs", "jepa_swin", area, k + ".tif")
        if not os.path.exists(p):
            continue
        if p not in cache:
            b = rasterio.open(p).read()
            cache[p] = (b[0].astype(np.float32) / 254, (b[1] == 1).astype(np.float32))
        pr, v = cache[p]
        w = v * uf
        num = pr * w if num is None else num + pr * w
        den = w if den is None else den + w
    if num is None:
        return None
    return np.where(den > 0, num / np.maximum(den, 1e-6), np.nan)


def series(run, area, member, synth, cache):
    d = os.path.join(ROOT, "timeseries_rolling", run, area)
    keys = sorted(os.path.basename(f)[:8] for f in glob.glob(os.path.join(d, "2*_unet.tif")))
    out = []
    for k in keys:
        P = np.fmax(rdp(os.path.join(d, f"{k}_unet.tif")), rdp(os.path.join(d, f"{k}_swin.tif")))
        if member == "triple":
            Jw = jepa_window(area, dt(k), synth, cache)
            if Jw is None:
                return None
            P = np.fmax(P, Jw)
        out.append((k, P))
    return out


def postprocess(seq, how):
    out, state, prevp, pend = [], None, None, None
    for k, P in seq:
        p = P if prevp is None or "mean2" not in how else np.nanmean([P, prevp], 0)
        prevp = P
        if "hyst" in how:
            state = (p >= 0.5) if state is None else np.where(p > 0.6, True, np.where(p < 0.4, False, state))
            s = state
        elif how == "persist":
            new = p >= 0.5
            if state is None:
                state, pend = new, np.zeros_like(new)
            else:
                cand = new != state
                flip = cand & pend                          # differed last window too -> accept
                state = np.where(flip, new, state); pend = cand & ~flip
            s = state
        else:
            s = p >= 0.5
        out.append((k, s & ~np.isnan(P)))
    return out


def f1(sg, L, m):
    lab = m & ((L == 1) | (L == 2))
    tp = (sg & lab & (L == 2)).sum(); fp = (sg & lab & (L == 1)).sum(); fn = (~sg & lab & (L == 2)).sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def noise(seq_cls, area):
    L, depth, water = rd(area, "labels.tif"), rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
    zone = water & (depth >= -15) & (depth <= 0)
    res, flips, f1s = {}, [], []
    for lo, hi, nm in (("20180701", "20210101", "2018_2020"), ("20240101", "20251231", "2024_2025")):
        ha = [s[zone].sum() * 0.01 for k, s in seq_cls if lo <= k <= hi]
        res[f"wiggle_{nm}"] = round(float(np.std(ha) / max(np.mean(ha), 1e-6)), 3) if len(ha) > 2 else None
    prev = None
    for k, s in seq_cls:
        if k < "20180701":
            continue
        if prev is not None and (k[:4] != "2024" or prev[0][:4] != "2021"):
            flips.append(100 * (s != prev[1])[zone].mean())
        prev = (k, s)
        f1s.append(f1(s, L, zone))
    res["flip_pct"] = round(float(np.median(flips)), 2); res["f1"] = round(float(np.mean(f1s)), 3)
    return res


def change(seq_cls, area):
    R = rasterio.open(os.path.join(ROOT, "synthetic", area, "regions.tif")).read(1)
    t0 = dt(json.load(open(os.path.join(ROOT, "synthetic", area, "regions.json")))["t0"].replace("-", ""))
    res = {}
    for code, nm in ((1, "loss_full"), (2, "loss_half"), (3, "gain"), (4, "control")):
        m = R == code
        fr = [(k, float(s[m].mean())) for k, s in seq_cls]
        before = np.mean([f for k, f in fr if dt(k) <= t0 and k >= "20180701"])
        after = np.mean([f for k, f in fr if dt(k).toordinal() >= t0.toordinal() + WINDOW])
        lag = None
        for k, f in fr:
            if dt(k) <= t0:
                continue
            hit = f < before / 2 if nm.startswith("loss") else (f > after / 2 and after > before + 0.1)
            if hit:
                lag = dt(k).toordinal() - t0.toordinal(); break
        res[nm] = dict(before=round(before, 2), after=round(after, 2), lag_days=lag)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["w365_ckpt", "w365_win", "w365c30_win"])
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    a = ap.parse_args()
    rows, cache = [], {}
    for run in a.runs:
        synth_run = run.replace("_", "_synth_", 1)                     # w365_win -> w365_synth_win
        for member in ("pair", "triple"):
            for area in a.areas:
                base = series(run, area, member, False, cache)
                if not base:
                    continue
                syn = series(synth_run, area, member, True, cache) if os.path.isdir(os.path.join(ROOT, "timeseries_rolling", synth_run, area)) else None
                for how in ("raw", "mean2", "hyst", "mean2+hyst", "persist"):
                    r = dict(run=run, member=member, area=area, post=how, **noise(postprocess(base, how), area))
                    if syn:
                        ref = change(postprocess(base, how), area)        # same windows, no synthetic change: drift baseline
                        for nm, v in change(postprocess(syn, how), area).items():
                            r[f"{nm}_before"], r[f"{nm}_after"], r[f"{nm}_lag"] = v["before"], v["after"], v["lag_days"]
                            r[f"{nm}_effect"] = round(v["after"] - ref[nm]["after"], 2)   # change caused by the synthetic edit
                    rows.append(r); print(r, flush=True)
            cache = {k: v for k, v in cache.items() if isinstance(k, tuple)}   # free per-date rasters between members
    json.dump(rows, open(os.path.join(ROOT, "change_eval.json"), "w"), indent=1)
    cols = ["run", "member", "area", "post", "f1", "wiggle_2018_2020", "wiggle_2024_2025", "flip_pct",
            "loss_full_effect", "loss_full_lag", "loss_half_effect", "loss_half_lag", "gain_effect", "gain_lag",
            "control_effect", "loss_full_before", "loss_full_after", "gain_after"]
    lines = ["# Change evaluation (scripts/change_eval.py)", "",
             "Noise columns on real data. *_effect = share of the region called seagrass with the synthetic change at "
             "2019-07-01 minus without it, in windows fully after the change (loss: ideally about minus the 'before' level; "
             "gain: positive; control: 0). lag = days from the change until it shows (smaller = faster).", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    open(os.path.join(ROOT, "change_eval.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
