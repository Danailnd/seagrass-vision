"""Per-date seagrass probability from the Swin-MLP + JEPA model (model_jepa_plus_v2_swinmlp_convhead_surf), for EVERY
usable cleaned date 2017-2025, so any time window can be averaged later (scripts/change_eval.py).

Usage:  python scripts/jepa_dates.py [--areas sozopol nesebar burgas] [--synth]
Output: datapack/perdate_probs/jepa_swin[_synth]/<area>/<YYYYMMDD>.tif  band 1 = seagrass prob 0-254, band 2 = 1 where the
        date saw the pixel (q == 0), 0 otherwise; 255 = nodata. Uses the fold model that never saw <area>.
--synth: dates from datapack/synthetic/<area>/clean/ where they exist (scripts/synth_change.py).
"""
import argparse, json, os, sys
import numpy as np
import rasterio
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa_plus_train as J  # noqa: E402
from unet_train import rd, ROOT  # noqa: E402

MODEL = "model_jepa_plus_v2_swinmlp_convhead_surf"


class OneDate:
    """The bits of jepa_plus_train.CleanSeries that predict() uses, for a single date."""
    zero_invalid = True

    def __init__(self, path, zone, deep):
        z = np.load(path)
        x, ok = z["x"].astype(np.float32) / 1e4, z["q"] == 0
        ref, zn = ok & deep, ok & zone
        self.usable = zn.sum() > 100
        if not self.usable:
            return
        med = [np.median(b[ref]) if ref.sum() > 500 else np.median(b[zn]) for b in x]
        spr = [np.subtract(*np.percentile(b[zn], [84, 16])) / 2 + 1e-4 for b in x]
        x[:, ~ok] = 0
        self.X = torch.tensor(x[None], device="cuda"); self.V = torch.tensor(ok[None], device="cuda")
        self.med = torch.tensor([med], dtype=torch.float32, device="cuda")[:, :, None, None]
        self.spr = torch.tensor([spr], dtype=torch.float32, device="cuda")[:, :, None, None]
        self.N, self.C, self.H, self.W = self.X.shape
        self.ok = ok

    def norm(self, x, idx=None):
        idx = torch.as_tensor(idx, device="cuda").reshape(-1)
        return ((x - self.med[idx]) / self.spr[idx]).clamp(-10, 10)


def load(area):
    folds = [area] if area in ("burgas", "sozopol", "nesebar") else ["burgas", "sozopol", "nesebar"]
    out = []
    for f in folds:
        ck = torch.load(os.path.join(ROOT, MODEL, f"{f}_model.pt"), map_location="cuda")
        crop = ck["args"]["crop"]
        model = J.SatJEPA(in_ch=7, grid=crop // 2, n_classes=3)
        dim = model.enc.norm.normalized_shape[0]
        model.enc = J.SwinMLPEncoder(7, dim)
        heads = nn.ModuleDict(dict(seg=J.ConvHead(dim, 7), mid=nn.Linear(dim, 3), depth=nn.Linear(dim, 1)))
        model.load_state_dict(ck["model"]); heads.load_state_dict(ck["heads"])
        out.append((model.cuda(), heads.cuda(), crop))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    ap.add_argument("--synth", action="store_true")
    a = ap.parse_args()
    for area in a.areas:
        info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
        keys = [d["key"] for d in info["dates"] if d["usable"]]
        water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
        zone, deep = water & (depth >= -15) & (depth <= 0), water & (depth < -20)
        with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
            prof = src.profile | dict(count=2, compress="deflate")
        od = os.path.join(ROOT, "perdate_probs", "jepa_swin" + ("_synth" if a.synth else ""), area); os.makedirs(od, exist_ok=True)
        models = load(area)
        n = 0
        for k in keys:
            out = os.path.join(od, k + ".tif")
            if os.path.exists(out):
                continue
            p = os.path.join(ROOT, "clean", area, k + ".npz")
            if a.synth:
                s = os.path.join(ROOT, "synthetic", area, "clean", k + ".npz")
                if not os.path.exists(s):
                    continue                                   # unchanged date: use the non-synthetic file later
                p = s
            d = OneDate(p, zone, deep)
            if not d.usable:
                continue
            prob = np.mean([J.predict(m, h, d, crop)[2] for m, h, crop in models], 0)
            b1 = np.round(prob * 254).astype(np.uint8); b2 = (d.ok & zone).astype(np.uint8)
            b1[~zone] = 255; b2[~zone] = 255
            with rasterio.open(out, "w", **prof) as f:
                f.write(np.stack([b1, b2]))
            n += 1
            if n % 25 == 0:
                print(f"  {area}: {n} dates", flush=True)
        print(f"  {area}: wrote {n} dates -> {od}", flush=True)


if __name__ == "__main__":
    main()
