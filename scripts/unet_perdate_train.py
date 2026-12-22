"""Per-date U-Net (plan step 2): the model sees ONE cleaned date at a time; time is handled after the model.

Usage:  python scripts/unet_perdate_train.py [--surf] [--steps 6000] [--max_dates 40] [--arch unet|swinmlp] [--seed 0]
Input:  datapack/clean/<area>/ from scripts/preprocess.py (x = 7 bands x 1e4, q = quality code, dates.json)
Output: datapack/model_unet_perdate[_surf]/<area>_pred.tif, <area>_seagrass_prob.tif, <area>_model.pt
        (leave-one-area-out, same model as unet_train.py, so per-date vs composite compares INPUT, not model)

Per date:
  - only usable dates (dates.json) from the survey years 2017-2020, the clearest --max_dates of them
  - normalised against that date's OWN water: (band - median of clear deep water) / spread over the clear 0..-15 m zone,
    so a hazy or bright date and a clear one land on the same scale, and absolute colour (which does not transfer
    between areas) is removed
  - pixels with q != 0 are zeroed and flagged in an extra "valid" channel; loss only on labelled q == 0 pixels
  - augmentation: per-band gain/offset + global contrast (water clarity), rot90/flip
Prediction: every selected date of the test area -> class probabilities -> quality-weighted vote
  (weight = pixel is q == 0 on that date x share of the date's seagrass zone that is clean). Never-clean pixels = 255.
"""
import argparse, json, math, os, time
import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from unet_train import UNet, rd, train_labels, ROOT
from swin_mlp import SwinMLPUNet

DEV = "cuda"


class DateStack:
    def __init__(self, area, max_dates, surf):
        info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
        ds = [d for d in info["dates"] if d["usable"] and 2017 <= int(d["key"][:4]) <= 2020]
        ds = sorted(sorted(ds, key=lambda d: -d["usable_frac"])[:max_dates], key=lambda d: d["key"])
        water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
        self.zone = water & (depth >= -15) & (depth <= 0)
        deep = water & (depth < -20)
        xs, ws = [], []
        for d in ds:
            z = np.load(os.path.join(ROOT, "clean", area, d["key"] + ".npz"))
            x, q = z["x"].astype(np.float32) / 1e4, z["q"]
            ok = q == 0
            ref, zn = ok & deep, ok & self.zone
            med = np.array([np.median(b[ref]) for b in x]) if ref.sum() > 500 else np.array([np.median(b[zn]) for b in x])
            spr = np.array([np.subtract(*np.percentile(b[zn], [84, 16])) / 2 for b in x]) + 1e-4
            xn = np.clip((x - med[:, None, None]) / spr[:, None, None], -10, 10)
            xn[:, ~ok] = 0
            xs.append(np.concatenate([xn, ok[None].astype(np.float32)]).astype(np.float16))
            ws.append(d["usable_frac"])
        self.X = torch.tensor(np.stack(xs), device=DEV)                         # (N, 8, H, W)
        self.w = torch.tensor(ws, device=DEV)
        self.keys = [d["key"] for d in ds]
        self.N, self.C, self.H, self.W = self.X.shape
        self.name = area
        self.L = torch.tensor(train_labels(area, surf).astype(np.int64), device=DEV)
        self.cent = [torch.nonzero((self.L == 1) | (self.L == 2)),
                     torch.nonzero(torch.tensor(water & (depth >= -25), device=DEV))]
        print(f"  {area}: {self.N} usable dates 2017-2020 ({self.keys[0]}..{self.keys[-1]}), "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU", flush=True)

    def sample(self, B, crop):
        t = torch.randint(0, self.N, (B,), device=DEV)
        k = torch.rand(B, device=DEV) < 0.6
        c = torch.where(k[:, None], self.cent[0][torch.randint(0, len(self.cent[0]), (B,), device=DEV)],
                        self.cent[1][torch.randint(0, len(self.cent[1]), (B,), device=DEV)])
        ys = (c[:, 0] - crop // 2 + torch.randint(-crop // 4, crop // 4 + 1, (B,), device=DEV)).clamp(0, self.H - crop)
        xs = (c[:, 1] - crop // 2 + torch.randint(-crop // 4, crop // 4 + 1, (B,), device=DEV)).clamp(0, self.W - crop)
        o = torch.arange(crop, device=DEV)
        Y = (ys[:, None] + o)[:, :, None].expand(B, crop, crop); Xi = (xs[:, None] + o)[:, None, :].expand(B, crop, crop)
        x = self.X[t[:, None, None], :, Y, Xi].permute(0, 3, 1, 2).float()
        y = self.L[Y, Xi].clone()
        y[x[:, -1] < 0.5] = 255                                                  # loss only where this date is clean
        return x, y


def augment(x, y):
    B = x.shape[0]
    v, valid = x[:, :-1], x[:, -1:]
    v = v * (1 + 0.3 * (torch.rand(B, v.shape[1], 1, 1, device=DEV) - 0.5)) + 0.25 * torch.randn(B, v.shape[1], 1, 1, device=DEV)
    v = v * (1 + 0.4 * (torch.rand(B, 1, 1, 1, device=DEV) - 0.5))
    x = torch.cat([v * valid, valid], 1)
    k = int(torch.randint(0, 4, (1,))); f = bool(torch.rand(1) < 0.5)
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    if f:
        x, y = x.flip(-1), y.flip(-1)
    return x, y


@torch.no_grad()
def predict_date(model, X, tile=256, margin=32):
    C, H, W = X.shape
    step = tile - 2 * margin
    Hp, Wp = math.ceil(H / step) * step, math.ceil(W / step) * step
    Xp = F.pad(F.pad(X[None].float(), (margin,) * 4, mode="reflect"), (0, Wp - W, 0, Hp - H), mode="reflect")[0]
    prob = torch.zeros(3, Hp, Wp, device=DEV)
    for y in range(0, Hp, step):
        for x in range(0, Wp, step):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(Xp[None, :, y:y + tile, x:x + tile]).float()
            prob[:, y:y + step, x:x + step] = lo.softmax(1)[0, :, margin:margin + step, margin:margin + step]
    return prob[:, :H, :W]


@torch.no_grad()
def predict(model, s):
    model.eval()
    acc = torch.zeros(3, s.H, s.W, device=DEV); wsum = torch.zeros(s.H, s.W, device=DEV)
    for t in range(s.N):
        w = s.X[t, -1].float() * s.w[t]                                         # quality-weighted vote
        acc += predict_date(model, s.X[t]) * w; wsum += w
    model.train()
    return (acc / wsum.clamp(min=1e-6)).cpu().numpy(), (wsum > 0).cpu().numpy()


def write_maps(area, prob, out_dir, mapped):
    pred = prob.argmax(0).astype(np.uint8); pred[~mapped] = 255
    sg = np.round(prob[2] * 254).astype(np.uint8); sg[~mapped] = 255
    with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
        prof = src.profile
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in (("pred", pred), ("seagrass_prob", sg)):
        with rasterio.open(os.path.join(out_dir, f"{area}_{name}.tif"), "w", **prof) as d:
            d.write(arr, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="+", default=["burgas", "sozopol", "nesebar"])
    ap.add_argument("--max_dates", type=int, default=40)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--surf", action="store_true", help="add surf-zone negatives (scripts/build_surf.py) to training labels")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=["unet", "swinmlp"], default="unet", help="backbone; everything else identical")
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, ("model_unet_perdate" if a.arch == "unet" else "model_swinmlp_perdate") + ("_surf" if a.surf else ""))
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
    S = {n: DateStack(n, a.max_dates, a.surf) for n in a.areas}
    for test in a.areas:
        train = [S[n] for n in a.areas if n != test]
        cnt = sum(torch.bincount(t.L[t.L != 255], minlength=3).float() for t in train)
        wts = (cnt.sum() / cnt).sqrt(); wts = wts / wts.mean()
        model = (UNet if a.arch == "unet" else SwinMLPUNet)(train[0].C).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        t0 = time.time()
        print(f"\n== per-date U-Net, test {test}: train on {[t.name for t in train]}", flush=True)
        for step in range(a.steps):
            lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for g in opt.param_groups:
                g["lr"] = lr
            xs, ys = zip(*[t.sample(a.bs // len(train), a.crop) for t in train])
            x, y = augment(torch.cat(xs), torch.cat(ys))
            if not (y != 255).any():
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(x).float()
            loss = F.cross_entropy(lo, y, weight=wts, ignore_index=255)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 1000 == 0 or step == a.steps - 1:
                print(f"  step {step:5d} loss {loss.item():.4f} [{time.time() - t0:.0f}s]", flush=True)
        prob, mapped = predict(model, S[test])
        write_maps(test, prob, out, S[test].zone & mapped)
        torch.save(model.state_dict(), os.path.join(out, f"{test}_model.pt"))
        print(f"  wrote {out}/{test}_pred.tif [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
