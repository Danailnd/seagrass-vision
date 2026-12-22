"""U-Net on multi-date composites (scripts/composites.py), leave-one-area-out.

Usage:  python scripts/unet_train.py [--steps 4000] [--areas burgas sozopol nesebar] [--surf]
For each area A: train on the other areas, predict A -> datapack/model_unet/A_pred.tif + A_seagrass_prob.tif.
Loss only on labelled pixels (255 ignored), class-weighted. Augmentation: rot90/flip, per-channel gain/offset
jitter and a global contrast change per crop (imitates different water clarity between areas).
"""
import argparse, glob, math, os, time
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "datapack"
DEV = "cuda"


def rd(area, name):
    return rasterio.open(os.path.join(ROOT, f"labels_{area}", name)).read(1)


class Block(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, 1, 1, padding_mode="reflect"), nn.GroupNorm(8, o), nn.GELU(),
                         nn.Conv2d(o, o, 3, 1, 1, padding_mode="reflect"), nn.GroupNorm(8, o), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin, n_cls=3, base=32, levels=4, drop=0.1):
        super().__init__()
        ch = [base * 2 ** i for i in range(levels)]
        self.downs = nn.ModuleList([Block(cin if i == 0 else ch[i - 1], ch[i]) for i in range(levels)])
        self.mid = nn.Sequential(Block(ch[-1], ch[-1] * 2), nn.Dropout2d(drop))
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i] * 2, ch[i], 2, 2) for i in reversed(range(levels))])
        self.decs = nn.ModuleList([Block(ch[i] * 2, ch[i]) for i in reversed(range(levels))])
        self.out = nn.Conv2d(base, n_cls, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, s in zip(self.ups, self.decs, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.out(x)


def train_labels(name, surf=False):
    """labels.tif, plus surf-zone negatives (build_surf.py) as other_shallow when surf=True. Training only."""
    L = rd(name, "labels.tif").copy()
    if surf:
        L[(rd(name, "surf.tif") == 1) & (L == 255)] = 1
    return L


class Area:
    def __init__(self, name, years, surf=False, windows=None):
        z = np.load(os.path.join(ROOT, "composites", f"{name}_{years}.npz"))
        xs = [z["X"]]
        if windows:                                    # --windows: also train on rolling composites of the survey years
            fs = sorted(glob.glob(os.path.join(ROOT, "composites_rolling", windows, f"{name}_*.npz")))
            fs = [f for f in fs if os.path.basename(f)[len(name) + 1:-4] <= "20210101"]   # windows inside 2017-2020 only
            xs += [np.load(f)["X"] for f in fs]
            print(f"  {name}: full composite + {len(fs)} rolling {windows} composites", flush=True)
        self.XS = torch.tensor(np.stack(xs), device=DEV)                        # (K, C, H, W) fp16, K = 1 without --windows
        self.name, self.X = name, self.XS[0]                                     # predict() uses the full composite
        self.L = torch.tensor(train_labels(name, surf).astype(np.int64), device=DEV)
        depth, water = rd(name, "depth.tif"), rd(name, "water.tif").astype(bool)
        self.zone = water & (depth >= -15) & (depth <= 0)
        self.C, self.H, self.W = self.X.shape
        sh = torch.nonzero((self.L == 1) | (self.L == 2))                        # the hard, interesting pixels
        wz = torch.nonzero(torch.tensor(water & (depth >= -25), device=DEV))      # coastal water incl. some deep
        self.cent = [sh, wz]

    def sample(self, B, crop):
        k = torch.rand(B, device=DEV) < 0.6
        c = torch.where(k[:, None], self.cent[0][torch.randint(0, len(self.cent[0]), (B,), device=DEV)],
                        self.cent[1][torch.randint(0, len(self.cent[1]), (B,), device=DEV)])
        ys = (c[:, 0] - crop // 2 + torch.randint(-crop // 4, crop // 4 + 1, (B,), device=DEV)).clamp(0, self.H - crop)
        xs = (c[:, 1] - crop // 2 + torch.randint(-crop // 4, crop // 4 + 1, (B,), device=DEV)).clamp(0, self.W - crop)
        o = torch.arange(crop, device=DEV)
        Y = (ys[:, None] + o)[:, :, None].expand(B, crop, crop); Xi = (xs[:, None] + o)[:, None, :].expand(B, crop, crop)
        kk = torch.randint(0, len(self.XS), (B,), device=DEV)                   # random composite (window) per crop
        x = self.XS[kk[:, None, None], :, Y, Xi].permute(0, 3, 1, 2).float()
        return x, self.L[Y, Xi]


def augment(x, y):
    B, C = x.shape[:2]
    x = x * (1 + 0.3 * (torch.rand(B, C, 1, 1, device=DEV) - 0.5)) + 0.25 * torch.randn(B, C, 1, 1, device=DEV)
    x = x * (1 + 0.4 * (torch.rand(B, 1, 1, 1, device=DEV) - 0.5))                # global contrast (water clarity)
    k = int(torch.randint(0, 4, (1,))); f = bool(torch.rand(1) < 0.5)
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    if f:
        x, y = x.flip(-1), y.flip(-1)
    return x, y


@torch.no_grad()
def predict(model, a, tile=256, margin=32):
    model.eval()
    X = F.pad(a.X[None].float(), (margin,) * 4, mode="reflect")[0]
    step = tile - 2 * margin
    H, W = a.H, a.W
    Hp, Wp = math.ceil(H / step) * step, math.ceil(W / step) * step
    X = F.pad(X[None], (0, Wp - W, 0, Hp - H), mode="reflect")[0]
    prob = torch.zeros(3, Hp, Wp, device=DEV)
    for y in range(0, Hp, step):
        for x in range(0, Wp, step):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(X[None, :, y:y + tile, x:x + tile]).float()
            prob[:, y:y + step, x:x + step] = lo.softmax(1)[0, :, margin:margin + step, margin:margin + step]
    model.train()
    return prob[:, :H, :W].cpu().numpy()


def write_maps(area, prob, out_dir, zone):
    pred = prob.argmax(0).astype(np.uint8); pred[~zone] = 255
    sg = np.round(prob[2] * 254).astype(np.uint8); sg[~zone] = 255
    with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
        prof = src.profile
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in (("pred", pred), ("seagrass_prob", sg)):
        with rasterio.open(os.path.join(out_dir, f"{area}_{name}.tif"), "w", **prof) as d:
            d.write(arr, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="+", default=["burgas", "sozopol", "nesebar"])
    ap.add_argument("--years", default="2017_2020")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=None, help="default datapack/model_unet[_surf]")
    ap.add_argument("--surf", action="store_true", help="add surf-zone negatives (scripts/build_surf.py) to training labels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="unet", choices=["unet", "swinmlp"], help="swinmlp = scripts/swin_mlp.SwinMLPUNet")
    ap.add_argument("--windows", default=None, help="e.g. w365: also train on datapack/composites_rolling/<w>/ (2017-2020 windows), "
                    "so the model works on short-window composites (scripts/rolling_composites.py)")
    a = ap.parse_args()
    a.out = a.out or os.path.join(ROOT, ("model_unet" if a.arch == "unet" else "model_swinmlp") + ("_surf" if a.surf else ""))
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
    A = {n: Area(n, a.years, a.surf, a.windows) for n in a.areas}
    for test in a.areas:
        train = [A[n] for n in a.areas if n != test]
        cnt = sum(torch.bincount(t.L[t.L != 255], minlength=3).float() for t in train)
        wts = (cnt.sum() / cnt).sqrt(); wts = wts / wts.mean()                    # inverse-sqrt frequency
        if a.arch == "swinmlp":
            from swin_mlp import SwinMLPUNet
            model = SwinMLPUNet(train[0].C).to(DEV)
        else:
            model = UNet(train[0].C).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        t0 = time.time()
        print(f"\n== test {test}: train on {[t.name for t in train]}, class weights {wts.tolist()}", flush=True)
        for step in range(a.steps):
            lr = a.lr * min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
            for g in opt.param_groups:
                g["lr"] = lr
            xs, ys = [], []
            for t in train:                                       # equal share per training area
                x, y = t.sample(a.bs // len(train), a.crop); xs.append(x); ys.append(y)
            x, y = augment(torch.cat(xs), torch.cat(ys))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(x).float()
            loss = F.cross_entropy(lo, y, weight=wts, ignore_index=255)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if step % 500 == 0 or step == a.steps - 1:
                print(f"  step {step:5d} loss {loss.item():.4f} [{time.time() - t0:.0f}s]", flush=True)
        write_maps(test, predict(model, A[test]), a.out, A[test].zone)
        torch.save(model.state_dict(), os.path.join(a.out, f"{test}_model.pt"))
        print(f"  wrote {a.out}/{test}_pred.tif + {test}_model.pt", flush=True)


if __name__ == "__main__":
    main()
