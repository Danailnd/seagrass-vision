"""Temporal Sat-JEPA (teammate's model, loaded from JEPA_CLS_DIR or third_party/jepa_cls) + semi-supervised extras,
leave-one-area-out, on the raw per-date Sentinel-2 series.

Usage:  python scripts/jepa_plus_train.py                 # improved: label loss + deep supervision + depth aux
        python scripts/jepa_plus_train.py --plain         # teammate's original joint training (JEPA + final label loss)
        add --surf to train with surf-zone negatives (scripts/build_surf.py) -> model_<tag>_surf/
        v2 (--clean --crop 64 --bs 32): cleaned per-date input normalised per date, 640 m context -> model_jepa_plus_v2[_surf]/
Output: datapack/model_jepa_plus/ (or model_jepa_plain/): <area>_pred.tif, <area>_seagrass_prob.tif

What "plus" adds on top of the teammate's train.py (whose JEPA loss, VISReg, augmentations are reused unchanged):
  - several areas per run (one GPU series per area, each normalised per area like S2Series)
  - crops centred on labelled seagrass / other_shallow pixels half the time (instead of a generic coastal band)
  - deep supervision: a second segmentation head on the middle ViT block
  - depth as an auxiliary TARGET (predicted from the embedding, never an input): separates "deep" from "dark seagrass"
Prediction: per-date class probabilities averaged over the test area's clear dates (temporal ensemble).
"""
import argparse, glob, math, os, sys, time
from datetime import date
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

JEPA = os.environ.get("JEPA_CLS_DIR") or os.path.join(os.path.dirname(__file__), "..", "third_party", "jepa_cls")
if not os.path.isfile(os.path.join(JEPA, "sat", "model.py")):
    raise SystemExit("Sat-JEPA source missing. Set JEPA_CLS_DIR to an authorised checkout; see docs/reproduction.md.")
sys.path.insert(0, JEPA); sys.path.insert(0, os.path.join(JEPA, "sat"))
from model import SatJEPA, time_features  # noqa: E402  (teammate's code, not modified)
from exp import visreg  # noqa: E402
from train import photometric, geometric  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import write_maps, train_labels, UNet  # noqa: E402
from swin_mlp import SwinMLPUNet  # noqa: E402

ROOT = "datapack"
DEV = "cuda"
INVALID = (0, 1, 3, 8, 9, 10)


def rd(area, name):
    return rasterio.open(os.path.join(ROOT, f"labels_{area}", name)).read(1)


class Series:
    """Like the teammate's S2Series, but: date cap (clearest first), per-area stats on a CPU sample, labels+depth."""
    def __init__(self, area, years, max_dates, surf=False):
        files = sorted(glob.glob(os.path.join(ROOT, f"{area}_{years}", "*.npz")))
        clear = []
        for f in files:
            clear.append((~np.isin(np.load(f)["scl"], INVALID)).mean())
        keep = sorted(np.argsort(clear)[::-1][:max_dates])
        xs, vs, ds = [], [], []
        for i in keep:
            d = np.load(files[i])
            xs.append(((d["x"].astype(np.float32) + int(d["offset"])) / 1e4).clip(0, 1.5).astype(np.float16))
            vs.append(~np.isin(d["scl"], INVALID)); ds.append(date.fromisoformat(str(d["date"])))
        X = np.stack(xs); V = np.stack(vs)
        rng = np.random.default_rng(0)
        n, c = X.shape[0], X.shape[1]
        ti = rng.integers(0, n, 300_000); yi = rng.integers(0, X.shape[2], 300_000); xi = rng.integers(0, X.shape[3], 300_000)
        ok = V[ti, yi, xi]
        smp = X[ti[ok], :, yi[ok], xi[ok]].astype(np.float32)                   # (k, C)
        self.mean = torch.tensor(smp.mean(0), device=DEV).view(1, -1, 1, 1)
        self.std = torch.tensor(smp.std(0) + 1e-6, device=DEV).view(1, -1, 1, 1)
        self.X = torch.tensor(X, device=DEV); self.V = torch.tensor(V, device=DEV)
        self.days = torch.tensor([(d - date(2020, 1, 1)).days for d in ds], device=DEV)
        self.doy = torch.tensor([d.timetuple().tm_yday for d in ds], device=DEV)
        self.N, self.C, self.H, self.W = self.X.shape
        self.name = area
        self.L = torch.tensor(train_labels(area, surf).astype(np.int64), device=DEV)
        depth, water = rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
        self.zone = water & (depth >= -15) & (depth <= 0)
        dn = np.where(water & ~np.isnan(depth), np.clip(depth, -30, 0) / 10.0, np.nan)
        self.D = torch.tensor(dn, dtype=torch.float32, device=DEV)               # depth target (NaN = none)
        self.cent = [torch.nonzero((self.L == 1) | (self.L == 2)),
                     torch.nonzero(torch.tensor(water & (depth >= -25), device=DEV))]
        print(f"  {area}: {self.N} dates, {self.C} bands, {self.H}x{self.W}, "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU", flush=True)

    zero_invalid = False                         # raw series: invalid pixels stay as delivered (original behaviour)

    def norm(self, x, idx=None):
        return (x - self.mean) / self.std

    def sample(self, B, crop, max_dt, p_lab):
        i1 = torch.randint(0, self.N, (B,), device=DEV)
        dd = (self.days[None, :] - self.days[i1][:, None]).abs()
        i2 = torch.multinomial(((dd <= max_dt) & (dd > 0)).float() + 1e-9, 1)[:, 0]
        k = torch.rand(B, device=DEV) < p_lab
        c = torch.where(k[:, None], self.cent[0][torch.randint(0, len(self.cent[0]), (B,), device=DEV)],
                        self.cent[1][torch.randint(0, len(self.cent[1]), (B,), device=DEV)])
        ys = (c[:, 0] - crop // 2 + torch.randint(-crop // 4, crop // 4 + 1, (B,), device=DEV)).clamp(0, self.H - crop)
        xs = (c[:, 1] - crop // 2 + torch.randint(-crop // 4, crop // 4 + 1, (B,), device=DEV)).clamp(0, self.W - crop)
        o = torch.arange(crop, device=DEV)
        Y = (ys[:, None] + o)[:, :, None].expand(B, crop, crop); Xi = (xs[:, None] + o)[:, None, :].expand(B, crop, crop)
        take = lambda i: (self.X[i[:, None, None], :, Y, Xi].permute(0, 3, 1, 2).float(), self.V[i[:, None, None], Y, Xi])
        x1, v1 = take(i1); x2, v2 = take(i2)
        return dict(x1=x1, x2=x2, v1=v1, v2=v2, i1=i1, i2=i2, dt=self.days[i2] - self.days[i1], doy2=self.doy[i2],
                    lab=self.L[Y, Xi], dep=self.D[Y, Xi])


class CleanSeries(Series):
    """--clean: preprocessed dates (datapack/clean, q == 0 only, usable dates of the survey years, clearest first),
    normalised PER DATE against that date's own water (as unet_perdate_train.py), after the reflectance-space
    augmentations. Bands: coastal, blue, green, red, rededge1, nir, swir16."""
    def __init__(self, area, years, max_dates, surf=False):
        import json
        y0, y1 = (int(v) for v in years.split("_"))
        info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
        ds = [d for d in info["dates"] if d["usable"] and y0 <= int(d["key"][:4]) <= y1]
        ds = sorted(sorted(ds, key=lambda d: -d["usable_frac"])[:max_dates], key=lambda d: d["key"])
        water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
        self.zone = water & (depth >= -15) & (depth <= 0)
        deep = water & (depth < -20)
        xs, vs, med, spr, dts = [], [], [], [], []
        for d in ds:
            z = np.load(os.path.join(ROOT, "clean", area, d["key"] + ".npz"))
            x, ok = z["x"].astype(np.float32) / 1e4, z["q"] == 0
            ref, zn = ok & deep, ok & self.zone
            med.append([np.median(b[ref]) if ref.sum() > 500 else np.median(b[zn]) for b in x])
            spr.append([np.subtract(*np.percentile(b[zn], [84, 16])) / 2 + 1e-4 for b in x])
            x[:, ~ok] = 0
            xs.append(x.astype(np.float16)); vs.append(ok)
            dts.append(date(int(d["key"][:4]), int(d["key"][4:6]), int(d["key"][6:8])))
        self.X = torch.tensor(np.stack(xs), device=DEV); self.V = torch.tensor(np.stack(vs), device=DEV)
        self.med = torch.tensor(med, dtype=torch.float32, device=DEV)[:, :, None, None]
        self.spr = torch.tensor(spr, dtype=torch.float32, device=DEV)[:, :, None, None]
        self.days = torch.tensor([(d - date(2020, 1, 1)).days for d in dts], device=DEV)
        self.doy = torch.tensor([d.timetuple().tm_yday for d in dts], device=DEV)
        self.N, self.C, self.H, self.W = self.X.shape
        self.name = area
        self.L = torch.tensor(train_labels(area, surf).astype(np.int64), device=DEV)
        dn = np.where(water & ~np.isnan(depth), np.clip(depth, -30, 0) / 10.0, np.nan)
        self.D = torch.tensor(dn, dtype=torch.float32, device=DEV)
        self.cent = [torch.nonzero((self.L == 1) | (self.L == 2)),
                     torch.nonzero(torch.tensor(water & (depth >= -25), device=DEV))]
        print(f"  {area}: {self.N} clean dates, {self.C} bands, {self.H}x{self.W}, "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on GPU", flush=True)

    zero_invalid = True                          # clean series: q != 0 pixels are set to 0 after normalisation

    def norm(self, x, idx=None):
        idx = torch.as_tensor(idx, device=DEV).reshape(-1)
        return ((x - self.med[idx]) / self.spr[idx]).clamp(-10, 10)



class SwinMLPEncoder(nn.Module):
    """--encoder swinmlp: the Swin-MLP U-Net trunk (scripts/swin_mlp.py) as the JEPA encoder. Runs the encoder and the
    decoder up to 20 m (stride 2), projects to `dim` -> tokens on the same 20 m grid as the ViT encoder, so the
    teammate's projector / predictor / VISReg and our heads are unchanged. mid = deepest level (160 m), for deep
    supervision. Crops must be multiples of 64 px."""
    swin = True

    def __init__(self, in_ch, dim=192):
        super().__init__()
        u = SwinMLPUNet(in_ch)
        self.inp, self.downs, self.ups = u.inp, u.downs, u.ups[:3]           # ups[3] (to 10 m) is not used
        self.to_tok = nn.Conv2d(128, dim, 1)                                 # 20 m decoder level: 64 up + 64 skip
        self.to_mid = nn.Conv2d(512, dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList()                                        # keeps len(model.enc.blocks) valid

    def forward(self, x):
        skips = [self.inp(x)]
        h = skips[0]
        for d in self.downs:
            h = d(h); skips.append(h)
        mid = self.to_mid(skips.pop()).flatten(2).transpose(1, 2)
        for up in self.ups:
            h = torch.cat([up(h), skips.pop()], 1)
        return self.norm(self.to_tok(h).flatten(2).transpose(1, 2)), mid


class UNetEncoder(nn.Module):
    """--encoder unet: our plain U-Net (scripts/unet_train.UNet) as the JEPA encoder, same recipe as SwinMLPEncoder:
    encoder 10-20-40-80 m + bottleneck (160 m), decoder up to 20 m (stride 2) -> 1x1 conv to `dim` -> tokens on the
    ViT's 20 m grid, so projector / predictor / VISReg / heads are unchanged. mid = bottleneck (160 m) for deep
    supervision. Crops must be multiples of 16 px."""
    swin = True                                                              # = "custom encoder" for encode()

    def __init__(self, in_ch, dim=192):
        super().__init__()
        u = UNet(in_ch)
        self.downs, self.mid = u.downs, u.mid
        self.ups, self.decs = u.ups[:3], u.decs[:3]                          # last up (to 10 m) is not used
        self.to_tok = nn.Conv2d(64, dim, 1)                                  # 20 m decoder level
        self.to_mid = nn.Conv2d(512, dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList()                                        # keeps len(model.enc.blocks) valid

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.mid(x)
        mid = self.to_mid(x).flatten(2).transpose(1, 2)
        for up, dec, s in zip(self.ups, self.decs, reversed(skips[1:])):
            x = dec(torch.cat([up(x), s], 1))
        return self.norm(self.to_tok(x).flatten(2).transpose(1, 2)), mid


def encode(model, x, mid_at):
    if getattr(model.enc, "swin", False):
        return model.enc(x)
    """Teammate's encoder forward, also returning the middle block's tokens (for deep supervision)."""
    e = model.enc
    t = e.stem(x).flatten(2).transpose(1, 2)
    mid = None
    for i, b in enumerate(e.blocks):
        t = b(t)
        if i == mid_at:
            mid = t
    return e.norm(t), mid


def tok_to_px(tok, head, out_hw):
    B, T, _ = tok.shape
    g = int(math.isqrt(T))
    return F.interpolate(head(tok).transpose(1, 2).reshape(B, -1, g, T // g), size=out_hw, mode="bilinear",
                         align_corners=False)


class ConvHead(nn.Module):
    """--head conv (idea 4): 20 m JEPA tokens -> transposed conv to 10 m, fused with a full-resolution conv on the
    input crop (skip), -> 3x3 conv -> classes. Replaces 'linear per token + bilinear stretch' (blurry meadow edges)."""
    def __init__(self, dim, cin, n_cls=3, ch=64):
        super().__init__()
        self.up = nn.Sequential(nn.ConvTranspose2d(dim, ch, 2, 2), nn.GroupNorm(8, ch), nn.GELU())
        self.skip = nn.Sequential(nn.Conv2d(cin, 32, 3, 1, 1, padding_mode="reflect"), nn.GroupNorm(8, 32), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(ch + 32, ch, 3, 1, 1, padding_mode="reflect"), nn.GroupNorm(8, ch), nn.GELU(),
                                  nn.Conv2d(ch, n_cls, 1))

    def forward(self, tok, x):
        B, T, D = tok.shape
        g = int(math.isqrt(T))
        f = tok.transpose(1, 2).reshape(B, D, g, T // g)
        return self.fuse(torch.cat([self.up(f), self.skip(x)], 1))


def seg_logits(heads, h, x):
    return heads["seg"](h, x) if isinstance(heads["seg"], ConvHead) else tok_to_px(h, heads["seg"], x.shape[-2:])


@torch.no_grad()
def predict(model, heads, s, crop, stride=16, bs=512):
    stride = max(stride, crop // 2)
    model.eval()
    H, W = s.H, s.W
    ys = list(range(0, H - crop + 1, stride)) + [H - crop]; xs = list(range(0, W - crop + 1, stride)) + [W - crop]
    pos = torch.tensor([(y, x) for y in ys for x in xs], device=DEV)
    acc = torch.zeros(3, H, W, device=DEV); wsum = torch.zeros(H, W, device=DEV)
    o = torch.arange(crop, device=DEV)
    for t in range(s.N):
        for i in range(0, len(pos), bs):
            p = pos[i:i + bs]; B = len(p)
            Y = (p[:, 0, None] + o)[:, :, None].expand(B, crop, crop); Xi = (p[:, 1, None] + o)[:, None, :].expand(B, crop, crop)
            x = s.X[t][:, Y, Xi].permute(1, 0, 2, 3).float()
            v = s.V[t][Y, Xi].float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xn = s.norm(x, t) * (v[:, None] if s.zero_invalid else 1)
                h, _ = encode(model, xn, -1)
                pr = seg_logits(heads, h, xn).float().softmax(1)
            for k in range(B):                                  # overlapping tiles: accumulate, weight by validity
                y0, x0 = int(p[k, 0]), int(p[k, 1])
                acc[:, y0:y0 + crop, x0:x0 + crop] += pr[k] * v[k]
                wsum[y0:y0 + crop, x0:x0 + crop] += v[k]
    model.train()
    prob = (acc / wsum.clamp(min=1e-6)).cpu().numpy()
    prob[:, (wsum == 0).cpu().numpy()] = np.array([1, 0, 0], np.float32)[:, None]
    return prob


def run_steps(model, heads, params, opt, train, a, mid_at, wts, steps, lr0, labels, t0):
    """One training phase. labels=False: self-supervised pretraining (JEPA + VISReg + depth aux, no seagrass labels)."""
    for step in range(steps):
        lr = lr0 * min(1, (step + 1) / max(steps // 20, 1)) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.999 + 0.001)
        for g in opt.param_groups:
            g["lr"] = lr
        bs = [t.sample(a.bs // len(train), a.crop, a.max_dt, 0.0 if (a.plain or not labels) else 0.5) for t in train]
        cat = lambda k: torch.cat([b[k] for b in bs])
        x1, x2, v1, v2 = cat("x1"), cat("x2"), cat("v1").float()[:, None], cat("v2").float()[:, None]
        lab, dep = cat("lab").float()[:, None], cat("dep")[:, None]
        # teammate's photometric() in reflectance space, then per-area normalisation
        x1n = torch.cat([t.norm(photometric(b["x1"]), b["i1"]) * (b["v1"][:, None] if t.zero_invalid else 1) for t, b in zip(train, bs)])
        x2n = torch.cat([t.norm(photometric(b["x2"]), b["i2"]) * (b["v2"][:, None] if t.zero_invalid else 1) for t, b in zip(train, bs)])
        x1n, x2n, v1, v2, lab, dep = geometric(x1n, x2n, v1, v2, lab, dep)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h1, m1 = encode(model, x1n, mid_at)
            h2, _ = encode(model, x2n, mid_at)
            z1, z2 = model.project(h1).float(), model.project(h2).float()
            zp = model.pred(z1, time_features(cat("dt"), cat("doy2"))).float()
        tv1 = (F.avg_pool2d(v1, 2) >= 0.5).flatten(1); tv2 = (F.avg_pool2d(v2, 2) >= 0.5).flatten(1)
        l_pred = ((zp - z2).square().mean(-1) * tv2).sum() / tv2.sum().clamp(min=1)
        z1c, z2c = z1 - z1.mean(0, keepdim=True), z2 - z2.mean(0, keepdim=True)
        zs = torch.cat([z1c[tv1], z2c[tv2]]); zs = zs[torch.randperm(len(zs), device=DEV)[:4096]]
        l_reg, _ = visreg(zs, 1024)
        loss = (1 - a.lam) * l_pred + a.lam * l_reg
        tgt = lab[:, 0].long(); tgt[v1[:, 0] < 0.5] = 255
        info = dict(pred=l_pred.item())
        if labels and (tgt != 255).any():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = seg_logits(heads, h1, x1n).float()
            ce = F.cross_entropy(lo, tgt, weight=wts, ignore_index=255)
            loss = loss + a.alpha * ce; info["ce"] = ce.item()
            if not a.plain:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lm = tok_to_px(m1, heads["mid"], x1.shape[-2:]).float()
                loss = loss + a.beta * F.cross_entropy(lm, tgt, weight=wts, ignore_index=255)
        if not a.plain:
            dtok = F.avg_pool2d(torch.nan_to_num(dep, nan=0.0), 2).flatten(1)
            dval = F.avg_pool2d((~torch.isnan(dep)).float(), 2).flatten(1) > 0.99
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dp = heads["depth"](h1)[..., 0].float()
            if dval.any():
                ld = F.smooth_l1_loss(dp[dval], dtok[dval]); loss = loss + a.gamma * ld; info["depth"] = ld.item()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0); opt.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"  step {step:5d} loss {loss.item():.4f} " + " ".join(f"{k}={v:.4f}" for k, v in info.items())
                  + f" [{time.time() - t0:.0f}s]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="+", default=["burgas", "sozopol", "nesebar"])
    ap.add_argument("--years", default="2017_2020")
    ap.add_argument("--plain", action="store_true", help="teammate's original joint training only")
    ap.add_argument("--max_dates", type=int, default=50)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--crop", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.5, help="final segmentation loss")
    ap.add_argument("--beta", type=float, default=0.25, help="middle-block segmentation loss (deep supervision)")
    ap.add_argument("--gamma", type=float, default=0.2, help="depth auxiliary loss")
    ap.add_argument("--max_dt", type=int, default=120)
    ap.add_argument("--surf", action="store_true", help="add surf-zone negatives (scripts/build_surf.py) to training labels")
    ap.add_argument("--clean", action="store_true", help="cleaned per-date input (preprocess.py), normalised per date")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--init", default=None, help="start every fold from this checkpoint (model + heads), e.g. datapack/model_jepa_coast/final.pt")
    ap.add_argument("--head", choices=["linear", "conv"], default="linear",
                    help="segmentation head: teammate's linear-per-token (default) or ConvHead decoder with 10 m skip")
    ap.add_argument("--encoder", choices=["vit", "swinmlp", "unet"], default="vit",
                    help="JEPA encoder: teammate's ViT (default), Swin-MLP U-Net trunk (scripts/swin_mlp.py) or plain U-Net trunk")
    a = ap.parse_args()
    tag = (("jepa_plain" if a.plain else "jepa_plus") + ("_v2" if a.clean else "") + ("" if a.encoder == "vit" else "_" + a.encoder)
           + ("_convhead" if a.head == "conv" else "") + ("_surf" if a.surf else ""))
    out = a.out or os.path.join(ROOT, f"model_{tag}")
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True
    S = {}
    for n in a.areas:
        S[n] = (CleanSeries if a.clean else Series)(n, a.years, a.max_dates, a.surf)
    for test in a.areas:
        train = [S[n] for n in a.areas if n != test]
        cnt = sum(torch.bincount(t.L[t.L != 255], minlength=3).float() for t in train)
        wts = (cnt.sum() / cnt).sqrt(); wts = wts / wts.mean()
        model = SatJEPA(in_ch=train[0].C, grid=a.crop // 2, n_classes=3)
        if a.encoder == "swinmlp":
            model.enc = SwinMLPEncoder(train[0].C, model.enc.norm.normalized_shape[0])
        elif a.encoder == "unet":
            model.enc = UNetEncoder(train[0].C, model.enc.norm.normalized_shape[0])
        model = model.to(DEV)
        dim = model.enc.norm.normalized_shape[0]
        mid_at = len(model.enc.blocks) // 2 - 1
        seg = model.seg if a.head == "linear" else ConvHead(dim, train[0].C)
        heads = nn.ModuleDict(dict(seg=seg, mid=nn.Linear(dim, 3), depth=nn.Linear(dim, 1))).to(DEV)
        if a.init:                                  # coast-wide self-supervised pretrain (scripts/jepa_pretrain_coast.py)
            ck = torch.load(a.init, map_location=DEV, weights_only=False)
            model.load_state_dict(ck["model"]); heads.load_state_dict(ck["heads"], strict=False)
        params = list(model.parameters()) + list(heads["mid"].parameters()) + list(heads["depth"].parameters())
        if a.head == "conv":
            params += list(heads["seg"].parameters())
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
        print(f"\n== {tag}, test {test}: train on {[t.name for t in train]}", flush=True)
        t0 = time.time()
        run_steps(model, heads, params, opt, train, a, mid_at, wts, a.steps, a.lr, labels=True, t0=t0)
        prob = predict(model, heads, S[test], a.crop)
        write_maps(test, prob, out, S[test].zone)
        torch.save(dict(model=model.state_dict(), heads=heads.state_dict(), args=vars(a)), os.path.join(out, f"{test}_model.pt"))
        print(f"  wrote {out}/{test}_pred.tif + {test}_model.pt [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
