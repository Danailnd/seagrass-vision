"""Temporal seagrass model: sees ALL clear dates of a 12-month window at once and learns which dates to trust.

Usage:  python scripts/temporal_train.py train   [--steps 4000] [--areas burgas sozopol nesebar] [--smoke]
                                                  [--tag 2 --murk_p 0.5 --erase_p 0.35] [--all]
        python scripts/temporal_train.py predict [--areas ...] [--synth] [--tag 2] [--use_all]
  v2 (2026-11-21, for Burgas + new seagrass): --murk_p 0.5 simulates turbid water on half the dates (signal fades into
  a hazy water colour, detail blurs, noise grows); --erase_p 0.35 = more "seagrass appears" changes; --all trains one
  model on all three areas for the final maps (no fair score for any area).
  v3: --extra baltic1 baltic2 adds the Baltic Kuhwald et al. 2022 points (turbid Zostera marina + sand far from meadows)
  as training-only areas (scripts/build_baltic_labels.py); predict --depth_cap 7: no seagrass below 7 m (Sentinel-2
  cannot see the seabed deeper, Kuhwald et al. 2022 report ~5 m; our meadows reach ~7 m).
  --rock: 4th class "rock" (EUSeaMap rock >= 100 m from meadows, scripts/build_rock_labels.py) so shore stones are
  learned as their own thing; predict writes <key>_rock.tif too.
  v4 (2026-11-22): --shore_neg 150 = unlabelled water <= 150 m from the shore, 0 to -6 m, >= 150 m from any mapped
  meadow becomes "other shallow" (the error gallery showed a false seagrass strip along every beach).
Output: train   -> datapack/model_temporal/<area>_model.pt   (leave-one-area-out: <area>'s model never saw <area>)
        predict -> datapack/timeseries_rolling/w365_temporal[_synth]/<area>/<YYYYMMDD>_{seagrass_prob,conf,unet,swin}.tif
                   (unet/swin = copies of the probability, so scripts/change_eval.py scores it like the other runs)

Model (U-TAE / L-TAE idea, built on our own pretrained parts):
  1. per-date encoder = the Swin-MLP trunk pretrained with JEPA (model_jepa_plus_v2_swinmlp_convhead_surf, same
     fold, so the test area stays unseen) -> 192-d tokens on a 20 m grid for every date
  2. temporal attention per token: 4 learned queries attend over the dates (keys = features + date encoding:
     day of year and days before the window end), cloudy / masked dates excluded -> one feature per spot.
     The attention weights also average the 10 m input pixels for the decoder skip.
  3. decoder = the JEPA model's ConvHead (initialised from it) -> 3 classes (deep, other shallow, seagrass) at 10 m
  confidence = 1 - normalised entropy of the 3 class probabilities.
Training data: cleaned dates (preprocess.py), normalised per date against its own water, 2017-2020 only (the labels'
  survey years), random 12-month windows, up to --T dates per window, 64 px (640 m) crops = SMALL spatial context.
Copy-paste change augmentation (half the windows): from a random date in the window on, either a labelled seagrass
  patch becomes sand or a random sand patch at seagrass depth becomes seagrass; each changed pixel gets the spectrum
  of a random pixel of that class and 1 m depth bin FROM THE SAME DATE; the label follows the change (target = state
  at the END of the window). Location then no longer predicts the answer: the model must read the images over time.
Loss: class-weighted cross-entropy + Dice on seagrass (labelled pixels only).
"""
import argparse, json, math, os, sys, time
from datetime import date
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa_plus_train as J  # noqa: E402
from unet_train import rd, train_labels, ROOT  # noqa: E402

DEV = "cuda"
ERASE_P = 0.5          # share of copy-paste changes that erase seagrass (the rest add it); --erase_p
MURK_P = 0.0           # share of dates made murky in training (turbid-water simulation); --murk_p
ROCK = False           # --rock: 4th class 3 = rock from labels_<area>/rock.tif (scripts/build_rock_labels.py)
SHORE_NEG = 0          # --shore_neg M: unlabelled water within M m of the shoreline and >= 150 m from any mapped meadow = "other shallow"
JEPA = "model_jepa_plus_v2_swinmlp_convhead_surf"
FOLDS = ["burgas", "sozopol", "nesebar"]
WINDOW = 365


def day(k):
    return date(int(k[:4]), int(k[4:6]), int(k[6:8])).toordinal()


class Stack:
    """All usable cleaned dates of an area in [y0, y1], normalised per date, on the CPU (float16)."""

    def __init__(self, area, y0, y1, synth=False, surf=True, max_dates=None, weight=1.0):
        info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
        ds = [d for d in info["dates"] if d["usable"] and y0 <= int(d["key"][:4]) <= y1]
        if max_dates and len(ds) > max_dates:                              # extra areas: clearest dates only (RAM)
            ds = sorted(sorted(ds, key=lambda d: -d["usable_frac"])[:max_dates], key=lambda d: d["key"])
        self.weight = weight
        water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
        self.zone = water & (depth >= -15) & (depth <= 0)
        deep = water & (depth < -20)
        xs, vs, keys = [], [], []
        for d in ds:
            p = os.path.join(ROOT, "clean", area, d["key"] + ".npz")
            if synth:
                s = os.path.join(ROOT, "synthetic", area, "clean", d["key"] + ".npz")
                p = s if os.path.exists(s) else p
            z = np.load(p)
            x, ok = z["x"].astype(np.float32) / 1e4, z["q"] == 0
            ref, zn = ok & deep, ok & self.zone
            if zn.sum() < 100:
                continue
            med = np.array([np.median(b[ref]) if ref.sum() > 500 else np.median(b[zn]) for b in x])
            spr = np.array([np.subtract(*np.percentile(b[zn], [84, 16])) / 2 + 1e-4 for b in x])
            xn = np.clip((x - med[:, None, None]) / spr[:, None, None], -10, 10)
            xn[:, ~ok] = 0
            xs.append(xn.astype(np.float16)); vs.append(ok); keys.append(d["key"])
        if not xs:
            raise ValueError(f"{area}: no usable dates")
        self.X, self.V, self.keys = np.stack(xs), np.stack(vs), keys
        self.days = np.array([day(k) for k in keys])
        self.doy = np.array([date.fromordinal(int(t)).timetuple().tm_yday for t in self.days])
        self.N, self.C, self.H, self.W = self.X.shape
        self.L = train_labels(area, surf and os.path.exists(os.path.join(ROOT, f"labels_{area}", "surf.tif"))).astype(np.int64)
        rp = os.path.join(ROOT, f"labels_{area}", "rock.tif")
        if ROCK and os.path.exists(rp):                 # rock (EUSeaMap, >= 100 m from meadows) becomes its own class
            r = rasterio.open(rp).read(1) == 1
            self.L[r & (self.L != 2) & (self.L != 0)] = 3
        if SHORE_NEG and area in FOLDS:                # hard negatives: the false "shoreline strip" the models paint
            from scipy import ndimage
            wo = os.path.join(ROOT, f"labels_{area}", "water_orig.tif")
            wsh = rasterio.open(wo).read(1).astype(bool) if os.path.exists(wo) else water
            dist = ndimage.distance_transform_edt(wsh) * 10                                   # m to the nearest land
            mid = rd(area, "meadow_id.tif") > 0
            far = ~ndimage.binary_dilation((self.L == 2) | mid, iterations=15)
            sn = water & (dist <= SHORE_NEG) & (depth >= -6) & far & (self.L == 255)
            self.L[sn] = 1
            print(f"  {area}: shore negatives {sn.sum() * 0.01:.0f} ha", flush=True)
        self.name = area
        dbin = np.floor(np.nan_to_num(depth, nan=-99)).astype(np.int32)
        self.dbin = dbin
        # donor pools for copy-paste: (y, x) of sand / seagrass pixels per 1 m depth bin
        self.pool = {}
        for cls in (1, 2):
            yy, xx = np.nonzero(self.L == cls)
            for b in np.unique(dbin[yy, xx]):
                m = dbin[yy, xx] == b
                self.pool[(cls, int(b))] = (yy[m], xx[m])
        self.sg_depth = np.nanpercentile(depth[self.L == 2], [10, 90]) if np.isfinite(depth[self.L == 2]).any() else (-6, -2)
        self.depth = depth
        cy, cx = np.nonzero(np.isin(self.L, (1, 2, 3)))
        wy, wx = np.nonzero(water & (depth >= -25))
        self.cent = [(cy, cx), (wy, wx)]
        print(f"  {area}: {self.N} dates {keys[0]}..{keys[-1]}, {self.X.nbytes / 2**30:.1f} GiB (CPU)", flush=True)

    def window(self, end_day, T, rng=None):
        idx = np.nonzero((self.days >= end_day - WINDOW) & (self.days < end_day))[0]
        if len(idx) > T:
            idx = np.sort(rng.choice(idx, T, replace=False)) if rng is not None else idx[np.round(np.linspace(0, len(idx) - 1, T)).astype(int)]
        return idx

    def donor(self, cls, b, n, rng):
        for bb in (b, b - 1, b + 1, b - 2, b + 2):
            if (cls, bb) in self.pool and len(self.pool[(cls, bb)][0]) >= 20:
                yy, xx = self.pool[(cls, bb)]
                k = rng.integers(0, len(yy), n)
                return yy[k], xx[k]
        return None

    def sample(self, crop, T, rng, change_p=0.5):
        """One training window: x (T, C, crop, crop), v (T, crop, crop), t features (T, 2), y (crop, crop)."""
        k = rng.random() < 0.6
        cy, cx = self.cent[0] if k else self.cent[1]
        i = rng.integers(0, len(cy))
        y0 = int(np.clip(cy[i] - crop // 2 + rng.integers(-crop // 4, crop // 4 + 1), 0, self.H - crop))
        x0 = int(np.clip(cx[i] - crop // 2 + rng.integers(-crop // 4, crop // 4 + 1), 0, self.W - crop))
        lo, hi = self.days.min() + WINDOW // 2, self.days.max() + 1
        end = int(rng.integers(lo, hi))
        idx = self.window(end, T, rng)
        if len(idx) < 4:
            return None
        sl = (slice(y0, y0 + crop), slice(x0, x0 + crop))
        x = self.X[idx, :, sl[0], sl[1]].astype(np.float32)                     # crop first: no full-scene copy
        v = self.V[idx, sl[0], sl[1]].copy()
        y = self.L[sl].copy()
        if rng.random() < change_p:
            self.paint(x, v, y, idx, sl, rng)
        tf = np.stack([np.sin(2 * np.pi * self.doy[idx] / 365.25), np.cos(2 * np.pi * self.doy[idx] / 365.25),
                       (end - self.days[idx]) / WINDOW], 1).astype(np.float32)
        return x, v, tf, y

    def paint(self, x, v, y, idx, sl, rng):
        crop = y.shape[0]
        dz = self.depth[sl]; zone = self.zone[sl]; db = self.dbin[sl]
        yy, xx = np.mgrid[:crop, :crop]
        cy, cx = rng.integers(8, crop - 8, 2); ry, rx = rng.integers(4, 16, 2)
        ell = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        if (y == 2).sum() > 30 and rng.random() < ERASE_P:
            reg, new, src = ell & (y == 2), 1, 1                   # erase seagrass -> sand
            if reg.sum() < 15:
                reg = y == 2
        else:
            reg = ell & zone & (y != 2) & (dz >= self.sg_depth[0]) & (dz <= self.sg_depth[1])
            new, src = 2, 2                                       # sand -> seagrass
        if reg.sum() < 10:
            return
        t0 = int(rng.integers(0, max(1, int(len(idx) * 0.75))))
        ry_, rx_ = np.nonzero(reg)
        for b in np.unique(db[ry_, rx_]):
            m = db[ry_, rx_] == b
            d = self.donor(src, int(b), int(m.sum()), rng)
            if d is None:
                continue
            for j in range(t0, len(idx)):                       # same date as the target pixel
                t = idx[j]
                x[j][:, ry_[m], rx_[m]] = self.X[t][:, d[0], d[1]].astype(np.float32)
                v[j][ry_[m], rx_[m]] = self.V[t][d[0], d[1]]
        y[reg] = new


class TemporalSeagrass(nn.Module):
    def __init__(self, cin=7, dim=192, heads=4, n_cls=3):
        super().__init__()
        self.enc = J.SwinMLPEncoder(cin, dim)
        self.tenc = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, dim))
        self.key = nn.Linear(dim, dim)
        self.q = nn.Parameter(torch.randn(heads, dim) * 0.02)
        self.val = nn.Linear(dim, dim)
        self.mix = nn.Linear(dim * heads, dim)
        self.norm = nn.LayerNorm(dim)
        self.head = J.ConvHead(dim, cin, n_cls=n_cls)
        self.n_cls = n_cls
        self.heads, self.dim = heads, dim

    def forward(self, x, v, tf):
        """x (B, T, C, H, W) normalised, v (B, T, H, W) clear mask, tf (B, T, 3) -> logits (B, 3, H, W), attn (B, T, h, w)"""
        B, T, C, H, W = x.shape
        tok, _ = self.enc((x * v[:, :, None]).reshape(B * T, C, H, W))                   # (B*T, g*g, D)
        g = H // 2
        tok = tok.reshape(B, T, g * g, self.dim)
        vt = F.avg_pool2d(v.float().reshape(B * T, 1, H, W), 2).reshape(B, T, g * g) > 0.5  # date sees this 20 m cell
        k = self.key(tok + self.tenc(tf)[:, :, None])                                    # (B, T, P, D)
        s = torch.einsum("btpd,hd->bpht", k, self.q) / math.sqrt(self.dim)              # (B, P, heads, T)
        s = s.masked_fill(~vt.permute(0, 2, 1)[:, :, None], -1e4)
        a = s.softmax(-1)                                                                 # weight of each date
        val = self.val(tok)                                                               # (B, T, P, D)
        o = torch.einsum("bpht,btpd->bphd", a, val).reshape(B, g * g, self.heads * self.dim)
        o = self.norm(self.mix(o))                                                        # (B, P, D)
        am = a.mean(2).permute(0, 2, 1).reshape(B, T, 1, g, g)                            # mean over heads
        am = F.interpolate(am.reshape(B * T, 1, g, g), scale_factor=2, mode="nearest").reshape(B, T, 1, H, W)
        skip = (x * v[:, :, None] * am).sum(1) / (v[:, :, None] * am).sum(1).clamp(min=1e-6)
        return self.head(o, skip), am[:, :, 0]


def build_model(fold, n_cls=3):
    m = TemporalSeagrass(n_cls=n_cls)
    ck = torch.load(os.path.join(ROOT, JEPA, f"{fold}_model.pt"), map_location="cpu")
    m.enc.load_state_dict({k[4:]: v for k, v in ck["model"].items() if k.startswith("enc.")})
    hs = {k[4:]: v for k, v in ck["heads"].items() if k.startswith("seg.")}
    if n_cls != 3:                                      # rock: new output row, initialised from "other shallow"
        for k in ("fuse.3.weight", "fuse.3.bias"):
            w = hs[k]; hs[k] = torch.cat([w, w[1:2]], 0)
    m.head.load_state_dict(hs)
    return m.to(DEV)


def batch(stacks, bs, crop, T, rng, change_p):
    items = []
    w = np.array([s.weight for s in stacks], float); w /= w.sum()
    while len(items) < bs:
        s = stacks[int(rng.choice(len(stacks), p=w))]
        it = s.sample(crop, T, rng, change_p)
        if it is not None:
            items.append(it)
    Tm = max(len(i[0]) for i in items)
    X = np.zeros((bs, Tm, 7, crop, crop), np.float32); V = np.zeros((bs, Tm, crop, crop), bool)
    TF = np.zeros((bs, Tm, 3), np.float32); Y = np.stack([i[3] for i in items])
    for b, (x, v, tf, _) in enumerate(items):
        X[b, :len(x)], V[b, :len(x)], TF[b, :len(x)] = x, v, tf             # padded dates: v = 0 -> masked out
    return (torch.from_numpy(X).to(DEV), torch.from_numpy(V).to(DEV), torch.from_numpy(TF).to(DEV),
            torch.from_numpy(Y).to(DEV))


def augment(x, v, y):
    k = int(torch.randint(0, 4, (1,))); f = bool(torch.rand(1) < 0.5)
    x, v, y = torch.rot90(x, k, (-2, -1)), torch.rot90(v, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    if f:
        x, v, y = x.flip(-1), v.flip(-1), y.flip(-1)
    B, T, C = x.shape[:3]
    x = x * (1 + 0.2 * (torch.rand(B, T, C, 1, 1, device=DEV) - 0.5)) + 0.15 * torch.randn(B, T, C, 1, 1, device=DEV)
    if MURK_P > 0:                       # turbid water: the seabed signal fades into a hazy water colour, plus noise
        on = (torch.rand(B, T, 1, 1, 1, device=DEV) < MURK_P).float()
        al = on * 0.75 * torch.rand(B, T, 1, 1, 1, device=DEV)
        haze = 0.5 * torch.randn(B, T, C, 1, 1, device=DEV)
        smooth = F.avg_pool2d(x.reshape(B * T * C, 1, *x.shape[-2:]), 5, 1, 2).reshape(x.shape)   # silt blurs detail
        x = (1 - al) * (x * (1 - 0.5 * al) + smooth * 0.5 * al) + al * haze + 0.3 * al * torch.randn_like(x)
    return x, v, y


def train(a):
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    S = {n: Stack(n, 2017, 2020) for n in a.areas}
    X = {n: Stack(n, 2017, 2020, max_dates=a.extra_max_dates, weight=a.extra_weight) for n in a.extra}   # train only
    od = os.path.join(ROOT, "model_temporal" + a.tag); os.makedirs(od, exist_ok=True)
    tests = ["all"] if a.all else (a.areas[:1] if a.smoke else a.areas)
    for test in tests:
        train_s = [S[n] for n in a.areas if n != test] + list(X.values())
        nc = 4 if ROCK else 3
        cnt = np.maximum(sum(np.bincount(s.L[s.L != 255].ravel(), minlength=nc)[:nc] for s in train_s).astype(np.float32), 1)
        wts = torch.tensor(np.sqrt(cnt.sum() / cnt), device=DEV); wts = wts / wts.mean()
        model = build_model(test if test in FOLDS else "nesebar", nc)     # "all": encoder init from one JEPA fold
        if getattr(a, "tinit", None):    # hide-dates pretrained date attention (scripts/temporal_pretrain.py); head stays JEPA's
            tp = os.path.join(ROOT, a.tinit, f"{test if test in FOLDS else 'all'}.pt")
            sd = torch.load(tp, map_location=DEV, weights_only=False)["state"]
            model.load_state_dict({k: v for k, v in sd.items() if not k.startswith("head.")}, strict=False)
            print(f"  date attention + encoder from {tp}", flush=True)
        enc_p = list(model.enc.parameters()); rest = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
        opt = torch.optim.AdamW([dict(params=enc_p, lr=a.lr * 0.2), dict(params=rest, lr=a.lr)], weight_decay=0.01)
        steps = 30 if a.smoke else a.steps
        t0 = time.time()
        print(f"\n== temporal, test {test}: train on {[s.name for s in train_s]}, {steps} steps", flush=True)
        for step in range(steps):
            f = min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * 0.2 * f, a.lr * f
            x, v, tf, y = batch(train_s, a.bs, a.crop, a.T, rng, a.change_p)
            x, v, y = augment(x, v, y)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = model(x, v, tf)
            lo = lo.float()
            ce = F.cross_entropy(lo, y, weight=wts, ignore_index=255)
            m = y != 255
            p = lo.softmax(1)[:, 2][m]; t = (y[m] == 2).float()
            dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
            loss = ce + 0.5 * dice
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if step % 250 == 0 or step == steps - 1:
                print(f"  step {step:5d} loss {loss.item():.4f} ce {ce.item():.4f} dice {dice.item():.4f} "
                      f"[{time.time() - t0:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB]", flush=True)
        torch.save(dict(state=model.state_dict(), args=vars(a)) if not a.smoke else model.state_dict(),
                   os.path.join(od, f"{test}_model{'_smoke' if a.smoke else ''}.pt"))
        print(f"  saved {od}/{test}_model.pt [{time.time() - t0:.0f}s]", flush=True)


@torch.no_grad()
def predict_window(model, s, idx, end, crop=64, stride=32, bs=6, T=32):
    if len(idx) > T:
        idx = idx[np.round(np.linspace(0, len(idx) - 1, T)).astype(int)]
    zone = s.zone
    acc = np.zeros((model.n_cls, s.H, s.W), np.float32); wsum = np.zeros((s.H, s.W), np.float32)
    ys = list(range(0, s.H - crop + 1, stride)) + [s.H - crop]; xs = list(range(0, s.W - crop + 1, stride)) + [s.W - crop]
    pos = [(y, x) for y in ys for x in xs if zone[y:y + crop, x:x + crop].any()]
    tf = np.stack([np.sin(2 * np.pi * s.doy[idx] / 365.25), np.cos(2 * np.pi * s.doy[idx] / 365.25),
                   (end - s.days[idx]) / WINDOW], 1).astype(np.float32)
    TF = torch.from_numpy(tf).to(DEV)
    wk = np.outer(np.hanning(crop + 2)[1:-1], np.hanning(crop + 2)[1:-1]).astype(np.float32)   # soft tile blending
    Xa, Va = s.X[idx], s.V[idx]
    for i in range(0, len(pos), bs):
        P = pos[i:i + bs]
        x = torch.from_numpy(np.stack([Xa[:, :, y:y + crop, x_:x_ + crop] for y, x_ in P]).astype(np.float32)).to(DEV)
        v = torch.from_numpy(np.stack([Va[:, y:y + crop, x_:x_ + crop] for y, x_ in P])).to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo, _ = model(x, v, TF[None].expand(len(P), -1, -1))
        pr = lo.float().softmax(1).cpu().numpy()
        for k, (y, x_) in enumerate(P):
            acc[:, y:y + crop, x_:x_ + crop] += pr[k] * wk; wsum[y:y + crop, x_:x_ + crop] += wk
    prob = acc / np.maximum(wsum, 1e-6)
    seen = (s.V[idx].any(0)) & zone & (wsum > 0)
    return prob, seen


def predict(a):
    import rolling_composites as RC
    for area in a.areas:
        try:
            s = Stack(area, 2017, 2026, synth=a.synth)
        except ValueError as e:
            print("skip", e); continue
        folds = ["all"] if a.use_all else ([area] if area in FOLDS else FOLDS)
        models = []
        for f in folds:
            ck = torch.load(os.path.join(ROOT, "model_temporal" + a.tag, f"{f}_model.pt"), map_location=DEV)
            nc = 4 if ("args" in ck and ck["args"].get("rock")) else 3
            m = TemporalSeagrass(n_cls=nc).to(DEV); m.load_state_dict(ck["state"] if "state" in ck else ck)
            m.eval(); models.append(m)
        for t in (a.ens if a.use_all else []):           # seed ensemble: more --all models, probabilities averaged
            ck = torch.load(os.path.join(ROOT, "model_temporal" + t, "all_model.pt"), map_location=DEV)
            m = TemporalSeagrass(n_cls=4 if ck["args"].get("rock") else 3).to(DEV); m.load_state_dict(ck["state"])
            m.eval(); models.append(m)
        run = ("w365_synth_temporal" if a.synth else "w365_temporal") + a.tag + ("_all" if a.use_all else "")
        run += f"_d{a.depth_cap:g}" if a.depth_cap else ""
        od = os.path.join(ROOT, "timeseries_rolling", run, area)
        os.makedirs(od, exist_ok=True)
        with rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")) as src:
            prof = src.profile
        for T_ in RC.end_dates(WINDOW, 3):
            end = T_.toordinal()
            idx = s.window(end, 32)
            if len(idx) < 4:
                continue
            prob = np.mean([predict_window(m, s, idx, end)[0] for m in models], 0)
            if a.depth_cap:                       # deeper than the cap: the satellite cannot see the seabed -> not seagrass
                deep = ~(s.depth >= -a.depth_cap)
                prob[1][deep] += prob[2][deep]; prob[2][deep] = 0
            seen = s.V[idx].any(0) & s.zone
            pc = np.clip(prob, 1e-6, 1)
            conf = 1 - (-(pc * np.log(pc)).sum(0) / np.log(len(prob)))
            extra = (("rock", prob[3]),) if len(prob) > 3 else ()
            for nm, arr in (("seagrass_prob", prob[2]), ("unet", prob[2]), ("swin", prob[2]), ("conf", conf)) + extra:
                o = np.round(arr * 254).astype(np.uint8); o[~seen] = 255
                with rasterio.open(os.path.join(od, f"{T_:%Y%m%d}_{nm}.tif"), "w", **prof) as f:
                    f.write(o, 1)
            print(f"  {area} {T_}: {len(idx)} dates, seagrass {((prob[2] >= 0.5) & seen).sum() * 0.01:.0f} ha", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "predict"])
    ap.add_argument("--areas", nargs="+", default=FOLDS)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--change_p", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="30 steps on the first fold only")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--tag", default="", help="version suffix: model_temporal<tag>/, timeseries_rolling/w365_temporal<tag>/")
    ap.add_argument("--erase_p", type=float, default=0.5, help="share of copy-paste changes that ERASE seagrass")
    ap.add_argument("--murk_p", type=float, default=0.0, help="share of dates made murky in training")
    ap.add_argument("--all", action="store_true", help="train ONE model on all areas (no held-out area; production use)")
    ap.add_argument("--use_all", action="store_true", help="predict with the --all model (output dir gets _all)")
    ap.add_argument("--extra", nargs="*", default=[], help="extra TRAINING-only areas, e.g. baltic1 baltic2 (never scored)")
    ap.add_argument("--extra_max_dates", type=int, default=30, help="clearest dates kept per extra area (RAM)")
    ap.add_argument("--extra_weight", type=float, default=0.5, help="sampling weight of each extra area (Bulgarian = 1)")
    ap.add_argument("--rock", action="store_true", help="train with rock as a 4th class (labels_<area>/rock.tif)")
    ap.add_argument("--ens", nargs="*", default=[], help="predict --use_all: also average these tags' all_model.pt (seed ensemble)")
    ap.add_argument("--shore_neg", type=float, default=0, help="train: shoreline strip (m) as hard negatives, e.g. 150")
    ap.add_argument("--jepa", default=None, help="JEPA model dir to initialise from (default model_jepa_plus_v2_swinmlp_convhead_surf)")
    ap.add_argument("--depth_cap", type=float, default=None, help="predict: no seagrass deeper than this (m), e.g. 7")
    ap.add_argument("--tinit", default=None, help="train: dir with hide-dates pretrained <fold>.pt (scripts/temporal_pretrain.py)")
    a = ap.parse_args()
    global ERASE_P, MURK_P, ROCK, SHORE_NEG, JEPA
    ERASE_P, MURK_P, ROCK, SHORE_NEG = a.erase_p, a.murk_p, a.rock, a.shore_neg
    JEPA = a.jepa or JEPA
    train(a) if a.step == "train" else predict(a)


if __name__ == "__main__":
    main()
