"""Big self-supervised JEPA pretrain of the Swin-MLP encoder on the WHOLE coast (no labels), resumable and pausable.

Usage:  python scripts/jepa_pretrain_coast.py [--steps 30000] [--smoke] [--resume]
Output: datapack/model_jepa_coast/last.pt (every 500 steps + on pause), step<N>.pt (every 5000), final.pt
        keys model / heads / args (same layout as jepa_plus_train.py's <fold>_model.pt) + opt / step for resuming.
Exit code 0 = finished, 3 = paused (checkpoint saved; run again with --resume).

Pause: touch datapack/train_logs/PAUSE_PRETRAIN (resumes when the wrapper sees it gone), or automatically while the
  final full-coast GPU predict is pending (train_logs/DATES_EXTRA_READY exists and queue_night.log shows neither
  "all done" nor the CPU step that follows the predict).

Same as jepa_plus_train.py (so the encoder drops into temporal_train.py unchanged):
  SatJEPA (teammate's projector / predictor / VISReg, imported read-only) with the Swin-MLP trunk as encoder, 192-d tokens
  on a 20 m grid, ConvHead (saved, not trained here), 64 px crops, cleaned per-date input normalised per date against
  its own water, teammate's photometric + geometric augmentations, depth auxiliary target (no seagrass labels).
Different:
  - every area with cleaned data (Bulgarian coast + Baltic), all usable dates 2017-2026, turbid ones included
    (random dates, not the clearest), loaded in rounds of --areas_per_round areas x --dates dates onto the GPU,
    arrays cut to the bounding box of the 0..-25 m zone (+ one crop of margin);
  - crops centred on the 0..-15 m zone (no-go water excluded via water.tif);
  - one global LR schedule (warm-up, cosine) over all rounds;
  - starts from scratch, so no fold has seen any label: leave-one-area-out scores downstream stay fair.
"""
import argparse, json, math, os, sys, time
from datetime import date
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa_plus_train as J  # noqa: E402  (also puts the teammate's sat/ on the path)
from jepa_plus_train import SatJEPA, time_features, visreg, photometric, geometric, SwinMLPEncoder, ConvHead, encode, rd  # noqa: E402

ROOT, DEV = "datapack", "cuda"
OUT = os.path.join(ROOT, "model_jepa_coast")
LOGS = os.path.join(ROOT, "train_logs")
AREAS = ["sozopol", "nesebar", "burgas", "ropotamo", "tsarevo"] + [f"coast{i:02d}" for i in range(1, 18)] + ["baltic1", "baltic2"]


def pause_reason():
    if os.path.exists(os.path.join(LOGS, "PAUSE_PRETRAIN")):
        return "PAUSE_PRETRAIN file"
    q = os.path.join(LOGS, "queue_night.log")
    done = os.path.exists(q) and any(t in open(q, encoding="utf-8", errors="ignore").read()      # GPU part of it finished
                                     for t in ("all done", "meadow_objects.py --run w365_temporalF3b_all_d7"))
    if os.path.exists(os.path.join(LOGS, "DATES_EXTRA_READY")) and not done:
        return "final full-coast predict pending"
    return None


class CoastSeries(J.CleanSeries):
    """One area on the GPU: random usable dates in [y0, y1], cropped to the coastal zone, no labels needed."""

    def __init__(self, area, n_dates, rng, y0=2017, y1=2026, crop=64):
        info = json.load(open(os.path.join(ROOT, "clean", area, "dates.json")))
        ds = [d for d in info["dates"] if d["usable"] and y0 <= int(d["key"][:4]) <= y1]
        if len(ds) > n_dates:
            ds = [ds[i] for i in sorted(rng.choice(len(ds), n_dates, replace=False))]
        water, depth = rd(area, "water.tif").astype(bool), rd(area, "depth.tif")
        coast = water & (depth >= -25) & (depth <= 0)
        ys, xs = np.nonzero(coast)
        if len(ys) < 1000:
            raise ValueError(f"{area}: no coastal zone")
        H0, W0 = water.shape
        y0_, y1_ = max(0, ys.min() - crop), min(H0, ys.max() + crop + 1)
        x0_, x1_ = max(0, xs.min() - crop), min(W0, xs.max() + crop + 1)
        if y1_ - y0_ < crop or x1_ - x0_ < crop:
            raise ValueError(f"{area}: zone smaller than a crop")
        sl = (slice(y0_, y1_), slice(x0_, x1_))
        water, depth = water[sl], depth[sl]
        self.zone = water & (depth >= -15) & (depth <= 0)
        deep = water & (depth < -20)
        xs_, vs, med, spr, dts = [], [], [], [], []
        for d in ds:
            try:
                z = np.load(os.path.join(ROOT, "clean", area, d["key"] + ".npz"))
                x, ok = z["x"][:, sl[0], sl[1]].astype(np.float32) / 1e4, z["q"][sl] == 0
            except Exception:                      # a file being rewritten by preprocess: skip it
                continue
            ref, zn = ok & deep, ok & self.zone
            if zn.sum() < 100:
                continue
            med.append([np.median(b[ref]) if ref.sum() > 500 else np.median(b[zn]) for b in x])
            spr.append([np.subtract(*np.percentile(b[zn], [84, 16])) / 2 + 1e-4 for b in x])
            x[:, ~ok] = 0
            xs_.append(x.astype(np.float16)); vs.append(ok)
            dts.append(date(int(d["key"][:4]), int(d["key"][4:6]), int(d["key"][6:8])))
        if len(xs_) < 4:
            raise ValueError(f"{area}: fewer than 4 readable dates")
        self.X = torch.tensor(np.stack(xs_), device=DEV); self.V = torch.tensor(np.stack(vs), device=DEV)
        self.med = torch.tensor(med, dtype=torch.float32, device=DEV)[:, :, None, None]
        self.spr = torch.tensor(spr, dtype=torch.float32, device=DEV)[:, :, None, None]
        self.days = torch.tensor([(d - date(2020, 1, 1)).days for d in dts], device=DEV)
        self.doy = torch.tensor([d.timetuple().tm_yday for d in dts], device=DEV)
        self.N, self.C, self.H, self.W = self.X.shape
        self.name = area
        self.L = torch.full((self.H, self.W), 255, dtype=torch.int64, device=DEV)      # no labels in pretraining
        dn = np.where(water & ~np.isnan(depth), np.clip(depth, -30, 0) / 10.0, np.nan)
        self.D = torch.tensor(dn, dtype=torch.float32, device=DEV)
        c = torch.nonzero(torch.tensor(self.zone, device=DEV))
        self.cent = [c, c]                                                               # crops centred on 0..-15 m


def build(C, crop):
    model = SatJEPA(in_ch=C, grid=crop // 2, n_classes=3)
    model.enc = SwinMLPEncoder(C, model.enc.norm.normalized_shape[0])
    model = model.to(DEV)
    dim = model.enc.norm.normalized_shape[0]
    heads = nn.ModuleDict(dict(seg=ConvHead(dim, C), mid=nn.Linear(dim, 3), depth=nn.Linear(dim, 1))).to(DEV)
    return model, heads


def save(path, model, heads, opt, step, a):
    tmp = path + ".tmp"
    torch.save(dict(model=model.state_dict(), heads=heads.state_dict(), opt=opt.state_dict(), step=step, args=vars(a)), tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.2, help="depth auxiliary loss")
    ap.add_argument("--max_dt", type=int, default=120)
    ap.add_argument("--areas_per_round", type=int, default=4)
    ap.add_argument("--dates", type=int, default=40, help="random usable dates per area per round")
    ap.add_argument("--round_steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 areas, 10 dates, 60 steps, no pause checks")
    ap.add_argument("--areas", nargs="+", default=AREAS)
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.areas_per_round, a.dates, a.round_steps = 60, 2, 10, 30
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True
    model, heads = build(7, a.crop)
    params = list(model.parameters()) + list(heads["depth"].parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    step = 0
    last = os.path.join(OUT, "last.pt")
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["model"]); heads.load_state_dict(ck["heads"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    rng = np.random.default_rng(a.seed + step)
    areas = [x for x in a.areas if os.path.exists(os.path.join(ROOT, "clean", x, "dates.json"))]
    t0 = time.time()
    while step < a.steps:
        pick = list(rng.choice(areas, min(a.areas_per_round, len(areas)), replace=False))
        S = []
        for n in pick:
            try:
                S.append(CoastSeries(n, a.dates, rng, crop=a.crop))
            except Exception as e:
                print(f"  skip {n}: {e}", flush=True)
        if not S:
            continue
        print(f"round at step {step}: {[(s.name, s.N) for s in S]}, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
        for _ in range(a.round_steps):
            if step >= a.steps:
                break
            lr = a.lr * min(1, (step + 1) / 1000) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.999 + 0.001)
            for g in opt.param_groups:
                g["lr"] = lr
            bs = [s.sample(max(1, a.bs // len(S)), a.crop, a.max_dt, 0.0) for s in S]
            cat = lambda k: torch.cat([b[k] for b in bs])
            v1, v2, dep = cat("v1").float()[:, None], cat("v2").float()[:, None], cat("dep")[:, None]
            x1n = torch.cat([s.norm(photometric(b["x1"]), b["i1"]) * b["v1"][:, None] for s, b in zip(S, bs)])
            x2n = torch.cat([s.norm(photometric(b["x2"]), b["i2"]) * b["v2"][:, None] for s, b in zip(S, bs)])
            x1n, x2n, v1, v2, dep = geometric(x1n, x2n, v1, v2, dep)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h1, _ = encode(model, x1n, -1)
                h2, _ = encode(model, x2n, -1)
                z1, z2 = model.project(h1).float(), model.project(h2).float()
                zp = model.pred(z1, time_features(cat("dt"), cat("doy2"))).float()
                dp = heads["depth"](h1)[..., 0].float()
            tv1 = (F.avg_pool2d(v1, 2) >= 0.5).flatten(1); tv2 = (F.avg_pool2d(v2, 2) >= 0.5).flatten(1)
            l_pred = ((zp - z2).square().mean(-1) * tv2).sum() / tv2.sum().clamp(min=1)
            z1c, z2c = z1 - z1.mean(0, keepdim=True), z2 - z2.mean(0, keepdim=True)
            zs = torch.cat([z1c[tv1], z2c[tv2]]); zs = zs[torch.randperm(len(zs), device=DEV)[:4096]]
            l_reg, _ = visreg(zs, 1024)
            loss = (1 - a.lam) * l_pred + a.lam * l_reg
            dtok = F.avg_pool2d(torch.nan_to_num(dep, nan=0.0), 2).flatten(1)
            dval = (F.avg_pool2d((~torch.isnan(dep)).float(), 2).flatten(1) > 0.99) & tv1
            ld = F.smooth_l1_loss(dp[dval], dtok[dval]) if dval.any() else torch.zeros((), device=DEV)
            loss = loss + a.gamma * ld
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0); opt.step()
            step += 1
            if step % 250 == 0 or step == 1 or (a.smoke and step % 10 == 0):
                print(f"  step {step:6d} loss {loss.item():.4f} pred={l_pred.item():.4f} reg={l_reg.item():.4f} depth={ld.item():.4f} "
                      f"lr={lr:.2e} [{time.time() - t0:.0f}s]", flush=True)
            if not a.smoke and step % 500 == 0:
                save(last, model, heads, opt, step, a)
            if not a.smoke and step % 5000 == 0:
                save(os.path.join(OUT, f"step{step}.pt"), model, heads, opt, step, a)
            if not a.smoke and step % 100 == 0:
                why = pause_reason()
                if why:
                    save(last, model, heads, opt, step, a)
                    print(f"PAUSED at step {step}: {why}", flush=True)
                    sys.exit(3)
        del S; torch.cuda.empty_cache()
    save(last, model, heads, opt, step, a)
    torch.save(dict(model=model.state_dict(), heads=heads.state_dict(), args=vars(a), step=step), os.path.join(OUT, "final.pt"))
    print(f"done: {step} steps [{time.time() - t0:.0f}s] -> {OUT}/final.pt", flush=True)


if __name__ == "__main__":
    main()
