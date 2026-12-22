"""Seed-averaged comparison: one training run swings Nesebar F1 by +-0.15, so models are ranked on 3 seeds.

Usage:  python scripts/seed_eval.py
Groups datapack/model_<m>/ (seed 0) with datapack/seeds/<m>_s1/, <m>_s2/ ... and scores each with seg_eval.score.
Writes datapack/model_comparison_seeds.md: mean F1 per area (min-max over seeds), mean precision / recall,
surf-zone false-alarm rate, number of seeds. Models with a single run are listed with n=1 (not comparable).
"""
import glob, os, re, sys
import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_eval import score, ROOT  # noqa: E402

AREAS = ["sozopol", "nesebar", "burgas"]
NAMES = {"rf": "Random Forest", "rf_surf": "Random Forest + surf", "unet": "U-Net, composites",
         "unet_surf": "U-Net, composites + surf", "unet_perdate_surf": "U-Net, per-date + surf",
         "swinmlp_perdate_surf": "Swin-MLP, per-date + surf", "swinmlp_surf": "Swin-MLP, composites + surf", "jepa_plain": "JEPA plain (teammate)",
         "jepa_plus": "JEPA plus v1", "jepa_plus_v2_surf": "JEPA plus v2 (clean, 640 m) + surf",
         "jepa_plus_v2_convhead_surf": "JEPA plus v2 + conv head + surf",
         "jepa_plus_v2_swinmlp_convhead_surf": "JEPA plus v2, Swin-MLP encoder + conv head + surf",
         "jepa_plus_v2_swinmlp_surf": "JEPA plus v2, Swin-MLP encoder + surf", "jepa_plus_v2_unet_surf": "JEPA plus v2, U-Net encoder + surf"}


def main():
    runs = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "model_*"))):
        runs.setdefault(os.path.basename(d)[6:], []).append(d)
    for d in sorted(glob.glob(os.path.join(ROOT, "seeds", "*_s[0-9]*"))):
        runs.setdefault(re.sub(r"_s\d+$", "", os.path.basename(d)), []).append(d)
    rows = []
    for m, dirs in runs.items():
        S = {a: [score(a, rasterio.open(os.path.join(d, f"{a}_pred.tif")).read(1)) for d in dirs
                 if os.path.exists(os.path.join(d, f"{a}_pred.tif"))] for a in AREAS}
        if not all(S.values()):
            continue
        n = min(len(v) for v in S.values())
        f = {a: [s["f1"] for s in S[a]] for a in AREAS}
        rows.append(dict(m=m, n=n, f=f,
                         two=np.mean([np.mean(f["sozopol"]), np.mean(f["nesebar"])]),
                         all=np.mean([np.mean(f[a]) for a in AREAS]),
                         prec=np.mean([s["precision"] for a in AREAS for s in S[a]]),
                         rec=np.mean([s["recall"] for a in AREAS for s in S[a]]),
                         surf=np.nanmean([s["surf_fp"] for a in AREAS for s in S[a]])))
    rows.sort(key=lambda r: (-r["n"] >= -2, -r["all"]))
    cell = lambda v: f"{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})" if len(v) > 1 else f"{v[0]:.2f}"
    lines = ["| model | seeds | Sozopol F1 | Nesebar F1 | Burgas F1 | **mean F1 (3 areas)** | mean (Soz+Nes) | precision | recall | surf zone→seagrass |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {NAMES.get(r['m'], r['m'])} | {r['n']} | {cell(r['f']['sozopol'])} | {cell(r['f']['nesebar'])} | "
                     f"{cell(r['f']['burgas'])} | **{r['all']:.2f}** | {r['two']:.2f} | {r['prec']:.2f} | {r['rec']:.2f} | {r['surf']:.2f} |")
    txt = "\n".join(lines)
    print(txt.encode("ascii", "replace").decode() if (sys.stdout.encoding or "").lower() not in ("utf-8", "utf8") else txt)
    open(os.path.join(ROOT, "model_comparison_seeds.md"), "w", encoding="utf-8").write(
        "# Model comparison, averaged over training seeds\n\nLeave-one-area-out seagrass F1 (= Dice); in brackets min-max over seeds. "
        "Rank only models with 3 seeds: one run can move Nesebar F1 by +-0.15.\n\n" + txt + "\n")


if __name__ == "__main__":
    main()
