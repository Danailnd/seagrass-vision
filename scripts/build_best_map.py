"""Best seagrass map so far (2026-11-21): union of composite U-Net + composite Swin-MLP + Swin-MLP trained with JEPA.

Usage:  python scripts/build_best_map.py   (CPU, ~1 min; same deps as build_demo_map.py)
Input:  model_unet_surf + seeds/unet_surf_s1,_s2          composite U-Net, 3 seeds (probabilities averaged)
        model_swinmlp_surf + seeds/swinmlp_surf_s1,_s2    composite Swin-MLP, 3 seeds (averaged)
        model_jepa_plus_v2_swinmlp_convhead_surf          per-date Swin-MLP trained with JEPA (jepa_plus_train.py
                                                          --clean --surf --crop 64 --bs 32 --head conv --encoder swinmlp), 1 seed
Rule:   seagrass if ANY of the three >= 0.5 (union). Same code as build_demo_map.py, only the model list and README differ.
Output: datapack/best_map/
Per-seed evaluation (_tmp/ens.py on the club PC): F1 Sozopol 0.76, Nesebar 0.75, Burgas 0.64, mean 0.716
(demo map, composite pair only: 0.84 / 0.61 / 0.61, mean 0.687). ViT+JEPA instead of Swin-MLP+JEPA: 0.720, same
within seed noise, but its weights are not saved; the Swin-MLP+JEPA weights are (<area>_model.pt).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_demo_map as B  # noqa: E402

B.MODELS = ["unet_surf", "swinmlp_surf", "jepa_plus_v2_swinmlp_convhead_surf"]
B.OUT = os.path.join(B.ROOT, "best_map")


def write_readme(summary):
    rows = "\n".join(f"| {s['area']} | {s['seagrass_ha']} | {s['f1']:.2f} | {s['iou']:.2f} | {s['precision']:.2f} | {s['recall']:.2f} | {s['seeds_per_model']} |"
                     for s in summary)
    txt = f"""# Best seagrass map so far (3-model union)

Built by `scripts/build_best_map.py` (2026-11-21). Same files and format as `../demo_map/` (drop-in replacement).

**Models** (all leave-one-area-out: each area is mapped by models that never saw its labels):
| model | input | training | alone: Sozopol / Nesebar / Burgas F1 |
|---|---|---|---|
| U-Net (`model_unet_surf` + 2 seeds) | composite of all clear dates 2017-2020 | labels only | 0.81 / 0.59 / 0.49 |
| Swin-MLP (`model_swinmlp_surf` + 2 seeds) | same composite | labels only | 0.83 / 0.52 / 0.50 |
| Swin-MLP + JEPA (`model_jepa_plus_v2_swinmlp_convhead_surf`) | one cleaned date at a time, averaged over 50 dates | JEPA (predict another date) + labels | 0.72 / 0.67 / 0.20 |

**Rule:** per model, average its seeds' seagrass probability; pixel is seagrass if **any** model says >= 0.5.

**Why three:** the composite models are best in Sozopol and Burgas, JEPA fixes Nesebar (+0.14). Both composite models
are needed for Burgas (turbid; with only one of them Burgas drops 0.64 -> 0.55).
Per-seed evaluation: **F1 0.76 / 0.75 / 0.64, mean 0.716** (demo map without JEPA: 0.84 / 0.61 / 0.61, mean 0.687).
Trade-off: more false positives in Sozopol (0.84 -> 0.76); for a Sozopol-only view the demo map is better.

## Scores of this map (seed-averaged probabilities, 0 to -15 m, F1 = Dice)
| area | predicted seagrass (ha) | F1 | IoU | precision | recall | seeds per model |
|---|---|---|---|---|---|---|
{rows}

Ground truth: Berov et al. 2022, SEANOE doi:10.17882/79590, CC BY-NC-ND 4.0 (cite it).

## Files
`<area>_class.tif`, `<area>_seagrass_prob.tif`, `seagrass_union.geojson` (WGS84), `<area>.png`, `summary.json`;
formats as in `../demo_map/README.md`.

## Limits
- 2017-2020 only (one map, not a time series). Over time: `../timeseries_rolling/` (composite pair only so far).
- Same inland-water and Burgas caveats as the demo map.
"""
    open(os.path.join(B.OUT, "README.md"), "w", encoding="utf-8").write(txt)


B.write_readme = write_readme

if __name__ == "__main__":
    B.main()
