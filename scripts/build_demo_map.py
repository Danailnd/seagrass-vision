"""Demo seagrass map: union of the two composite models (U-Net + Swin-MLP), no JEPA. CPU only, ~1 min.

Usage:  python scripts/build_demo_map.py   (needs rasterio + shapely + matplotlib)
Input:  datapack/model_unet_surf/, model_swinmlp_surf/ and seeds/<m>_s1, _s2/  ->  <area>_seagrass_prob.tif
        (leave-one-area-out: each area's map comes from models that never saw that area's labels)
Rule:   per model, average the seagrass probability of its 3 training seeds; pixel is seagrass if EITHER model's
        averaged probability >= 0.5 (union). Union of the two = mean F1 0.69 / IoU 0.54 in the per-seed evaluation.
Input imagery: per-pixel multi-date composites of all clear Sentinel-2 dates 2017-2020 (scripts/composites.py).
Output: datapack/demo_map/  (see the README.md written there)
"""
import glob, json, os, sys
import numpy as np
import rasterio
import rasterio.features
from rasterio.warp import transform_geom
from shapely.geometry import shape, mapping

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_eval import score, ROOT  # noqa: E402

AREAS = ["sozopol", "nesebar", "burgas"]
MODELS = ["unet_surf", "swinmlp_surf"]
OUT = os.path.join(ROOT, "demo_map")
MIN_HA = 0.5                                        # drop specks smaller than 0.5 ha (50 pixels) from the polygons


def seed_dirs(m):
    return [os.path.join(ROOT, f"model_{m}")] + [os.path.join(ROOT, "seeds", f"{m}_s{k}") for k in (1, 2)]


def mean_prob(m, area):
    ps = []
    for d in seed_dirs(m):
        f = os.path.join(d, f"{area}_seagrass_prob.tif")
        if os.path.exists(f):
            ps.append(rasterio.open(f).read(1))
    out = np.any([p == 255 for p in ps], 0)
    return np.mean([p.astype(np.float32) / 254 for p in ps], 0), out, len(ps)


def main():
    os.makedirs(OUT, exist_ok=True)
    feats, summary = [], []
    for area in AREAS:
        probs, outs, n = zip(*[mean_prob(m, area) for m in MODELS])
        p = np.max(probs, 0)                                         # union = per-pixel max
        out = np.any(outs, 0)
        ref = rasterio.open(os.path.join(ROOT, "model_unet_surf", f"{area}_pred.tif"))
        base = ref.read(1)
        cls = np.where(base == 2, 1, base).astype(np.uint8)          # non-seagrass class from the U-Net (deep / shallow)
        cls[p >= 0.5] = 2
        cls[out] = 255
        prof = ref.profile | dict(dtype="uint8", nodata=255, compress="deflate")
        with rasterio.open(os.path.join(OUT, f"{area}_class.tif"), "w", **prof) as w:
            w.write(cls, 1)
        pb = np.round(p * 254).astype(np.uint8); pb[out] = 255
        with rasterio.open(os.path.join(OUT, f"{area}_seagrass_prob.tif"), "w", **prof) as w:
            w.write(pb, 1)
        s = score(area, cls)
        n_dates = len(glob.glob(os.path.join(ROOT, f"{area}_2017_2020", "*.npz")))
        ha = float((cls == 2).sum()) * 100 / 1e4
        summary.append(dict(area=area, seagrass_ha=round(ha, 1), f1=round(s["f1"], 3), iou=round(s["f1"] / (2 - s["f1"]), 3),
                            precision=round(s["precision"], 3), recall=round(s["recall"], 3), dates_2017_2020=n_dates,
                            seeds_per_model=list(n)))
        # polygons (WGS84) for the web app
        mask = (cls == 2).astype(np.uint8)
        k = 0
        for geom, v in rasterio.features.shapes(mask, mask=mask.astype(bool), transform=ref.transform):
            g = shape(geom)
            a_ha = g.area / 1e4
            if a_ha < MIN_HA:
                continue
            k += 1
            gp = rasterio.features.geometry_mask([geom], out_shape=mask.shape, transform=ref.transform, invert=True)
            feats.append(dict(type="Feature", geometry=transform_geom(ref.crs, "EPSG:4326", mapping(g.simplify(5))),
                              properties=dict(area=area, id=f"{area}_{k}", area_ha=round(a_ha, 2),
                                              mean_prob=round(float(p[gp].mean()), 3))))
        print(f"  {area}: {ha:.0f} ha seagrass, {k} polygons >= {MIN_HA} ha, F1 {s['f1']:.2f}", flush=True)
    json.dump(dict(type="FeatureCollection", features=feats), open(os.path.join(OUT, "seagrass_union.geojson"), "w"))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    write_readme(summary)
    previews()


def previews():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    for area in AREAS:
        cls = rasterio.open(os.path.join(OUT, f"{area}_class.tif")).read(1)
        lab = rasterio.open(os.path.join(ROOT, f"labels_{area}", "labels.tif")).read(1)
        water = rasterio.open(os.path.join(ROOT, f"labels_{area}", "water.tif")).read(1).astype(bool)
        img = np.where(water, 4, 0).astype(np.uint8)                 # 0 land, 4 water outside the scored zone
        img[cls == 0] = 1; img[cls == 1] = 2; img[cls == 2] = 3
        fig, ax = plt.subplots(figsize=(10, 10 * cls.shape[0] / cls.shape[1]))
        ax.imshow(img, cmap=ListedColormap(["#d9d4c7", "#1f4e79", "#7fb3d5", "#2e8b3d", "#2b3f55"]), interpolation="nearest", vmin=0, vmax=4)
        ax.contour(lab == 2, levels=[0.5], colors="#ffcc00", linewidths=0.8)
        ax.set_title(f"{area.capitalize()}, Bulgarian Black Sea coast: predicted seagrass (green), mapped meadows (yellow outline)")
        ax.axis("off")
        fig.savefig(os.path.join(OUT, f"{area}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)


def write_readme(summary):
    rows = "\n".join(f"| {s['area']} | {s['seagrass_ha']} | {s['f1']:.2f} | {s['iou']:.2f} | {s['precision']:.2f} | {s['recall']:.2f} | {s['dates_2017_2020']} |"
                     for s in summary)
    txt = f"""# Demo seagrass map (U-Net + Swin-MLP union, no JEPA)

Built by `scripts/build_demo_map.py` (CPU, about 1 minute). Placeholder map for building the demo app.

**What it is:** predicted *Zostera* seagrass on the Bulgarian Black Sea coast for the three labelled areas
(Sozopol, Nesebar, Burgas). Input imagery = per-pixel multi-date composites of **all clear Sentinel-2 dates
2017-2020** (median / p20 / p80 reflectance, summer / winter medians; `scripts/composites.py`), so the map
summarises many days, not one image.

**How:** two models (U-Net and Swin-MLP), 3 training seeds each. Per model the 3 seeds' probabilities are averaged;
a pixel is seagrass if **either** model says >= 0.5 (union). Each area's map comes from models trained on the
**other two areas only** (leave-one-area-out), so the scores below are honest out-of-area scores.

## Files (all 10 m, UTM 35N / EPSG:32635, nodata 255)
| file | what |
|---|---|
| `<area>_class.tif` | 0 deep water, 1 other shallow seabed, 2 **seagrass**, 255 outside the scored zone (land, > 25 m deep, no data) |
| `<area>_seagrass_prob.tif` | union seagrass probability, 0-254 (= 0-1), 255 nodata |
| `seagrass_union.geojson` | predicted meadows as polygons, **WGS84 lon/lat**, >= {MIN_HA} ha; fields `area`, `id`, `area_ha`, `mean_prob` |
| `<area>.png` | preview: predicted seagrass green, mapped meadows (Berov et al. 2022) yellow outline |
| `summary.json` | numbers below |

## Scores against the mapped meadows (0 to -15 m, F1 = Dice)
| area | predicted seagrass (ha) | F1 | IoU | precision | recall | clear dates 2017-2020 |
|---|---|---|---|---|---|---|
{rows}

Mean over areas of the per-seed evaluation: F1 0.69 / IoU 0.54 (U-Net alone 0.63 / 0.48). Burgas is turbid and
weakest. Ground truth: Berov et al. 2022, SEANOE doi:10.17882/79590, CC BY-NC-ND 4.0 (cite it).

## Limits
- Only the 3 labelled areas. Other coast (Ropotamo, Tsarevo, Kavarna) needs a model trained on all 3 areas (weights
  for the composite models are not saved yet) plus composites for those areas.
- Only 2017-2020. A 2023-2025 map for change detection needs 2023-2025 composites (the raw dates are downloaded).
- The full best model (adds per-date JEPA, F1 0.72) is not in this map.
- Inland water bodies (lakes, reservoirs) can show false seagrass (e.g. a patch west of Nesebar); mask them in the
  app or keep only polygons touching the sea.
- Burgas area (ha) includes unlabelled water, so it is larger than the mapped meadow area.
"""
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
