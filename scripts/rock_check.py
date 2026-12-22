"""Rock check: how often does a model call EUSeaMap rock "seagrass"?

Usage:  python scripts/rock_check.py [model_dir]        (default datapack/model_rf; needs <area>_seagrass_prob.tif)
Uses data/raw/euseamap/<area>.geojson (EUSeaMap 2025, field `substrate`), rasterised onto each area's 10 m grid.
Only the mapped zone (water, 0 to -15 m) counts. EUSeaMap is a coarse, partly modelled map: treat it as a hint.
Writes <model_dir>/rock_check.json and <model_dir>/rock_check_<area>.png
"""
import json, os, sys
import numpy as np
import rasterio
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as stransform
from scipy.ndimage import binary_dilation
from PIL import Image, ImageDraw, ImageFont

ROOT = "datapack"
GROUPS = {"rock": ["Rock or other hard substrata"], "coarse": ["Coarse substrate", "Mixed sediment"],
          "sand/mud": ["Sand", "Muddy sand", "Sandy mud", "Fine mud", "Mud"]}


def main():
    mdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "model_rf")
    out = {}
    for area in ["sozopol", "burgas", "nesebar"]:
        pt = os.path.join(mdir, f"{area}_seagrass_prob.tif")
        gj = f"data/raw/euseamap/{area}.geojson"
        if not (os.path.exists(pt) and os.path.exists(gj)):
            continue
        with rasterio.open(pt) as s:
            P, T, crs, (H, W) = s.read(1), s.transform, s.crs, s.shape
        rd = lambda n: rasterio.open(os.path.join(ROOT, f"labels_{area}", n)).read(1)
        L, depth, water = rd("labels.tif"), rd("depth.tif"), rd("water.tif").astype(bool)
        zone = water & (depth >= -15) & (P != 255)
        pred = zone & (P >= 127)
        tr = Transformer.from_crs(4326, crs.to_epsg(), always_xy=True).transform
        feats = json.load(open(gj, encoding="utf-8"))["features"]
        sub = np.zeros((H, W), np.uint8)                       # 0 unknown, 1 rock, 2 coarse, 3 sand/mud
        for gi, (g, names) in enumerate(GROUPS.items(), 1):
            geoms = [stransform(tr, shape(f["geometry"])) for f in feats if f["properties"]["substrate"] in names]
            if geoms:
                m = rasterize([(x, 1) for x in geoms], (H, W), transform=T, dtype="uint8").astype(bool)
                sub[m & (sub == 0)] = gi
        res = {}
        for gi, g in enumerate(GROUPS, 1):
            z = zone & (sub == gi)
            res[g] = dict(zone_px=int(z.sum()), called_seagrass=round(float(pred[z].mean()), 3) if z.any() else None)
        sg = L == 2
        res["dive_verified_seagrass_on"] = {g: round(float((sub[sg & zone] == gi).mean()), 3) for gi, g in enumerate(GROUPS, 1)} if (sg & zone).any() else None
        fp = pred & (L != 2)                                    # predicted seagrass outside dive-verified meadows
        res["predicted_outside_meadows_px"] = int(fp.sum())
        res["predicted_outside_meadows_on"] = {g: round(float((sub[fp] == gi).mean()), 3) for gi, g in enumerate(GROUPS, 1)} if fp.any() else None
        out[area] = res
        print(f"\n{area}")
        for g in GROUPS:
            r = res[g]
            print(f"  {g:9} zone px {r['zone_px']:>7}   called seagrass: {'-' if r['called_seagrass'] is None else f'{r['called_seagrass']:.0%}'}")
        if res["dive_verified_seagrass_on"]:
            print("  dive-verified seagrass lies on (per EUSeaMap): " + ", ".join(f"{g} {v:.0%}" for g, v in res["dive_verified_seagrass_on"].items()))
        if res["predicted_outside_meadows_on"]:
            print(f"  predicted seagrass outside dive-verified meadows ({fp.sum()} px) lies on: "
                  + ", ".join(f"{g} {v:.0%}" for g, v in res["predicted_outside_meadows_on"].items()))

        # picture: clearest date, rock tinted red, prediction yellow, dive-verified outline in a thin line (separate panel)
        import glob
        best = None
        for f in sorted(glob.glob(os.path.join(ROOT, f"{area}_2017_2020", "*.npz"))):
            v = (~np.isin(np.load(f)["scl"], (0, 1, 3, 8, 9, 10))).mean()
            if best is None or v > best[0]: best = (v, f)
        d = np.load(best[1]); x = (d["x"][:3].astype(np.float32) + int(d["offset"])) / 1e4
        base = (np.clip(np.stack([x[2], x[1], x[0]], -1) / np.array([.04, .07, .08]), 0, 1) ** 0.6 * 255).astype(np.uint8)
        a = base.copy(); r = zone & (sub == 1)
        a[r] = (0.5 * a[r] + 0.5 * np.array([230, 40, 40])).astype(np.uint8)
        a[pred] = (0.35 * a[pred] + 0.65 * np.array([255, 235, 0])).astype(np.uint8)
        b = base.copy(); e = binary_dilation(sg, iterations=1) & ~sg; b[e] = (255, 0, 200)
        try: fnt = ImageFont.truetype("arial.ttf", 22)
        except Exception: fnt = ImageFont.load_default()
        tiles = []
        for img, t in [(a, "red = EUSeaMap rock, yellow = model says seagrass"), (b, "reference: dive-verified seagrass (magenta)")]:
            im = Image.fromarray(img); dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, im.width, 32], fill=(0, 0, 0)); dr.text((8, 4), f"{area}: {t}", fill="white", font=fnt)
            tiles.append(np.array(im))
        Image.fromarray(np.vstack([tiles[0], np.full((10, W, 3), 255, np.uint8), tiles[1]])).save(os.path.join(mdir, f"rock_check_{area}.png"))
    json.dump(out, open(os.path.join(mdir, "rock_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
