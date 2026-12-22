"""Sanity check of the official model outside Bulgaria (Tendra Bay, Odesa Bay; scripts/queue_odesa.sh).

There are no real labels there, only a coarse UNEP-WCMC Zostera outline (labels_<area>/outline.tif). The check:
in shallow water (0..-7 m), does the model put seagrass mostly INSIDE the outline and little outside it?
Usage:  python scripts/ext_eval.py [--run w365_temporalF3b_all_d7] [--areas tendra odesa]
Output: datapack/ext_eval.json, datapack/ext_<area>.png (true colour, model raw vs prior, outline in magenta)
"""
import argparse, json, os, sys
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet_train import rd, ROOT  # noqa: E402
from error_gallery import mean_prob, rgb  # noqa: E402

YEARS = ("2023", "2024", "2025")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="w365_temporalF3b_all_d7")
    ap.add_argument("--areas", nargs="+", default=["tendra", "odesa"])
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = {}
    for area in a.areas:
        if mean_prob(a.run + "_prior", area, YEARS) is None:
            print(f"{area}: no maps yet, skipped"); continue
        water = rd(area, "water.tif").astype(bool)
        depth = rd(area, "depth.tif")
        shallow = water & np.isfinite(depth) & (depth <= 0) & (depth >= -7)
        inside = rd(area, "outline.tif") > 0
        res[area] = dict(shallow_ha=round(shallow.sum() * 0.01), shallow_inside_ha=round((shallow & inside).sum() * 0.01))
        maps = {}
        for post, run in (("raw", a.run), ("prior", a.run + "_prior")):
            m = mean_prob(run, area, YEARS)
            maps[post] = m
            sg = (m >= 0.5) & water
            r = dict(seagrass_ha=round(sg.sum() * 0.01),
                     inside_ha=round((sg & inside).sum() * 0.01), outside_ha=round((sg & ~inside).sum() * 0.01))
            si, so = (shallow & inside).sum(), (shallow & ~inside).sum()
            r["share_of_shallow_inside"] = round(float((sg & shallow & inside).sum() / si), 3) if si else None
            r["share_of_shallow_outside"] = round(float((sg & shallow & ~inside).sum() / so), 3) if so else None
            res[area][post] = r
        img = rgb(area, YEARS)
        edge = inside & ~ndimage.binary_erosion(inside, iterations=3)
        fig, ax = plt.subplots(1, 3, figsize=(21, 8))
        ax[0].imshow(img if img is not None else np.zeros(water.shape)); ax[0].set_title(f"{area}: true colour 2023-2025")
        for k, post in ((1, "raw"), (2, "prior")):
            ax[k].imshow(img if img is not None else np.zeros(water.shape))
            ov = np.zeros(water.shape + (4,))
            ov[(maps[post] >= 0.5) & water] = (0.1, 0.9, 0.2, 0.6)
            ov[edge] = (1, 0.1, 0.8, 1)
            ax[k].imshow(ov)
            r = res[area][post]
            ax[k].set_title(f"model {post}: seagrass {r['seagrass_ha']} ha (inside outline {r['inside_ha']}, outside {r['outside_ha']})")
        for x in ax:
            x.axis("off")
        fig.text(0.5, 0.02, "green = seagrass (p>=0.5, mean 2023-2025)   magenta = UNEP-WCMC Zostera outline (coarse)", ha="center")
        plt.tight_layout(rect=(0, 0.04, 1, 1))
        p = os.path.join(ROOT, f"ext_{area}.png"); plt.savefig(p, dpi=100); print("wrote", p)
        print(area, json.dumps(res[area]), flush=True)
    json.dump(res, open(os.path.join(ROOT, "ext_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
