"""Overlay labels.tif on the clearest date of a pack.
Usage: python scripts/preview_labels.py <pack> <labels_dir> <out.png>
Colours: blue deep, orange other_shallow, seagrass green=train / cyan=val / magenta=test."""
import glob, sys, numpy as np, rasterio
from PIL import Image
pack, lab, out = sys.argv[1:4]
best = None
for f in sorted(glob.glob(pack + "/*.npz")):
    s = np.load(f)["scl"]; v = (~np.isin(s, (0,1,3,8,9,10))).mean()
    if best is None or v > best[0]: best = (v, f)
d = np.load(best[1]); x = (d["x"].astype(np.float32) + int(d["offset"])) / 1e4
rgb = np.stack([x[2], x[1], x[0]], -1)
land = x[5] > 0.06
rgb = np.clip(rgb / np.array([0.04, 0.07, 0.08]), 0, 1) ** 0.6
rgb[land] = np.clip(np.stack([x[2], x[1], x[0]], -1)[land] / 0.3, 0, 1)
L = rasterio.open(lab + "/labels.tif").read(1); S = rasterio.open(lab + "/split.tif").read(1)
img = (rgb * 255).astype(np.uint8); ov = img.copy()
ov[L == 0] = (30, 60, 160); ov[L == 1] = (230, 160, 40)
col = {1: (40, 220, 60), 2: (40, 220, 220), 3: (230, 50, 200)}
for k, c in col.items(): ov[(L == 2) & (S == k)] = c
m = L != 255
img[m] = (0.45 * img[m] + 0.55 * ov[m]).astype(np.uint8)
Image.fromarray(img).save(out); print(best[1], f"{best[0]:.0%} clear")
