"""Draw the official meadow outlines (Berov = yellow, EMODnet BG004003 = green) on a fetch_s2.py preview.

Usage: .venv/Scripts/python scripts/overlay_groundtruth.py data/raw/s2/sozopol_2025-09-20.tif
Output: <same name>_overlay.png
"""
import json, sys, warnings
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
LAYERS = [("data/processed/zostera_bulgaria.geojson", (255, 212, 0)),
          ("data/processed/emodnet_bg004003.geojson", (57, 255, 20))]

tif = sys.argv[1]
with rasterio.open(tif) as src:
    transform, h, w = src.transform, src.height, src.width
with rasterio.open(tif.replace(".tif", "_preview.png")) as p:
    img = p.read()

for path, color in LAYERS:
    feats = json.load(open(path, encoding="utf-8"))["features"]
    lines = [shape(f["geometry"]).boundary.buffer(transform.a * 0.8) for f in feats]
    mask = rasterize(lines, out_shape=(h, w), transform=transform).astype(bool)
    for c in range(3):
        img[c][mask] = color[c]
    print(f"{path}: {len(feats)} polygons, {mask.sum()} outline px in view")

out = tif.replace(".tif", "_overlay.png")
with rasterio.open(out, "w", driver="PNG", width=w, height=h, count=3, dtype="uint8") as dst:
    dst.write(img)
print("saved", out)
