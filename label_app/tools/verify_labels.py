r"""Check exported manual labels: rasterise review geojson with rasterio onto labels.tif
and compare with the npz grid and with the raw jsonl pixels. Prints what the labels/prob grids say under them.
    python label_app/tools/verify_labels.py <area> [labels_dir]"""
import sys, os, json
from pathlib import Path
import numpy as np, rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
area = sys.argv[1]
L = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "labels")
D = str(Path(__file__).resolve().parents[2] / "datapack")
codes = {"sand": 1, "seagrass": 2, "rock": 3, "not_seagrass": 4, "unsure": 5}
with rasterio.open(os.path.join(D, f"labels_{area}", "labels.tif")) as s:
    lab, tr, crs, shape = s.read(1), s.transform, s.crs, s.shape
cls = rasterio.open(os.path.join(D, "best_map", f"{area}_class.tif")).read(1)
z = np.load(os.path.join(L, f"manual_{area}.npz"))
grid = z["labels"]
assert grid.shape == shape and np.allclose(z["transform"], list(tr)[:6]), "grid mismatch"
gj = json.load(open(os.path.join(L, f"manual_{area}.geojson")))
ras = np.zeros(shape, np.uint8)
for f in gj["features"]:
    g = transform_geom("EPSG:4326", crs, f["geometry"])
    m = rasterize([(g, 1)], out_shape=shape, transform=tr, dtype="uint8").astype(bool)
    ras[m] = codes[f["properties"]["class"]]
raw = np.zeros(shape, np.uint8)
for line in open(os.path.join(L, f"{area}.jsonl")):
    r = json.loads(line)
    for rr, cc in r["pixels"]:
        raw[rr, cc] = codes[r["class"]]
print("npz vs raw jsonl pixels: mismatches", int((grid != raw).sum()), "of", int((raw > 0).sum()))
print("geojson rasterised vs npz: mismatches", int((ras != grid).sum()), "of", int((grid > 0).sum()))
for k, v in codes.items():
    m = grid == v
    if m.any():
        print(f"  {k:12s} n={int(m.sum()):4d} labels.tif values {dict(zip(*map(lambda a: a.tolist(), np.unique(lab[m], return_counts=True))))}"
              f" best_map class==2: {int((cls[m] == 2).sum())}")
