"""Check that a data pack loads with the teammate's jepa_cls loader (imported read-only) and that labels line up.

python scripts\\verify_datapack.py datapack\\sozopol_2017_2020 datapack\\labels_sozopol
"""
import sys, os
import numpy as np
import torch
import rasterio

# Teammate's Sat-JEPA code: vendored copy in third_party/jepa_cls, or set JEPA_CLS_DIR to a live checkout.
_JEPA = os.environ.get("JEPA_CLS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "jepa_cls")
sys.path.insert(0, os.path.join(_JEPA, "sat"))
from data import S2Series, rasterize_polygons  # noqa: E402  (teammate's code, not modified)

pack, lab_dir = sys.argv[1], sys.argv[2]
torch.cuda.reset_peak_memory_stats()
ds = S2Series(pack)
print(f"S2Series: {ds.N} dates {ds.dates[0]}..{ds.dates[-1]}, {ds.C} bands, {ds.H}x{ds.W} px, "
      f"coastal px {len(ds.coast_yx)}, mean clear {ds.valid_frac.mean():.0%}")
print(f"GPU peak while loading: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
      f"resident now: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

lab_gj, names = rasterize_polygons(os.path.join(lab_dir, "labels_all.geojson"), ds.meta, ds.H, ds.W, "class")
lab_tif = torch.tensor(rasterio.open(os.path.join(lab_dir, "labels.tif")).read(1).astype(np.int64), device=lab_gj.device)
agree = (lab_gj == lab_tif).float().mean().item()
print(f"classes via their rasterize_polygons: {names}; agreement with labels.tif: {agree:.4%}")

b = ds.sample(64, 32, 120)
print(f"sample batch OK: x1 {tuple(b['x1'].shape)}, dt range {int(b['dt'].min())}..{int(b['dt'].max())} days")
sg = lab_tif == 2
print(f"seagrass px inside their coastal band: {(sg & ds.coast).sum().item()} / {sg.sum().item()}")
print("VERIFY_OK")
