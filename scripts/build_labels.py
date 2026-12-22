"""Build label / meadow / split / depth layers on the exact grid of each area's data pack(s).

Usage:  python scripts/build_labels.py                 # every area in scripts/areas.py that has a pack in datapack/
        python scripts/build_labels.py sozopol burgas  # only these areas
Packs:  datapack/<area>_*/ (e.g. sozopol_2017_2020, sozopol_2023_2025); all packs of an area must share one grid.
Output: datapack/labels_<area>/
  labels.tif      uint8   0 deep, 1 other_shallow, 2 seagrass, 255 unknown (ignore)
  meadow_id.tif   uint8   meadow id (see meadows.json, unique along the whole coast), 0 = none; seagrass AND its ring
  split.tif       uint8   1 train, 2 val, 3 test, 0 none   (whole area = one split, see areas.py)
  depth.tif       float32 EMODnet depth (m, negative = below sea level), bilinear to 10 m
  water.tif       uint8   1 = water in > 50 % of clear dates (SCL class 6)
  labels_all.geojson / labels_train.geojson   polygons with a `class` field and a UTM `crs` member,
                  for jepa_cls  sat/train.py --labels <file> --label_field class
  meadows.json    meadows, source polygons, split, pixel counts
and datapack/labels_summary.json (all areas).

Label rules (keep them honest; see docs/datapack.md):
  seagrass       inside a dive-verified polygon (Berov groundtrth == yes, or any EMODnet BG004003 polygon)
  other_shallow  water, depth 0..-10 m, 50-250 m outside a dive-verified meadow, not inside ANY polygon
                 (divers mapped the meadow edge, so the nearby seabed is known non-seagrass: sand or rock)
  deep           water deeper than 15 m (seagrass limit along this coast is about 9 m)
  unknown        everything else, incl. satellite-only polygons (Kavaci, ...) to avoid training on
                 another satellite classification, the -10..-15 m band, and pixels owned by an earlier area
"""
import glob, json, os, sys
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize, shapes
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as stransform, unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS, DEPTH  # noqa: E402

BEROV = "data/processed/zostera_bulgaria.geojson"
EMOD = "data/processed/emodnet_bg004003.geojson"
CLASSES = ["deep", "other_shallow", "seagrass"]          # = sorted(); jepa_cls rasterize_polygons sorts names too
ROOT = "datapack"
SPLITS = {1: "train", 2: "val", 3: "test"}


def read_meta(root):
    m = dict(l.strip().split("=", 1) for l in open(os.path.join(root, "meta.txt")) if "=" in l)
    return int(m["epsg"]), [float(v) for v in m["bounds_utm"].split(",")]


def build_area(area, packs, owned_before, meadow_ids):
    epsg, (x0, y0, x1, y1) = read_meta(packs[0])
    for p in packs[1:]:
        assert read_meta(p) == (epsg, [x0, y0, x1, y1]), f"{p} is on a different grid"
    W, H = int(round((x1 - x0) / 10)), int(round((y1 - y0) / 10))
    T = from_bounds(x0, y0, x1, y1, W, H)
    od = os.path.join(ROOT, f"labels_{area}")
    os.makedirs(od, exist_ok=True)
    tr = Transformer.from_crs(4326, epsg, always_xy=True).transform
    split_code = AREAS[area]["split"]

    # ---- water: SCL == 6 in more than half of the clear observations, across all packs
    wat = np.zeros((H, W), np.int32); obs = np.zeros((H, W), np.int32)
    files = sorted(f for p in packs for f in glob.glob(os.path.join(p, "*.npz")))
    for f in files:
        scl = np.load(f)["scl"]
        wat += (scl == 6); obs += ~np.isin(scl, (0, 1, 3, 8, 9, 10))
    water = wat > 0.5 * np.maximum(obs, 1)

    # ---- depth to the 10 m grid
    depth = np.full((H, W), np.nan, np.float32)
    with rasterio.open(DEPTH) as src:
        reproject(rasterio.band(src, 1), depth, dst_transform=T, dst_crs=f"EPSG:{epsg}", resampling=Resampling.bilinear)

    # ---- pixels already owned by an area listed earlier in areas.py
    owned = np.zeros((H, W), bool)
    if owned_before:
        owned = rasterize([(stransform(tr, box(*b)), 1) for b in owned_before], (H, W), transform=T,
                          dtype="uint8").astype(bool)

    # ---- meadows: Berov polygons; EMODnet polygons join the Berov meadow they touch
    frame = box(x0, y0, x1, y1)
    berov = [(f["properties"], stransform(tr, shape(f["geometry"]))) for f in json.load(open(BEROV, encoding="utf-8"))["features"]]
    emod = [stransform(tr, shape(f["geometry"])) for f in json.load(open(EMOD, encoding="utf-8"))["features"]]
    groups = [dict(name=p["NAME"], verified=p["groundtrth"] == "yes", geoms=[g], sources=["berov"])
              for p, g in berov if g.intersects(frame)]
    for g in emod:
        if not g.intersects(frame):
            continue
        tgt = min(groups, key=lambda m: unary_union(m["geoms"]).distance(g)) if groups else None
        if tgt and unary_union(tgt["geoms"]).distance(g) < 300:
            tgt["geoms"].append(g); tgt["verified"] = True
            if "emodnet" not in tgt["sources"]: tgt["sources"].append("emodnet")
        else:
            groups.append(dict(name=f"emodnet_{area}_{len(groups)}", verified=True, geoms=[g], sources=["emodnet"]))

    any_poly = rasterize([(unary_union(m["geoms"]), 1) for m in groups], (H, W), transform=T, dtype="uint8").astype(bool) \
        if groups else np.zeros((H, W), bool)
    labels = np.full((H, W), 255, np.uint8)
    meadow = np.zeros((H, W), np.uint8)
    for m in groups:
        m["id"] = meadow_ids.setdefault(m["name"], len(meadow_ids) + 1)
        if not m["verified"]:
            continue
        u = unary_union(m["geoms"])
        ring = u.buffer(250).difference(u.buffer(50))
        in_m = rasterize([(u, 1)], (H, W), transform=T, dtype="uint8").astype(bool) & water & ~owned
        in_r = rasterize([(ring, 1)], (H, W), transform=T, dtype="uint8").astype(bool)
        in_r &= water & ~any_poly & (depth <= 0) & (depth >= -10) & ~owned
        labels[in_m] = 2
        labels[in_r & (labels == 255)] = 1
        meadow[in_m | in_r] = m["id"]
    labels[water & (depth < -15) & (labels == 255) & ~owned] = 0
    split = np.where(labels != 255, split_code, 0).astype(np.uint8)

    # ---- write rasters
    prof = dict(driver="GTiff", width=W, height=H, count=1, crs=f"EPSG:{epsg}", transform=T, compress="deflate")
    for name, arr in [("labels", labels), ("meadow_id", meadow), ("split", split), ("water", water.astype(np.uint8))]:
        with rasterio.open(os.path.join(od, name + ".tif"), "w", dtype="uint8", nodata=None, **prof) as d:
            d.write(arr, 1)
    with rasterio.open(os.path.join(od, "depth.tif"), "w", dtype="float32", nodata=np.nan, **prof) as d:
        d.write(depth, 1)

    # ---- polygons for jepa_cls train.py (class field, UTM crs member)
    def to_geojson(mask_split, path):
        feats = []
        for cid, cname in enumerate(CLASSES):
            mm = (labels == cid) & mask_split
            for geom, v in shapes(mm.astype(np.uint8), mask=mm, transform=T):
                feats.append(dict(type="Feature", properties={"class": cname}, geometry=geom))
        json.dump(dict(type="FeatureCollection", crs={"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}},
                       features=feats), open(os.path.join(od, path), "w"))
        return len(feats)
    to_geojson(np.ones((H, W), bool), "labels_all.geojson")
    to_geojson(split == 1, "labels_train.geojson")

    # ---- summary
    sp = SPLITS.get(split_code, "none")                 # 0 = whole-coast box, not used for training
    info = dict(area=area, packs=[os.path.basename(p) for p in packs], split=sp,
                grid=dict(epsg=epsg, bounds_utm=[x0, y0, x1, y1], res=10, H=H, W=W), classes=CLASSES,
                split_codes={str(k): v for k, v in SPLITS.items()}, dates_used_for_water=len(files), meadows=[])
    print(f"\n== {area} ({sp}): {len(files)} dates, water {water.mean():.0%} of box, {owned.mean():.0%} owned by earlier areas")
    for m in groups:
        sg = int(((meadow == m["id"]) & (labels == 2)).sum()); rg = int(((meadow == m["id"]) & (labels == 1)).sum())
        print(f"  {m['id']:>3} {m['name']:16} verified={str(m['verified']):5} seagrass {sg:>6} px  ring {rg:>6} px  {'+'.join(m['sources'])}")
        info["meadows"].append(dict(id=m["id"], name=m["name"], verified=m["verified"], split=sp if m["verified"] else "-",
                                    seagrass_px=sg, ring_px=rg, sources=m["sources"]))
    info["pixels"] = {c: {s: int(((labels == cid) & (split == k)).sum()) for k, s in SPLITS.items()} for cid, c in enumerate(CLASSES)}
    print("  " + ", ".join(f"{c} {int((labels == cid).sum())}" for cid, c in enumerate(CLASSES)))
    json.dump(info, open(os.path.join(od, "meadows.json"), "w"), indent=1)
    return info


def main():
    want = sys.argv[1:] or list(AREAS)
    owned_before, meadow_ids, summary = [], {}, {}
    for area in AREAS:                                   # always walk in areas.py order (ownership + stable ids)
        packs = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(ROOT, f"{area}_*", "meta.txt")))
        if area in want and packs:
            summary[area] = build_area(area, packs, owned_before, meadow_ids)
        elif area in want:
            print(f"\n== {area}: no pack in {ROOT}/ yet, skipped")
        owned_before.append(AREAS[area]["bbox"])
    tot = {c: {s: 0 for s in SPLITS.values()} for c in CLASSES}
    for info in summary.values():
        for c in CLASSES:
            for s in SPLITS.values():
                tot[c][s] += info["pixels"][c][s]
    print("\nall areas:")
    for c in CLASSES:
        print(f"  {c:14} {tot[c]}")
    if set(summary) == {a for a in AREAS if glob.glob(os.path.join(ROOT, f"{a}_*", "meta.txt"))}:
        json.dump(dict(areas={a: dict(split=i["split"], packs=i["packs"], meadows=i["meadows"], pixels=i["pixels"])
                              for a, i in summary.items()}, total_pixels=tot),
                  open(os.path.join(ROOT, "labels_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
