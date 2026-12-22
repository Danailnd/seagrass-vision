"""'Rocks' layer of the app: seabed rock from the official EU habitat map (EUSeaMap 2025, EMODnet Seabed Habitats,
substrate "Rock or other hard substrata"). Only where we downloaded it: the Burgas, Nesebar and Sozopol boxes.
A fixed map (no dates), modelled and coarse (~100 m), not ground truth. Licence CC BY 4.0.

Usage:  python scripts/build_rock_layer.py
Input:  data/raw/euseamap/<area>.geojson   (lon/lat)
Output: datapack/viewer/rocks.js   window.ROCKS = GeoJSON (rock polygons, merged and simplified)
"""
import json, os
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
AREAS = ["burgas", "nesebar", "sozopol"]
ROCK = "Rock or other hard substrata"
OUT = os.path.join(ROOT, "datapack", "viewer", "rocks.js")


def rnd(c):
    return [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 5), round(c[1], 5)]


def main():
    geoms = []
    for a in AREAS:
        feats = json.load(open(os.path.join(ROOT, "data", "raw", "euseamap", f"{a}.geojson"), encoding="utf-8"))["features"]
        geoms += [shape(f["geometry"]).buffer(0) for f in feats if f["properties"]["substrate"] == ROCK]
    rock = unary_union(geoms).simplify(0.0002, preserve_topology=True)       # ~20 m, the map's own cells are ~100 m
    g = mapping(rock)
    g = dict(type=g["type"], coordinates=rnd(g["coordinates"]))
    fc = dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(source="EUSeaMap 2025"), geometry=g)])
    with open(OUT, "w") as f:
        f.write("window.ROCKS = " + json.dumps(fc, separators=(",", ":")) + ";\n")
    print(f"{len(geoms)} rock polygons -> {OUT} ({os.path.getsize(OUT) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
