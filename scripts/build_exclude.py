"""No-go areas: water that must never be trained on or mapped (lakes, ports, marinas, hand-drawn zones).

Usage:  python scripts/build_exclude.py [sozopol nesebar burgas]
Output: datapack/labels_<area>/exclude.tif  uint8 1 = excluded water (and why: 1 lake, 2 port/marina, 3 manual)
        datapack/labels_<area>/water.tif    REWRITTEN as water AND NOT excluded (original kept once as water_orig.tif),
        so every script that builds its zone from water.tif (training, prediction, scores, objects, demo) skips them.
Rules:
  lake    water bodies not connected to the open sea: after cutting channels narrower than ~60 m (binary opening),
          water that cannot reach EMODnet depth < -10 m, >= 5 ha; plus OSM natural=water / salt_pond polygons (+20 m)
          (Atanasovsko, Pomorie, Varna lake: joined to the sea by a canal, so the mask alone cannot separate them)
  port    water inside / within 30 m of OpenStreetMap landuse=port|harbour, harbour=*, leisure=marina,
          industrial=port polygons (Overpass API, cached in data/raw/osm/ports_<area>.geojson)
  manual  polygons in review/exclude_<area>.geojson (WGS84, any properties), e.g. drawn on geojson.io
"""
import json, os, sys, urllib.parse, urllib.request
import numpy as np
import rasterio
from rasterio.features import rasterize
from pyproj import Transformer
from shapely.geometry import shape, Polygon, mapping
from shapely.ops import transform as stransform
from scipy import ndimage

ROOT = "datapack"
OVERPASS = os.environ.get("OVERPASS_URL", "https://overpass-api.de/api/interpreter")   # mirror: https://overpass.kumi.systems/api/interpreter


def osm_ports(area, bbox):
    cache = f"data/raw/osm/ports_{area}.geojson"
    if os.path.exists(cache):
        return json.load(open(cache))["features"]
    s, w, n, e = bbox[1], bbox[0], bbox[3], bbox[2]
    q = f"""[out:json][timeout:60];
(way["landuse"~"^(port|harbour)$"]({s},{w},{n},{e}); relation["landuse"~"^(port|harbour)$"]({s},{w},{n},{e});
 way["harbour"]({s},{w},{n},{e}); way["leisure"="marina"]({s},{w},{n},{e}); relation["leisure"="marina"]({s},{w},{n},{e});
 way["industrial"="port"]({s},{w},{n},{e}););
out geom;"""
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "seagrass-hackathon-research/1.0"})
    els = json.load(urllib.request.urlopen(req, timeout=90))["elements"]
    feats = []
    for el in els:
        rings = []
        if el["type"] == "way" and "geometry" in el:
            rings = [[(p["lon"], p["lat"]) for p in el["geometry"]]]
        elif el["type"] == "relation":
            rings = [[(p["lon"], p["lat"]) for p in m["geometry"]] for m in el.get("members", []) if m.get("role") == "outer" and "geometry" in m]
        for r in rings:
            if len(r) >= 4 and r[0] == r[-1]:
                feats.append(dict(type="Feature", geometry=mapping(Polygon(r)), properties=el.get("tags", {})))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(dict(type="FeatureCollection", features=feats), open(cache, "w"))
    return feats


def osm_lakes(area, bbox):
    """OSM inland water (lakes, lagoons, salt pans, reservoirs, ponds); multipolygon outer ways stitched together."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union
    cache = f"data/raw/osm/lakes_{area}.geojson"
    if os.path.exists(cache):
        return json.load(open(cache))["features"]
    s, w, n, e = bbox[1], bbox[0], bbox[3], bbox[2]
    q = f"""[out:json][timeout:90];
(way["natural"="water"]["water"!~"^(river|canal|stream|ditch|harbour|bay)$"]({s},{w},{n},{e});
 relation["natural"="water"]["water"!~"^(river|canal|stream|ditch|harbour|bay)$"]({s},{w},{n},{e});
 way["landuse"="salt_pond"]({s},{w},{n},{e}); relation["landuse"="salt_pond"]({s},{w},{n},{e}););
out geom;"""
    req = urllib.request.Request(OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
                                 headers={"User-Agent": "seagrass-hackathon-research/1.0"})
    els = json.load(urllib.request.urlopen(req, timeout=120))["elements"]
    feats = []
    for el in els:
        lines = []
        if el["type"] == "way" and "geometry" in el:
            lines = [[(p["lon"], p["lat"]) for p in el["geometry"]]]
        elif el["type"] == "relation":
            lines = [[(p["lon"], p["lat"]) for p in m["geometry"]] for m in el.get("members", [])
                     if m.get("role") == "outer" and "geometry" in m]
        polys = list(polygonize(unary_union([LineString(l) for l in lines if len(l) >= 2]))) if lines else []
        for g in polys:
            feats.append(dict(type="Feature", geometry=mapping(g), properties=el.get("tags", {})))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(dict(type="FeatureCollection", features=feats), open(cache, "w"))
    return feats


def main():
    for area in sys.argv[1:] or ["sozopol", "nesebar", "burgas"]:
        lab = os.path.join(ROOT, f"labels_{area}")
        orig = os.path.join(lab, "water_orig.tif")
        if not os.path.exists(orig):
            os.replace(os.path.join(lab, "water.tif"), orig)
        with rasterio.open(orig) as s:
            water, T, crs, prof = s.read(1).astype(bool), s.transform, s.crs, s.profile
        depth = rasterio.open(os.path.join(lab, "depth.tif")).read(1)
        H, W = water.shape
        why = np.zeros((H, W), np.uint8)
        # lakes: water that never reaches water deeper than 10 m once channels < ~60 m wide are cut
        # (lagoons such as Atanasovsko / Pomorie / Varna lake hang on the sea by a narrow canal)
        opened = ndimage.binary_opening(water, iterations=3)
        comp, n = ndimage.label(opened)
        sea = np.zeros(n + 1, bool)
        sea[np.unique(comp[opened & (depth < -10)])] = True
        sea[0] = False
        sea_px = water & ndimage.binary_dilation(sea[comp], iterations=4)
        rest, k = ndimage.label(water & ~sea_px)
        big = np.zeros(k + 1, bool)
        big[1:] = ndimage.sum(np.ones_like(rest), rest, range(1, k + 1)) >= 500          # >= 5 ha: a lake, not a sea fringe
        why[big[rest]] = 1
        # ports / marinas from OpenStreetMap
        tr = Transformer.from_crs(crs.to_epsg(), 4326, always_xy=True)
        x0, y1 = T * (0, 0); x1, y0 = T * (W, H)
        lo0, la0 = tr.transform(x0, y0); lo1, la1 = tr.transform(x1, y1)
        back = Transformer.from_crs(4326, crs.to_epsg(), always_xy=True).transform
        try:
            ports = osm_ports(area, (lo0, la0, lo1, la1))
        except Exception as e:
            print(f"  {area}: OSM ports not available ({e}); lakes and manual zones only"); ports = []
        try:                                         # OSM lakes / lagoons (the mask cannot always tell them from the sea)
            lakes = osm_lakes(area, (lo0, la0, lo1, la1))
        except Exception as e:
            print(f"  {area}: OSM lakes not available ({e})"); lakes = []
        if lakes:
            g = [stransform(back, shape(f["geometry"])).buffer(20) for f in lakes]
            m = rasterize([(x, 1) for x in g if x.is_valid and not x.is_empty], (H, W), transform=T, dtype="uint8").astype(bool)
            why[water & m & (why == 0)] = 1
        if ports:
            g = [stransform(back, shape(f["geometry"])).buffer(30) for f in ports]
            m = rasterize([(x, 1) for x in g], (H, W), transform=T, dtype="uint8").astype(bool)
            why[water & m & (why == 0)] = 2
        # manual zones
        mp = f"review/exclude_{area}.geojson"
        n_man = 0
        if os.path.exists(mp):
            g = [stransform(back, shape(f["geometry"])) for f in json.load(open(mp))["features"]]
            m = rasterize([(x, 1) for x in g], (H, W), transform=T, dtype="uint8").astype(bool)
            why[water & m & (why == 0)] = 3; n_man = len(g)
        p = prof | dict(dtype="uint8", nodata=None)
        with rasterio.open(os.path.join(lab, "exclude.tif"), "w", **p) as d:
            d.write(why, 1)
        with rasterio.open(os.path.join(lab, "water.tif"), "w", **p) as d:
            d.write((water & (why == 0)).astype(np.uint8), 1)
        zone = water & (depth >= -15) & (depth <= 0)
        print(f"{area}: excluded lakes {(why == 1).sum() * 0.01:.0f} ha, ports/marinas {(why == 2).sum() * 0.01:.0f} ha "
              f"({len(ports)} OSM polygons), manual {(why == 3).sum() * 0.01:.0f} ha ({n_man} polygons); "
              f"0..-15 m zone loses {(zone & (why > 0)).sum() * 0.01:.0f} ha", flush=True)


if __name__ == "__main__":
    main()
