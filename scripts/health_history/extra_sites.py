"""Extra health sites so every meadow in the app has one within 4 km (the health engine's 'nearest site' radius).

The colleague's 55 sites (scripts/viewer/health/sites.js) cover Burgas-Tsarevo; the meadow map covers the whole coast.
Every meadow blob of every window (datapack/viewer/tiles/objects/*.json) with no site within MAX_KM gets one, biggest
meadows first, at the blob's label point; the next blobs then count that new site too. Name = the blob's name,
depth = the deepest EMODnet DTM cell touching the blob (the meadow's depth limit, as the colleague's sites), 1-15 m.

Usage:  python scripts/health_history/extra_sites.py          (run in the repository root)
Output: scripts/viewer/health/sites_extra.js   (appends to window.HEALTH_SITES; load it right after sites.js)
"""
import glob, json, math, os
import rasterio
from rasterio.mask import mask
from shapely.geometry import shape, mapping

MAX_KM = 4.0
DTM = os.path.join("data", "raw", "emodnet_bathymetry", "bg_coast_full_dtm_mean.tif")
HERE = os.path.dirname(os.path.abspath(__file__))
SITES = os.path.join(HERE, "..", "viewer", "health", "sites.js")
OUT = os.path.join(HERE, "..", "viewer", "health", "sites_extra.js")


def km(a, b):
    dy = (a[0] - b[0]) * 111.2
    dx = (a[1] - b[1]) * 111.2 * math.cos(math.radians(a[0]))
    return math.hypot(dx, dy)


def main():
    s = open(SITES, encoding="utf-8").read()
    sites = json.loads(s[s.index("["):s.rindex("]") + 1])
    pts = [(x["lat"], x["lon"]) for x in sites]
    blobs = []
    for f in glob.glob(os.path.join("datapack", "viewer", "tiles", "objects", "2*.json")):
        for ft in json.load(open(f))["features"]:
            blobs.append(ft)
    blobs.sort(key=lambda ft: -ft["properties"]["ha"])
    dtm = rasterio.open(DTM)
    extra = []
    for ft in blobs:
        p = ft["properties"]
        lab = tuple(p["label"])
        if any(km(lab, q) <= MAX_KM for q in pts):
            continue
        try:
            a, _ = mask(dtm, [mapping(shape(ft["geometry"]))], crop=True, all_touched=True, filled=False)
            v = a.compressed()
            deep = float(v.min()) if v.size else None
        except ValueError:
            deep = None
        depth = int(round(min(15, max(1, -deep)))) if deep is not None and deep < 0 else 5
        sid = f"x_{len(extra) + 1}"
        extra.append(dict(id=sid, name=p["name"], kind="candidate", verified=False, lat=lab[0], lon=lab[1],
                          depth=depth, area=p["ha"], mtype="model"))
        pts.append(lab)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("// Extra health sites (scripts/health_history/extra_sites.py): one per meadow area with no site within 4 km\n")
        f.write("window.HEALTH_SITES = (window.HEALTH_SITES || []).concat(" + json.dumps(extra, ensure_ascii=False) + ");\n")
    print(f"{len(extra)} extra sites -> {OUT}")
    for x in extra:
        print(f"  {x['id']} {x['name']} {x['lat']:.4f},{x['lon']:.4f} depth {x['depth']} m, {x['area']} ha")


if __name__ == "__main__":
    main()
