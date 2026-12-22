"""Stream a zipped shapefile, keep records whose bbox hits the Black Sea, write GeoJSON (WGS84)."""
import zipfile, struct, sys, json
from pyproj import CRS, Transformer
zp, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
z = zipfile.ZipFile(zp)
prj = z.read(base + ".prj").decode()
crs = CRS.from_wkt(prj); print("CRS:", crs.to_epsg() or crs.name)
tr = Transformer.from_crs(crs, 4326, always_xy=True)
fwd = Transformer.from_crs(4326, crs, always_xy=True)
xs, ys = fwd.transform([27.0, 42.0, 27.0, 42.0], [40.5, 40.5, 47.5, 47.5])
BB = (min(xs), min(ys), max(xs), max(ys))
keep = {}
with z.open(base + ".shp") as f:
    f.read(100); i = 0
    while True:
        h = f.read(8)
        if len(h) < 8: break
        n = struct.unpack(">i", h[4:8])[0] * 2
        c = f.read(n)
        st = struct.unpack("<i", c[:4])[0]
        if st == 1:  # point
            x, y = struct.unpack("<2d", c[4:20]); bb = (x, y, x, y)
        elif st in (3, 5, 13, 15, 23, 25):
            bb = struct.unpack("<4d", c[4:36])
        else:
            bb = None
        if bb and not (bb[2] < BB[0] or bb[0] > BB[2] or bb[3] < BB[1] or bb[1] > BB[3]):
            keep[i] = c
        i += 1
print("records", i, "in Black Sea bbox", len(keep))
with z.open(base + ".dbf") as f:
    hdr = f.read(32); nrec, hlen, rlen = struct.unpack("<IHH", hdr[4:12])
    fields = []; rest = f.read(hlen - 32)
    for k in range(0, len(rest) - 1, 32):
        if rest[k] == 0x0D: break
        fields.append((rest[k:k+11].split(b"\0")[0].decode(), rest[k+16]))
    attrs = {}
    for r in range(nrec):
        rec = f.read(rlen)
        if r in keep:
            vals, p = {}, 1
            for name, ln in fields:
                vals[name] = rec[p:p+ln].decode("utf-8", "replace").strip(); p += ln
            attrs[r] = vals
feats = []
for r, c in keep.items():
    st = struct.unpack("<i", c[:4])[0]
    if st == 1:
        x, y = struct.unpack("<2d", c[4:20]); lo, la = tr.transform(x, y)
        g = {"type": "Point", "coordinates": [lo, la]}
    else:
        nparts, npts = struct.unpack("<2i", c[36:44])
        parts = list(struct.unpack(f"<{nparts}i", c[44:44+4*nparts])) + [npts]
        o = 44 + 4 * nparts
        pts = struct.unpack(f"<{2*npts}d", c[o:o+16*npts])
        X, Y = tr.transform(pts[0::2], pts[1::2])
        rings = [[[X[k], Y[k]] for k in range(parts[j], parts[j+1])] for j in range(nparts)]
        g = {"type": "MultiPolygon" if nparts > 1 else "Polygon",
             "coordinates": [[ring] for ring in rings] if nparts > 1 else rings}
        # note: multi-part rings kept as separate polygons (holes not resolved); fine for inspection
    feats.append({"type": "Feature", "geometry": g, "properties": attrs.get(r, {})})
json.dump({"type": "FeatureCollection", "features": feats}, open(out, "w"))
print("fields", [n for n, _ in fields])
