"""Convert the SEANOE Zostera shapefile (WGS84 polygons) to GeoJSON without extra dependencies."""
import struct, json, sys
base = sys.argv[1]; out = sys.argv[2]
shp = open(base + ".shp", "rb").read(); dbf = open(base + ".dbf", "rb").read()
n = struct.unpack("<I", dbf[4:8])[0]; hl, rl = struct.unpack("<HH", dbf[8:12])
fields = []; i = 32
while dbf[i] != 0x0D:
    fields.append((dbf[i:i+11].split(b"\0")[0].decode(), dbf[i+16])); i += 32
def rec(r):
    o = hl + r*rl + 1; row = {}
    for nm, ln in fields:
        v = dbf[o:o+ln].decode("utf-8", "replace").strip(); o += ln
        try: v = float(v) if nm in ("area_ha", "depthlimit") else v
        except ValueError: pass
        row[nm] = v
    return row
feats = []; pos = 100; r = 0
while pos < len(shp):
    clen = struct.unpack(">i", shp[pos+4:pos+8])[0]*2; c = shp[pos+8:pos+8+clen]; pos += 8 + clen
    if struct.unpack("<i", c[:4])[0] != 5: r += 1; continue
    np_, npt = struct.unpack("<ii", c[36:44]); parts = list(struct.unpack(f"<{np_}i", c[44:44+4*np_])) + [npt]
    pts = [struct.unpack("<2d", c[44+4*np_+16*k:44+4*np_+16*k+16]) for k in range(npt)]
    rings = [[list(p) for p in pts[parts[k]:parts[k+1]]] for k in range(np_)]
    feats.append({"type": "Feature", "properties": rec(r), "geometry": {"type": "MultiPolygon" if np_ > 1 else "Polygon", "coordinates": [[rg] for rg in rings] if np_ > 1 else rings}})
    r += 1
json.dump({"type": "FeatureCollection", "features": feats}, open(out, "w"), indent=1)
print(len(feats), "features ->", out)
