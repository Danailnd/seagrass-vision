import json, sys
g = json.load(open(sys.argv[1]))
def r(c): return [r(x) for x in c] if isinstance(c[0], list) else [round(c[0], 6), round(c[1], 6)]
for f in g["features"]: f["geometry"]["coordinates"] = r(f["geometry"]["coordinates"])
s = json.dumps(g, separators=(",", ":")); open(sys.argv[2], "w").write(s); print(len(s))
