"""Fill the basemap cache (datapack/base_cache) ahead of time, through the running scripts/serve.py.

Every Sentinel-2 cloudless tile the app can show: years 2020-2024, the whole map rectangle at zoom 8-13 and the coast
boxes (scripts/coast_boxes.json) at zoom 14-15. About 50 000 tiles / 1 GB. Tiles already cached are skipped by the
server, so it can be stopped and restarted any time. Gentle on EOX: a few requests at a time.

Usage:  python scripts/warm_basemap.py [--server http://127.0.0.1:8766] [--workers 3]
"""
import argparse, json, math, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "..", "datapack", "base_cache")
RECT = (27.30, 41.95, 28.75, 43.80)                 # lon0, lat0, lon1, lat1 (same as COAST in the app)
YEARS = range(2020, 2025)


def tile(lat, lon, z):
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def tiles():
    boxes = [v["bbox"] for v in json.load(open(os.path.join(HERE, "coast_boxes.json"))).values()]
    out = set()
    for z in range(8, 16):
        for b in ([RECT] if z <= 13 else boxes):
            x0, y0 = tile(b[3], b[0], z)
            x1, y1 = tile(b[1], b[2], z)
            out |= {(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8766")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    todo = [(f"s2cloudless-{yr}_3857", z, x, y) for yr in YEARS for z, x, y in tiles()]
    todo = [t for t in todo if not os.path.exists(os.path.join(CACHE, t[0], str(t[1]), str(t[3]), f"{t[2]}.jpg"))]
    print(f"{len(todo)} tiles to fetch", flush=True)
    stats = dict(ok=0, fail=0)
    t0 = time.time()

    def get(t):
        layer, z, x, y = t
        for attempt in range(3):
            try:
                urllib.request.urlopen(f"{a.server}/base/{layer}/{z}/{y}/{x}.jpg", timeout=30).read()
                stats["ok"] += 1
                return
            except Exception:
                time.sleep(2 + 3 * attempt)
        stats["fail"] += 1

    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(get, todo), 1):
            if i % 1000 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  ok {stats['ok']}  failed {stats['fail']}  ({time.time() - t0:.0f}s)", flush=True)
    print("WARM_DONE", flush=True)


if __name__ == "__main__":
    main()
