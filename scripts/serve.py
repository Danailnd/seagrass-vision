"""Backend for the seagrass map app (datapack/viewer): standard library only, no extra packages.

  /                      the app (index.html) and its static files, gzip for text, no-cache for html / steps.js
  /tiles/...             our XYZ tiles; URLs carry ?<built> so they are cached for a year; a tile that does not
                         exist (no water there) is answered with a 1x1 transparent image instead of a 404
  /tiles/{raw,model}/<month>/14/x/y.webp  zoom 14 (full 10 m detail) of the Normal / Model view layers, cut on
                         first request from that month's own dates (tiles/raw/meta.json) and saved
  /base/<layer>/z/y/x.jpg  Sentinel-2 cloudless basemap (EOX) through a disk cache in datapack/base_cache/:
                         every tile is fetched from EOX once, then served locally (fast, and the demo keeps working
                         if the venue network is slow); only s2cloudless[-YYYY]_3857 layers, so not an open proxy
  /tiles/steps.js        served slim: the month list without the seagrass dots (536 KB -> ~10 KB)
  /tiles/dots/<YYYY-MM>.json  one month's dots, fetched by the app when that month is shown
  /api/health            {"ok": true, "built": ..., "months": n}
  /api/stats             seagrass hectares per month and the areas / model the tiles were built from

Usage:  python scripts/serve.py [--port 8766] [--host 127.0.0.1]
        python scripts/serve.py --demo                  # source frontend and bundled synthetic data
        python scripts/serve.py --viewer-data datapack/viewer
"""
import argparse, base64, gzip, json, os, re, threading, time, urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)                               # scripts/build_raw_tiles.py for the zoom-14 tiles
ROOT = os.path.normpath(os.path.join(HERE, "..", "datapack"))
APP = os.path.join(ROOT, "viewer")
CACHE = os.path.join(ROOT, "base_cache")
SRC = None                                             # --demo: the app's own files come from scripts/viewer/
EOX = "https://tiles.maps.eox.at/wmts/1.0.0/{layer}/default/g/{z}/{y}/{x}.jpg"
BASE_RE = re.compile(r"^/base/(s2cloudless(?:-20\d\d)?_3857)/(\d{1,2})/(\d{1,6})/(\d{1,6})\.jpg$")
TEXT = (".html", ".js", ".json", ".css", ".svg")
OPTIONAL_HEALTH = {
    "/health/sites.js", "/health/sites_extra.js", "/health/health_snapshot.js",
    "/health/pressures.js", "/health/trends.js", "/health/history.js",
}


# 1x1 transparent tiles (made once with Pillow, embedded so the server needs no packages)
BLANK = {".png": (base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="), "image/png"),
         ".webp": (base64.b64decode("UklGRkAAAABXRUJQVlA4WAoAAAAQAAAAAAAAAAAAQUxQSAIAAAAAAFZQOCAYAAAAMAEAnQEqAQABAAFAJiWkAANwAP79NmgA"), "image/webp")}
DOTS_RE = re.compile(r"^/tiles/dots/(\d{4}-\d{2})\.json$")
_steps = {"mtime": 0, "data": None, "slim": b"", "dots": {}}
_lock = threading.Lock()


Z14_RE = re.compile(r"^/tiles/(raw|model)/(\d{4}-\d{2})/14/(\d+)/(\d+)\.webp$")
_meta = {"mtime": 0, "data": None}
_grids = {}


def raw_meta():
    p = os.path.join(APP, "tiles", "raw", "meta.json")
    if not os.path.exists(p):
        return None
    m = os.path.getmtime(p)
    with _lock:
        if m != _meta["mtime"]:
            _meta.update(mtime=m, data=json.load(open(p)))
    return _meta["data"]


def render_z14(layer, month, x, y):
    """Zoom 14 (full 10 m detail) for the Normal / Model view layers, cut on demand from the month's own dates
    (tiles/raw/meta.json from scripts/build_raw_tiles.py) and saved, so each tile is made once. Nearest neighbour:
    the satellite's 10 m pixels as they are."""
    meta = raw_meta()
    mm = meta and meta["months"].get(month)
    if not mm:                                         # e.g. the demo dataset: no source images, no zoom 14
        return None
    import io, math
    import numpy as np, rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds
    from PIL import Image
    import build_raw_tiles as B
    R = 6378137.0
    size = 2 * math.pi * R / 2 ** 14
    minx, maxy = -math.pi * R + x * size, math.pi * R - y * size
    dst_tr = from_origin(minx, maxy, size / 256, size / 256)
    out = np.zeros((256, 256, 4), np.uint8)
    for name in reversed(meta["order"]):                # first-listed area is drawn last = wins overlaps
        info = mm.get(name)
        if not info:
            continue
        if name not in _grids:
            with rasterio.open(os.path.join(ROOT, f"labels_{name}", "water.tif")) as r:
                _grids[name] = (r.transform, r.crs, r.shape)
        tr, crs, (h, w) = _grids[name]
        win = from_bounds(*transform_bounds("EPSG:3857", crs, minx, maxy - size, minx + size, maxy), transform=tr)
        r0, c0 = max(0, int(win.row_off) - 2), max(0, int(win.col_off) - 2)
        r1, c1 = min(h, int(win.row_off + win.height) + 3), min(w, int(win.col_off + win.width) + 3)
        if r1 <= r0 or c1 <= c0:
            continue
        rgb, q = load_npz_cached(os.path.join(ROOT, info["npz"]))
        rs, qs = rgb[r0:r1, c0:c1], q[r0:r1, c0:c1]
        src = B.raw_rgba(rs, qs) if layer == "raw" else B.model_rgba(rs, qs, info["usable"], info["lo"], info["ref"])
        tmp = np.zeros((256, 256, 4), np.uint8)
        for c in range(4):
            reproject(src[..., c], tmp[..., c], src_transform=tr * tr.translation(c0, r0), src_crs=crs,
                      dst_transform=dst_tr, dst_crs="EPSG:3857", resampling=Resampling.nearest)
        on = tmp[..., 3] > 0
        out[on] = tmp[on]
    if not out[..., 3].any():
        return None
    b = io.BytesIO()
    Image.fromarray(out, "RGBA").save(b, "WEBP", quality=80, method=4)
    return b.getvalue()


_npz = {}


def load_npz_cached(path, keep=6):
    """Decoded red/green/blue + quality of one date; the last few kept in memory (a zoomed-in view reuses them)."""
    with _lock:
        if path in _npz:
            _npz[path] = _npz.pop(path)                 # most recently used goes last
            return _npz[path]
    import build_raw_tiles as B
    v = B.load_npz(path)
    with _lock:
        _npz[path] = v
        while len(_npz) > keep:
            _npz.pop(next(iter(_npz)))
    return v


def steps():
    """steps.js parsed once per rebuild; also split into a slim steps.js (no dots) and per-month dot lists."""
    p = os.path.join(APP, "tiles", "steps.js")
    m = os.path.getmtime(p)
    with _lock:
        if m != _steps["mtime"]:
            s = open(p, encoding="utf-8").read()
            d = json.loads(s[s.index("{"):s.rindex("}") + 1])
            dots = {mo["month"]: json.dumps(mo.get("dots", [])).encode() for mo in d["months"]}
            slim = dict(d, months=[{k: v for k, v in mo.items() if k != "dots"} for mo in d["months"]], dots_url=True)
            _steps.update(mtime=m, data=d, dots=dots, slim=("window.TILES = " + json.dumps(slim) + ";\n").encode())
    return _steps["data"]


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"                      # keep-alive: one connection for many tiles

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=APP, **kw)

    def translate_path(self, path):
        # --demo: the app's own files (index.html, health/, ...) from scripts/viewer/ when they exist there
        f = super().translate_path(path)
        if SRC and not path.split("?", 1)[0].startswith("/tiles/"):
            g = os.path.join(SRC, os.path.relpath(f, APP))
            if os.path.exists(g):
                return g
        return f

    def log_message(self, fmt, *args):                 # quiet: only errors
        if args and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)

    def send(self, body, ctype, cache, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_text(self, body, ctype, cache):
        gz = "gzip" in self.headers.get("Accept-Encoding", "") and len(body) > 1024
        if gz:
            body = gzip.compress(body, 6)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Vary", "Accept-Encoding")
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        try:
            if path.startswith("/api/"):
                return self.api(path)
            m = BASE_RE.match(path)
            if m:
                return self.base(*m.groups())
            if path.startswith("/tiles/") and path.endswith((".png", ".webp")):
                f = self.translate_path(path)
                m = Z14_RE.match(path)
                if m and not os.path.isfile(f):          # zoom 14: made on first request, then served from disk
                    body = render_z14(m.group(1), m.group(2), int(m.group(3)), int(m.group(4)))
                    if body:
                        os.makedirs(os.path.dirname(f), exist_ok=True)
                        tmp = f"{f}.{threading.get_ident()}.tmp"
                        open(tmp, "wb").write(body)
                        os.replace(tmp, f)
                if not os.path.isfile(f):
                    body, ctype = BLANK[os.path.splitext(path)[1]]
                    return self.send(body, ctype, "public, max-age=31536000, immutable")
                return self.send(open(f, "rb").read(), BLANK[os.path.splitext(path)[1]][1],
                                 "public, max-age=31536000, immutable")
            m = DOTS_RE.match(path)
            if m:                                      # one month's seagrass dots (URL carries ?<built>)
                steps()
                body = _steps["dots"].get(m.group(1))
                if body is None:
                    return self.send(b"[]", "application/json", "no-store", 404)
                return self.send_text(body, "application/json", "public, max-age=31536000, immutable")
            if path == "/tiles/steps.js":              # slim: months without dots, the app fetches dots per month
                steps()
                return self.send_text(_steps["slim"], "text/javascript; charset=utf-8", "no-cache")
            if path.endswith("/"):
                path += "index.html"
            f = self.translate_path(path)
            if path.endswith(TEXT) and os.path.isfile(f):
                ctype = self.guess_type(f) + ("; charset=utf-8" if path.endswith((".html", ".js")) else "")
                return self.send_text(open(f, "rb").read(), ctype, "no-cache")   # revalidate: a rebuild shows at once
            if SRC and path in OPTIONAL_HEALTH:
                return self.send(b"", "text/javascript; charset=utf-8", "no-cache")
            return super().do_GET()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def api(self, path):
        t = steps()
        if path == "/api/health":
            out = dict(ok=True, built=t.get("built"), months=len(t["months"]))
        elif path == "/api/stats":
            out = dict(built=t.get("built"), areas=t.get("areas"), model=t.get("sg_src"), max_depth=t.get("max_depth"),
                       months=[dict(month=m["month"], seagrass_ha=m["seagrass_ha"], patches=len(m.get("dots", [])))
                               for m in t["months"]])
        else:
            return self.send(b'{"error": "unknown endpoint"}', "application/json", "no-store", 404)
        self.send(json.dumps(out).encode(), "application/json", "no-cache")

    def base(self, layer, z, y, x):
        f = os.path.join(CACHE, layer, z, y, x + ".jpg")
        if not os.path.isfile(f):
            try:
                req = urllib.request.Request(EOX.format(layer=layer, z=z, y=y, x=x), headers={"User-Agent": "seagrass-map"})
                body = urllib.request.urlopen(req, timeout=15).read()
            except Exception:
                return self.send(b"", "image/jpeg", "no-store", 502)
            os.makedirs(os.path.dirname(f), exist_ok=True)
            tmp = f"{f}.{threading.get_ident()}.tmp"
            open(tmp, "wb").write(body)
            os.replace(tmp, f)
        self.send(open(f, "rb").read(), "image/jpeg", "public, max-age=2592000")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", action="append", help="address to listen on (repeatable); default 127.0.0.1")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="serve the bundled synthetic data")
    mode.add_argument("--viewer-data", help="serve a locally generated viewer data directory with the source frontend")
    a = ap.parse_args()
    if a.demo or a.viewer_data:
        global APP, CACHE, SRC
        demo = os.path.normpath(os.path.join(HERE, "..", "demo_data"))
        APP = os.path.abspath(a.viewer_data) if a.viewer_data else os.path.join(demo, "viewer")
        CACHE = os.path.join(os.path.dirname(APP), "base_cache")
        SRC = os.path.join(HERE, "viewer")
        if not os.path.isfile(os.path.join(APP, "tiles", "steps.js")):
            raise SystemExit(f"missing {APP}/tiles/steps.js; see docs/reproduction.md")
    servers = []
    for h in a.host or ["127.0.0.1"]:
        s = ThreadingHTTPServer((h, a.port), Handler)
        s.daemon_threads = True
        servers.append(s)
        print(f"serving {APP} on http://{h}:{a.port}/", flush=True)
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
