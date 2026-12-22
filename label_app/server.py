"""Seagrass labelling game server (stdlib only, Python 3.8+).

    python server.py --host <vpn-ip or 127.0.0.1> --port 8770

No auth: bind only to the VPN interface or localhost.
"""
import argparse
import json
import os
import random
import threading
import time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import posixpath
from urllib.parse import urlparse, unquote

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
LABELS = os.path.join(ROOT, "labels")
STATIC = os.path.join(ROOT, "static")
CLASSES = {"sand", "seagrass", "rock", "not_seagrass", "unsure"}
TYPE_CLASS = {"sand": "sand", "seagrass": "seagrass", "rock": "rock"}
WEIGHTS = {"sand": 0.5, "candidate": 0.3, "seagrass": 0.12, "rock": 0.08}
LEASE_S = 600
VIEW_PAD = 50       # grid px of context shown (and paintable) around each task window: 1 km window -> 2 km view

lock = threading.Lock()
TASKS = {}          # id -> task
META = {}           # area -> meta
done = set()        # task ids with a submission
skipped = {}        # task id -> skip count
leases = {}         # task id -> (nickname, expiry)
scores = {}         # nickname -> points
counts = {}         # nickname -> submissions
seen_sub = set()    # submission uuids (dedupe retries)


def points_for(rec):
    return 10 + min(10, len(rec.get("pixels") or []) // 20)


def load():
    t = json.load(open(os.path.join(DATA, "tasks.json"), encoding="utf-8"))
    for task in t["tasks"]:
        TASKS[task["id"]] = task
    for a in sorted(os.listdir(DATA)):
        mp = os.path.join(DATA, a, "meta.json")
        if os.path.exists(mp):
            META[a] = json.load(open(mp, encoding="utf-8"))
    os.makedirs(LABELS, exist_ok=True)
    for fn in os.listdir(LABELS):
        path = os.path.join(LABELS, fn)
        if fn == "skips.jsonl":
            for line in open(path, encoding="utf-8"):
                try:
                    r = json.loads(line)
                    skipped[r["task_id"]] = skipped.get(r["task_id"], 0) + 1
                except Exception:
                    pass
        elif fn.endswith(".jsonl"):
            for line in open(path, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                done.add(r["task_id"])
                seen_sub.add(r.get("submission_id"))
                n = r.get("nickname", "?")
                scores[n] = scores.get(n, 0) + points_for(r)
                counts[n] = counts.get(n, 0) + 1


def append(path, rec):
    line = json.dumps(rec, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def view_of(t):
    """Task window padded by VIEW_PAD, clipped to the grid; WGS84 bounds extrapolated linearly (< 1 px error)."""
    m = META[t["area"]]
    r0, c0, h, w = t["window"]
    R0, C0 = max(0, r0 - VIEW_PAD), max(0, c0 - VIEW_PAD)
    R1, C1 = min(m["height"], r0 + h + VIEW_PAD), min(m["width"], c0 + w + VIEW_PAD)
    (s, wl), (n, e) = t["bounds"]
    dlat, dlon = (n - s) / h, (e - wl) / w
    vb = [[n - (R1 - r0) * dlat, wl + (C0 - c0) * dlon], [n - (R0 - r0) * dlat, wl + (C1 - c0) * dlon]]
    return [R0, C0, R1 - R0, C1 - C0], vb


def public_task(t):
    out = {k: v for k, v in t.items() if k != "priority"}
    out["view"], out["view_bounds"] = view_of(t)
    out["meta"] = {k: META[t["area"]][k] for k in ("height", "width", "bounds_wgs84")}
    return out


def pick_next(nick, exclude):
    now = time.time()
    for k in [k for k, (_, exp) in leases.items() if exp < now]:
        del leases[k]

    def free(t):
        if t["id"] in done or t["id"] in exclude:
            return False
        lease = leases.get(t["id"])
        return lease is None or lease[0] == nick

    pool = [t for t in TASKS.values() if free(t)]
    if not pool:
        return None
    fresh = [t for t in pool if not skipped.get(t["id"])]
    pool = fresh or sorted(pool, key=lambda t: skipped.get(t["id"], 0))[:20]
    by_type = {}
    for t in pool:
        by_type.setdefault(t["type"], []).append(t)
    types = list(by_type)
    typ = random.choices(types, weights=[WEIGHTS.get(x, 0.1) for x in types])[0]
    cand = by_type[typ]
    if typ == "candidate":   # biggest object first
        task = max(cand, key=lambda t: (t.get("priority", 0), -t.get("part", 0)))
    else:
        task = random.choice(cand)
    leases[task["id"]] = (nick, now + LEASE_S)
    return task


def stats(nick=None):
    s = {"done": len(done & set(TASKS)), "total": len(TASKS),
         "leaderboard": sorted(([n, p, counts.get(n, 0)] for n, p in scores.items()), key=lambda x: -x[1])[:10]}
    if nick:
        s["points"] = scores.get(nick, 0)
        s["submitted"] = counts.get(nick, 0)
    return s


def validate(body):
    t = TASKS.get(body.get("task_id"))
    if not t:
        raise ValueError("unknown task")
    cls = body.get("class")
    if cls not in CLASSES:
        raise ValueError("bad class")
    if t["type"] in TYPE_CLASS and cls != TYPE_CLASS[t["type"]]:
        raise ValueError("class does not match task type")
    if t["type"] == "candidate" and cls not in ("seagrass", "not_seagrass", "unsure"):
        raise ValueError("candidate needs a verdict")
    nick = str(body.get("nickname", "")).strip()[:40]
    if not nick:
        raise ValueError("nickname required")
    r0, c0, h, w = view_of(t)[0]
    px = body.get("pixels") or []
    clean = set()
    for p in px:
        r, c = int(p[0]), int(p[1])
        if not (r0 <= r < r0 + h and c0 <= c < c0 + w):
            raise ValueError("pixel outside task view")
        clean.add((r, c))
    return t, nick, cls, sorted(clean)


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, fmt, *args):
        if "/api/" in (self.path or ""):
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 5_000_000:
            raise ValueError("too big")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        path = posixpath.normpath(unquote(u.path))
        if u.path in ("/", "/index.html"):
            self.path = "/static/index.html"
        elif u.path.startswith("/api/stats"):
            from urllib.parse import parse_qs
            nick = (parse_qs(u.query).get("nickname") or [None])[0]
            with lock:
                return self.send_json(stats(nick))
        elif not (path.startswith("/static/") or path.startswith("/data/")) or path.endswith(".py"):
            return self.send_error(404)
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = self.read_json()
            with lock:
                if u.path == "/api/next":
                    nick = str(body.get("nickname", "?"))[:40]
                    t = pick_next(nick, set(body.get("exclude") or []))
                    return self.send_json({"task": public_task(t) if t else None, "stats": stats(nick)})
                if u.path == "/api/submit":
                    sid = body.get("submission_id")
                    if sid and sid in seen_sub:
                        return self.send_json({"ok": True, "duplicate": True, "stats": stats(body.get("nickname"))})
                    t, nick, cls, px = validate(body)
                    rec = dict(submission_id=sid, task_id=t["id"], area=t["area"], task_type=t["type"],
                               **{"class": cls}, verdict=body.get("verdict"), nickname=nick,
                               timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                               window=view_of(t)[0], task_window=t["window"], pixels=[list(p) for p in px],
                               basemap=body.get("basemap"), duration_s=body.get("duration_s"))
                    append(os.path.join(LABELS, t["area"] + ".jsonl"), rec)
                    seen_sub.add(sid)
                    done.add(t["id"])
                    leases.pop(t["id"], None)
                    pts = points_for(rec)
                    scores[nick] = scores.get(nick, 0) + pts
                    counts[nick] = counts.get(nick, 0) + 1
                    return self.send_json({"ok": True, "points": pts, "stats": stats(nick)})
                if u.path == "/api/skip":
                    tid = body.get("task_id")
                    if tid in TASKS:
                        append(os.path.join(LABELS, "skips.jsonl"),
                               dict(task_id=tid, nickname=str(body.get("nickname", "?"))[:40],
                                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
                        skipped[tid] = skipped.get(tid, 0) + 1
                        leases.pop(tid, None)
                    return self.send_json({"ok": True})
            return self.send_error(404)
        except ValueError as e:
            return self.send_json({"ok": False, "error": str(e)}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, help="VPN interface IP or 127.0.0.1 (never 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    if a.host in ("0.0.0.0", "::", ""):
        raise SystemExit("refusing to listen on all interfaces (no auth)")
    load()
    print(f"{len(TASKS)} tasks, {len(done)} done; serving http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
