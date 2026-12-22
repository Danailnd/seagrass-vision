"""Download every area in scripts/areas.py for every period, then build labels and the viewer.

Usage:  python scripts/fetch_all.py                     # all areas, both periods, 2 areas at a time
        python scripts/fetch_all.py --areas burgas --periods 2017_2020
        python scripts/fetch_all.py --coast --periods 2017_2020 --parallel 4 --no-build   # whole coast (coast_boxes.json)
Re-running is safe: dates already on disk are skipped, so it also resumes after a network drop.
Logs: datapack/fetch_<area>_<period>.log
"""
import argparse, concurrent.futures as cf, glob, os, shutil, subprocess, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from areas import AREAS  # noqa: E402
from coast_boxes import load as load_coast  # noqa: E402

ALL = {**AREAS, **load_coast()}

PERIODS = {"2017_2020": "2017-01-01/2020-12-31",     # survey years: training / evaluation
           "2023_2025": "2023-01-01/2025-10-31",     # recent: tracking change
           "2021_2022": "2021-01-01/2022-12-31",     # gap years (added 2026-11-22: every date we can get)
           "2025_2026": "2025-11-01/2026-11-21",     # up to now
           "2026_now": "2026-11-22/2026-11-23"}      # 2026-11-23: the newest dates, for the map to reach today
DEFAULT_PERIODS = ["2017_2020", "2023_2025"]
HERE = os.path.dirname(os.path.abspath(__file__))


def fetch(area, period):
    b = ALL[area]["bbox"]
    log = os.path.join("datapack", f"fetch_{area}_{period}.log")
    cmd = [sys.executable, "-X", "utf8", os.path.join(HERE, "fetch_s2_series.py"), "--aoi", f"{area}_{period}",
           "--bbox", *map(str, b), "--dates", PERIODS[period]]
    with open(log, "a", encoding="utf-8") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"{area}_{period}: download failed with exit {r.returncode}; see {log}")
    tail = open(log, encoding="utf-8", errors="replace").read().replace("\r", "\n").strip().splitlines()[-2:]
    return f"{area}_{period}: exit {r.returncode} | {' | '.join(tail)}"


def reject_bad():
    """Move files whose median water reflectance is negative (bad BOA offset in the metadata) out of the packs."""
    for f in glob.glob(os.path.join("datapack", "*_20*_20*", "*.npz")):
        try:
            with np.load(f) as d:                        # close the file, or Windows refuses the move below
                w = d["scl"] == 6
                bad = bool(w.any() and np.median(d["x"][1][w].astype(np.int32)) + int(d["offset"]) < 0)
        except Exception:
            bad = True                                   # unreadable / half-written
        if bad:
            dst = os.path.join("datapack", "rejected", os.path.basename(os.path.dirname(f)))
            os.makedirs(dst, exist_ok=True); shutil.move(f, dst); print("rejected", f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--areas", nargs="*", default=None, help="default: the labelled areas in areas.py")
    ap.add_argument("--coast", action="store_true", help="the whole-coast boxes from coast_boxes.json")
    ap.add_argument("--periods", nargs="*", default=DEFAULT_PERIODS)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--no-build", action="store_true")
    a = ap.parse_args()
    os.makedirs("datapack", exist_ok=True)
    areas = a.areas or (list(load_coast()) if a.coast else list(AREAS))
    jobs = [(ar, p) for ar in areas for p in a.periods]
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        for r in cf.as_completed([ex.submit(fetch, ar, p) for ar, p in jobs]):
            print(r.result(), flush=True)
    reject_bad()
    if not a.no_build:
        for s in ("build_labels.py", "build_viewer.py"):
            subprocess.run([sys.executable, "-X", "utf8", "-W", "ignore", os.path.join(HERE, s)], check=True)
    print("FETCH_ALL_DONE")


if __name__ == "__main__":
    main()
