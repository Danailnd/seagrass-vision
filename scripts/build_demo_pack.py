"""Subset locally generated research layers for frontend development.

Takes from datapack/viewer/ (the full app data):
  tiles/raw, tiles/model   Normal / Model view images of the chosen months, zoom 8..ZMAX (whole coast)
  tiles/land               land mask (zoom 8..ZMAX)
  tiles/objects            the meadow outlines (named blobs) of the windows those months show, + index.json
  tiles/steps.js           only the chosen months, no dots; sea_zmax = ZMAX so the app never asks for zoom 14
  rocks.js                 EUSeaMap rock layer (hidden in the app for now)
The app itself is served from scripts/viewer/ with
`python scripts/serve.py --viewer-data datapack/local_demo/viewer`.

Usage:  python scripts/build_demo_pack.py [--months 2018-08 2025-07 ...] [--zmax 13] [--out datapack/local_demo/viewer]
"""
import argparse, json, os, shutil

SRC = os.path.join("datapack", "viewer")
MONTHS = ["2018-08", "2020-08", "2023-08", "2025-06", "2025-07", "2025-08", "2025-09", "2026-08"]


def copy_tree(src, dst, zmax):
    n = 0
    for z in sorted(os.listdir(src), key=lambda s: int(s) if s.isdigit() else 99):
        if not z.isdigit() or int(z) > zmax:
            continue
        shutil.copytree(os.path.join(src, z), os.path.join(dst, z), dirs_exist_ok=True)
        n += sum(len(f) for _, _, f in os.walk(os.path.join(dst, z)))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", nargs="+", default=MONTHS)
    ap.add_argument("--zmax", type=int, default=13)
    ap.add_argument("--out", default=os.path.join("datapack", "local_demo", "viewer"))
    a = ap.parse_args()
    t_src, t_out = os.path.join(SRC, "tiles"), os.path.join(a.out, "tiles")
    if os.path.exists(a.out):
        ap.error(f"output already exists: {a.out}; choose a fresh --out directory")
    os.makedirs(t_out)

    s = open(os.path.join(t_src, "steps.js"), encoding="utf-8").read()
    steps = json.loads(s[s.index("{"):s.rindex("}") + 1])
    have = {m["month"] for m in steps["months"]}
    months = [m for m in a.months if m in have]
    missing = sorted(set(a.months) - have)
    if missing:
        print("not in the app data, skipped:", missing)

    for layer in ("raw", "model"):
        for m in months:
            n = copy_tree(os.path.join(t_src, layer, m), os.path.join(t_out, layer, m), a.zmax)
            print(f"{layer} {m}: {n} tiles", flush=True)
    print("land:", copy_tree(os.path.join(t_src, "land"), os.path.join(t_out, "land"), a.zmax), "tiles")

    # meadow outlines: the latest window up to the end of each month (as the app picks them)
    idx = json.load(open(os.path.join(t_src, "objects", "index.json")))
    wins = sorted({max((w for w in idx["windows"] if w <= m.replace("-", "") + "31"), default=None) for m in months} - {None})
    os.makedirs(os.path.join(t_out, "objects"))
    for w in wins:
        shutil.copy(os.path.join(t_src, "objects", f"{w}.json"), os.path.join(t_out, "objects", f"{w}.json"))
    json.dump(dict(idx, windows=wins), open(os.path.join(t_out, "objects", "index.json"), "w"))
    print("meadow windows:", wins)

    slim = dict(steps, months=[{k: v for k, v in m.items() if k != "dots"} for m in steps["months"] if m["month"] in months],
                zmax=min(steps["zmax"], a.zmax), sea_zmax=a.zmax, demo=True)
    with open(os.path.join(t_out, "steps.js"), "w", encoding="utf-8") as f:
        f.write("window.TILES = " + json.dumps(slim) + ";\n")
    if os.path.exists(os.path.join(SRC, "rocks.js")):
        shutil.copy(os.path.join(SRC, "rocks.js"), os.path.join(a.out, "rocks.js"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(a.out) for f in fs)
    print(f"{len(months)} months -> {a.out} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
