"""Timeline images for the label app.

    python label_app/tools/images.py [out_dir] [per_year]

Per area writes <out>/<area>/img/<id>.jpg and <out>/<area>/images.json:
  - one summer (May-Sep) median per year,
  - the `per_year` clearest usable summer dates per year (>= 12 days apart).
Each image gets its own shallow-water stretch (same method as rgb.png), so single dates with different
light/water clarity stay readable. Brightness is therefore not comparable between images; shapes are.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, json, ctypes, datetime, warnings
from pathlib import Path
import numpy as np
import rasterio
from PIL import Image

try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass
warnings.simplefilter("ignore")

D = str(Path(__file__).resolve().parents[2] / "datapack")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out")
PER_YEAR = int(sys.argv[2]) if len(sys.argv) > 2 else 5
GAMMA = float(os.environ.get("LABEL_GAMMA", "0.6"))
AREAS = ["sozopol", "nesebar", "burgas"]


def read(p):
    with rasterio.open(p) as s:
        return s.read(1), s.profile


def stretch_params(rgb, water, d):
    zl = water & (d <= 0) & (d >= -15)
    zh = water & (d <= 0) & (d >= -6)
    los = [np.nanpercentile(rgb[b][zl], 2) for b in range(3)]
    his = [np.nanpercentile(rgb[b][zh], 99) for b in range(3)]
    return los, max(h - l for h, l in zip(his, los))


def to_img(rgb, los, rng):
    out = np.zeros(rgb.shape, np.float32)
    for b in range(3):
        x = np.clip((rgb[b] - los[b]) / rng, 0, None) ** GAMMA
        k = 0.85
        x = np.where(x > k, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k))), x)
        out[b] = np.nan_to_num(x, nan=0.0)
    return np.moveaxis((np.clip(out, 0, 1) * 255).round().astype(np.uint8), 0, -1)


def save(arr, path):
    Image.fromarray(arr).save(path, quality=82, optimize=True)


def main():
    for area in AREAS:
        od = os.path.join(OUT, area, "img")
        os.makedirs(od, exist_ok=True)
        water = read(os.path.join(D, f"labels_{area}", "water.tif"))[0] > 0
        depth, dp = read(os.path.join(D, f"labels_{area}", "depth.tif"))
        nod = dp.get("nodata")
        d = np.where(np.isfinite(depth) & ((depth != nod) if nod is not None else True), depth, np.nan)
        base = np.load(os.path.join(HERE, "cache", f"{area}_median.npz"))["rgb"]
        los, rng = stretch_params(base, water, d)

        cdir = os.path.join(D, "clean", area)
        dj = json.load(open(os.path.join(cdir, "dates.json")))
        bands = list(dj["bands"])
        bi = [bands.index("red"), bands.index("green"), bands.index("blue")]
        summer = [x for x in dj["dates"] if x.get("usable") and 5 <= int(x["key"][4:6]) <= 9
                  and os.path.exists(os.path.join(cdir, x["key"] + ".npz"))]
        items = []
        for year in sorted({x["key"][:4] for x in summer}):
            ys = [x for x in summer if x["key"][:4] == year]
            # clearest dates, at least 12 days apart
            pick = []
            for x in sorted(ys, key=lambda x: -x["usable_frac"]):
                t = datetime.date(int(x["key"][:4]), int(x["key"][4:6]), int(x["key"][6:]))
                if all(abs((t - p[0]).days) >= 12 for p in pick):
                    pick.append((t, x))
                if len(pick) >= PER_YEAR:
                    break
            pick_keys = {x["key"] for _, x in pick}
            stack, qs = [], []
            for x in ys:
                z = np.load(os.path.join(cdir, x["key"] + ".npz"))
                xr = z["x"][bi]
                stack.append(xr)
                qs.append(z["q"])
                if x["key"] in pick_keys:
                    raw = xr.astype(np.float32) / 1e4
                    raw[:, z["q"] == 1] = np.nan          # no data
                    ok = z["q"] == 0
                    save(to_img(raw, *stretch_params(raw, water & ok, d)), os.path.join(od, x["key"] + ".jpg"))
                    items.append(dict(id=x["key"], kind="date", year=int(year),
                                      label=f"{x['key'][:4]}-{x['key'][4:6]}-{x['key'][6:]}",
                                      clear=round(x["usable_frac"], 2)))
            stack = np.stack(stack)
            qs = np.stack(qs)
            H, W = qs.shape[1:]
            med = np.full((3, H, W), np.nan, np.float32)
            for r0 in range(0, H, 128):
                sl = slice(r0, r0 + 128)
                xx = stack[:, :, sl].astype(np.float32) / 1e4
                q = qs[:, sl]
                good = np.where(water[sl][None], q == 0, (q == 0) | (q == 6))
                m = np.nanmedian(np.where(good[:, None], xx, np.nan), axis=0)
                fb = np.nanmedian(np.where((q != 1)[:, None], xx, np.nan), axis=0)
                med[:, sl] = np.where(np.isfinite(m), m, fb)
            save(to_img(med, *stretch_params(med, water, d)), os.path.join(od, f"median_{year}.jpg"))
            items.append(dict(id=f"median_{year}", kind="median", year=int(year),
                              label=f"{year} summer median ({len(ys)} dates)", n=len(ys)))
            del stack, qs
            print(area, year, len(ys), "dates,", len(pick), "picked", flush=True)
        items.sort(key=lambda it: (it["year"], 0 if it["kind"] == "median" else 1, it["id"]))
        json.dump(items, open(os.path.join(OUT, area, "images.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
