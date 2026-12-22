"""Per-meadow change report: seagrass hectares per meadow over time, with a noise floor, 2018-2020 vs 2024-2025.

Usage:  python scripts/meadow_report.py --run w365_win --member triple --post mean2+hyst [--areas ...]
Input:  datapack/timeseries_rolling/<run>/<area>/ (+ perdate_probs/jepa_swin for --member triple), same members and
        post-processing as scripts/change_eval.py (imported from there, so the numbers match its table)
Output: datapack/meadow_change/<area>.csv   one row per meadow x window (hectares)
        datapack/meadow_change/summary.csv  one row per meadow: mean ha 2018-2020, mean ha 2024-2025, change, noise
                                             floor, verdict
        datapack/meadow_change/<area>.png    hectares over time per meadow, with the noise band
        datapack/meadow_change/README.md

Meadows = the mapped meadows (labels_<area>/meadow_id.tif, grown by 50 m so edge gains count) plus "new" = predicted
seagrass outside every mapped meadow (candidate unmapped meadows).
Noise floor = 2 x the std of the meadow's hectares across the 2018-2020 windows (truth there is one 2017-2020 survey, so
that spread is model noise). Verdict: "loss" / "gain" if |change| > noise floor AND > 1 ha, else "stable (within noise)".
"""
import argparse, csv, json, os, sys
import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import change_eval as C  # noqa: E402
from unet_train import rd, ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="w365_win")
    ap.add_argument("--member", default="triple", choices=["pair", "triple"])
    ap.add_argument("--post", default="mean2+hyst")
    ap.add_argument("--areas", nargs="+", default=["sozopol", "nesebar", "burgas"])
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    od = os.path.join(ROOT, "meadow_change"); os.makedirs(od, exist_ok=True)
    summary, cache = [], {}
    for area in a.areas:
        seq = C.series(a.run, area, a.member, False, cache)
        if not seq:
            print(f"{area}: no data for {a.run}/{a.member}"); continue
        cls = C.postprocess(seq, a.post)
        mid = rd(area, "meadow_id.tif"); L = rd(area, "labels.tif")
        depth, water = rd(area, "depth.tif"), rd(area, "water.tif").astype(bool)
        zone = water & (depth >= -15) & (depth <= 0)
        meta = {m["id"]: m["name"] for m in json.load(open(os.path.join(ROOT, f"labels_{area}", "meadows.json")))["meadows"]}
        ids = [int(i) for i in np.unique(mid[(L == 2) & (mid > 0)])]
        masks = {}
        for i in ids:
            masks[f"{meta.get(i, i)}"] = ndimage.binary_dilation((mid == i) & (L == 2), iterations=5) & zone
        mapped = np.any(list(masks.values()), 0)
        masks["new (outside mapped meadows)"] = zone & ~mapped
        rows = []
        for k, s in cls:
            for nm, m in masks.items():
                rows.append(dict(window_end=k, meadow=nm, seagrass_ha=round(float((s & m).sum()) * 0.01, 2)))
        with open(os.path.join(od, f"{area}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        fig, ax = plt.subplots(figsize=(10, 5))
        for nm in masks:
            r = [(C.dt(x["window_end"]), x["seagrass_ha"]) for x in rows if x["meadow"] == nm]
            early = [h for d, h in r if "20180701" <= d.strftime("%Y%m%d") <= "20210101"]
            late = [h for d, h in r if d.year >= 2024]
            if not early or not late:
                continue
            e, l_, sd = float(np.mean(early)), float(np.mean(late)), float(np.std(early))
            floor = 2 * sd; ch = l_ - e
            verdict = ("loss" if ch < 0 else "gain") if abs(ch) > floor and abs(ch) > 1 else "stable (within noise)"
            summary.append(dict(area=area, meadow=nm, ha_2018_2020=round(e, 1), ha_2024_2025=round(l_, 1), change_ha=round(ch, 1),
                                change_pct=round(100 * ch / max(e, 1e-6), 1), noise_floor_ha=round(floor, 1), verdict=verdict))
            if nm.startswith("new"):
                continue
            ln, = ax.plot([d for d, _ in r], [h for _, h in r], marker="o", ms=3, label=f"{nm}: {verdict}")
            ax.fill_between([d for d, _ in r], e - floor, e + floor, color=ln.get_color(), alpha=0.08)
        ax.set_ylabel("seagrass (ha)"); ax.set_title(f"{area.capitalize()}: seagrass per mapped meadow, 12-month windows "
                                                     f"(band = 2017-2020 noise floor)")
        ax.legend(fontsize=7, ncol=2); fig.autofmt_xdate()
        fig.savefig(os.path.join(od, f"{area}.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
        print(f"{area}: {len(masks)} meadows", flush=True)
    with open(os.path.join(od, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    lines = [f"# Per-meadow seagrass change ({a.run}, {a.member}, {a.post})", "",
             "Built by `scripts/meadow_report.py`. Hectares of predicted seagrass inside each mapped meadow (grown by 50 m), "
             "mean over the 2018-2020 windows vs the 2024-2025 windows. Noise floor = 2 x std across 2018-2020 windows.", "",
             "| area | meadow | ha 2018-2020 | ha 2024-2025 | change ha | change % | noise floor ha | verdict |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s['area']} | {s['meadow']} | {s['ha_2018_2020']} | {s['ha_2024_2025']} | {s['change_ha']} | {s['change_pct']} | "
              f"{s['noise_floor_ha']} | {s['verdict']} |" for s in summary]
    open(os.path.join(od, "README.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
