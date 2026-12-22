"""Pick the best temporal model version from the held-out scores (no human in the loop overnight).

Usage:  python scripts/select_best.py 2 3b 4 [4b]
Input:  datapack/change_eval.json (scripts/change_eval.py over w365_temporal<tag>_d7, member "pair", post "raw")
        datapack/objects/w365_temporal<tag>_d7/metrics.json (scripts/meadow_objects.py)
Output: datapack/best_model.json  {best: tag, train_flags: "...", table: [...]}, also printed
Score = mean F1 (Sozopol, Nesebar, Burgas)
      + 0.2 x change score (mean over Sozopol/Nesebar of -erased-meadow effect and +new-seagrass effect)
      + 0.1 x strictness (1 - candidate hectares outside mapped meadows / the same for v2)
F1 dominates; change and strictness break near-ties, matching what the user asked for (see change over time, be strict).
"""
import json, os, sys
import numpy as np

R = "datapack"
BASE = "--murk_p 0.5 --erase_p 0.35 --bs 8 --T 32 --steps 8000"
FLAGS = {"2": BASE, "2r": BASE + " --rock", "3": BASE + " --rock --extra baltic1 baltic2",
         "3b": BASE + " --extra baltic1 baltic2", "4": BASE + " --shore_neg 150",
         "4b": BASE + " --shore_neg 150 --extra baltic1 baltic2",
         "5b": BASE + " --extra baltic1 baltic2 --jepa model_jepa_coastpt"}


def outside_ha(tag):
    p = f"{R}/objects/w365_temporal{tag}_d7/metrics.json"
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return float(sum(np.mean([w["outside_ha"] for w in v]) for v in m.values()))


def main():
    tags = sys.argv[1:] or ["2", "3b", "4"]
    rows = json.load(open(f"{R}/change_eval.json"))
    get = lambda tag, area: next((r for r in rows if r["run"] == f"w365_temporal{tag}_d7" and r["member"] == "pair"
                                  and r["post"] == "raw" and r["area"] == area), None)
    ref_out = outside_ha("2")
    table = []
    for t in tags:
        rs = {a: get(t, a) for a in ("sozopol", "nesebar", "burgas")}
        if any(v is None for v in rs.values()):
            print(f"  {t}: missing scores, skipped"); continue
        f1 = float(np.mean([rs[a]["f1"] for a in rs]))
        ch = float(np.mean([-(rs[a].get("loss_full_effect") or 0) + (rs[a].get("gain_effect") or 0)
                            for a in ("sozopol", "nesebar")]) / 2)
        out = outside_ha(t)
        strict = 1 - out / ref_out if (out is not None and ref_out) else 0.0
        table.append(dict(tag=t, score=round(f1 + 0.2 * ch + 0.1 * strict, 4), mean_f1=round(f1, 3),
                          f1={a: rs[a]["f1"] for a in rs}, change=round(ch, 3), outside_ha=out and round(out, 1),
                          strictness=round(strict, 3)))
    table.sort(key=lambda r: -r["score"])
    best = table[0]["tag"]
    res = dict(best=best, train_flags=FLAGS[best], table=table)
    json.dump(res, open(f"{R}/best_model.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
