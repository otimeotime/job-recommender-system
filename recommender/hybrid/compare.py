"""One table of every system in data/models/compare/*.npz on the same 772 test CVs, with the paired
bootstrap difference of each measure against current_final (* = p < 0.05).

    python -m recommender.hybrid.compare

Writes data/models/compare/summary_all.json."""
import glob
import json
import os

import numpy as np

from recommender.hybrid.evaluate import bootstrap, paired_difference

MEASURES = ["family_p10", "role_p10", "ndcg10", "mrr", "level_match", "skill_cover"]
files = sorted(glob.glob("data/models/compare/*.npz"))
data = {os.path.basename(f)[:-4]: np.load(f, allow_pickle=True) for f in files}
ref = data["current_final"]
ref_ids = list(ref["cv_id"])

rows = []
for name, d in data.items():
    assert list(d["cv_id"]) == ref_ids, f"{name}: CV order differs"
    row = {"system": name}
    for m in MEASURES:
        if m not in d.files:
            continue
        row[m] = bootstrap(d[m].astype(float))["mean"]
        if name != "current_final":
            pdiff = paired_difference(d[m].astype(float), ref[m].astype(float))
            row[m + "_d"] = pdiff["difference"]
            row[m + "_p"] = pdiff["p_value"]
    rows.append(row)

short = {"family_p10": "fam", "role_p10": "role", "ndcg10": "ndcg", "mrr": "mrr", "level_match": "lvl", "skill_cover": "skill"}
print(f"{'system':44s}" + "".join(f"{short[m]:>17s}" for m in MEASURES))
for r in sorted(rows, key=lambda r: -(r.get("ndcg10") or 0)):
    cells = []
    for m in MEASURES:
        v = r.get(m)
        if v is None:
            cells.append(f"{'-':>17s}")
        elif r["system"] == "current_final":
            cells.append(f"{v:>9.3f}{'(ref)':>8s}")
        else:
            star = "*" if r[m + "_p"] < 0.05 else " "
            cells.append(f"{v:>7.3f} {r[m + '_d']:+.3f}{star}")
    print(f"{r['system']:44s}" + "".join(cells))
out = "data/models/compare/summary_all.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=1, default=float)
print("saved", out)
