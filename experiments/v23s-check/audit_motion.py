"""Print the main diagnostics in percent from the original V23-S-Check result."""

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

with zipfile.ZipFile(Path(sys.argv[1])) as z:
    if z.getinfo("result.json").file_size > 2_000_000:
        raise ValueError("not the pilot")
    data = z.read("result.json")
if (
    hashlib.sha256(data).hexdigest()
    != "1aab250e42ef39363405e3056d55615f66e746e23bc137a0ece30b501d035476"
):
    raise ValueError("not the 451b54b motion result")
r = json.loads(data)
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(
    [
        "arm",
        "second",
        "channel",
        "method",
        "pairs",
        "ties",
        "accuracy_pct",
        "pair_skill_pct",
        "skill_macro_pct",
        "positive_people",
        "rms_ratio_pct",
        "pair_cos",
        "uniform_nonnegative_scaling_ceiling_pct",
        "single_window_skill_pct",
    ]
)
for name, rec in r["runs"].items():
    for sec in ("1", "4"):
        for key, rows in rec["scores"][sec].items():
            if not key.endswith("_change"):
                continue
            for tag in (
                "original",
                "reverse",
                "replay",
                "without_text",
                "adaptive_no_delta",
                "adaptive",
            ):
                if tag not in rows:
                    continue
                d = rows[tag]
                c, s, b = [d[k] for k in ("pair_cos", "pair_skill", "pair_rms_ratio")]
                if c is None or abs(s - (2 * b * c - b * b)) > 1e-7:
                    raise ValueError("unexpected geometry")
                npos = sum(v > 0 for v in d["pair_skill_by_person"].values())
                w.writerow(
                    [
                        name,
                        sec,
                        key,
                        tag,
                        d["n"],
                        d["ties"],
                        d["micro"] * 100,
                        s * 100,
                        d["pair_skill_macro"] * 100,
                        npos,
                        b * 100,
                        c,
                        max(c, 0) ** 2 * 100,
                        (1 - d["change_mse"] / rows["copy"]["change_mse"]) * 100,
                    ]
                )
