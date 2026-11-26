"""
e2_split.py
-----------
Prints the Experiment 2 figures that e2_summary.py does not include: micro
P/R/F1, labels per clip and clips with no label, for clips with and without
music, plus the number of clips with a perfect and a zero F1-score.

Usage: python e2_split.py
"""

import json
from pathlib import Path

r = json.loads(Path("sound_event_labels/evaluation/acm_prf_results.json").read_text(encoding="utf-8"))
pf = r["per_file"]


def micro(rows):
    tp, fp, fn = (sum(x[k] for x in rows) for k in ("tp", "fp", "fn"))
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * rc / (p + rc) if p + rc else 0.0
    return p, rc, f


for name, rows in (("Without music", [v for k, v in pf.items() if k.endswith("_nomusic.wav")]),
                   ("With music",    [v for k, v in pf.items() if not k.endswith("_nomusic.wav")])):
    if not rows:
        print(f"{name:<14} no clips")
        continue
    p, rc, f = micro(rows)
    empty = sum(len(x["predicted"]) == 0 for x in rows)
    mean_pred = sum(len(x["predicted"]) for x in rows) / len(rows)
    print(f"{name:<14} n={len(rows)}  P={p:.3f}  R={rc:.3f}  F1={f:.3f}  "
          f"no label={empty} ({empty / len(rows):.0%})  labels/clip={mean_pred:.1f}")

print(f"Clips with F1 = 1: {sum(x['f1'] == 1 for x in pf.values())}")
print(f"Clips with F1 = 0: {sum(x['f1'] == 0 for x in pf.values())}")
