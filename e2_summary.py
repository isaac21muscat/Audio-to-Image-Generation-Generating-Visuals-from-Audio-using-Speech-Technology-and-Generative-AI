"""
e2_summary.py
-------------
Collects everything needed to write up Experiment 2 (sound event detection)
into one small file, e2_summary.json, so the large per-file results do not
have to be shared.

Reads (missing files are skipped with a note):
  sound_event_labels/evaluation/acm_prf_results.json              final run
  archive_v1/sound_event_labels/evaluation/acm_prf_results.json   first run
                                                                  (no non-event filter)
  evaluation/baselines/baselines.json                             clean condition
                                                                  (python evaluation.py --baselines)

Usage: python e2_summary.py
"""

import json
from pathlib import Path

FINAL    = Path("sound_event_labels/evaluation/acm_prf_results.json")
FIRST    = Path("archive_v1/sound_event_labels/evaluation/acm_prf_results.json")
BASELINE = Path("evaluation/baselines/baselines.json")
OUT      = Path("e2_summary.json")
TOP_N    = 15


def load(path: Path):
    if not path.exists():
        print(f"Note: {path} not found; skipped.")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def headline(r: dict) -> dict:
    """Settings and averaged scores, without the per-file and per-label tables."""
    return {k: v for k, v in r.items() if k not in ("per_file", "per_label")}


def per_file_stats(r: dict) -> dict:
    """How many labels each clip received (does the top-10 cut ever apply?)."""
    counts = [len(f["predicted"]) for f in r.get("per_file", {}).values()]
    refs = [len(f["reference"]) for f in r.get("per_file", {}).values()]
    if not counts:
        return {}
    dist = {}
    for c in counts:
        dist[c] = dist.get(c, 0) + 1
    return {
        "clips": len(counts),
        "mean_predicted_labels": sum(counts) / len(counts),
        "mean_reference_labels": sum(refs) / len(refs),
        "clips_with_no_prediction": sum(c == 0 for c in counts),
        "clips_at_top_k_limit": sum(c >= r.get("top_k", 10) for c in counts),
        "clips_with_at_least_one_correct": sum(f["tp"] > 0 for f in r["per_file"].values()),
        "predicted_labels_per_clip": dict(sorted(dist.items())),
    }


def top_labels(r: dict, key: str, n: int = TOP_N) -> list[dict]:
    """The n labels with the most true positives, false positives or false negatives."""
    rows = [{"label": lbl, **{k: round(v, 3) if isinstance(v, float) else v
                              for k, v in m.items()}}
            for lbl, m in r.get("per_label", {}).items()]
    return sorted(rows, key=lambda x: -x[key])[:n]


def main() -> None:
    out = {}
    final = load(FINAL)
    if final:
        out["final_run"] = {
            "headline": headline(final),
            "per_file": per_file_stats(final),
            "labels_in_references_or_predictions": len(final.get("per_label", {})),
            "top_correct_tp": top_labels(final, "tp"),
            "top_false_alarms_fp": top_labels(final, "fp"),
            "top_missed_fn": top_labels(final, "fn"),
        }
    first = load(FIRST)
    if first:
        out["first_run_without_non_event_filter"] = {
            "headline": {k: first[k] for k in ("micro", "macro", "samples", "files_evaluated")
                         if k in first},
            "per_file": per_file_stats(first),
            "top_false_alarms_fp": top_labels(first, "fp"),
        }
    base = load(BASELINE)
    if base:
        out["clean_baseline"] = {k: v for k, v in base.items() if "sound_event" in k}

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
