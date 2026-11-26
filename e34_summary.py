"""
e34_summary.py
--------------
Collects everything needed to write up Experiments 3 (music presence) and 4
(genre classification) into one small file, e34_summary.json.

Reads (missing files are skipped with a note):
  evaluation/summary.json                          gate and genre headline (evaluation.py)
  evaluation/baselines/baselines.json              clean and no-gate genre figures
  evaluation/music/per_genre.csv                   per-genre table (evaluation.py)
  threshold_tuning/results.json                    tuning-set result for the gate
  genre_labels/evaluation/                         per-clip outputs, DistilHuBERT (pipeline)
  genre_labels/evaluation_ast/                     per-clip outputs, AST comparison run

From the per-clip outputs it also computes, for each classifier, figures that
compare them on exactly the same clips (the gate is the same AST model in
both runs, so the same clips pass it):
  - top-1 accuracy of the top guess over every music clip past the gate,
    overall and per genre, and averaged per recording (the independent unit)
  - accuracy over accepted clips, coverage, and how many clips were uncertain
  - how often each genre was predicted (does one genre attract predictions?)
  - mean confidence of correct and wrong accepted predictions
  - a paired comparison of the two classifiers' top guesses with an exact
    McNemar test (clips correct for one classifier but not the other)

Usage: python e34_summary.py
"""

import csv
import json
from pathlib import Path

SUMMARY   = Path("evaluation/summary.json")
BASELINES = Path("evaluation/baselines/baselines.json")
PER_GENRE = Path("evaluation/music/per_genre.csv")
TUNING    = Path("threshold_tuning/results.json")
RUNS      = {"distilhubert": Path("genre_labels/evaluation"),
             "ast":          Path("genre_labels/evaluation_ast")}
OUT       = Path("e34_summary.json")


def load(path: Path):
    if not path.exists():
        print(f"Note: {path} not found; skipped.")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def norm(g):
    return "".join(c for c in g.lower() if c.isalpha()) if g else None


def recording(stem: str) -> str:
    return stem.rsplit("_", 1)[1]          # e.g. "blues.00012"


def load_run(folder: Path) -> dict:
    """stem → per-clip genre output (summary files skipped)."""
    out = {}
    if folder.exists():
        for p in sorted(folder.glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            if "source_file" in d and "status" in d:
                out[p.stem] = d
    return out


def run_stats(clips: dict) -> dict:
    music = {s: d for s, d in clips.items() if d.get("true_is_music")}
    past = {s: d for s, d in music.items() if d.get("music_detected")}
    accepted = {s: d for s, d in past.items() if d["status"] == "genre"}
    correct_top = {s for s, d in past.items() if d.get("raw_top_genre") == norm(d.get("true_genre"))}
    correct_acc = {s for s, d in accepted.items() if d.get("top_genre") == norm(d.get("true_genre"))}

    predicted = {}
    for d in past.values():
        predicted[d["raw_top_genre"]] = predicted.get(d["raw_top_genre"], 0) + 1

    per_genre = {}
    for s, d in music.items():
        g = norm(d.get("true_genre"))
        row = per_genre.setdefault(g, {"clips": 0, "past_gate": 0, "top1_correct": 0,
                                       "accepted": 0, "accepted_correct": 0})
        row["clips"] += 1
        row["past_gate"] += s in past
        row["top1_correct"] += s in correct_top
        row["accepted"] += s in accepted
        row["accepted_correct"] += s in correct_acc
    for row in per_genre.values():
        row["top1_accuracy"] = row["top1_correct"] / row["past_gate"] if row["past_gate"] else None
        row["accepted_accuracy"] = row["accepted_correct"] / row["accepted"] if row["accepted"] else None

    by_rec = {}
    for s in past:
        by_rec.setdefault(recording(s), []).append(s in correct_top)
    rec_acc = [sum(v) / len(v) for v in by_rec.values()]

    conf = lambda ss: (sum(accepted[s]["confidence"] for s in ss) / len(ss)) if ss else None
    wrong_acc = set(accepted) - correct_acc
    no_music_passed = [d for d in clips.values() if not d.get("true_is_music") and d.get("music_detected")]
    return {
        "music_clips": len(music),
        "past_gate": len(past),
        "top1_accuracy_past_gate": len(correct_top) / len(past) if past else None,
        "top1_accuracy_mean_per_recording": sum(rec_acc) / len(rec_acc) if rec_acc else None,
        "recordings": len(by_rec),
        "accepted": len(accepted),
        "uncertain": sum(d["status"] == "uncertain" for d in past.values()),
        "coverage": len(accepted) / len(music) if music else None,
        "accuracy_accepted": len(correct_acc) / len(accepted) if accepted else None,
        "mean_confidence_accepted_correct": conf(correct_acc),
        "mean_confidence_accepted_wrong": conf(wrong_acc),
        "predicted_genre_counts_past_gate": dict(sorted(predicted.items(), key=lambda x: -x[1])),
        "no_music_clips_past_gate_top_guess": sorted(d.get("raw_top_genre") for d in no_music_passed),
        "per_genre": dict(sorted(per_genre.items())),
        "_correct_top": correct_top,
        "_past": set(past),
    }


def mcnemar(a: set, b: set, common: set) -> dict:
    """Exact McNemar test on clips correct for one classifier only."""
    only_a, only_b = len((a - b) & common), len((b - a) & common)
    res = {"clips": len(common), "both_correct": len(a & b & common),
           "only_distilhubert": only_a, "only_ast": only_b,
           "neither": len(common - a - b)}
    try:
        from scipy.stats import binomtest
        n = only_a + only_b
        res["exact_mcnemar_p"] = binomtest(only_a, n, 0.5).pvalue if n else None
    except ImportError:
        res["exact_mcnemar_p"] = "scipy not installed"
    return res


def main() -> None:
    out = {}
    s = load(SUMMARY)
    if s:
        out["evaluation_summary_music"] = s.get("music")
    b = load(BASELINES)
    if b:
        out["baselines_genre"] = {k: v for k, v in b.items() if "genre" in k}
    t = load(TUNING)
    if t:
        out["gate_tuning"] = {k: t.get(k) for k in ("chosen_threshold", "tied_range",
                                                    "tuning_roc_auc", "metrics_at_chosen")}
    if PER_GENRE.exists():
        with open(PER_GENRE, encoding="utf-8") as f:
            out["per_genre_table_distilhubert"] = list(csv.DictReader(f))
    else:
        print(f"Note: {PER_GENRE} not found; skipped.")

    stats = {}
    for name, folder in RUNS.items():
        clips = load_run(folder)
        if not clips:
            print(f"Note: no per-clip outputs in {folder}; skipped.")
            continue
        r = load(folder / "genre_eval_results.json")
        stats[name] = run_stats(clips)
        out[f"run_{name}"] = {
            "headline": {k: v for k, v in (r or {}).items() if k != "per_class"},
            "per_class_accepted": (r or {}).get("genre_classification", {}).get("per_class"),
            **{k: v for k, v in stats[name].items() if not k.startswith("_")},
        }
    if len(stats) == 2:
        common = stats["distilhubert"]["_past"] & stats["ast"]["_past"]
        out["paired_top1_comparison"] = mcnemar(stats["distilhubert"]["_correct_top"],
                                                stats["ast"]["_correct_top"], common)

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Saved {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
