"""
e5_summary.py
-------------
Collects everything needed to write up Experiment 5 (prompt generation) into
one small file, e5_summary.json. No models are loaded.

Uses the same keyword checks as evaluation.py (it imports them), so the
counts match the thesis pipeline exactly, and also rewrites
evaluation/images/prompt_checks_flagged.csv (now including rule 2).

Reads:
  generated_prompts/evaluation/      prompts, with the LLM input of each
  generated_images/evaluation/       image sidecars (the prompt actually rendered)
  genre_labels/evaluation/           music branch outputs
  sound_event_labels/evaluation/acm_prf_results.json
  evaluation_dataset/metadata/       ground truth

Usage: python e5_summary.py
"""

import json
import re
from collections import Counter
from pathlib import Path

import evaluation as ev

PROMPTS = Path("generated_prompts/evaluation")
OUT     = Path("e5_summary.json")
N_EXAMPLES = 6


def main() -> None:
    out: dict = {}

    # ── Length and format ──────────────────────────────────────────────────
    prompts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(PROMPTS.glob("*.json"))]
    prompts = [d for d in prompts if "clip_tokens" in d]
    words = [d["word_count"] for d in prompts]
    tokens = [d["clip_tokens"] for d in prompts]
    over = sorted(t for t in tokens if t > 77)
    out["length"] = {
        "prompts": len(prompts),
        "mean_words": sum(words) / len(words),
        "max_words": max(words),
        "over_50_words": sum(w > 50 for w in words),
        "mean_clip_tokens": sum(tokens) / len(tokens),
        "max_clip_tokens": max(tokens),
        "over_77_tokens": len(over),
        "token_counts_of_overlong_prompts": over,
        "with_line_break": sum("\n" in d["prompt"] for d in prompts),
        "with_preamble": sum(bool(re.match(r"\s*(here|sure|certainly|prompt|image prompt)\b",
                                           d["prompt"], re.I)) for d in prompts),
        "enclosed_in_quotes": sum(d["prompt"].strip()[:1] in "\"'" and
                                  d["prompt"].strip()[-1:] in "\"'" for d in prompts),
    }

    # ── What the LLM was given ─────────────────────────────────────────────
    views = [d.get("llm_input") for d in prompts if isinstance(d.get("llm_input"), dict)]
    music_views = Counter(json.dumps(v.get("music"), sort_keys=True)
                          if v.get("music") is None or v["music"].get("music") != "present"
                          or v["music"].get("genre") == "unknown"
                          else "genre named in input" for v in views)
    out["llm_input"] = {
        "prompts_with_reduced_view": len(views),
        "music_field": dict(music_views),
        # Should be 0: the reduced view has only speech, sound_events and music.
        "views_with_unexpected_fields": sum(
            set(v) - {"speech", "sound_events", "music"} != set()
            or (isinstance(v.get("music"), dict) and set(v["music"]) - {"music", "genre"} != set())
            for v in views),
    }

    # ── Keyword checks (same functions as evaluation.py) ───────────────────
    records = ev._assemble_image_records()
    acm_per_file = (ev._load_json(ev.ACM_RESULTS) or {}).get("per_file", {})
    checks = ev.prompt_checks(records, acm_per_file, ev.OUTPUT_DIR / "images")
    out["checks"] = checks

    # Genre named: compare correct and incorrect accepted genres.
    accepted = [r for r in records if r["pipeline_genre"]]
    named = [r for r in accepted if ev._genre_pattern(r["pipeline_genre"]).search(r["prompt"])]
    correct = [r for r in accepted if r["true_genre"] == r["pipeline_genre"]]
    wrong = [r for r in accepted if r["true_genre"] != r["pipeline_genre"]]
    out["genre_naming"] = {
        "accepted": len(accepted),
        "accepted_correct": len(correct), "accepted_wrong": len(wrong),
        "named_when_correct": sum(r in named for r in correct),
        "named_when_wrong": sum(r in named for r in wrong),
        "accepted_on_no_music_clips": sum(not r["contains_music"] for r in accepted),
        "named_on_no_music_clips": sum((not r["contains_music"]) and r in named for r in accepted),
        "named_genre_counts": dict(Counter(r["pipeline_genre"] for r in named).most_common()),
    }

    # Sound events: share of spurious detections overall, for comparison.
    preds = [set(pf["predicted"]) for pf in acm_per_file.values()]
    refs = [set(pf["reference"]) for pf in acm_per_file.values()]
    n_pred = sum(len(p) for p in preds)
    n_spur = sum(len(p - r) for p, r in zip(preds, refs))
    out["sound_events_overall"] = {"detections": n_pred, "spurious_detections": n_spur,
                                   "spurious_share": n_spur / n_pred if n_pred else None}

    # ── Flagged cases: counts and examples ─────────────────────────────────
    import csv
    flagged_path = ev.OUTPUT_DIR / "images" / "prompt_checks_flagged.csv"
    with open(flagged_path, encoding="utf-8") as f:
        flagged = list(csv.DictReader(f))
    by_check: dict[str, list] = {}
    for row in flagged:
        by_check.setdefault(row["check"], []).append(row)
    out["flagged"] = {}
    for check, rows in by_check.items():
        entry = {"count": len(rows),
                 "examples": [{"file": r["file"], "detail": r["detail"], "prompt": r["prompt"]}
                              for r in rows[:N_EXAMPLES]]}
        if check in ("spurious sound event in prompt", "acoustic wording (rule 2)"):
            details = Counter(w.strip() for r in rows for w in r["detail"].split(","))
            entry["most_common"] = dict(details.most_common(15))
        if check in ("music mentioned despite no_music", "genre named despite uncertain"):
            entry["examples"] = [{"file": r["file"], "detail": r["detail"], "prompt": r["prompt"]}
                                 for r in rows]      # few cases: list all for manual review
        out["flagged"][check] = entry

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
