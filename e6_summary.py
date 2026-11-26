"""
e6_summary.py
-------------
Collects the figures needed to write up Experiment 6 (image generation), the
End-to-End Examples and the parts of the bias analysis that bias_tests.json
does not contain, into one small file, e6_summary.json. No models are loaded.

Reads:
  evaluation/images/per_file.csv                     CLIPScore per image (evaluation.py --images)
  generated_prompts/evaluation/                      prompt token counts
  transcriptions/evaluation/asr_wer_results.json     WER per clip
  sound_event_labels/evaluation/acm_prf_results.json sound event F1 per clip
  genre_labels/evaluation/                           top genre guess per clip

Also proposes candidate clips for the four hand-picked pipeline traces in
make_examples.py (success, wrong genre, speech failure, errors everywhere),
since the clips used before may no longer show what the text describes.

Usage: python e6_summary.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

import evaluation as ev

PER_FILE = Path("evaluation/images/per_file.csv")
PROMPTS  = Path("generated_prompts/evaluation")
WER      = Path("transcriptions/evaluation/asr_wer_results.json")
ACM      = Path("sound_event_labels/evaluation/acm_prf_results.json")
GENRE    = Path("genre_labels/evaluation")
OUT      = Path("e6_summary.json")


def describe(x) -> dict:
    x = np.asarray(x, dtype=float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else None,
            "median": float(np.median(x)),
            "q1": float(np.percentile(x, 25)), "q3": float(np.percentile(x, 75)),
            "min": float(x.min()), "max": float(x.max())}


def mwu(a, b) -> dict:
    if len(a) < 2 or len(b) < 2:
        return {}
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"U": float(u), "p": float(p),
            "rank_biserial": float(2 * u / (len(a) * len(b)) - 1)}


def kruskal(groups: dict) -> dict:
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    h, p = stats.kruskal(*groups.values())
    n, k = sum(len(v) for v in groups.values()), len(groups)
    return {"H": float(h), "p": float(p), "groups": k, "n": n,
            "eta2_H": float((h - k + 1) / (n - k))}


def main() -> None:
    with open(PER_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    wer = json.loads(WER.read_text(encoding="utf-8"))["per_file"]
    acm = json.loads(ACM.read_text(encoding="utf-8"))["per_file"]

    for r in rows:
        r["clipscore"] = float(r["clipscore"])
        p = ev._load_quiet(PROMPTS / f"{r['stem']}.json") or {}
        r["tokens"] = p.get("clip_tokens")
        g = ev._load_quiet(GENRE / f"{r['stem']}.json") or {}
        r["raw_top_genre"] = g.get("raw_top_genre")
        r["wer"] = wer.get(r["file"], {}).get("wer")
        a = acm.get(r["file"], {})
        r["sfx_f1"] = a.get("f1")
        r["sfx_pred"], r["sfx_ref"] = a.get("predicted", []), a.get("reference", [])
        r["spurious_in_prompt"] = any(
            (pat := ev._event_pattern(lbl)) and pat.search(r["prompt"])
            for lbl in r["sfx_pred"] if lbl not in r["sfx_ref"])
        r["genre_named"] = bool(r["pipeline_genre"]) and bool(
            ev._genre_pattern(r["pipeline_genre"]).search(r["prompt"]))
        r["has_music"] = r["contains_music"] == "True"

    cs = np.array([r["clipscore"] for r in rows])
    out: dict = {"clipscore": {**describe(cs),
                               "cosine_min": float(cs.min() / ev.CLIPSCORE_WEIGHT),
                               "cosine_max": float(cs.max() / ev.CLIPSCORE_WEIGHT)}}

    over = [r["clipscore"] for r in rows if r["tokens"] and r["tokens"] > 77]
    out["overlong_prompts"] = describe(over)

    # ── CLIPScore by outcome of earlier stages ──────────────────────────────
    sel = lambda f: [r["clipscore"] for r in rows if f(r)]
    groups = {
        "genre_correct":   sel(lambda r: r["pipeline_genre"] and r["pipeline_genre"] == r["true_genre"]),
        "genre_incorrect": sel(lambda r: r["pipeline_genre"] and r["pipeline_genre"] != r["true_genre"]),
        "genre_uncertain": sel(lambda r: r["pipeline_status"] == "uncertain"),
        "no_music_detected": sel(lambda r: r["pipeline_status"] == "no_music"),
        "spurious_event_in_prompt":    sel(lambda r: r["spurious_in_prompt"]),
        "no_spurious_event_in_prompt": sel(lambda r: not r["spurious_in_prompt"]),
        "genre_named_in_prompt":     sel(lambda r: r["genre_named"]),
        "genre_not_named_in_prompt": sel(lambda r: r["pipeline_genre"] and not r["genre_named"]),
        "contains_music":  sel(lambda r: r["has_music"]),
        "no_music":        sel(lambda r: not r["has_music"]),
    }
    out["groups"] = {k: describe(v) for k, v in groups.items()}
    out["tests"] = {
        "genre_correct_vs_incorrect": mwu(groups["genre_correct"], groups["genre_incorrect"]),
        "spurious_vs_none": mwu(groups["spurious_event_in_prompt"], groups["no_spurious_event_in_prompt"]),
        "genre_named_vs_not": mwu(groups["genre_named_in_prompt"], groups["genre_not_named_in_prompt"]),
        "music_vs_no_music": mwu(groups["contains_music"], groups["no_music"]),
    }
    pairs = [(r["sfx_f1"], r["clipscore"]) for r in rows if r["sfx_f1"] is not None]
    rho, p = stats.spearmanr(*zip(*pairs))
    out["tests"]["spearman_sfx_f1_vs_clipscore"] = {"rho": float(rho), "p": float(p), "n": len(pairs)}
    pairs = [(r["wer"], r["clipscore"]) for r in rows if r["wer"] is not None]
    rho, p = stats.spearmanr(*zip(*pairs))
    out["tests"]["spearman_wer_vs_clipscore"] = {"rho": float(rho), "p": float(p), "n": len(pairs)}
    pairs = [(r["tokens"], r["clipscore"]) for r in rows if r["tokens"]]
    rho, p = stats.spearmanr(*zip(*pairs))
    out["tests"]["spearman_tokens_vs_clipscore"] = {"rho": float(rho), "p": float(p), "n": len(pairs)}

    # ── Rank-based examples (as in evaluation.py's end_to_end_examples) ─────
    ranked = sorted(rows, key=lambda r: r["clipscore"])
    show = lambda r: {"stem": r["stem"], "clipscore": round(r["clipscore"], 3), "prompt": r["prompt"]}
    out["examples_by_rank"] = {
        "highest": show(ranked[-1]), "median": show(ranked[len(ranked) // 2]),
        "lowest": show(ranked[0]),
        "lowest_five": [show(r) for r in ranked[:5]],
        "highest_five": [show(r) for r in ranked[-5:][::-1]],
    }

    # ── Genre classifier accuracy per recording, top guess (bias section) ───
    by_rec: dict = {}
    for r in rows:
        if r["has_music"]:
            by_rec.setdefault((r["true_genre"], r["music_recording"]), []).append(
                r["raw_top_genre"] == r["true_genre"])
    acc_by_genre: dict = {}
    for (g, _), hits in by_rec.items():
        acc_by_genre.setdefault(g, []).append(sum(hits) / len(hits))
    out["genre_accuracy_per_recording_test"] = kruskal(acc_by_genre)

    # ── Candidate clips for make_examples.py ────────────────────────────────
    def cand(f, key, n=5):
        picked = sorted([r for r in rows if f(r)], key=key)[:n]
        return [{"stem": r["stem"], "wer": r["wer"], "sfx_f1": r["sfx_f1"],
                 "true_genre": r["true_genre"], "pipeline": r["pipeline_genre"] or r["pipeline_status"],
                 "clipscore": round(r["clipscore"], 3), "prompt": r["prompt"]} for r in picked]
    ok_wer = lambda r: r["wer"] is not None and r["wer"] <= 0.1
    out["trace_candidates"] = {
        "success": cand(lambda r: ok_wer(r) and (r["sfx_f1"] or 0) >= 0.67 and r["pipeline_genre"]
                        and r["pipeline_genre"] == r["true_genre"] and r["genre_named"],
                        key=lambda r: -r["clipscore"]),
        "partial_wrong_genre": cand(lambda r: ok_wer(r) and (r["sfx_f1"] or 0) >= 0.5
                                    and r["pipeline_genre"] and r["pipeline_genre"] != r["true_genre"]
                                    and r["genre_named"], key=lambda r: -r["clipscore"]),
        "speech_failure": cand(lambda r: r["wer"] is not None, key=lambda r: -r["wer"]),
        "errors_everywhere": cand(lambda r: r["wer"] is not None and r["wer"] >= 0.2
                                  and r["sfx_f1"] == 0 and r["sfx_pred"]
                                  and r["pipeline_genre"] and r["pipeline_genre"] != r["true_genre"]
                                  and r["genre_named"], key=lambda r: -r["wer"]),
    }

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
