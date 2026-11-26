"""
tune_gate_threshold.py
----------------------
Separate experiment: selects the music-presence gate threshold on the tuning
set, which shares no source clips with the evaluation dataset.

Tuning set
----------
  Built beforehand by dataset_builder.py into tuning_dataset/, with the same
  mixing code and levels as the evaluation dataset and the same share of
  clips without music:

    python dataset_builder.py --n 200 --seed 7 --music-split train \
        --output-dir tuning_dataset --exclude-dataset evaluation_dataset \
        --librispeech-subsets test-clean dev-clean dev-other

  - Dialogue and sound effects: clips NOT used in evaluation_dataset/.
    Dialogue includes dev-other because the evaluation set uses almost all
    usable clean utterances; no WER is computed on the tuning set.
  - Music: GTZAN's training portion (disjoint from the held-out clips used
    for evaluation). This is appropriate for tuning the gate because the gate
    uses AST, which was not trained on GTZAN; only the genre classifier was.

  Disjointness from the evaluation set is re-checked here before tuning.

Selection rule (fixed in advance)
---------------------------------
  The threshold with the highest F1 on the tuning set. If several thresholds
  tie, the middle of the tied range is taken, as it is furthest from both
  failure modes.

Output (threshold_tuning/)
--------------------------
  scores.csv                 music-presence score of every tuning clip
  results.json               chosen threshold, tuning-set metrics, AUC
  threshold_sweep.png/.pdf   precision, recall and F1 across thresholds
  score_distribution.png/.pdf

Usage
-----
  python tune_gate_threshold.py
  python tune_gate_threshold.py --tuning-dir tuning_dataset
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import genre_classification_module as gen
from dataset_builder import load_metadata_records
from evaluation import (
    INK_2, MUTED, SERIES, _save, _style, _write_csv, roc_curve,
)


# ── Settings ───────────────────────────────────────────────────────────────────
OUTPUT_DIR      = Path("threshold_tuning")
TUNING_DIR      = Path("tuning_dataset")
EVALUATION_DIR  = Path("evaluation_dataset")
THRESHOLD_GRID  = np.round(np.arange(0.001, 1.0, 0.001), 3)


# ══════════════════════════════════════════════════════════════════════════════
# Disjointness check
# ══════════════════════════════════════════════════════════════════════════════
def source_ids(records: list[tuple[Path, dict]]) -> dict[str, set[str]]:
    """IDs of every source clip used by a dataset."""
    used = {"dialogue": set(), "sfx": set(), "music": set()}
    for _, meta in records:
        used["dialogue"].add(Path(meta["dialogue"]["source_file"]).stem)
        used["sfx"].add(Path(meta["sfx"]["source_file"]).stem)
        if meta.get("music"):
            used["music"].add(Path(meta["music"]["source_file"]).stem)
    return used


def check_disjoint(tuning: dict[str, set[str]], evaluation: dict[str, set[str]]) -> None:
    """Stop if the tuning set shares any source clip with the evaluation set."""
    overlaps = {k: tuning[k] & evaluation[k] for k in tuning}
    if any(overlaps.values()):
        details = ", ".join(f"{k}: {len(v)}" for k, v in overlaps.items() if v)
        raise SystemExit(f"[Tune] Tuning set overlaps the evaluation set ({details}). "
                         "Rebuild it with --exclude-dataset evaluation_dataset.")
    print("[Tune] Disjointness check passed: no source clip is shared with the "
          "evaluation set.")


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════
def gate_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    pred = s > threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "accuracy": (tp + tn) / len(y),
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def choose_threshold(y: np.ndarray, s: np.ndarray) -> tuple[float, list[float]]:
    """Highest F1; ties resolved by taking the middle of the tied range."""
    f1s = np.array([gate_metrics(y, s, t)["f1"] for t in THRESHOLD_GRID])
    tied = THRESHOLD_GRID[f1s >= f1s.max() - 1e-12]
    chosen = float(np.round(np.median(tied), 3))
    return chosen, [float(tied.min()), float(tied.max())]


# ══════════════════════════════════════════════════════════════════════════════
# Figures
# ══════════════════════════════════════════════════════════════════════════════
def plot_sweep(y, s, chosen, original):
    rows = [gate_metrics(y, s, t) for t in THRESHOLD_GRID]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for k, (key, label) in enumerate((("precision", "Precision"),
                                      ("recall", "Recall"), ("f1", "F1"))):
        ax.plot(THRESHOLD_GRID, [r[key] for r in rows], color=SERIES[k],
                linewidth=2, label=label)
    ax.axvline(chosen, color=INK_2, linewidth=1.2, linestyle="--")
    ax.annotate(f"chosen {chosen}", (chosen, 0.04), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=INK_2)
    if abs(original - chosen) > 1e-9:
        ax.axvline(original, color=MUTED, linewidth=1, linestyle=":")
        ax.annotate(f"previous {original}", (original, 0.12), xytext=(-4, 0),
                    textcoords="offset points", ha="right", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(THRESHOLD_GRID[0], 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Music-presence threshold (log scale)")
    ax.set_ylabel("Score (tuning set)")
    ax.set_title("Gate threshold tuning: precision, recall and F1")
    ax.legend(loc="center left")
    _save(fig, OUTPUT_DIR / "threshold_sweep")


def plot_distribution(y, s, chosen):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bins = np.logspace(np.log10(max(1e-4, s.min() * 0.9)), 0, 30)
    ax.hist(s[y == 1], bins=bins, histtype="step", linewidth=2,
            color=SERIES[0], label="Contains music")
    ax.hist(s[y == 0], bins=bins, histtype="step", linewidth=2,
            color=SERIES[1], label="No music")
    ax.axvline(chosen, color=INK_2, linewidth=1.2, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("AST Music score (log scale)")
    ax.set_ylabel("Clips")
    ax.set_title("Gate threshold tuning: score distribution")
    ax.legend(loc="upper left")
    _save(fig, OUTPUT_DIR / "score_distribution")


# ══════════════════════════════════════════════════════════════════════════════
# Experiment
# ══════════════════════════════════════════════════════════════════════════════
def main(tuning_dir: Path) -> None:
    _style()

    tuning_records = load_metadata_records(tuning_dir)
    if not tuning_records:
        raise SystemExit(f"[Tune] No tuning set found at '{tuning_dir}'. "
                         "Build it with dataset_builder.py first (see the docstring).")
    eval_records = load_metadata_records(EVALUATION_DIR)
    if eval_records:
        check_disjoint(source_ids(tuning_records), source_ids(eval_records))
    else:
        print(f"[Tune] Warning: no evaluation set at '{EVALUATION_DIR}'; "
              "disjointness not checked.")

    info_path = tuning_dir / "dataset_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}

    detector = gen.load_music_detector()
    rows = []
    for k, (audio_path, meta) in enumerate(tuning_records, start=1):
        is_music = bool(meta["contains_music"])
        try:
            # Same loading path as the evaluation run (16 kHz mono from the file).
            score = gen.detect_music_presence(detector, gen.load_audio(audio_path))
        except Exception as e:
            print(f"[Tune] Skipping '{audio_path.name}': {e}")
            continue
        rows.append({
            "file":           audio_path.name,
            "dialogue_subset": meta["dialogue"]["source_subset"],
            "is_music":       int(is_music),
            "music_presence": round(score, 6),
        })
        print(f"[Tune] ({k}/{len(tuning_records)}) music={is_music!s:<5} "
              f"score={score:.4f}")

    y = np.array([r["is_music"] for r in rows])
    s = np.array([r["music_presence"] for r in rows])

    original = gen.MUSIC_PRESENCE_THRESHOLD
    chosen, tied_range = choose_threshold(y, s)
    _, _, auc = roc_curve(y, s)

    results = {
        "selection_rule":     "maximum F1 on the tuning set; middle of tied range",
        "chosen_threshold":   chosen,
        "tied_range":         tied_range,
        "previous_threshold": original,
        "tuning_set": {
            "directory":  str(tuning_dir),
            "n": len(rows), "n_music": int(y.sum()), "n_no_music": int((1 - y).sum()),
            "build_info": info,
        },
        "tuning_roc_auc":      auc,
        "metrics_at_chosen":   gate_metrics(y, s, chosen),
        "metrics_at_previous": gate_metrics(y, s, original),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUTPUT_DIR / "scores.csv", rows)
    with open(OUTPUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    plot_sweep(y, s, chosen, original)
    plot_distribution(y, s, chosen)

    at_c, at_o = results["metrics_at_chosen"], results["metrics_at_previous"]
    print("\n[Tune] ── Result ──────────────────────────────────────────────")
    print(f"  Tuning set: {len(rows)} clips ({int(y.sum())} music, "
          f"{int((1 - y).sum())} no music), ROC-AUC {auc:.3f}")
    print(f"  Previous threshold {original}:  P {at_o['precision']:.3f}  "
          f"R {at_o['recall']:.3f}  F1 {at_o['f1']:.3f}")
    print(f"  Chosen threshold   {chosen}:  P {at_c['precision']:.3f}  "
          f"R {at_c['recall']:.3f}  F1 {at_c['f1']:.3f}  "
          f"(tied range {tied_range[0]}–{tied_range[1]})")
    print(f"\n  Next: set MUSIC_PRESENCE_THRESHOLD = {chosen} in "
          "genre_classification_module.py, then run the evaluation.")
    print(f"[Tune] Saved to '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune the music-presence gate threshold")
    parser.add_argument("--tuning-dir", type=Path, default=TUNING_DIR,
                        help=f"prebuilt tuning set (default {TUNING_DIR})")
    args = parser.parse_args()
    main(args.tuning_dir)
