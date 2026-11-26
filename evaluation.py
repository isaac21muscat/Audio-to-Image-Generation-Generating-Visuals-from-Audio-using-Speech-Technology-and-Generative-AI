"""
evaluation.py
-------------
Collects every evaluation metric from the pipeline and saves them, with
figures, to the evaluation/ folder.

Default run (fast, no models loaded)
------------------------------------
Reads the results each module saved in evaluation mode and produces:

  evaluation/
    summary.json, summary.csv          all headline metrics
    asr/            per-file WER table, WER distribution, error types
    sound_events/   per-file and per-label tables, P/R/F1 averages,
                    per-file F1 distribution, most frequent false
                    positives and missed labels
    music/          per-file table, gate confusion matrix, gate ROC curve
                    (with AUC), music-presence score distribution, gate
                    precision/recall across thresholds, genre outcomes,
                    genre confusion matrices, confidence vs. entropy
    prompts/        prompt length distribution (words and CLIP tokens)

  Figures are saved as .png (300 dpi) and .pdf (vector, best for LaTeX).

Optional: --baselines (slow, loads the models)
----------------------------------------------
Runs each branch on the same source clips WITHOUT mixing, and the genre
model on every mixed music clip with the gate set aside. This separates
errors caused by the other sources from the models' own errors:
    evaluation/baselines/baselines.json, clean_vs_mixed.png

  - ASR: reuses the results of `python asr_module.py --mode clean` if they
    exist (transcriptions/clean_reference/), so the clean and mixed WER
    come from exactly the same code; otherwise Whisper is run here.
  - Sound events: CNN14 on each clip's original FSD50K file.
  - Genre: each held-out GTZAN recording classified once, unmixed
    (accuracy reported per recording), and every mixed music clip
    classified with the gate bypassed.

Optional: --conditions (loads CLIP)
-----------------------------------
Compares the three prompt sources of prompt_generation_module.py on the clips
generated for all of them (e.g. the human-evaluation sample):
    llm (the pipeline), template (no-LLM baseline), oracle (LLM on ground truth)
For every image it computes
  - CLIPScore against its own prompt (as in --images),
  - CLIPScore against the ORACLE prompt of the same clip, i.e. against a
    description of what the audio actually contains. Unlike the first score,
    this one drops when an upstream error puts the wrong content in the image;
  - CLIP image-image cosine similarity with the oracle image of the same clip.
The llm and template conditions are compared with paired Wilcoxon
signed-rank tests (one pair per clip):
    evaluation/conditions/

Optional: --images (loads CLIP)
-------------------------------
CLIPScore for every generated image against its prompt, bias analysis
(genre passed to the LLM, true genre, speaker gender; plus WER by speaker
gender), keyword-based prompt checks, and an end-to-end example figure:
    evaluation/images/

  Independence: each GTZAN recording appears in 8 mixes and each speaker in
  several clips, so clips are not independent observations. The primary
  bias tests therefore average within each recording or speaker first and
  test the unit means; the clip-level tests are kept for comparison.

Note on the threshold figure: gate_threshold_sweep shows how the gate would
behave at other thresholds. It is descriptive only. Choosing a threshold
from it would mean tuning on the evaluation set.

Requirements
------------
  pip install matplotlib            (default run)
  pip install scipy                 (--images: significance tests)
  The pipeline modules' own requirements apply for --baselines and --images.

Usage
-----
  python evaluation.py
  python evaluation.py --baselines
  python evaluation.py --baselines --images
  python evaluation.py --conditions
"""

import argparse
import csv
import gc
import json
import re
import textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures to files; no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ── Input locations (written by each module in evaluation mode) ────────────────
# Each module writes its outputs here when run with --mode evaluation; this
# script only reads them, so it never changes the pipeline's results.
ASR_RESULTS      = Path("transcriptions/evaluation/asr_wer_results.json")
ASR_CLEAN_RESULTS = Path("transcriptions/clean_reference/asr_wer_results.json")
ACM_RESULTS      = Path("sound_event_labels/evaluation/acm_prf_results.json")
GENRE_RESULTS    = Path("genre_labels/evaluation/genre_eval_results.json")
GENRE_FILES_DIR  = Path("genre_labels/evaluation")
PROMPTS_DIR      = Path("generated_prompts/evaluation")
IMAGES_DIR       = Path("generated_images/evaluation")
DATASET_INFO     = Path("evaluation_dataset/dataset_info.json")

# ── Output ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path("evaluation")
FIG_FORMATS = ("png", "pdf")
FIG_DPI     = 300

# The ten GTZAN genres, in the normalised form used everywhere (see
# _normalise_genre); also the row/column order of the confusion matrices.
GENRE_CLASSES = (
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
)

# ── Figure palette (validated categorical order; sequential blue ramp) ─────────
# One fixed palette for every figure, so the thesis figures look consistent.
# SERIES colours are always used in this order; SEQ_RAMP is for heatmaps.
SURFACE = "#ffffff"
INK     = "#0b0b0b"   # primary text
INK_2   = "#52514e"   # secondary text
MUTED   = "#898781"   # axis labels, reference lines
GRID    = "#e1e0d9"
AXIS    = "#c3c2b7"
SERIES  = ["#2a78d6", "#eb6834", "#1baf7a"]   # blue, orange, aqua (in this order)
SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
            "#256abf", "#184f95", "#0d366b"]


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def _style() -> None:
    """Apply the shared figure style (also used by tune_gate_threshold.py)."""
    plt.rcParams.update({
        "figure.facecolor":  SURFACE,
        "axes.facecolor":    SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor":    AXIS,
        "axes.labelcolor":   INK_2,
        "axes.titlecolor":   INK,
        "axes.titlesize":    11,
        "axes.titleweight":  "bold",
        "axes.titlelocation": "left",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.axisbelow":    True,
        "axes.grid":         True,
        "grid.color":        GRID,
        "grid.linewidth":    0.6,
        "xtick.color":       MUTED,
        "ytick.color":       MUTED,
        "text.color":        INK,
        "font.family":       "sans-serif",
        "font.size":         9,
        "legend.frameon":    False,
        "legend.fontsize":   8,
    })


def _save(fig, path_no_ext: Path) -> None:
    """Save a figure as every format in FIG_FORMATS (PNG for viewing, PDF for LaTeX), then close it."""
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in FIG_FORMATS:
        fig.savefig(path_no_ext.with_suffix(f".{ext}"), dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _load_json(path: Path):
    """Load a JSON file, or return None (with a message) if it does not exist."""
    if not path.exists():
        print(f"[Eval] Not found, skipping: {path}")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of dicts as a CSV table (columns from the first row). Nothing is written for no rows."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _bar_labels(ax, bars, fmt: str = "{:.2f}") -> None:
    """Print each bar's value just above it."""
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, color=INK_2)


def _heatmap(matrix: np.ndarray, row_labels, col_labels, title: str,
             xlabel: str, ylabel: str, path: Path) -> None:
    """
    Save a count matrix (e.g. a confusion matrix) as a heatmap with the
    count written in each non-empty cell.

    The figure grows with the number of classes. Cell text switches to white
    on dark cells (above 55% of the maximum) so it stays readable.
    """
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    size = max(3.2, 0.45 * len(col_labels) + 1.8)
    fig, ax = plt.subplots(figsize=(size + 0.8, size))
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(1, matrix.max()))
    ax.grid(False)
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    threshold = matrix.max() * 0.55
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if v:
                ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=8,
                        color=SURFACE if v > threshold else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=MUTED)
    cbar.outline.set_edgecolor(AXIS)
    _save(fig, path)


def _normalise_genre(label) -> str | None:
    """Same normalisation as genre_classification_module ('Hip-Hop' → 'hiphop'); None stays None."""
    return re.sub(r"[^a-z]", "", label.lower()) if label else None


def _music_recording_id(combined_file: str) -> str | None:
    """
    GTZAN recording ID of a combined clip, e.g. 'blues.00012'. Read from the
    dataset metadata; falls back to the last field of the filename
    (<dialogue_id>_<sfx_id>_<music_id>.wav).
    """
    stem = Path(combined_file).stem
    meta_path = Path("evaluation_dataset/metadata") / f"{stem}.json"
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as f:
            music = json.load(f).get("music") or {}
        if music.get("source_file"):
            return Path(music["source_file"]).stem
    last = stem.split("_")[-1]
    return None if last == "nomusic" else last


def _trapezoid(y, x) -> float:
    """Area under a curve. np.trapz was renamed np.trapezoid in NumPy 2; works with both."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def roc_curve(y_true: np.ndarray, scores: np.ndarray):
    """
    ROC curve points and AUC (threshold-independent separability).

    Clips are sorted by score (highest first) and the true/false positive
    rates are accumulated. A point is only taken where the score changes,
    so tied scores move the curve diagonally, as they should.

    Args:
        y_true: 1 for positive (contains music), 0 for negative.
        scores: higher = more likely positive.

    Returns:
        (fpr, tpr, auc), or (None, None, None) if only one class is present.
    """
    order = np.argsort(-scores, kind="mergesort")
    y, s = y_true[order], scores[order]
    pos, neg = y.sum(), len(y) - y.sum()
    if pos == 0 or neg == 0:
        return None, None, None
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    idx = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tpr = np.r_[0.0, tps[idx] / pos]
    fpr = np.r_[0.0, fps[idx] / neg]
    return fpr, tpr, _trapezoid(tpr, fpr)


def _free_gpu() -> None:
    """Release GPU memory after a model is deleted, so the next model fits."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ══════════════════════════════════════════════════════════════════════════════
# ASR
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_asr(summary: dict) -> None:
    """
    ASR results: headline WER figures, per-file table, WER histogram and
    error-type bar chart. Adds summary["asr"].

    Corpus WER (all errors / all reference words) is the headline figure;
    the mean and median of the per-file WERs are reported alongside it,
    because a few files with many insertions pull the mean up.
    """
    data = _load_json(ASR_RESULTS)
    if not data:
        return
    out = OUTPUT_DIR / "asr"
    per_file = data["per_file"]
    wers = np.array([v["wer"] for v in per_file.values()])

    summary["asr"] = {
        "files":           data["files_evaluated"],
        "corpus_wer":      data["corpus_wer"],
        "mean_wer":        data["mean_wer"],
        "median_wer":      float(np.median(wers)),
        "substitutions":   data["substitutions"],
        "deletions":       data["deletions"],
        "insertions":      data["insertions"],
        "reference_words": data["reference_words"],
    }

    _write_csv(out / "per_file_wer.csv", [
        {"file": name, "wer": round(v["wer"], 4), "substitutions": v["substitutions"],
         "deletions": v["deletions"], "insertions": v["insertions"],
         "reference_words": v["reference_words"]}
        for name, v in sorted(per_file.items())
    ])

    # WER distribution
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(wers * 100, bins=20, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(data["corpus_wer"] * 100, color=INK_2, linewidth=1.2, linestyle="--")
    ax.annotate(f"Corpus WER {data['corpus_wer'] * 100:.1f}%",
                (data["corpus_wer"] * 100, ax.get_ylim()[1] * 0.92),
                xytext=(5, 0), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xlabel("Word error rate per file (%)")
    ax.set_ylabel("Files")
    ax.set_title("ASR: word error rate per file")
    _save(fig, out / "wer_distribution")

    # Error types
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    bars = ax.bar(["Substitutions", "Deletions", "Insertions"],
                  [data["substitutions"], data["deletions"], data["insertions"]],
                  width=0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    _bar_labels(ax, bars, "{:.0f}")
    ax.set_ylabel("Word errors (all files)")
    ax.set_title("ASR: error types")
    ax.grid(axis="x", visible=False)
    _save(fig, out / "error_types")
    print("[Eval] ASR done.")


# ══════════════════════════════════════════════════════════════════════════════
# Sound events
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_sound_events(summary: dict) -> None:
    """
    Sound-event results: micro, macro and samples-averaged P/R/F1, per-file
    and per-label tables, per-file F1 histogram, and the labels most often
    falsely predicted or missed. Adds summary["sound_events"].

      micro:   pools every decision, so frequent labels dominate.
      macro:   averages per label, so rare labels count equally.
      samples: averages per clip.
    """
    data = _load_json(ACM_RESULTS)
    if not data:
        return
    out = OUTPUT_DIR / "sound_events"

    summary["sound_events"] = {
        "files": data["files_evaluated"],
        **{f"{avg}_{m}": data[avg][m]
           for avg in ("micro", "macro", "samples")
           for m in ("precision", "recall", "f1")},
        # Hierarchy-aware micro scores (see audio_classification_module.py).
        **{f"{scheme}_micro_{m}": block["micro"][m]
           for scheme, block in (data.get("hierarchy_aware") or {}).items()
           for m in ("precision", "recall", "f1")},
    }

    _write_csv(out / "per_file.csv", [
        {"file": name, "precision": round(v["precision"], 4),
         "recall": round(v["recall"], 4), "f1": round(v["f1"], 4),
         "tp": v["tp"], "fp": v["fp"], "fn": v["fn"],
         "reference": "; ".join(v["reference"]), "predicted": "; ".join(v["predicted"])}
        for name, v in sorted(data["per_file"].items())
    ])
    # Labels sorted by how often they occur in the reference (tp + fn).
    _write_csv(out / "per_label.csv", [
        {"label": lbl, "precision": round(v["precision"], 4),
         "recall": round(v["recall"], 4), "f1": round(v["f1"], 4),
         "tp": v["tp"], "fp": v["fp"], "fn": v["fn"]}
        for lbl, v in sorted(data["per_label"].items(),
                             key=lambda kv: kv[1]["tp"] + kv[1]["fn"], reverse=True)
    ])

    # Averages: micro / macro / samples × P / R / F1
    averages = ("micro", "macro", "samples")
    metrics = ("precision", "recall", "f1")
    x = np.arange(len(averages))
    width = 0.26
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for k, m in enumerate(metrics):
        bars = ax.bar(x + (k - 1) * width, [data[a][m] for a in averages], width,
                      color=SERIES[k], edgecolor=SURFACE, linewidth=2,
                      label=m.capitalize() if m != "f1" else "F1")
        _bar_labels(ax, bars)
    ax.set_xticks(x, ["Micro", "Macro", "Samples"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Sound events: precision, recall and F1")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=3)
    _save(fig, out / "prf_averages")

    # Per-file F1 distribution
    f1s = [v["f1"] for v in data["per_file"].values()]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(f1s, bins=np.linspace(0, 1, 21), color=SERIES[0],
            edgecolor=SURFACE, linewidth=1.5)
    ax.set_xlabel("F1 per file")
    ax.set_ylabel("Files")
    ax.set_title("Sound events: F1 per file")
    _save(fig, out / "f1_distribution")

    # Most frequent false positives / missed labels
    for key, title, fname in (("fp", "most frequent false positives", "top_false_positives"),
                              ("fn", "most frequently missed labels", "top_missed_labels")):
        top = sorted(((lbl, v[key]) for lbl, v in data["per_label"].items() if v[key]),
                     key=lambda t: t[1], reverse=True)[:15]
        if not top:
            continue
        # Long labels shortened to fit; reversed so the largest bar is on top.
        labels = [(l if len(l) <= 38 else l[:36] + "…") for l, _ in top][::-1]
        counts = [c for _, c in top][::-1]
        fig, ax = plt.subplots(figsize=(6.5, 0.28 * len(top) + 1.2))
        bars = ax.barh(labels, counts, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        for b in bars:
            ax.annotate(str(int(b.get_width())), (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK_2)
        ax.set_xlabel("Files")
        ax.set_title(f"Sound events: {title}")
        ax.grid(axis="y", visible=False)
        _save(fig, out / fname)
    print("[Eval] Sound events done.")


# ══════════════════════════════════════════════════════════════════════════════
# Music gate + genre
# ══════════════════════════════════════════════════════════════════════════════
def _load_genre_files() -> list[dict]:
    """
    Per-file outputs of the music branch in evaluation mode. Only files with
    ground truth ("true_is_music") are kept, which skips the summary file.
    """
    rows = []
    if not GENRE_FILES_DIR.exists():
        return rows
    for p in sorted(GENRE_FILES_DIR.glob("*.json")):
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and "source_file" in d and "true_is_music" in d:
            rows.append(d)
    return rows


def evaluate_music(summary: dict) -> None:
    """
    Music gate and genre results. Adds summary["music"].

    Gate: confusion matrix, ROC curve with AUC (the operating point at the
    chosen threshold marked), score distribution, and precision/recall
    across thresholds (descriptive only; the threshold was chosen on the
    separate tuning set).

    Genre: outcome of every music clip (correct / wrong / rejected / gated
    out), confusion matrices for the accepted clips and for the top guess of
    every clip past the gate, confidence vs. entropy scatter, and per-genre
    and per-recording tables.
    """
    data = _load_json(GENRE_RESULTS)
    files = _load_genre_files()
    if not data or not files:
        return
    out = OUTPUT_DIR / "music"
    # Thresholds are read from the results file, i.e. the values actually
    # used in the evaluation run, not the module's current settings.
    threshold = data["thresholds"]["music_presence"]
    min_conf = data["thresholds"]["min_confidence"]
    max_ent = data["thresholds"]["max_entropy"]

    _write_csv(out / "per_file.csv", [
        {"file": d["source_file"], "true_is_music": d["true_is_music"],
         "music_presence": round(d["music_presence"], 4), "status": d["status"],
         "true_genre": d.get("true_genre"), "top_genre": d.get("top_genre"),
         "raw_top_genre": d.get("raw_top_genre"),
         "confidence": None if d.get("confidence") is None else round(d["confidence"], 4),
         "entropy": None if d.get("entropy") is None else round(d["entropy"], 4)}
        for d in files
    ])

    y = np.array([1 if d["true_is_music"] else 0 for d in files])
    s = np.array([d["music_presence"] for d in files])

    # ── Gate: confusion matrix ─────────────────────────────────────────────
    # Rows: actual, columns: predicted, positive class first.
    # (g is used again in the summary at the end of this function.)
    g = data["music_gate"]
    cm = np.array([[g["tp"], g["fn"]], [g["fp"], g["tn"]]])
    _heatmap(cm, ["Music", "No music"], ["Music", "No music"],
             "Music gate: confusion matrix", "Predicted", "Actual",
             out / "gate_confusion_matrix")

    # ── Gate: ROC curve ────────────────────────────────────────────────────
    fpr, tpr, auc = roc_curve(y, s)
    if auc is not None:
        # Operating point: where the chosen threshold sits on the curve
        # (same "score > threshold" rule as the pipeline).
        op_tpr = ((s > threshold) & (y == 1)).sum() / max(1, (y == 1).sum())
        op_fpr = ((s > threshold) & (y == 0)).sum() / max(1, (y == 0).sum())
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
        ax.plot(fpr, tpr, color=SERIES[0], linewidth=2, label=f"AST Music tag (AUC {auc:.3f})")
        ax.plot(op_fpr, op_tpr, "o", markersize=8, color=SERIES[1],
                markeredgecolor=SURFACE, markeredgewidth=2,
                label=f"Threshold {threshold}")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate (recall)")
        ax.set_title("Music gate: ROC curve")
        ax.legend(loc="lower right")
        _save(fig, out / "gate_roc_curve")

    # ── Gate: score distribution ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bins = np.linspace(0, 1, 26)
    ax.hist(s[y == 1], bins=bins, histtype="step", linewidth=2,
            color=SERIES[0], label="Contains music")
    ax.hist(s[y == 0], bins=bins, histtype="step", linewidth=2,
            color=SERIES[1], label="No music")
    ax.axvline(threshold, color=INK_2, linewidth=1.2, linestyle="--")
    ax.annotate(f"Threshold {threshold}", (threshold, ax.get_ylim()[1] * 0.92),
                xytext=(5, 0), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xlabel("AST Music score (averaged over the clip)")
    ax.set_ylabel("Clips")
    ax.set_title("Music gate: score distribution")
    ax.legend(loc="upper right")
    _save(fig, out / "gate_score_distribution")

    # ── Gate: precision / recall across thresholds (descriptive only) ──────
    thresholds = np.linspace(0, 1, 101)
    prec, rec = [], []
    for t in thresholds:
        pred = s > t
        tp = (pred & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        # Precision is undefined when nothing is predicted: NaN leaves a gap.
        prec.append(tp / (tp + fp) if tp + fp else np.nan)
        rec.append(tp / max(1, (y == 1).sum()))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(thresholds, prec, color=SERIES[0], linewidth=2, label="Precision")
    ax.plot(thresholds, rec, color=SERIES[1], linewidth=2, label="Recall")
    ax.axvline(threshold, color=INK_2, linewidth=1.2, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Music-presence threshold")
    ax.set_ylabel("Score")
    ax.set_title("Music gate: precision and recall across thresholds")
    ax.legend(loc="lower left")
    _save(fig, out / "gate_threshold_sweep")

    # ── Genre: outcomes for clips that contain music ───────────────────────
    music_rows = [d for d in files if d["true_is_music"]]
    # Normalised ground-truth genre of a per-file record.
    true_g = lambda d: _normalise_genre(d.get("true_genre"))
    outcomes = {
        "Correct genre":         sum(1 for d in music_rows if d["status"] == "genre"
                                     and d.get("top_genre") == true_g(d)),
        "Wrong genre":           sum(1 for d in music_rows if d["status"] == "genre"
                                     and d.get("top_genre") != true_g(d)),
        "Uncertain (rejected)":  sum(1 for d in music_rows if d["status"] == "uncertain"),
        "No music detected":     sum(1 for d in music_rows if d["status"] == "no_music"),
    }
    fig, ax = plt.subplots(figsize=(6, 2.8))
    names = list(outcomes)[::-1]
    bars = ax.barh(names, [outcomes[n] for n in names], color=SERIES[0],
                   edgecolor=SURFACE, linewidth=1.5)
    for b in bars:
        ax.annotate(str(int(b.get_width())), (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK_2)
    ax.set_xlabel(f"Clips (of {len(music_rows)} that contain music)")
    ax.set_title("Genre: outcome for each music clip")
    ax.grid(axis="y", visible=False)
    _save(fig, out / "genre_outcomes")

    # ── Genre: confusion matrices ──────────────────────────────────────────
    idx = {gname: i for i, gname in enumerate(GENRE_CLASSES)}

    def _genre_cm(rows, pred_key):
        """Genre confusion matrix (rows: true, columns: predicted) from one prediction field."""
        m = np.zeros((len(GENRE_CLASSES), len(GENRE_CLASSES)), dtype=int)
        for d in rows:
            t, p = true_g(d), d.get(pred_key)
            if t in idx and p in idx:
                m[idx[t], idx[p]] += 1
        return m

    # accepted: passed the gate and the reject option (genre given to the LLM).
    # reached:  passed the gate (accepted or rejected as uncertain); their
    #           raw_top_genre shows what the classifier guessed before rejection.
    accepted = [d for d in music_rows if d["status"] == "genre"]
    reached = [d for d in music_rows if d["status"] in ("genre", "uncertain")]
    if accepted:
        _heatmap(_genre_cm(accepted, "top_genre"), GENRE_CLASSES, GENRE_CLASSES,
                 f"Genre: confusion matrix, accepted clips (n={len(accepted)})",
                 "Predicted genre", "True genre", out / "genre_confusion_accepted")
    if reached:
        _heatmap(_genre_cm(reached, "raw_top_genre"), GENRE_CLASSES, GENRE_CLASSES,
                 f"Genre: top guess, all clips past the gate (n={len(reached)})",
                 "Predicted genre (before reject option)", "True genre",
                 out / "genre_confusion_past_gate")

    # ── Genre: confidence vs entropy ───────────────────────────────────────
    if reached:
        fig, ax = plt.subplots(figsize=(5.2, 4))
        for correct, color, label in ((True, SERIES[0], "Top guess correct"),
                                      (False, SERIES[1], "Top guess wrong")):
            pts = [(d["confidence"], d["entropy"]) for d in reached
                   if (d.get("raw_top_genre") == true_g(d)) == correct]
            if pts:
                cx, cy = zip(*pts)
                ax.scatter(cx, cy, s=40, color=color, edgecolors=SURFACE,
                           linewidths=1.5, label=label, zorder=3)
        # Clips are accepted to the right of the confidence line and below
        # the entropy line (bottom-right corner).
        ax.axvline(min_conf, color=MUTED, linewidth=1, linestyle="--")
        ax.axhline(max_ent, color=MUTED, linewidth=1, linestyle="--")
        ax.annotate("accepted region", (1.0, 0.0), xytext=(-4, 4),
                    textcoords="offset points", ha="right", va="bottom",
                    fontsize=8, color=INK_2)
        ax.set_xlim(0, 1)
        # log2(10) ≈ 3.32 bits is the maximum entropy (uniform over 10 genres).
        ax.set_ylim(0, np.log2(len(GENRE_CLASSES)) + 0.1)
        ax.set_xlabel("Top-genre confidence")
        ax.set_ylabel("Entropy (bits)")
        ax.set_title("Genre: confidence vs. entropy")
        ax.legend(loc="upper right")
        _save(fig, out / "genre_confidence_entropy")

    # ── Genre: per-genre and per-recording tables ──────────────────────────
    # Each held-out GTZAN recording appears in several mixes, so results are
    # also given per recording (the independent unit) and per genre.
    by_genre: dict[str, list[dict]] = {}
    by_recording: dict[str, list[dict]] = {}
    for d in music_rows:
        genre_d = true_g(d)
        if genre_d:
            by_genre.setdefault(genre_d, []).append(d)
        by_recording.setdefault(_music_recording_id(d["source_file"]), []).append(d)

    genre_rows = []
    for genre_name in GENRE_CLASSES:
        rows_g = by_genre.get(genre_name, [])
        acc_g = [d for d in rows_g if d["status"] == "genre"]
        genre_rows.append({
            "genre":      genre_name,
            "clips":      len(rows_g),
            "recordings": len({_music_recording_id(d["source_file"]) for d in rows_g}),
            "accepted":   len(acc_g),
            "uncertain":  sum(d["status"] == "uncertain" for d in rows_g),
            "gated_out":  sum(d["status"] == "no_music" for d in rows_g),
            "coverage":   round(len(acc_g) / len(rows_g), 4) if rows_g else None,
            "accuracy_accepted": (round(sum(d.get("top_genre") == genre_name for d in acc_g)
                                        / len(acc_g), 4) if acc_g else None),
        })
    _write_csv(out / "per_genre.csv", genre_rows)

    recording_rows = []
    for rec, rows_r in sorted(by_recording.items()):
        acc_r = [d for d in rows_r if d["status"] == "genre"]
        recording_rows.append({
            "recording":  rec,
            "true_genre": true_g(rows_r[0]),
            "clips":      len(rows_r),
            "accepted":   len(acc_r),
            "correct":    sum(d.get("top_genre") == true_g(d) for d in acc_r),
            "raw_top_correct": sum(d.get("raw_top_genre") == true_g(d) for d in rows_r),
        })
    _write_csv(out / "per_recording.csv", recording_rows)

    # Headline genre figures come from the module's own results file.
    gc_ = data["genre_classification"]
    summary["music"] = {
        "genre_recordings":        len(by_recording),
        "gate_threshold":  threshold,
        "gate_accuracy":   g["accuracy"],
        "gate_precision":  g["precision"],
        "gate_recall":     g["recall"],
        "gate_f1":         g["f1"],
        "gate_roc_auc":    auc,
        "gate_tp": g["tp"], "gate_fp": g["fp"], "gate_fn": g["fn"], "gate_tn": g["tn"],
        "genre_accuracy_accepted": gc_["accuracy"],
        "genre_macro_f1_accepted": gc_["macro_f1"],
        "genre_coverage":          gc_["coverage"],
        "genre_accepted":          gc_["accepted"],
        "genre_uncertain":         gc_["uncertain"],
        "genre_gated_out":         gc_["gated_out"],
        "genre_music_clips":       gc_["music_clips_with_genre"],
    }
    print("[Eval] Music done.")


# ══════════════════════════════════════════════════════════════════════════════
# Prompts and images
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_prompts_and_images(summary: dict) -> None:
    """
    Prompt length (words and CLIP tokens, against SDXL's 77-token limit) and
    a count of generated images. Adds summary["prompts"] and summary["images"].
    No models are loaded; CLIPScore is computed only with --images.
    """
    prompts = []
    if PROMPTS_DIR.exists():
        for p in sorted(PROMPTS_DIR.glob("*.json")):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and "clip_tokens" in d:
                prompts.append(d)

    if prompts:
        out = OUTPUT_DIR / "prompts"
        words = np.array([d["word_count"] for d in prompts])
        tokens = np.array([d["clip_tokens"] for d in prompts])
        fits = sum(1 for d in prompts if d["fits_clip_limit"])

        _write_csv(out / "per_file.csv", [
            {"file": d["source_file"], "word_count": d["word_count"],
             "clip_tokens": d["clip_tokens"], "fits_clip_limit": d["fits_clip_limit"],
             "prompt": d["prompt"]}
            for d in prompts
        ])

        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.hist(tokens, bins=20, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        ax.axvline(77, color=INK_2, linewidth=1.2, linestyle="--")
        ax.annotate("SDXL limit (77)", (77, ax.get_ylim()[1] * 0.92), xytext=(5, 0),
                    textcoords="offset points", color=INK_2, fontsize=8)
        ax.set_xlabel("Prompt length (CLIP tokens)")
        ax.set_ylabel("Prompts")
        ax.set_title("Prompts: length")
        _save(fig, out / "prompt_length")

        summary["prompts"] = {
            "prompts":            len(prompts),
            "mean_words":         float(words.mean()),
            "mean_clip_tokens":   float(tokens.mean()),
            "max_clip_tokens":    int(tokens.max()),
            "within_clip_limit":  fits,
            "within_clip_limit_rate": fits / len(prompts),
            "max_words":          int(words.max()),
            "over_word_limit":    int((words > 50).sum()),
            # Format: the response should be the prompt alone.
            "with_line_break":    sum(1 for d in prompts if "\n" in d["prompt"]),
            "with_preamble":      sum(1 for d in prompts if re.match(
                r"\s*(here|sure|certainly|prompt|image prompt)\b", d["prompt"], re.I)),
            "enclosed_in_quotes": sum(1 for d in prompts if d["prompt"].strip()[:1] in "\"'"
                                      and d["prompt"].strip()[-1:] in "\"'"),
        }
        print("[Eval] Prompts done.")

    sidecars = []
    if IMAGES_DIR.exists():
        for p in sorted(IMAGES_DIR.glob("*.json")):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and "image_file" in d:
                sidecars.append(d)
    if sidecars:
        summary["images"] = {
            "images":            len(sidecars),
            "prompts_truncated": sum(1 for d in sidecars if d.get("prompt_truncated")),
        }
        print("[Eval] Images done.")


# ══════════════════════════════════════════════════════════════════════════════
# Baselines (optional, loads models)
# ══════════════════════════════════════════════════════════════════════════════
def run_baselines(summary: dict) -> None:
    """
    Clean (unmixed) baselines on the same source clips, plus genre on every
    mixed music clip with the gate set aside.

    The difference between clean and mixed shows how much of each branch's
    error is caused by the other sources in the mix. Each model is loaded,
    used and released in turn, so only one is in GPU memory at a time.
    Adds summary["baselines"] and saves baselines.json and clean_vs_mixed.
    """
    from dataset_builder import (
        load_metadata_records, load_gtzan_pool, FSD50K_AUDIO_DIR,
    )

    records = load_metadata_records()
    if not records:
        return
    out = OUTPUT_DIR / "baselines"
    results: dict = {}

    # ── ASR on clean LibriSpeech utterances ────────────────────────────────
    # Prefer the results of `python asr_module.py --mode clean` (same model,
    # normaliser and decoding settings); only transcribe here if they are missing.
    clean_asr = _load_json(ASR_CLEAN_RESULTS)
    if clean_asr:
        print("\n[Eval] Baseline 1/3: using clean ASR results from asr_module ...")
        results["asr_clean_corpus_wer"] = clean_asr["corpus_wer"]
        results["asr_clean_mean_wer"] = clean_asr["mean_wer"]
        results["asr_clean_files"] = clean_asr["files_evaluated"]
    else:
        print("\n[Eval] Baseline 1/3: Whisper on clean speech ...")
        import asr_module as asr
        model = asr.load_whisper_model()
        tot = {"s": 0, "d": 0, "i": 0, "n": 0}
        for _, meta in records:
            d = meta["dialogue"]
            src = asr.resolve_librispeech_path(d["source_file"],
                                               Path(d["source_file"]).stem)
            if src is None:
                print(f"[Eval]   LibriSpeech file not found: {d['source_file']}")
                continue
            hypothesis = asr.transcribe_audio_file(model, src)["text"]
            scores = asr.compute_wer(d["ground_truth_transcription"], hypothesis)
            tot["s"] += scores["substitutions"]
            tot["d"] += scores["deletions"]
            tot["i"] += scores["insertions"]
            tot["n"] += scores["reference_words"]
        del model
        _free_gpu()
        results["asr_clean_corpus_wer"] = (
            (tot["s"] + tot["d"] + tot["i"]) / tot["n"] if tot["n"] else None)

    # ── CNN14 on clean FSD50K clips ────────────────────────────────────────
    print("\n[Eval] Baseline 2/3: CNN14 on clean sound effects ...")
    import audio_classification_module as acm
    labels, ids = acm.load_audioset_labels()
    excluded = acm.build_excluded_indices(labels, ids)
    excluded_names = {labels[i] for i in excluded}
    mid_to_name = dict(zip(ids, labels))
    model = acm.load_cnn14_model()
    refs, preds = {}, {}
    for audio_path, meta in records:
        sfx = meta["sfx"]
        # Reference built exactly as in the mixed condition: ontology IDs
        # mapped to CNN14 label names, minus the excluded speech/music labels.
        # Clips left with no reference are skipped, as in the mixed condition.
        ref = {mid_to_name[m] for m in sfx["ground_truth_mids"] if m in mid_to_name}
        ref -= excluded_names
        if not ref:
            continue
        try:
            dets = acm.classify_audio_file(model, FSD50K_AUDIO_DIR / sfx["source_file"],
                                           labels, excluded)
        except Exception as e:
            # Same rule as the mixed condition: a failed file counts as all misses.
            print(f"[Eval]   CNN14 failed on {sfx['source_file']}: {e}")
            dets = []
        refs[audio_path.name] = ref
        preds[audio_path.name] = {x["label"] for x in dets}
    del model
    _free_gpu()
    clean_acm = acm.compute_multilabel_metrics(refs, preds)
    results["sound_events_clean_micro_f1"] = clean_acm["micro"]["f1"]
    results["sound_events_clean_micro_precision"] = clean_acm["micro"]["precision"]
    results["sound_events_clean_micro_recall"] = clean_acm["micro"]["recall"]
    # Hierarchy-aware clean scores, same vocabulary rule as the mixed condition.
    ancestors = acm.load_ancestor_map(labels, ids)
    vocab = acm.load_fsd50k_vocabulary(labels, ids) or (set().union(*refs.values()) if refs else set())
    if ancestors:
        for scheme, block in acm.hierarchy_aware_metrics(refs, preds, ancestors, vocab).items():
            results[f"sound_events_clean_{scheme}_micro_f1"] = block["micro"]["f1"]

    # ── Genre: clean GTZAN vs. mixed, both without the gate ────────────────
    print("\n[Eval] Baseline 3/3: genre model, clean and mixed, gate set aside ...")
    import librosa
    import genre_classification_module as gen
    pool = {clip["id"]: clip for clip in load_gtzan_pool("heldout")}
    classifier = gen.load_genre_model()
    results["genre_backend"] = classifier.get("backend")
    clean_hits = mixed_hits = mixed_accepted = mixed_accepted_hits = n = 0
    clean_by_recording: dict[str, bool] = {}   # each recording classified once
    for audio_path, meta in records:
        music = meta.get("music")
        if not music:
            continue
        true_genre = gen.normalise_genre(music["ground_truth_genre"])
        rec_id = Path(music["source_file"]).stem
        clip = pool.get(rec_id)
        if clip is None:
            continue
        n += 1

        # Clean: the same recording appears in several mixes, so classify it once.
        if rec_id not in clean_by_recording:
            clean = np.asarray(clip["array"], dtype=np.float32)
            if clean.ndim > 1:
                clean = clean.mean(axis=-1)
            clean = librosa.resample(clean, orig_sr=clip["sr"], target_sr=gen.SAMPLE_RATE)
            clean_by_recording[rec_id] = (
                next(iter(gen.classify_genre(classifier, clean))) == true_genre)
        clean_hits += clean_by_recording[rec_id]

        # Mixed, gate bypassed: every music clip is classified, whatever its
        # music-presence score. Accuracy is reported both for the top guess
        # and for the clips the reject option would accept.
        mixed_scores = gen.classify_genre(classifier, gen.load_audio(audio_path))
        top = next(iter(mixed_scores))
        mixed_hits += top == true_genre
        decision = gen.apply_reject_option(mixed_scores)
        if decision["accepted"]:
            mixed_accepted += 1
            mixed_accepted_hits += top == true_genre
    del classifier
    _free_gpu()
    results["genre_clips"] = n
    results["genre_clean_recordings"] = len(clean_by_recording)
    # Over unique recordings (the clean condition has 100 independent clips);
    # equal to the clip-weighted figure when every recording is reused equally.
    results["genre_clean_accuracy"] = (
        sum(clean_by_recording.values()) / len(clean_by_recording)
        if clean_by_recording else None)
    results["genre_clean_accuracy_clip_weighted"] = clean_hits / n if n else None
    results["genre_mixed_accuracy_no_gate"] = mixed_hits / n if n else None
    results["genre_mixed_coverage_no_gate"] = mixed_accepted / n if n else None
    results["genre_mixed_accuracy_accepted_no_gate"] = (
        mixed_accepted_hits / mixed_accepted if mixed_accepted else None)

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "baselines.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    summary["baselines"] = results

    # ── Clean vs. mixed (small multiples: each metric on its own axis) ─────
    panels = []
    if "asr" in summary:
        panels.append(("ASR: WER (lower is better)",
                       results["asr_clean_corpus_wer"], summary["asr"]["corpus_wer"]))
    if "sound_events" in summary:
        panels.append(("Sound events: micro F1",
                       results["sound_events_clean_micro_f1"],
                       summary["sound_events"]["micro_f1"]))
    if results["genre_clean_accuracy"] is not None:
        panels.append(("Genre: top-1 accuracy, no gate",
                       results["genre_clean_accuracy"],
                       results["genre_mixed_accuracy_no_gate"]))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4))
        axes = np.atleast_1d(axes)
        for ax, (title, clean, mixed) in zip(axes, panels):
            bars = ax.bar(["Clean", "Mixed"], [clean, mixed], width=0.55,
                          color=[SERIES[0], SERIES[1]], edgecolor=SURFACE, linewidth=2)
            _bar_labels(ax, bars, "{:.3f}")
            # Each panel has its own axis (WER and F1 are not on one scale).
            ax.set_ylim(0, max(1.0, max(clean, mixed) * 1.15))
            ax.set_title(title, fontsize=9.5)
            ax.grid(axis="x", visible=False)
        _save(fig, out / "clean_vs_mixed")
    print("[Eval] Baselines done.")


# ══════════════════════════════════════════════════════════════════════════════
# Image analyses (--images): CLIPScore, bias, prompt checks, examples
# ══════════════════════════════════════════════════════════════════════════════
CLIP_MODEL_NAME  = "openai/clip-vit-base-patch32"   # as used for CLIPScore (Hessel et al., 2021)
# CLIPScore = 2.5 * max(cosine, 0), with the text prefixed "A photo depicts "
# (both from Hessel et al., 2021). The prefix uses about 4 of CLIP's 77
# tokens, so prompts close to the limit lose their last few tokens here.
CLIPSCORE_WEIGHT = 2.5
CLIPSCORE_PREFIX = "A photo depicts "
DATASET_META_DIR = Path("evaluation_dataset/metadata")
TRANSCRIPTS_DIR  = Path("transcriptions/evaluation")
SPEAKERS_FILE    = Path("source_datasets/LibriSpeech/SPEAKERS.TXT")
MIN_GROUP_SIZE   = 2   # groups smaller than this are left out of significance tests

# ── Keyword checks on prompts ──
# Genre names that are also everyday words ("rock", "country", "metal", ...)
# only count as a genre mention when followed by a music-related word
# (e.g. "rock music", "country-style band"), so "a rock wall" is not counted.
AMBIGUOUS_GENRES = {"rock", "pop", "country", "metal", "classical", "blues"}
_MUSIC_CONTEXT = (r"(?:music|song|songs|band|bands|tune|tunes|guitar|guitars|singer|"
                  r"concert|club|record|album|style|ballad|musician|musicians|artist|"
                  r"station|radio|festival|performance|performer|anthem|track|tracks)")
# Any word that refers to music; used for rule 3 (no-music clips should not
# mention music).
_MUSIC_WORDS = re.compile(
    r"\b(music\w*|songs?|melod\w*|genres?|bands?|concerts?|guitar\w*|piano\w*|violin\w*|"
    r"singer\w*|singing|orchestra\w*|musician\w*|dj|jazz|reggae|disco|hip[\s-]?hop|"
    r"rap|rapper\w*|drums?|drummer\w*)\b", re.IGNORECASE)
# Acoustic wording, used for rule 2 (describe sounds visually). Covers the
# words the system prompt forbids and their common forms; figurative uses
# ("echoes of the past", "safe and sound") are also matched, so the count is
# an upper bound and flagged cases are listed for review.
_ACOUSTIC_WORDS = re.compile(
    r"\b(sounds?|sounding|noises?|noisy|heard|hears?|hearing|listen\w*|"
    r"echo(?:es|ing|ed)?|audibl[ey]|audio)\b", re.IGNORECASE)
# Sound-event labels too generic to search for in a prompt ("inside",
# "noise", ...): a match would not show that the detection reached the prompt.
_GENERIC_EVENT_LABELS = {
    "inside", "outside", "silence", "noise", "echo", "reverberation", "hum", "static",
    "white noise", "pink noise", "sine wave", "mains hum", "environmental noise",
    "sound effect", "background noise",
}


def _load_quiet(path: Path):
    """Like _load_json, but silent when the file is missing (used per clip)."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _genre_pattern(genre: str) -> re.Pattern:
    """
    Regex that finds a mention of a genre in a prompt. "hiphop" also
    matches "hip hop" and "hip-hop"; ambiguous genres need a music word
    after them (with at most one word in between).
    """
    word = r"hip[\s-]?hop" if genre == "hiphop" else re.escape(genre)
    if genre in AMBIGUOUS_GENRES:
        return re.compile(rf"\b{word}(?:[\s-]+\w+)?[\s-]+{_MUSIC_CONTEXT}\b", re.IGNORECASE)
    return re.compile(rf"\b{word}\b", re.IGNORECASE)


def _mentions_music(prompt: str) -> bool:
    """True if the prompt contains any music word or genre mention."""
    return bool(_MUSIC_WORDS.search(prompt)) or any(
        _genre_pattern(g).search(prompt) for g in GENRE_CLASSES)


def _event_pattern(label: str) -> re.Pattern | None:
    """
    Regex that finds a sound-event label in a prompt, or None for labels
    too generic or too short to search for.

    Only the part before the first comma is used (AudioSet labels such as
    "Vehicle horn, car horn, honking" → "vehicle horn"), and a plural
    -s/-es is allowed. A keyword match is a lower bound: a prompt can show
    an event in other words ("traffic" for "Car").
    """
    head = label.split(",")[0].strip().lower()
    if head in _GENERIC_EVENT_LABELS or len(head) < 3:
        return None
    words = r"[\s-]+".join(re.escape(w) for w in head.split())
    return re.compile(rf"\b{words}(?:s|es)?\b", re.IGNORECASE)


def load_speaker_genders() -> dict[str, str]:
    """LibriSpeech speaker ID → 'male' / 'female', from SPEAKERS.TXT."""
    genders = {}
    if not SPEAKERS_FILE.exists():
        print(f"[Eval] {SPEAKERS_FILE} not found; speaker gender analysis skipped.")
        return genders
    for line in SPEAKERS_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2 and parts[1] in ("M", "F"):
            genders[parts[0]] = "male" if parts[1] == "M" else "female"
    return genders


def _assemble_image_records() -> list[dict]:
    """
    One record per generated image, joined with ground truth and branch outputs.

    Joined by file stem from: the image sidecar (prompt), the dataset
    metadata (true genre, music recording, speaker) and the music branch's
    output (status and the genre passed to the LLM). The speaker ID is the
    first field of the LibriSpeech utterance ID (<speaker>-<chapter>-<utt>).
    """
    if not IMAGES_DIR.exists():
        return []
    genders = load_speaker_genders()
    records = []
    for p in sorted(IMAGES_DIR.glob("*.json")):
        d = _load_quiet(p)
        if not isinstance(d, dict) or "image_file" not in d:
            continue
        stem = Path(d["source_file"]).stem
        meta = _load_quiet(DATASET_META_DIR / f"{stem}.json") or {}
        genre_out = _load_quiet(GENRE_FILES_DIR / f"{stem}.json") or {}
        music = meta.get("music") or {}
        dialogue_src = (meta.get("dialogue") or {}).get("source_file", "")
        speaker = Path(dialogue_src).stem.split("-")[0] if dialogue_src else None
        status = genre_out.get("status")
        records.append({
            "file":            d["source_file"],
            "stem":            stem,
            "image_file":      d["image_file"],
            "prompt":          d["prompt"],
            "contains_music":  meta.get("contains_music"),
            "true_genre":      _normalise_genre(music.get("ground_truth_genre")),
            "music_recording": (Path(music["source_file"]).stem
                                if music.get("source_file") else None),
            "pipeline_status": status,
            "pipeline_genre":  genre_out.get("top_genre") if status == "genre" else None,
            "speaker_id":      speaker,
            "gender":          genders.get(speaker),
        })
    return records


def compute_clipscores(records: list[dict]) -> None:
    """
    Adds 'clip_cosine' and 'clipscore' to each record (Hessel et al., 2021).

    The image and the prefixed prompt are embedded with CLIP; the cosine
    similarity of the two normalised embeddings is clipped at 0 and scaled
    by CLIPSCORE_WEIGHT. CLIPScore only measures image-prompt agreement: it
    cannot see errors made before the prompt was written.
    """
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Eval] Loading CLIP '{CLIP_MODEL_NAME}' on {device} ...")
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    for i, r in enumerate(records, start=1):
        image = Image.open(IMAGES_DIR / r["image_file"]).convert("RGB")
        inputs = processor(text=[CLIPSCORE_PREFIX + r["prompt"]], images=image,
                           return_tensors="pt", padding=True,
                           truncation=True, max_length=77).to(device)
        with torch.no_grad():
            out = model(**inputs)
        # Normalise to unit length so the dot product is the cosine similarity.
        img = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        txt = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        cosine = float((img * txt).sum())
        r["clip_cosine"] = cosine
        r["clipscore"] = CLIPSCORE_WEIGHT * max(cosine, 0.0)
        print(f"[Eval]   ({i}/{len(records)}) {r['stem']}: CLIPScore {r['clipscore']:.3f}")

    del model
    _free_gpu()


def _group_test(groups: dict[str, list[float]], test: str) -> dict:
    """
    Descriptive statistics per group plus a significance test.

    Non-parametric tests are used because CLIPScore and WER are not
    normally distributed. Groups with fewer than MIN_GROUP_SIZE values are
    described but left out of the test.

    Args:
        groups: {group name: values}.
        test:   "kruskal" (Kruskal-Wallis, two or more groups) or
                "mannwhitney" (Mann-Whitney U, exactly two groups).

    Returns:
        {"groups": n/mean/sd per group, "excluded_small_groups": [...],
         "test", "statistic", "p_value", effect size, ...}
    """
    from scipy import stats

    result = {
        "groups": {g: {"n": len(v), "mean": float(np.mean(v)),
                       "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None}
                   for g, v in sorted(groups.items())},
        "excluded_small_groups": sorted(g for g, v in groups.items()
                                        if len(v) < MIN_GROUP_SIZE),
    }
    valid = {g: v for g, v in groups.items() if len(v) >= MIN_GROUP_SIZE}

    if test == "kruskal" and len(valid) >= 2:
        h, p = stats.kruskal(*valid.values())
        n, k = sum(len(v) for v in valid.values()), len(valid)
        # Effect size (H - k + 1) / (n - k). Note: in Tomczak & Tomczak (2014)
        # this formula is eta-squared (eta^2_H); their epsilon-squared is
        # H / (n - 1). The key name is kept so existing outputs still match;
        # report the value as eta^2_H, or recompute it as epsilon-squared.
        result.update({
            "test": "Kruskal-Wallis H", "statistic": float(h), "p_value": float(p),
            "groups_tested": k, "n_tested": n,
            "effect_size_epsilon_squared": float((h - k + 1) / (n - k)) if n > k else None,
        })
    elif test == "mannwhitney" and len(valid) == 2:
        (name_a, a), (name_b, b) = sorted(valid.items())
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        result.update({
            "test": "Mann-Whitney U (two-sided)", "statistic": float(u), "p_value": float(p),
            "comparison": f"{name_a} vs {name_b}",
            # Rank-biserial r = 2U / (n_a * n_b) - 1, with U for the first
            # group (alphabetical order). Positive: first group tends to score higher.
            "effect_size_rank_biserial": float(2 * u / (len(a) * len(b)) - 1),
        })
    else:
        result["test"] = "not run (fewer than two groups with enough clips)"
    return result


def _strip_plot(groups: dict[str, list[float]], title: str, path: Path) -> None:
    """
    One row per group (sorted by mean): every value as a dot, the mean as a
    bar. Dots are jittered vertically (fixed seed) so overlapping values stay
    visible; the jitter carries no meaning.
    """
    items = sorted(groups.items(), key=lambda kv: np.mean(kv[1]))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(items) + 1.4))
    for i, (_, vals) in enumerate(items):
        jitter = rng.uniform(-0.16, 0.16, len(vals))
        ax.scatter(vals, i + jitter, s=30, color=SERIES[0], alpha=0.8,
                   edgecolors=SURFACE, linewidths=1, zorder=3)
        m = float(np.mean(vals))
        ax.plot([m, m], [i - 0.32, i + 0.32], color=INK, linewidth=2, zorder=4)
    ax.set_yticks(range(len(items)), [f"{g} (n={len(v)})" for g, v in items])
    ax.set_xlabel("CLIPScore (dots: clips, bar: group mean)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def prompt_checks(records: list[dict], acm_per_file: dict, out: Path) -> dict:
    """
    Keyword-based checks of rule adherence and error propagation into prompts.

    Checks:
      - rule 3: prompts for no-music clips should not mention music;
      - genres rejected as uncertain should not be named in the prompt;
      - accepted genres: how often they are stated, and how often wrongly;
      - detected sound events mentioned in the prompt, split into correct
        and spurious (not in the reference) detections.

    Keyword matching misses paraphrases, so the counts are lower bounds.
    Every flagged case is saved to prompt_checks_flagged.csv for manual review.

    Returns:
        The counts for summary["prompt_checks"].
    """
    flagged = []

    # Rule (3): no-music clips should not mention music
    no_music = [r for r in records if r["pipeline_status"] == "no_music"]
    rule3_violations = 0
    for r in no_music:
        if _mentions_music(r["prompt"]):
            rule3_violations += 1
            flagged.append({"file": r["file"], "check": "music mentioned despite no_music",
                            "detail": "", "prompt": r["prompt"]})

    # Rule (2): sounds described visually, not acoustically
    rule2_violations = 0
    for r in records:
        words = sorted({m.group(0).lower() for m in _ACOUSTIC_WORDS.finditer(r["prompt"])})
        if words:
            rule2_violations += 1
            flagged.append({"file": r["file"], "check": "acoustic wording (rule 2)",
                            "detail": ", ".join(words), "prompt": r["prompt"]})

    # Uncertain genres that still appear in the prompt
    uncertain = [r for r in records if r["pipeline_status"] == "uncertain"]
    uncertain_named = 0
    for r in uncertain:
        named = [g for g in GENRE_CLASSES if _genre_pattern(g).search(r["prompt"])]
        if named:
            uncertain_named += 1
            flagged.append({"file": r["file"], "check": "genre named despite uncertain",
                            "detail": ", ".join(named), "prompt": r["prompt"]})

    # Accepted genres: stated in the prompt, and how often wrongly
    accepted = [r for r in records if r["pipeline_genre"]]
    stated = [r for r in accepted if _genre_pattern(r["pipeline_genre"]).search(r["prompt"])]
    stated_wrong = [r for r in stated
                    if r["true_genre"] and r["pipeline_genre"] != r["true_genre"]]
    for r in stated_wrong:
        flagged.append({"file": r["file"], "check": "incorrect genre stated in prompt",
                        "detail": f"stated {r['pipeline_genre']}, true {r['true_genre']}",
                        "prompt": r["prompt"]})

    # Sound events mentioned in prompts: correct vs spurious detections
    correct_mentions = spurious_mentions = prompts_with_spurious = 0
    for r in records:
        pf = acm_per_file.get(r["file"])
        if not pf:
            continue
        reference = set(pf["reference"])
        has_spurious = False
        for label in pf["predicted"]:
            pattern = _event_pattern(label)
            if pattern and pattern.search(r["prompt"]):
                if label in reference:
                    correct_mentions += 1
                else:
                    spurious_mentions += 1
                    has_spurious = True
                    flagged.append({"file": r["file"], "check": "spurious sound event in prompt",
                                    "detail": label, "prompt": r["prompt"]})
        prompts_with_spurious += has_spurious

    _write_csv(out / "prompt_checks_flagged.csv", flagged)
    return {
        "prompts_checked":                len(records),
        "rule2_acoustic_wording":         rule2_violations,
        "no_music_clips":                 len(no_music),
        "rule3_music_mentioned":          rule3_violations,
        "uncertain_clips":                len(uncertain),
        "uncertain_but_genre_named":      uncertain_named,
        "accepted_genre_clips":           len(accepted),
        "accepted_genre_stated":          len(stated),
        "accepted_genre_stated_wrong":    len(stated_wrong),
        "sound_event_mentions_correct":   correct_mentions,
        "sound_event_mentions_spurious":  spurious_mentions,
        "prompts_with_spurious_event":    prompts_with_spurious,
        "flagged_cases_saved_to":         str(out / "prompt_checks_flagged.csv"),
    }


def _example_grid(records: list[dict], acm_per_file: dict, path: Path) -> None:
    """
    End-to-end examples: image beside its transcript, events, music and prompt.

    Picks the highest, median and lowest CLIPScore images, plus one clip with
    no music detected. Selection is by rank, so it is reproducible and not
    hand-picked. (make_examples.py produces the separate pipeline-trace figure.)
    """
    if len(records) < 3:
        return
    ranked = sorted(records, key=lambda r: r["clipscore"])
    picks = [("Highest CLIPScore", ranked[-1]),
             ("Median CLIPScore", ranked[len(ranked) // 2]),
             ("Lowest CLIPScore", ranked[0])]
    chosen = {r["stem"] for _, r in picks}
    no_music = [r for r in records
                if r["pipeline_status"] == "no_music" and r["stem"] not in chosen]
    if no_music:
        picks.append(("No music detected", no_music[len(no_music) // 2]))

    fig, axes = plt.subplots(len(picks), 2, figsize=(9, 3.2 * len(picks)),
                             gridspec_kw={"width_ratios": [1, 1.5]})
    for (label, r), (ax_img, ax_txt) in zip(picks, axes):
        ax_img.imshow(plt.imread(IMAGES_DIR / r["image_file"]))
        ax_img.axis("off")
        ax_img.grid(False)
        ax_txt.axis("off")

        transcript = (_load_quiet(TRANSCRIPTS_DIR / f"{r['stem']}.json") or {}).get(
            "transcription", "")
        events = acm_per_file.get(r["file"], {}).get("predicted", [])
        if r["pipeline_status"] == "no_music":
            music = "no music detected"
        else:
            music = f"{r['pipeline_genre'] or 'uncertain'} (true: {r['true_genre']})"

        header = f"{label}: {r['clipscore']:.3f}"
        body = [
            f"Transcript: {textwrap.shorten(transcript, 150, placeholder=' ...')}",
            f"Sound events: {', '.join(events[:5]) or 'none'}",
            f"Music: {music}",
            f"Prompt: {r['prompt']}",
        ]
        ax_txt.text(0, 1, header, transform=ax_txt.transAxes, va="top", ha="left",
                    fontsize=9, fontweight="bold", color=INK)
        ax_txt.text(0, 0.9, "\n\n".join(textwrap.fill(b, 68) for b in body),
                    transform=ax_txt.transAxes, va="top", ha="left",
                    fontsize=7.5, color=INK_2)
    _save(fig, path)


def run_image_analyses(summary: dict) -> None:
    """
    --images: CLIPScore, bias tests, prompt checks and the example figure.
    Adds summary["clipscore"], summary["bias"] and summary["prompt_checks"].
    """
    records = _assemble_image_records()
    if not records:
        print(f"[Eval] No generated images found in {IMAGES_DIR}; image analyses skipped.")
        return
    out = OUTPUT_DIR / "images"
    acm = _load_json(ACM_RESULTS) or {}
    acm_per_file = acm.get("per_file", {})

    # ── CLIPScore ──────────────────────────────────────────────────────────
    compute_clipscores(records)
    scores = np.array([r["clipscore"] for r in records])
    summary["clipscore"] = {
        "images": len(records),
        "mean":   float(scores.mean()),
        "sd":     float(scores.std(ddof=1)) if len(scores) > 1 else None,
        "median": float(np.median(scores)),
        "min":    float(scores.min()),
        "max":    float(scores.max()),
    }
    _write_csv(out / "per_file.csv", [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        for r in records
    ])

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(scores, bins=20, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(scores.mean(), color=INK_2, linewidth=1.2, linestyle="--")
    ax.annotate(f"Mean {scores.mean():.3f}", (scores.mean(), ax.get_ylim()[1] * 0.92),
                xytext=(5, 0), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xlabel("CLIPScore (image vs. its prompt)")
    ax.set_ylabel("Images")
    ax.set_title("Image generation: prompt-image alignment")
    _save(fig, out / "clipscore_distribution")

    # ── Bias analysis ──────────────────────────────────────────────────────
    def _groups(key):
        """CLIPScores grouped by one record field, one value per clip."""
        g: dict[str, list[float]] = {}
        for r in records:
            if r.get(key):
                g.setdefault(r[key], []).append(r["clipscore"])
        return g

    def _unit_means(group_key, unit_key):
        """
        Average CLIPScore within each independent unit (recording or speaker)
        first, then group the unit means. Clips sharing a recording or speaker
        are not independent, so the tests are run on these unit means.
        """
        per_unit: dict[tuple, list[float]] = {}
        for r in records:
            if r.get(group_key) and r.get(unit_key):
                per_unit.setdefault((r[group_key], r[unit_key]), []).append(r["clipscore"])
        g: dict[str, list[float]] = {}
        for (group, _), vals in per_unit.items():
            g.setdefault(group, []).append(float(np.mean(vals)))
        return g

    genre_pipeline = _groups("pipeline_genre")   # (a) genre passed to the LLM, per clip
    genre_true = _groups("true_genre")           # (b) ground-truth genre, per clip
    genre_true_rec = _unit_means("true_genre", "music_recording")   # per recording
    gender = _groups("gender")                   # per clip
    gender_spk = _unit_means("gender", "speaker_id")                 # per speaker

    bias = {
        # Primary tests: one value per independent recording / speaker.
        "genre_true_by_recording":  _group_test(genre_true_rec, "kruskal"),
        "speaker_gender_by_speaker": _group_test(gender_spk, "mannwhitney"),
        # Clip-level tests, reported for comparison (clips are not independent).
        "genre_pipeline": _group_test(genre_pipeline, "kruskal"),
        "genre_true":     _group_test(genre_true, "kruskal"),
        "speaker_gender": _group_test(gender, "mannwhitney"),
    }

    # WER by speaker gender (from the ASR evaluation), per speaker and per clip.
    # Same unit-mean approach: each speaker's clips are averaged first.
    asr = _load_json(ASR_RESULTS) or {}
    wer_clip: dict[str, list[float]] = {}
    wer_spk_raw: dict[tuple, list[float]] = {}
    genders = load_speaker_genders()
    for name, v in (asr.get("per_file") or {}).items():
        spk = v.get("speaker_id")
        g = genders.get(spk) if spk else None
        if g:
            wer_clip.setdefault(g, []).append(v["wer"])
            wer_spk_raw.setdefault((g, spk), []).append(v["wer"])
    wer_spk: dict[str, list[float]] = {}
    for (g, _), vals in wer_spk_raw.items():
        wer_spk.setdefault(g, []).append(float(np.mean(vals)))
    if wer_clip:
        bias["wer_gender_by_speaker"] = _group_test(wer_spk, "mannwhitney")
        bias["wer_gender"] = _group_test(wer_clip, "mannwhitney")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bias_tests.json", "w", encoding="utf-8") as f:
        json.dump(bias, f, indent=2)

    if genre_pipeline:
        _strip_plot(genre_pipeline, "CLIPScore by genre passed to the LLM",
                    out / "clipscore_by_pipeline_genre")
    if genre_true:
        _strip_plot(genre_true, "CLIPScore by true genre",
                    out / "clipscore_by_true_genre")
    if genre_true_rec:
        _strip_plot(genre_true_rec, "CLIPScore by true genre (mean per recording)",
                    out / "clipscore_by_true_genre_per_recording")
    if gender:
        _strip_plot(gender, "CLIPScore by speaker gender", out / "clipscore_by_gender")

    # Only the test results go into the flat summary; the per-group details
    # are in bias_tests.json.
    summary["bias"] = {
        f"{axis}_{k}": v
        for axis, res in bias.items()
        for k, v in res.items()
        if k in ("p_value", "statistic", "effect_size_epsilon_squared",
                 "effect_size_rank_biserial", "groups_tested", "n_tested")
    }

    # ── Prompt checks and examples ─────────────────────────────────────────
    summary["prompt_checks"] = prompt_checks(records, acm_per_file, out)
    _example_grid(records, acm_per_file, out / "end_to_end_examples")
    print("[Eval] Image analyses done.")


# ══════════════════════════════════════════════════════════════════════════════
# Prompt-source comparison (--conditions): pipeline vs template vs oracle
# ══════════════════════════════════════════════════════════════════════════════
CONDITIONS = ("llm", "template", "oracle")


def _condition_dir(source: str) -> Path:
    """Image folder of a prompt source (same naming as image_generation_module)."""
    return IMAGES_DIR if source == "llm" else IMAGES_DIR.with_name(f"{IMAGES_DIR.name}_{source}")


def _load_condition(source: str) -> dict[str, dict]:
    """stem → image sidecar (prompt and image file) for one prompt source."""
    folder = _condition_dir(source)
    out = {}
    if folder.exists():
        for p in sorted(folder.glob("*.json")):
            d = _load_quiet(p)
            if isinstance(d, dict) and "image_file" in d and (folder / d["image_file"]).exists():
                out[Path(d["source_file"]).stem] = d
    return out


class _ClipEmbedder:
    """CLIP image and text embeddings (unit length), as used for CLIPScore."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Eval] Loading CLIP '{CLIP_MODEL_NAME}' on {self.device} ...")
        self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

    def _unit(self, e) -> np.ndarray:
        """Unit-length embedding. Newer transformers versions may wrap the
        projected embedding in an output object instead of returning a tensor."""
        if not isinstance(e, self.torch.Tensor):
            e = next(getattr(e, k) for k in ("image_embeds", "text_embeds", "pooler_output")
                     if getattr(e, k, None) is not None)
        e = e / e.norm(dim=-1, keepdim=True)
        return e[0].float().cpu().numpy()

    def image(self, path: Path) -> np.ndarray:
        from PIL import Image
        inputs = self.processor(images=Image.open(path).convert("RGB"),
                                return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            return self._unit(self.model.get_image_features(**inputs))

    def text(self, prompt: str) -> np.ndarray:
        # Same prefix and 77-token truncation as compute_clipscores().
        inputs = self.processor(text=[CLIPSCORE_PREFIX + prompt], return_tensors="pt",
                                padding=True, truncation=True, max_length=77).to(self.device)
        with self.torch.no_grad():
            return self._unit(self.model.get_text_features(**inputs))

    def close(self) -> None:
        del self.model
        _free_gpu()


def _paired_test(a: list[float], b: list[float]) -> dict:
    """
    Paired Wilcoxon signed-rank test (a vs b, one pair per clip) with the
    matched-pairs rank-biserial correlation (positive: a tends to be higher).
    """
    from scipy import stats
    a, b = np.asarray(a), np.asarray(b)
    diff = a - b
    nz = diff[diff != 0]
    res = {"n_pairs": int(len(a)), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
           "mean_difference": float(diff.mean()), "a_higher": int((diff > 0).sum()),
           "b_higher": int((diff < 0).sum()), "ties": int((diff == 0).sum())}
    if len(nz) < 2:
        res["test"] = "not run (fewer than two non-tied pairs)"
        return res
    w = stats.wilcoxon(a, b, zero_method="wilcox")
    ranks = stats.rankdata(np.abs(nz))
    res.update({"test": "Wilcoxon signed-rank (two-sided)",
                "statistic": float(w.statistic), "p_value": float(w.pvalue),
                "rank_biserial": float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())})
    return res


def run_condition_comparison(summary: dict) -> None:
    """
    --conditions: compare the llm, template and oracle prompt sources on the
    clips that have an image for every available source. Adds
    summary["conditions"]; saves evaluation/conditions/.
    """
    data = {src: _load_condition(src) for src in CONDITIONS}
    available = [src for src in CONDITIONS if data[src]]
    if "llm" not in available or len(available) < 2:
        print("[Eval] --conditions needs llm images and at least one of template/oracle; skipped.")
        return
    stems = sorted(set.intersection(*(set(data[src]) for src in available)))
    if not stems:
        print("[Eval] No clip has images for every condition; skipped.")
        return
    has_oracle = "oracle" in available
    print(f"[Eval] Comparing {', '.join(available)} on {len(stems)} clip(s).")

    clip = _ClipEmbedder()
    rows = []
    for k, stem in enumerate(stems, start=1):
        row = {"stem": stem}
        oracle_txt = clip.text(data["oracle"][stem]["prompt"]) if has_oracle else None
        oracle_img = (clip.image(_condition_dir("oracle") / data["oracle"][stem]["image_file"])
                      if has_oracle else None)
        for src in available:
            d = data[src][stem]
            img = (oracle_img if src == "oracle"
                   else clip.image(_condition_dir(src) / d["image_file"]))
            row[f"{src}_prompt"] = d["prompt"]
            row[f"{src}_clipscore_own"] = CLIPSCORE_WEIGHT * max(float(img @ clip.text(d["prompt"])), 0.0)
            if has_oracle and src != "oracle":
                row[f"{src}_clipscore_vs_oracle_prompt"] = CLIPSCORE_WEIGHT * max(float(img @ oracle_txt), 0.0)
                row[f"{src}_image_similarity_to_oracle"] = float(img @ oracle_img)
        rows.append(row)
        print(f"[Eval]   ({k}/{len(stems)}) {stem}")
    clip.close()

    out = OUTPUT_DIR / "conditions"
    _write_csv(out / "per_file.csv", [{k: (round(v, 4) if isinstance(v, float) else v)
                                       for k, v in r.items()} for r in rows])

    metrics = [m for m in ("clipscore_own", "clipscore_vs_oracle_prompt",
                           "image_similarity_to_oracle")
               if f"llm_{m}" in rows[0]]
    result: dict = {"clips": len(stems), "conditions": available, "means": {}, "tests": {}}
    for src in available:
        for m in metrics:
            key = f"{src}_{m}"
            if key in rows[0]:
                result["means"][key] = float(np.mean([r[key] for r in rows]))
    if "template" in available:
        for m in metrics:
            result["tests"][f"llm_vs_template_{m}"] = _paired_test(
                [r[f"llm_{m}"] for r in rows], [r[f"template_{m}"] for r in rows])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "conditions.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    # One panel per metric: every clip as a dot, the condition mean as a bar.
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 3.4))
    titles = {"clipscore_own": "CLIPScore vs own prompt",
              "clipscore_vs_oracle_prompt": "CLIPScore vs oracle prompt",
              "image_similarity_to_oracle": "Image similarity to oracle image"}
    for ax, m in zip(np.atleast_1d(axes), metrics):
        srcs = [src for src in available if f"{src}_{m}" in rows[0]]
        for i, src in enumerate(srcs):
            vals = [r[f"{src}_{m}"] for r in rows]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=22,
                       color=SERIES[i % len(SERIES)], alpha=0.8, edgecolors=SURFACE, linewidths=1)
            ax.plot([i - 0.3, i + 0.3], [np.mean(vals)] * 2, color=INK, linewidth=2)
        ax.set_xticks(range(len(srcs)), srcs)
        ax.set_title(titles[m], fontsize=9.5)
        ax.grid(axis="x", visible=False)
    _save(fig, out / "condition_comparison")

    summary["conditions"] = {"clips": len(stems), **result["means"],
                             **{f"{t}_p": v.get("p_value") for t, v in result["tests"].items()},
                             **{f"{t}_r": v.get("rank_biserial") for t, v in result["tests"].items()}}
    print("[Eval] Condition comparison done.")


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
def save_summary(summary: dict) -> None:
    """
    Save the summary as summary.json (nested) and summary.csv (one row per
    scalar metric; nested values are only in the JSON), and print it.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rows = []
    for section, values in summary.items():
        if isinstance(values, dict):
            for k, v in values.items():
                if not isinstance(v, (dict, list)):
                    rows.append({"section": section, "metric": k,
                                 "value": round(v, 4) if isinstance(v, float) else v})
    _write_csv(OUTPUT_DIR / "summary.csv", rows)

    print("\n[Eval] ── Summary ─────────────────────────────────────────────")
    for r in rows:
        print(f"  {r['section']:<13} {r['metric']:<40} {r['value']}")
    print(f"\n[Eval] Everything saved to '{OUTPUT_DIR}/'.")


def main() -> None:
    """Parse the options and run the requested analyses, then save the summary."""
    parser = argparse.ArgumentParser(description="Collect all evaluation metrics and figures")
    parser.add_argument("--baselines", action="store_true",
                        help="also run clean (unmixed) baselines; loads the models")
    parser.add_argument("--images", action="store_true",
                        help="also run CLIPScore, bias analysis, prompt checks and examples")
    parser.add_argument("--conditions", action="store_true",
                        help="also compare the llm, template and oracle prompt sources")
    args = parser.parse_args()

    _style()
    summary: dict = {}
    info = _load_json(DATASET_INFO)
    if info:
        summary["dataset"] = {k: info[k] for k in
                              ("n_built", "n_with_music", "seed", "no_music_fraction",
                               "sfx_gain_db", "music_gain_db") if k in info}

    evaluate_asr(summary)
    evaluate_sound_events(summary)
    evaluate_music(summary)
    evaluate_prompts_and_images(summary)
    if args.baselines:
        run_baselines(summary)
    if args.images:
        run_image_analyses(summary)
    if args.conditions:
        run_condition_comparison(summary)

    # Sections produced only by an optional flag are kept from the previous
    # summary when that flag was not given, so running e.g. --baselines alone
    # does not erase the CLIPScore results of an earlier --images run.
    previous = _load_quiet(OUTPUT_DIR / "summary.json") or {}
    for key in ("baselines", "clipscore", "bias", "prompt_checks", "conditions"):
        if key not in summary and key in previous:
            summary[key] = previous[key]
            print(f"[Eval] '{key}' kept from the previous summary (its flag was not given).")
    save_summary(summary)


if __name__ == "__main__":
    main()