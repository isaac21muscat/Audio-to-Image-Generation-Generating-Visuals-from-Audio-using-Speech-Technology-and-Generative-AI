"""
genre_classification_module.py
-------------------------------
Two-stage music analysis branch.

Stage 3 of the pipeline (see main.py). Produces one JSON file per audio file
stating whether it contains music and, if so, its genre, which the fusion
stage passes on to the LLM.

Stage 1 — Music-presence gate
    The Audio Spectrogram Transformer (AST), trained on AudioSet, estimates
    the probability that a clip contains music using AudioSet's "Music" tag.
    Only clips whose score exceeds MUSIC_PRESENCE_THRESHOLD go on to genre
    classification; the rest are marked "no_music". The gate exists because
    the genre model is a closed-set classifier with no "not music" class.
    The threshold was selected on a separate tuning set (tune_gate_threshold.py).

Stage 2 — Genre classification with a reject option
    Gated clips are classified into one of the ten GTZAN genres by one of two
    interchangeable backends (GENRE_BACKEND, or --genre-backend):

      distilhubert  DistilHuBERT fine-tuned on GTZAN (the original backend).
      ast           The AST model already loaded for the gate, using its own
                    AudioSet genre classes, which cover all ten GTZAN genres
                    (AST_GENRE_LABELS). No extra model and no fine-tuning;
                    AST is a general audio model trained on AudioSet, not a
                    speech model, and AudioSet's genre labels were learned
                    from real recordings that often contain other sounds.
                    The ten sigmoid scores are renormalised to sum to 1 so
                    the same reject option can be applied.

    Because the classifier always produces a top prediction, a genre is
    accepted only when the top confidence is high enough AND the score
    distribution is peaked enough (low entropy). Otherwise the clip is
    marked "uncertain".

Each result has a status of "genre", "uncertain" or "no_music".

Both models are run through Hugging Face transformers directly (feature
extractor + model) rather than the high-level pipeline() helper, so that the
correct output activation can be applied to each: a sigmoid for AST's
multi-label output, a softmax for the single-label genre classifier.

Two run modes
-------------
  testing     Analyses every audio file in input_audio_files/ and saves
              results to genre_labels/. Default mode.

  evaluation  Analyses the evaluation dataset and reports:
                - music gate:  accuracy, precision, recall, F1 (binary)
                - genre:       accuracy and macro-F1 over confidently accepted
                               clips, plus coverage (share of music clips that
                               received a confident genre)
              Results go to genre_labels/evaluation/.

Usage
-----
  python genre_classification_module.py                    # testing mode
  python genre_classification_module.py --mode evaluation
  # Compare backends without overwriting the pipeline's outputs:
  python genre_classification_module.py --mode evaluation --genre-backend ast --tag ast
"""

import argparse
import json
import re
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


# ── Run modes ──────────────────────────────────────────────────────────────────
# See the module docstring for what each mode does.
MODE_TESTING    = "testing"
MODE_EVALUATION = "evaluation"
VALID_MODES     = (MODE_TESTING, MODE_EVALUATION)

# ── Result statuses ────────────────────────────────────────────────────────────
STATUS_GENRE     = "genre"       # music detected, genre confidently assigned
STATUS_UNCERTAIN = "uncertain"   # music detected, genre prediction rejected
STATUS_NO_MUSIC  = "no_music"    # clip did not pass the music-presence gate

# ── Directory paths ────────────────────────────────────────────────────────────
INPUT_AUDIO_DIR   = Path("input_audio_files")          # testing mode input
GENRE_LABELS_DIR  = Path("genre_labels")               # testing mode output

EVAL_DATASET_DIR  = Path("evaluation_dataset")         # evaluation mode input
EVAL_OUTPUT_DIR   = GENRE_LABELS_DIR / "evaluation"    # evaluation mode output
EVAL_RESULTS_PATH = EVAL_OUTPUT_DIR / "genre_eval_results.json"   # metrics summary

# ── Supported audio formats ────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".webm"}

# ── Audio ──────────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000              # both AST and DistilHuBERT expect 16 kHz mono
# Audio is loaded once at this rate and shared by both stages.

# ── Stage 1: music-presence gate (AST) ─────────────────────────────────────────
MUSIC_DETECTION_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
MUSIC_LABEL                = "Music"   # AudioSet's dedicated Music tag
# Clip passes only if its score exceeds this. Selected by tune_gate_threshold.py
# on the tuning set (maximum F1, middle of the tied range); specific to music
# mixed 12 dB below speech, so it may need re-selecting for other material.
MUSIC_PRESENCE_THRESHOLD   = 0.144
AST_WINDOW_SECONDS         = 10        # AST's input is fixed at ~10.24 s
                                       # (longer windows are truncated)
AST_MIN_CHUNK_SECONDS      = 1         # drop trailing scraps shorter than this

# ── Stage 2: genre classification ─────────────────────────────────────────────
# Backend used by default; see the module docstring.
BACKEND_DISTILHUBERT = "distilhubert"
BACKEND_AST          = "ast"
GENRE_BACKENDS       = (BACKEND_DISTILHUBERT, BACKEND_AST)
GENRE_BACKEND        = BACKEND_DISTILHUBERT

# DistilHuBERT-GTZAN: a publicly released checkpoint (fine-tuned by its
# author, not in this project), used as is.
GENRE_MODEL_NAME           = "sanchit-gandhi/distilhubert-finetuned-gtzan"

# AST backend: AudioSet display name of each GTZAN genre.
AST_GENRE_LABELS = {
    "blues":     "Blues",
    "classical": "Classical music",
    "country":   "Country",
    "disco":     "Disco",
    "hiphop":    "Hip hop music",
    "jazz":      "Jazz",
    "metal":     "Heavy metal",
    "pop":       "Pop music",
    "reggae":    "Reggae",
    "rock":      "Rock music",
}

# Run-time settings, changed by the command-line options (see the entry
# point), so every output records the backend actually used.
RUN_SETTINGS = {"backend": GENRE_BACKEND, "genre_model_name": GENRE_MODEL_NAME,
                "tag": None}


def _eval_output_dir() -> Path:
    """genre_labels/evaluation, or genre_labels/evaluation_<tag> for comparison runs."""
    tag = RUN_SETTINGS["tag"]
    return EVAL_OUTPUT_DIR.with_name(f"{EVAL_OUTPUT_DIR.name}_{tag}") if tag else EVAL_OUTPUT_DIR


def _load_both_models() -> tuple[dict, dict]:
    """Load the gate (AST) and the genre classifier, sharing AST when possible."""
    detector = load_music_detector()
    classifier = load_genre_model(RUN_SETTINGS["backend"], detector)
    RUN_SETTINGS["genre_model_name"] = classifier["name"]
    return detector, classifier
GENRE_WINDOW_SECONDS       = 30        # matches the 30 s GTZAN clips it was trained on
GENRE_MIN_CHUNK_SECONDS    = 5         # drop trailing scraps shorter than this

# The ten GTZAN genres, in the normalised form used throughout (see
# normalise_genre()).
GENRE_CLASSES = (
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
)

# ── Reject option ──────────────────────────────────────────────────────────────
# A genre is accepted only if BOTH conditions hold. Fixed in advance rather
# than tuned: the held-out GTZAN data is reserved for evaluation, and the
# tuning set's music comes from the classifier's own training clips, on which
# its overconfidence would bias any tuned value (Section 4.2.3).
MIN_CONFIDENCE_THRESHOLD = 0.4   # top genre probability; 4x chance for 10 genres
MAX_ENTROPY_THRESHOLD    = 2.5   # bits; about 75% of the log2(10) ≈ 3.32 maximum


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def _device() -> str:
    """Use the GPU if one is available, otherwise the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def normalise_genre(label: str) -> str:
    """Lower-case and strip non-letters so 'Hip-Hop' and 'hiphop' match."""
    return re.sub(r"[^a-z]", "", label.lower())


def load_audio(audio_path: Path) -> np.ndarray:
    """
    Load an audio file as 16 kHz mono float32.

    Raises ValueError for an empty file, so that it is reported as an error
    rather than producing a meaningless score.
    """
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError("audio file is empty")
    return audio.astype(np.float32)


def chunk_audio(audio: np.ndarray, window_sec: float,
                min_sec: float) -> list[np.ndarray]:
    """
    Split audio into consecutive, non-overlapping fixed-length windows.

    A trailing window shorter than min_sec is dropped, as it carries too
    little audio for a reliable prediction and would count as much as a
    full window in the average. If every window would be dropped, the start
    of the audio is used instead, so at least one window is always returned.

    Args:
        audio:      16 kHz mono signal.
        window_sec: Window length in seconds.
        min_sec:    Minimum length of the final window in seconds.

    Returns:
        List of windows (a clip no longer than one window is returned whole).
    """
    window_len = int(window_sec * SAMPLE_RATE)
    if len(audio) <= window_len:
        return [audio]   # fits in one window: no splitting needed

    min_len = int(min_sec * SAMPLE_RATE)
    chunks = [
        audio[i:i + window_len]
        for i in range(0, len(audio), window_len)
        if len(audio[i:i + window_len]) >= min_len
    ]
    return chunks or [audio[:window_len]]


def _load_hf_classifier(model_name: str, tag: str) -> dict:
    """
    Load a Hugging Face audio classifier and its feature extractor.

    The feature extractor converts raw audio into the model's input format
    (a spectrogram for AST, a normalised waveform for DistilHuBERT).

    Args:
        model_name: Hugging Face model identifier.
        tag:        Short description used in log messages.

    Returns:
        {"fe": feature extractor, "model": model, "device": "cuda" or "cpu"}
    """
    device = _device()
    where = f"GPU: {torch.cuda.get_device_name(0)}" if device == "cuda" else "CPU"
    print(f"[Genre] Loading {tag} '{model_name}' on {where} ...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModelForAudioClassification.from_pretrained(model_name)
    model.to(device).eval()   # eval(): inference mode (e.g. disables dropout)

    print(f"[Genre] {tag.capitalize()} loaded successfully.")
    return {"fe": feature_extractor, "model": model, "device": device}


@torch.no_grad()   # no gradients needed for inference: saves memory and time
def _logits(clf: dict, chunk: np.ndarray) -> torch.Tensor:
    """
    Run one audio chunk through a loaded classifier and return its logits.

    Logits are the raw, unnormalised outputs; the caller applies a sigmoid or
    softmax as appropriate for the model. Returned on the CPU as float32.
    """
    inputs = clf["fe"](chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = inputs.to(clf["device"])
    return clf["model"](**inputs).logits[0].float().cpu()


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: music-presence gate
# ══════════════════════════════════════════════════════════════════════════════
def load_music_detector() -> dict:
    """
    Load AST (AudioSet) and locate the index of its 'Music' tag.

    The index is looked up by name from the model's own label list rather
    than hard-coded, so it is correct for this checkpoint.
    """
    detector = _load_hf_classifier(MUSIC_DETECTION_MODEL_NAME, "music detector")
    label2id = detector["model"].config.label2id
    if MUSIC_LABEL not in label2id:
        raise RuntimeError(f"'{MUSIC_LABEL}' tag not found in the AST model labels.")
    detector["music_idx"] = label2id[MUSIC_LABEL]
    return detector


def detect_music_presence(detector: dict, audio: np.ndarray) -> float:
    """
    Probability that the clip contains music, from AST's 'Music' tag.

    AudioSet is multi-label and AST was trained with a sigmoid output per
    class, so a sigmoid (not a softmax over all 527 tags) is applied. Scores
    are averaged over ~10 s windows, AST's native input length.

    Args:
        detector: Output of load_music_detector().
        audio:    16 kHz mono signal.

    Returns:
        Mean Music probability in [0, 1].
    """
    scores = [
        torch.sigmoid(_logits(detector, chunk)[detector["music_idx"]]).item()
        for chunk in chunk_audio(audio, AST_WINDOW_SECONDS, AST_MIN_CHUNK_SECONDS)
    ]
    return float(np.mean(scores))


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: genre classification with reject option
# ══════════════════════════════════════════════════════════════════════════════
def load_genre_model(backend: str | None = None, detector: dict | None = None) -> dict:
    """
    Load the genre classifier for the chosen backend.

    Args:
        backend:  "distilhubert" or "ast" (default: GENRE_BACKEND).
        detector: an already loaded music detector (AST); reused by the "ast"
                  backend instead of loading AST a second time.

    Returns:
        A classifier dict for classify_genre(), with a "backend" key.
    """
    backend = backend or GENRE_BACKEND
    if backend not in GENRE_BACKENDS:
        raise ValueError(f"Unknown genre backend '{backend}'. Choose from {GENRE_BACKENDS}.")
    if backend == BACKEND_DISTILHUBERT:
        clf = _load_hf_classifier(GENRE_MODEL_NAME, "genre model")
        clf.update(backend=backend, name=GENRE_MODEL_NAME)
        return clf

    clf = dict(detector) if detector else _load_hf_classifier(
        MUSIC_DETECTION_MODEL_NAME, "genre model (AST)")
    label2id = clf["model"].config.label2id
    missing = [lbl for lbl in AST_GENRE_LABELS.values() if lbl not in label2id]
    if missing:
        raise RuntimeError(f"AST labels not found: {missing}")
    clf.update(backend=backend, name=f"{MUSIC_DETECTION_MODEL_NAME} (AudioSet genre classes)",
               genre_idx={g: label2id[lbl] for g, lbl in AST_GENRE_LABELS.items()})
    return clf


def _classify_genre_ast(classifier: dict, audio: np.ndarray) -> dict[str, float]:
    """
    AST backend: sigmoid score of each of the ten AudioSet genre classes,
    averaged over ~10 s windows and renormalised to sum to 1.
    """
    idx = classifier["genre_idx"]
    per_window = []
    for chunk in chunk_audio(audio, AST_WINDOW_SECONDS, AST_MIN_CHUNK_SECONDS):
        logits = _logits(classifier, chunk)
        per_window.append([torch.sigmoid(logits[idx[g]]).item() for g in GENRE_CLASSES])
    raw = np.mean(per_window, axis=0)
    probs = raw / raw.sum() if raw.sum() > 0 else np.full(len(GENRE_CLASSES), 1 / len(GENRE_CLASSES))
    scores = {g: float(p) for g, p in zip(GENRE_CLASSES, probs)}
    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))


def classify_genre(classifier: dict, audio: np.ndarray) -> dict[str, float]:
    """
    Full genre probability distribution for a clip.

    DistilHuBERT: GTZAN is single-label, so a softmax is applied per 30 s
    window and the probabilities are averaged across windows.
    AST: see _classify_genre_ast().

    Returns:
        {genre: probability}, sorted from most to least likely, with genre
        names normalised (see normalise_genre()).
    """
    if classifier.get("backend") == BACKEND_AST:
        return _classify_genre_ast(classifier, audio)
    id2label = classifier["model"].config.id2label
    probs = np.mean([
        torch.softmax(_logits(classifier, chunk), dim=-1).numpy()
        for chunk in chunk_audio(audio, GENRE_WINDOW_SECONDS, GENRE_MIN_CHUNK_SECONDS)
    ], axis=0)

    scores = {normalise_genre(id2label[i]): float(p) for i, p in enumerate(probs)}
    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))


def apply_reject_option(scores: dict[str, float]) -> dict:
    """
    Accept the top genre only if its confidence is high enough and the
    distribution is peaked enough (Shannon entropy in bits).

    Confidence rejects predictions split between competing genres; entropy
    rejects distributions spread across many genres, typical of input the
    model has not learned to recognise.

    Args:
        scores: Output of classify_genre(), sorted most likely first.

    Returns:
        {"raw_top_genre", "confidence", "entropy", "accepted"}
    """
    # scores is sorted, so the first entry is the top genre.
    top_genre, confidence = next(iter(scores.items()))

    # Shannon entropy H = -sum(p * log2 p). Zero probabilities are skipped,
    # as log2(0) is undefined and they contribute nothing to the sum.
    probs = np.array([p for p in scores.values() if p > 0])
    entropy = float(-np.sum(probs * np.log2(probs)))

    accepted = (confidence >= MIN_CONFIDENCE_THRESHOLD
                and entropy <= MAX_ENTROPY_THRESHOLD)

    return {
        "raw_top_genre": top_genre,
        "confidence":    confidence,
        "entropy":       entropy,
        "accepted":      accepted,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Full branch for one file
# ══════════════════════════════════════════════════════════════════════════════
def analyse_file(detector: dict, classifier: dict, audio_path: Path) -> dict:
    """
    Run the gate and, if passed, genre classification with the reject option.

    Returns a result dict with:
        status          "genre" | "uncertain" | "no_music"
        music_presence  AST Music score in [0, 1]
        music_detected  True if the score exceeded the threshold
        top_genre       accepted genre, or None
        raw_top_genre   the model's top guess even if rejected (for inspection)
        confidence, entropy, all_scores
    """
    print(f"[Genre] Analysing: {audio_path.name}")
    audio = load_audio(audio_path)   # loaded once, used by both stages

    # ── Stage 1: gate ─────────────────────────────────────────────────────
    music_presence = detect_music_presence(detector, audio)
    music_detected = music_presence > MUSIC_PRESENCE_THRESHOLD

    # Below the threshold: stop here. The genre model is never run, and all
    # genre fields are empty.
    if not music_detected:
        print(f"[Genre]   No music (presence {music_presence:.2f} "
              f"≤ {MUSIC_PRESENCE_THRESHOLD})")
        return {
            "status":         STATUS_NO_MUSIC,
            "music_presence": music_presence,
            "music_detected": False,
            "top_genre":      None,
            "raw_top_genre":  None,
            "confidence":     None,
            "entropy":        None,
            "all_scores":     {},
        }

    # ── Stage 2: genre with reject option ─────────────────────────────────
    scores = classify_genre(classifier, audio)
    decision = apply_reject_option(scores)
    status = STATUS_GENRE if decision["accepted"] else STATUS_UNCERTAIN

    print(f"[Genre]   Music {music_presence:.2f} -> {status}: "
          f"{decision['raw_top_genre']} (conf {decision['confidence']:.2f}, "
          f"entropy {decision['entropy']:.2f} bits)")

    return {
        "status":         status,
        "music_presence": music_presence,
        "music_detected": True,
        # Only an accepted genre is reported as top_genre; the model's top
        # guess is kept separately in raw_top_genre for analysis.
        "top_genre":      decision["raw_top_genre"] if decision["accepted"] else None,
        "raw_top_genre":  decision["raw_top_genre"],
        "confidence":     decision["confidence"],
        "entropy":        decision["entropy"],
        "all_scores":     scores,
    }


def save_genre_result(result: dict, audio_path: Path,
                      output_dir: Path = GENRE_LABELS_DIR,
                      extra: dict | None = None) -> Path:
    """
    Save a result to <output_dir>/<stem>.json.

    The thresholds in use are stored with every result, so each file records
    the settings that produced it.

    Args:
        result:     Output of analyse_file().
        audio_path: The audio file that was analysed.
        output_dir: Folder to save into.
        extra:      Additional fields, e.g. the ground truth in evaluation
                    mode (removed by the fusion stage).

    Returns:
        Path of the saved JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / (audio_path.stem + ".json")

    payload = {
        "source_file":    audio_path.name,
        "music_model":    MUSIC_DETECTION_MODEL_NAME,
        "genre_model":    RUN_SETTINGS["genre_model_name"],
        "genre_backend":  RUN_SETTINGS["backend"],
        "thresholds": {
            "music_presence": MUSIC_PRESENCE_THRESHOLD,
            "min_confidence": MIN_CONFIDENCE_THRESHOLD,
            "max_entropy":    MAX_ENTROPY_THRESHOLD,
        },
        **result,
    }
    if extra:
        payload.update(extra)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[Genre] Result saved: {json_path}")
    return json_path


def get_audio_files(directory: Path = INPUT_AUDIO_DIR) -> list[Path]:
    """Retrieve all supported audio files from a directory."""
    if not directory.exists():
        print(f"[Genre] Warning: Input directory '{directory}' not found.")
        return []

    # Sorted so that files are always processed in the same order.
    audio_files = sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not audio_files:
        print(f"[Genre] No supported audio files found in '{directory}'.")
    else:
        print(f"[Genre] Found {len(audio_files)} audio file(s) to process.")
    return audio_files


# ══════════════════════════════════════════════════════════════════════════════
# Testing mode
# ══════════════════════════════════════════════════════════════════════════════
def run_testing_mode() -> dict[str, dict]:
    """
    Analyse every audio file in input_audio_files/ and save the results.

    Returns:
        Dictionary mapping audio filename → result dict ({} on error).
    """
    results: dict[str, dict] = {}
    audio_files = get_audio_files(INPUT_AUDIO_DIR)
    if not audio_files:
        return results

    # Load both models once and reuse them for every file.
    detector, classifier = _load_both_models()

    for audio_path in audio_files:
        # An error on one file is reported and the others are still processed.
        try:
            result = analyse_file(detector, classifier, audio_path)
            save_genre_result(result, audio_path, GENRE_LABELS_DIR)
            results[audio_path.name] = result
        except Exception as e:
            print(f"[Genre] Error processing '{audio_path.name}': {e}")
            results[audio_path.name] = {}

    # Count the outcomes for the closing summary line.
    counts = {s: sum(1 for r in results.values() if r.get("status") == s)
              for s in (STATUS_GENRE, STATUS_UNCERTAIN, STATUS_NO_MUSIC)}
    print(f"\n[Genre] Testing mode complete. Processed {len(results)} file(s): "
          f"{counts[STATUS_GENRE]} genre, {counts[STATUS_UNCERTAIN]} uncertain, "
          f"{counts[STATUS_NO_MUSIC]} no music.")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation mode
# ══════════════════════════════════════════════════════════════════════════════
def load_evaluation_dataset() -> list[tuple[Path, bool, str | None]]:
    """
    Load (audio_path, is_music, genre) triples from the evaluation dataset
    built by dataset_builder.py (GTZAN held-out ground truth). Clips built
    without a music layer are the gate's negatives.

    Returns:
        List of (combined clip path, contains music, GTZAN genre or None).
    """
    from dataset_builder import load_metadata_records

    dataset = []
    for audio_path, meta in load_metadata_records(EVAL_DATASET_DIR):
        music = meta.get("music")
        if music:
            dataset.append((audio_path, True, music.get("ground_truth_genre")))
        else:
            dataset.append((audio_path, False, None))

    n_music = sum(1 for _, is_music, _ in dataset if is_music)
    print(f"[Genre-Eval] Loaded {len(dataset)} evaluation sample(s) "
          f"({n_music} with music, {len(dataset) - n_music} without).")
    return dataset


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """
    Precision, recall, F1 from counts (0.0 where undefined).

    precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = harmonic mean.
    """
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def compute_gate_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    """
    Binary accuracy, precision, recall and F1 for the music-presence gate.

    "Positive" means music: a false positive is a clip without music that
    passed the gate, a false negative a music clip that was rejected.

    Args:
        y_true: Whether each clip contains music (ground truth).
        y_pred: Whether the gate passed each clip.
    """
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))

    precision, recall, f1 = _prf(tp, fp, fn)
    n = len(y_true)
    return {
        "accuracy":  (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n":  n,
    }


def compute_genre_metrics(records: list[dict]) -> dict:
    """
    Genre accuracy and macro-F1 over confidently accepted clips, plus coverage.

    Only clips with a ground-truth GTZAN genre are considered.
      - coverage: accepted / all music clips with a genre label (clips
                  rejected by the gate or marked uncertain count as not covered)
      - accuracy, macro-F1: computed only over the accepted clips

    Args:
        records: One dict per music clip with "true_genre", "pred_genre"
                 (None unless accepted) and "status".

    Returns:
        Counts, coverage, accuracy, macro-F1 and per-class scores.
    """
    labelled = [r for r in records if r["true_genre"] in GENRE_CLASSES]
    accepted = [r for r in labelled if r["status"] == STATUS_GENRE]

    n_labelled, n_accepted = len(labelled), len(accepted)
    correct = sum(r["pred_genre"] == r["true_genre"] for r in accepted)

    # Per-genre precision, recall and F1 over the accepted clips, treating
    # each genre in turn as the positive class (one-vs-rest).
    per_class = {}
    for g in GENRE_CLASSES:
        tp = sum(r["pred_genre"] == g and r["true_genre"] == g for r in accepted)
        fp = sum(r["pred_genre"] == g and r["true_genre"] != g for r in accepted)
        fn = sum(r["pred_genre"] != g and r["true_genre"] == g for r in accepted)
        if tp + fp + fn == 0:
            continue   # class absent from accepted clips: left out of macro-F1
        p, r, f = _prf(tp, fp, fn)
        per_class[g] = {"precision": p, "recall": r, "f1": f,
                        "tp": tp, "fp": fp, "fn": fn}

    return {
        "music_clips_with_genre": n_labelled,
        "accepted":               n_accepted,
        "uncertain":  sum(r["status"] == STATUS_UNCERTAIN for r in labelled),
        "gated_out":  sum(r["status"] == STATUS_NO_MUSIC  for r in labelled),
        "coverage":   n_accepted / n_labelled if n_labelled else 0.0,
        "accuracy":   correct / n_accepted if n_accepted else 0.0,
        "macro_f1":   (sum(c["f1"] for c in per_class.values()) / len(per_class)
                       if per_class else 0.0),
        "per_class":  per_class,
    }


def run_evaluation_mode() -> dict[str, dict]:
    """
    Analyse the evaluation dataset and evaluate the gate and the genre
    classifier separately.

    Returns:
        Dictionary mapping audio filename → result dict
        (same shape as testing mode, so main.py's summary still works).
    """
    results: dict[str, dict] = {}
    dataset = load_evaluation_dataset()
    if not dataset:
        print("[Genre-Eval] No evaluation samples. Nothing to evaluate.")
        return results

    detector, classifier = _load_both_models()

    # gate_true / gate_pred: one entry per clip, for the gate metrics.
    # records: one entry per music clip, for the genre metrics.
    gate_true, gate_pred, records = [], [], []
    out_dir = _eval_output_dir()

    for audio_path, is_music, genre in dataset:
        name = audio_path.name
        # Normalise so the ground truth matches the model's label spelling.
        true_genre = normalise_genre(genre) if genre else None

        try:
            result = analyse_file(detector, classifier, audio_path)
        except Exception as e:
            print(f"[Genre-Eval] Error processing '{name}': {e}")
            results[name] = {}
            continue   # unreadable files are excluded from the metrics

        results[name] = result
        save_genre_result(result, audio_path, out_dir,
                          extra={"true_is_music": is_music,
                                 "true_genre":    true_genre})

        # The gate is scored on every clip; the genre only on music clips.
        gate_true.append(bool(is_music))
        gate_pred.append(result["music_detected"])
        if is_music:
            records.append({"true_genre": true_genre,
                            "pred_genre": result["top_genre"],
                            "status":     result["status"]})

    if not gate_true:
        print("[Genre-Eval] No files could be evaluated.")
        return results

    # ── Score both stages and save the summary ────────────────────────────
    gate = compute_gate_metrics(gate_true, gate_pred)
    genre = compute_genre_metrics(records)

    summary = {
        "music_model": MUSIC_DETECTION_MODEL_NAME,
        "genre_model": RUN_SETTINGS["genre_model_name"],
        "genre_backend": RUN_SETTINGS["backend"],
        "thresholds": {
            "music_presence": MUSIC_PRESENCE_THRESHOLD,
            "min_confidence": MIN_CONFIDENCE_THRESHOLD,
            "max_entropy":    MAX_ENTROPY_THRESHOLD,
        },
        "music_gate":           gate,
        "genre_classification": genre,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / EVAL_RESULTS_PATH.name
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Genre-Eval] Music gate  — Acc {gate['accuracy']:.4f}  "
          f"P {gate['precision']:.4f}  R {gate['recall']:.4f}  "
          f"F1 {gate['f1']:.4f}  (n={gate['n']})")
    print(f"[Genre-Eval] Genre       — Acc {genre['accuracy']:.4f}  "
          f"Macro-F1 {genre['macro_f1']:.4f}  "
          f"Coverage {genre['coverage']:.4f} "
          f"({genre['accepted']}/{genre['music_clips_with_genre']})")
    print(f"[Genre-Eval] Results saved: {results_path}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline entry
# ══════════════════════════════════════════════════════════════════════════════
def run_genre_classification_pipeline(mode: str = MODE_TESTING) -> dict[str, dict]:
    """
    Run the music branch in the chosen mode.

    Args:
        mode: "testing" (default) or "evaluation".

    Returns:
        Dictionary mapping audio filename → result dict.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown genre mode '{mode}'. Choose from {VALID_MODES}.")

    print(f"[Genre] Mode: {mode}")
    if mode == MODE_EVALUATION:
        return run_evaluation_mode()
    return run_testing_mode()


# ── Standalone entry point ─────────────────────────────────────────────────────
# Runs only when the file is executed directly, not when main.py imports it.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AST music gate + DistilHuBERT-GTZAN genre module")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: analyse input_audio_files/ (default); "
                             "evaluation: analyse the dataset and compute metrics")
    parser.add_argument("--genre-backend", choices=GENRE_BACKENDS, default=GENRE_BACKEND,
                        help=f"genre classifier (default {GENRE_BACKEND})")
    parser.add_argument("--tag", default=None,
                        help="evaluation: write to genre_labels/evaluation_<tag>/ "
                             "instead of the folder the pipeline reads")
    args = parser.parse_args()
    RUN_SETTINGS["backend"] = args.genre_backend
    RUN_SETTINGS["tag"] = args.tag
    if args.genre_backend != GENRE_BACKEND and not args.tag and args.mode == MODE_EVALUATION:
        print("[Genre] Warning: a non-default backend without --tag overwrites the "
              "outputs the rest of the pipeline reads.")
    run_genre_classification_pipeline(args.mode)