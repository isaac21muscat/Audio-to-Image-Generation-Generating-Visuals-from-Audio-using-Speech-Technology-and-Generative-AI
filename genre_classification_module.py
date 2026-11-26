# """
# genre_classification_module.py
# -------------------------------
# Music Genre Classification module using distilhubert-finetuned-gtzan.
# Processes audio files from the input_audio_files/ directory
# and saves genre predictions to the genre_classifications/ directory.
# """

# import os
# import json
# from pathlib import Path

# import numpy as np
# import librosa
# from transformers import pipeline


# # ── Directory paths ────────────────────────────────────────────────────────────
# INPUT_AUDIO_DIR = Path("input_audio_files")
# GENRE_CLASSIFICATIONS_DIR = Path("genre_classifications")

# # ── Supported audio formats ────────────────────────────────────────────────────
# SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".webm"}

# # ── Model configuration ────────────────────────────────────────────────────────
# GENRE_MODEL_NAME = "sanchit-gandhi/distilhubert-finetuned-gtzan"
# TARGET_SAMPLE_RATE = 16000
# WINDOW_SECONDS = 30  # matches GTZAN clip length used in model training

# # ── Music presence gating ──────────────────────────────────────────────────────
# # distilhubert-finetuned-gtzan has no "not music" class, so before running it
# # we first check whether the audio actually contains music at all, using a
# # general-purpose AudioSet-trained tagger. Only files that clear this gate
# # get sent to genre classification — speech, silence, and SFX-only files are
# # short-circuited before the (comparatively expensive) genre model ever runs.
# MUSIC_DETECTION_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
# MUSIC_PRESENCE_THRESHOLD = 0.5  # AudioSet "Music" tag score required to proceed

# # ── Confidence gating ──────────────────────────────────────────────────────────
# # distilhubert-finetuned-gtzan is a CLOSED-SET classifier over 10 genres — it
# # has no "not music" class and will always output a top genre, even for
# # speech, silence, or noise. These thresholds flag low-confidence / ambiguous
# # predictions instead of reporting a forced genre as fact. Tune based on your
# # own validation data; these are reasonable starting points, not derived values.
# MIN_CONFIDENCE_THRESHOLD = 0.4   # below this, top prediction is unreliable
# MAX_ENTROPY_THRESHOLD = 2.5      # above this (out of log2(10)=3.32 max), distribution is too flat/uncertain


# def load_genre_model(model_name: str = GENRE_MODEL_NAME, device: int = None):
#     """
#     Load the genre classification pipeline.

#     Args:
#         model_name: HuggingFace model identifier.
#         device:     Optional override. 0 (or a GPU index) forces CUDA,
#                     -1 forces CPU. Leave as None to auto-detect (uses
#                     CUDA if available, otherwise falls back to CPU).

#     Returns:
#         Loaded HuggingFace audio-classification pipeline.
#     """
#     import torch

#     if device is None:
#         device = 0 if torch.cuda.is_available() else -1

#     if device != -1 and torch.cuda.is_available():
#         print(f"[Genre] Using GPU: {torch.cuda.get_device_name(0)}")
#     else:
#         device = -1
#         print("[Genre] Using CPU")

#     print(f"[Genre] Loading model: '{model_name}' ...")
#     classifier = pipeline("audio-classification", model=model_name, device=device)
#     print("[Genre] Model loaded successfully.")
#     return classifier


# def load_music_detector(model_name: str = MUSIC_DETECTION_MODEL_NAME, device: int = None):
#     """
#     Load the music-presence detection pipeline (general-purpose AudioSet tagger).

#     Args:
#         model_name: HuggingFace model identifier.
#         device:     Optional override, same semantics as load_genre_model.
#                     Leave as None to auto-detect.

#     Returns:
#         Loaded HuggingFace audio-classification pipeline.
#     """
#     import torch

#     if device is None:
#         device = 0 if torch.cuda.is_available() else -1

#     if device != -1 and torch.cuda.is_available():
#         print(f"[Genre] Music detector using GPU: {torch.cuda.get_device_name(0)}")
#     else:
#         device = -1
#         print("[Genre] Music detector using CPU")

#     print(f"[Genre] Loading music detection model: '{model_name}' ...")
#     detector = pipeline("audio-classification", model=model_name, device=device)
#     print("[Genre] Music detection model loaded successfully.")
#     return detector


# def _load_and_chunk(audio_path: Path) -> list[np.ndarray]:
#     """
#     Load audio, resample to 16kHz mono, and split into 30s windows.
#     Chunking matches the clip length the model was trained on, and
#     prediction scores are later averaged across chunks for a single
#     track-level result.
#     """
#     audio, _ = librosa.load(str(audio_path), sr=TARGET_SAMPLE_RATE, mono=True)
#     window_len = WINDOW_SECONDS * TARGET_SAMPLE_RATE

#     if len(audio) <= window_len:
#         return [audio]

#     chunks = [
#         audio[i:i + window_len]
#         for i in range(0, len(audio), window_len)
#         if len(audio[i:i + window_len]) >= TARGET_SAMPLE_RATE * 5  # drop trailing <5s scraps
#     ]
#     return chunks if chunks else [audio[:window_len]]


# def detect_music_presence(detector, audio_path: Path) -> float:
#     """
#     Estimate the probability that an audio file contains music, using a
#     general-purpose AudioSet tagger's "Music" label score, averaged across
#     the same chunks used for genre classification.

#     Args:
#         detector:   Loaded HuggingFace audio-classification pipeline
#                     (AudioSet-trained, e.g. AST).
#         audio_path: Path to the audio file.

#     Returns:
#         Averaged "Music" tag score in [0, 1].
#     """
#     chunks = _load_and_chunk(audio_path)

#     music_scores = []
#     for chunk in chunks:
#         results = detector(chunk, top_k=None)
#         chunk_score = next((r["score"] for r in results if r["label"] == "Music"), 0.0)
#         music_scores.append(chunk_score)

#     return float(np.mean(music_scores))


# def classify_audio_file(classifier, audio_path: Path) -> dict:
#     """
#     Classify the genre of a single audio file using the provided pipeline.

#     Args:
#         classifier: Loaded HuggingFace audio-classification pipeline.
#         audio_path: Path to the audio file.

#     Returns:
#         Dictionary with top_genre, confidence, and the full averaged
#         genre score distribution.
#     """
#     print(f"[Genre] Classifying: {audio_path.name}")
#     chunks = _load_and_chunk(audio_path)

#     score_sums: dict = {}
#     for chunk in chunks:
#         results = classifier(chunk, top_k=None)
#         for r in results:
#             score_sums[r["label"]] = score_sums.get(r["label"], 0.0) + r["score"]

#     n_chunks = len(chunks)
#     averaged_scores = {label: score / n_chunks for label, score in score_sums.items()}
#     ranked_scores = dict(sorted(averaged_scores.items(), key=lambda x: x[1], reverse=True))

#     top_genre, confidence = next(iter(ranked_scores.items()))

#     # Shannon entropy of the distribution, in bits. Low confidence + high
#     # entropy together indicate the model is essentially guessing — a strong
#     # signal the input may not be music at all (speech, silence, SFX, noise),
#     # since the model has no "not music" class to fall back on.
#     probs = np.array(list(ranked_scores.values()))
#     probs = probs[probs > 0]  # avoid log(0)
#     entropy = float(-np.sum(probs * np.log2(probs)))

#     genre_detected = (confidence >= MIN_CONFIDENCE_THRESHOLD) and (entropy <= MAX_ENTROPY_THRESHOLD)

#     return {
#         "music_presence": None,  # populated by caller when gating is used
#         "top_genre": top_genre if genre_detected else None,
#         "confidence": confidence,
#         "entropy": entropy,
#         "genre_detected": genre_detected,
#         "all_scores": ranked_scores,
#     }


# def save_genre_classification(result: dict, audio_path: Path) -> Path:
#     """
#     Save genre classification result to a .json file in the
#     genre_classifications/ directory.

#     Args:
#         result:     Dictionary returned by classify_audio_file.
#         audio_path: Original audio file path (used to derive output filename).

#     Returns:
#         Path to the saved .json result file.
#     """
#     GENRE_CLASSIFICATIONS_DIR.mkdir(parents=True, exist_ok=True)
#     json_path = GENRE_CLASSIFICATIONS_DIR / (audio_path.stem + ".json")

#     payload = {
#         "source_file": audio_path.name,
#         "model": GENRE_MODEL_NAME,
#         "music_presence": result["music_presence"],
#         "genre_detected": result["genre_detected"],
#         "top_genre": result["top_genre"],
#         "confidence": result["confidence"],
#         "entropy": result["entropy"],
#         "all_scores": result["all_scores"],
#     }

#     with open(json_path, "w", encoding="utf-8") as f:
#         json.dump(payload, f, indent=2)

#     print(f"[Genre] Classification saved: {json_path}")
#     return json_path


# def get_audio_files() -> list[Path]:
#     """
#     Retrieve all supported audio files from the input_audio_files/ directory.

#     Returns:
#         List of Path objects for each supported audio file found.
#     """
#     if not INPUT_AUDIO_DIR.exists():
#         print(f"[Genre] Warning: Input directory '{INPUT_AUDIO_DIR}' not found.")
#         return []

#     audio_files = [
#         f for f in INPUT_AUDIO_DIR.iterdir()
#         if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
#     ]

#     if not audio_files:
#         print(f"[Genre] No supported audio files found in '{INPUT_AUDIO_DIR}'.")
#     else:
#         print(f"[Genre] Found {len(audio_files)} audio file(s) to process.")

#     return sorted(audio_files)


# def run_genre_classification_pipeline() -> dict[str, dict]:
#     """
#     Main genre classification pipeline: loads the music-presence detector
#     and genre model, gates each file behind a music-presence check, and
#     classifies genre only for files that pass. Results are saved to the
#     genre_classifications/ directory.

#     Returns:
#         Dictionary mapping audio filename → classification result
#         (music_presence, genre_detected, top_genre, confidence, all_scores).
#     """
#     results = {}
#     audio_files = get_audio_files()

#     if not audio_files:
#         return results

#     detector = load_music_detector()
#     classifier = load_genre_model()

#     for audio_path in audio_files:
#         try:
#             music_presence = detect_music_presence(detector, audio_path)

#             if music_presence < MUSIC_PRESENCE_THRESHOLD:
#                 print(
#                     f"[Genre] Skipping '{audio_path.name}': music presence "
#                     f"{music_presence:.2f} below threshold {MUSIC_PRESENCE_THRESHOLD}"
#                 )
#                 result = {
#                     "music_presence": music_presence,
#                     "top_genre": None,
#                     "confidence": None,
#                     "entropy": None,
#                     "genre_detected": False,
#                     "all_scores": {},
#                 }
#             else:
#                 result = classify_audio_file(classifier, audio_path)
#                 result["music_presence"] = music_presence

#             save_genre_classification(result, audio_path)
#             results[audio_path.name] = result
#         except Exception as e:
#             print(f"[Genre] Error processing '{audio_path.name}': {e}")
#             results[audio_path.name] = {}

#     print(f"\n[Genre] Pipeline complete. Processed {len(results)} file(s).")
#     return results


# # ── Standalone entry point ─────────────────────────────────────────────────────
# if __name__ == "__main__":
#     run_genre_classification_pipeline()

"""
genre_classification_module.py
-------------------------------
Two-stage music analysis branch.

Stage 1 — Music-presence gate
    The Audio Spectrogram Transformer (AST), trained on AudioSet, estimates
    the probability that a clip contains music using AudioSet's "Music" tag.
    Only clips whose score exceeds MUSIC_PRESENCE_THRESHOLD go on to genre
    classification; the rest are marked "no_music". The gate exists because
    the genre model is a closed-set classifier with no "not music" class.

Stage 2 — Genre classification with a reject option
    DistilHuBERT fine-tuned on GTZAN classifies gated clips into one of ten
    genres. Because it always produces a top prediction, a genre is accepted
    only when the top confidence is high enough AND the score distribution
    is peaked enough (low entropy). Otherwise the clip is marked "uncertain".

Each result has a status of "genre", "uncertain" or "no_music".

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
EVAL_RESULTS_PATH = EVAL_OUTPUT_DIR / "genre_eval_results.json"

# ── Supported audio formats ────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".webm"}

# ── Audio ──────────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000              # both AST and DistilHuBERT expect 16 kHz mono

# ── Stage 1: music-presence gate (AST) ─────────────────────────────────────────
MUSIC_DETECTION_MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
MUSIC_LABEL                = "Music"   # AudioSet's dedicated Music tag
MUSIC_PRESENCE_THRESHOLD   = 0.144       # clip passes only if score exceeds this
AST_WINDOW_SECONDS         = 10        # AST's input is fixed at ~10.24 s
AST_MIN_CHUNK_SECONDS      = 1         # drop trailing scraps shorter than this

# ── Stage 2: genre classification (DistilHuBERT-GTZAN) ─────────────────────────
GENRE_MODEL_NAME           = "sanchit-gandhi/distilhubert-finetuned-gtzan"
GENRE_WINDOW_SECONDS       = 30        # matches GTZAN clip length
GENRE_MIN_CHUNK_SECONDS    = 5         # drop trailing scraps shorter than this

GENRE_CLASSES = (
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
)

# ── Reject option ──────────────────────────────────────────────────────────────
# A genre is accepted only if BOTH conditions hold. Starting points, not
# derived values: tune on validation data.
MIN_CONFIDENCE_THRESHOLD = 0.4   # top genre probability must reach this
MAX_ENTROPY_THRESHOLD    = 2.5   # bits; max possible is log2(10) ≈ 3.32


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def normalise_genre(label: str) -> str:
    """Lower-case and strip non-letters so 'Hip-Hop' and 'hiphop' match."""
    return re.sub(r"[^a-z]", "", label.lower())


def load_audio(audio_path: Path) -> np.ndarray:
    """Load an audio file as 16 kHz mono float32."""
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError("audio file is empty")
    return audio.astype(np.float32)


def chunk_audio(audio: np.ndarray, window_sec: float,
                min_sec: float) -> list[np.ndarray]:
    """Split audio into fixed windows, dropping a short trailing scrap."""
    window_len = int(window_sec * SAMPLE_RATE)
    if len(audio) <= window_len:
        return [audio]

    min_len = int(min_sec * SAMPLE_RATE)
    chunks = [
        audio[i:i + window_len]
        for i in range(0, len(audio), window_len)
        if len(audio[i:i + window_len]) >= min_len
    ]
    return chunks or [audio[:window_len]]


def _load_hf_classifier(model_name: str, tag: str) -> dict:
    """Load a Hugging Face audio classifier and its feature extractor."""
    device = _device()
    where = f"GPU: {torch.cuda.get_device_name(0)}" if device == "cuda" else "CPU"
    print(f"[Genre] Loading {tag} '{model_name}' on {where} ...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModelForAudioClassification.from_pretrained(model_name)
    model.to(device).eval()

    print(f"[Genre] {tag.capitalize()} loaded successfully.")
    return {"fe": feature_extractor, "model": model, "device": device}


@torch.no_grad()
def _logits(clf: dict, chunk: np.ndarray) -> torch.Tensor:
    """Run one audio chunk through a loaded classifier and return its logits."""
    inputs = clf["fe"](chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = inputs.to(clf["device"])
    return clf["model"](**inputs).logits[0].float().cpu()


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: music-presence gate
# ══════════════════════════════════════════════════════════════════════════════
def load_music_detector() -> dict:
    """Load AST (AudioSet) and locate the index of its 'Music' tag."""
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
    """
    scores = [
        torch.sigmoid(_logits(detector, chunk)[detector["music_idx"]]).item()
        for chunk in chunk_audio(audio, AST_WINDOW_SECONDS, AST_MIN_CHUNK_SECONDS)
    ]
    return float(np.mean(scores))


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: genre classification with reject option
# ══════════════════════════════════════════════════════════════════════════════
def load_genre_model() -> dict:
    """Load DistilHuBERT fine-tuned on GTZAN."""
    return _load_hf_classifier(GENRE_MODEL_NAME, "genre model")


def classify_genre(classifier: dict, audio: np.ndarray) -> dict[str, float]:
    """
    Full genre probability distribution for a clip.

    GTZAN is single-label, so a softmax is applied per 30 s window and the
    probabilities are averaged across windows.
    """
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
    """
    top_genre, confidence = next(iter(scores.items()))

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
    audio = load_audio(audio_path)

    music_presence = detect_music_presence(detector, audio)
    music_detected = music_presence > MUSIC_PRESENCE_THRESHOLD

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

    scores = classify_genre(classifier, audio)
    decision = apply_reject_option(scores)
    status = STATUS_GENRE if decision["accepted"] else STATUS_UNCERTAIN

    print(f"[Genre]   Music {music_presence:.2f} → {status}: "
          f"{decision['raw_top_genre']} (conf {decision['confidence']:.2f}, "
          f"entropy {decision['entropy']:.2f} bits)")

    return {
        "status":         status,
        "music_presence": music_presence,
        "music_detected": True,
        "top_genre":      decision["raw_top_genre"] if decision["accepted"] else None,
        "raw_top_genre":  decision["raw_top_genre"],
        "confidence":     decision["confidence"],
        "entropy":        decision["entropy"],
        "all_scores":     scores,
    }


def save_genre_result(result: dict, audio_path: Path,
                      output_dir: Path = GENRE_LABELS_DIR,
                      extra: dict | None = None) -> Path:
    """Save a result to <output_dir>/<stem>.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / (audio_path.stem + ".json")

    payload = {
        "source_file":    audio_path.name,
        "music_model":    MUSIC_DETECTION_MODEL_NAME,
        "genre_model":    GENRE_MODEL_NAME,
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

    detector = load_music_detector()
    classifier = load_genre_model()

    for audio_path in audio_files:
        try:
            result = analyse_file(detector, classifier, audio_path)
            save_genre_result(result, audio_path, GENRE_LABELS_DIR)
            results[audio_path.name] = result
        except Exception as e:
            print(f"[Genre] Error processing '{audio_path.name}': {e}")
            results[audio_path.name] = {}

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
    """Precision, recall, F1 from counts (0.0 where undefined)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def compute_gate_metrics(y_true: list[bool], y_pred: list[bool]) -> dict:
    """Binary accuracy, precision, recall and F1 for the music-presence gate."""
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
    """
    labelled = [r for r in records if r["true_genre"] in GENRE_CLASSES]
    accepted = [r for r in labelled if r["status"] == STATUS_GENRE]

    n_labelled, n_accepted = len(labelled), len(accepted)
    correct = sum(r["pred_genre"] == r["true_genre"] for r in accepted)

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

    detector = load_music_detector()
    classifier = load_genre_model()

    gate_true, gate_pred, records = [], [], []

    for audio_path, is_music, genre in dataset:
        name = audio_path.name
        true_genre = normalise_genre(genre) if genre else None

        try:
            result = analyse_file(detector, classifier, audio_path)
        except Exception as e:
            print(f"[Genre-Eval] Error processing '{name}': {e}")
            results[name] = {}
            continue   # unreadable files are excluded from the metrics

        results[name] = result
        save_genre_result(result, audio_path, EVAL_OUTPUT_DIR,
                          extra={"true_is_music": is_music,
                                 "true_genre":    true_genre})

        gate_true.append(bool(is_music))
        gate_pred.append(result["music_detected"])
        if is_music:
            records.append({"true_genre": true_genre,
                            "pred_genre": result["top_genre"],
                            "status":     result["status"]})

    if not gate_true:
        print("[Genre-Eval] No files could be evaluated.")
        return results

    gate = compute_gate_metrics(gate_true, gate_pred)
    genre = compute_genre_metrics(records)

    summary = {
        "music_model": MUSIC_DETECTION_MODEL_NAME,
        "genre_model": GENRE_MODEL_NAME,
        "thresholds": {
            "music_presence": MUSIC_PRESENCE_THRESHOLD,
            "min_confidence": MIN_CONFIDENCE_THRESHOLD,
            "max_entropy":    MAX_ENTROPY_THRESHOLD,
        },
        "music_gate":           gate,
        "genre_classification": genre,
    }

    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Genre-Eval] Music gate  — Acc {gate['accuracy']:.4f}  "
          f"P {gate['precision']:.4f}  R {gate['recall']:.4f}  "
          f"F1 {gate['f1']:.4f}  (n={gate['n']})")
    print(f"[Genre-Eval] Genre       — Acc {genre['accuracy']:.4f}  "
          f"Macro-F1 {genre['macro_f1']:.4f}  "
          f"Coverage {genre['coverage']:.4f} "
          f"({genre['accepted']}/{genre['music_clips_with_genre']})")
    print(f"[Genre-Eval] Results saved: {EVAL_RESULTS_PATH}")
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
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AST music gate + DistilHuBERT-GTZAN genre module")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: analyse input_audio_files/ (default); "
                             "evaluation: analyse the dataset and compute metrics")
    args = parser.parse_args()
    run_genre_classification_pipeline(args.mode)