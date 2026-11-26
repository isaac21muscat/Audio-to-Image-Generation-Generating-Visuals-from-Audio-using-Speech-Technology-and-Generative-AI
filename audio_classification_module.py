"""
audio_classification_module.py
-------------------------------
Sound event detection using CNN14 from the PANNs family
(Pretrained Audio Neural Networks), pretrained on AudioSet.

Stage 2 of the pipeline (see main.py). Produces one JSON file per audio file
listing the non-speech, non-music sound events detected in it, which the
fusion stage passes on to the LLM.

CNN14 outputs a multi-label probability distribution over all 527 AudioSet
classes. For each file:
  1. labels whose confidence exceeds CONFIDENCE_THRESH are retained,
  2. speech- and music-related classes are filtered out (they are handled by
     the ASR and MIR branches, so the branches don't duplicate content),
  3. the TOP_K_LABELS highest-ranked remaining labels are kept.

Speech/music filtering uses the AudioSet ontology: every class under the
"Speech", "Singing" or "Music" nodes is excluded. A keyword check is applied
alongside it as a safeguard, and on its own if the ontology can't be loaded.

Classes that describe the recording rather than an event (acoustic
environments such as "Inside, small room", and noise or channel properties
such as "Echo" or "Static") are also excluded (NON_EVENT_LABELS): they cannot
be depicted as an object, and "Inside, small room" was the branch's most
frequent false detection, which the LLM turned into scene settings. Set
EXCLUDE_NON_EVENT_LABELS = False to reproduce the original behaviour.

Scoring and the label hierarchy
-------------------------------
FSD50K propagates every label up the AudioSet ontology (a barking dog is
labelled Bark, Dog, Domestic animals, Animal), but CNN14's outputs are
independent and rarely include the parents. The flat scores therefore count
a correct "Bark" with a missing "Animal" as a miss. Two hierarchy-aware
scores are reported alongside the flat ones (they change only the scoring,
not the branch's output):
  ancestor_expanded  each prediction is extended with its ontology ancestors
                     that belong to the FSD50K vocabulary, as the references
                     were;
  leaf_only          reference labels that are ancestors of another
                     reference label are dropped, keeping the specific events.

The whole file is processed in a single pass (no windowing): CNN14 accepts
inputs of any length and pools its output over time.

Two run modes
-------------
  testing     Classifies every audio file in input_audio_files/ and saves the
              labels to sound_event_labels/. Default mode.

  evaluation  Classifies the evaluation dataset and scores the predictions
              with precision, recall and F1 against the multi-label sound
              event annotations. Results go to sound_event_labels/evaluation/.

Usage
-----
  python audio_classification_module.py                    # testing mode
  python audio_classification_module.py --mode evaluation

Reference:
    Kong et al. (2020) - PANNs: Large-Scale Pretrained Audio Neural Networks
    for Audio Pattern Recognition. IEEE/ACM TASLP.
"""

import argparse
import csv
import io
import json
import re
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import torch


# ── Run modes ──────────────────────────────────────────────────────────────────
# See the module docstring for what each mode does.
MODE_TESTING    = "testing"
MODE_EVALUATION = "evaluation"
VALID_MODES     = (MODE_TESTING, MODE_EVALUATION)

# ── Directory paths ────────────────────────────────────────────────────────────
INPUT_AUDIO_DIR   = Path("input_audio_files")             # testing mode input
SOUND_LABELS_DIR  = Path("sound_event_labels")            # testing mode output

EVAL_DATASET_DIR  = Path("evaluation_dataset")            # evaluation mode input
EVAL_OUTPUT_DIR   = SOUND_LABELS_DIR / "evaluation"       # evaluation mode output
EVAL_RESULTS_PATH = EVAL_OUTPUT_DIR / "acm_prf_results.json"   # P/R/F1 summary

# AudioSet class list and ontology, downloaded on first use and cached here
# so later runs work offline.
METADATA_DIR      = Path("metadata")
LABELS_CSV_PATH   = METADATA_DIR / "class_labels_indices.csv"
ONTOLOGY_PATH     = METADATA_DIR / "ontology.json"

# ── Supported audio formats ────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".webm"}

# ── Model configuration ────────────────────────────────────────────────────────
# Pretrained CNN14 weights (mAP 0.431 on AudioSet), downloaded by
# panns_inference to this path if it is not already present.
CHECKPOINT_PATH    = Path("Cnn14_mAP=0.431.pth")
SAMPLE_RATE        = 32000      # CNN14 expects 32 kHz mono audio
NUM_CLASSES        = 527        # AudioSet classes
# A label is kept only if its score exceeds this. 0.10 follows Eren and Sert's
# audio captioning work, at the low end of the 0.1-0.3 range they found best,
# to favour recall (see Section 4.2.2 of the dissertation).
CONFIDENCE_THRESH  = 0.10
TOP_K_LABELS       = 10         # max sound event labels kept per file
MIN_INPUT_SECONDS  = 1.0        # shorter inputs are zero-padded (CNN14 needs ~0.3 s)

# ── AudioSet metadata sources ──────────────────────────────────────────────────
# Class list in CNN14's output order (index, ontology ID, display name), and
# the AudioSet ontology, which gives each class's children.
AUDIOSET_LABELS_URL = (
    "https://raw.githubusercontent.com/qiuqiangkong/"
    "audioset_tagging_cnn/master/metadata/class_labels_indices.csv"
)
AUDIOSET_ONTOLOGY_URL = (
    "https://raw.githubusercontent.com/audioset/ontology/master/ontology.json"
)

# ── Speech / music filtering ───────────────────────────────────────────────────
# Ontology nodes whose entire subtree is handled by the ASR / MIR branches.
# The IDs are AudioSet's machine IDs ("mids"), which identify classes in the
# ontology independently of their display names.
EXCLUDED_ROOT_IDS = {
    "/m/09x0r",    # Speech
    "/m/015lz1",   # Singing (sits under Human voice, not Music)
    "/m/04rlf",    # Music (instruments, genres, concepts, roles, moods)
}

# Backup keyword filter (whole-word, case-insensitive). Kept deliberately narrow
# so it can't catch sound events such as "Bird vocalization, bird call, bird song".
EXCLUDED_KEYWORDS = (
    "speech", "speaking", "conversation", "narration", "monologue", "babbling",
    "singing", "choir", "yodeling", "chant", "mantra", "rapping", "humming",
    "music", "musical", "instrument", "orchestra", "guitar", "piano",
    "drum", "synthesizer",
)
# One regular expression matching any keyword as a whole word ("\b" marks a
# word boundary), so "music" matches "Music" but not "Musicality".
_EXCLUDED_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(EXCLUDED_KEYWORDS) + r")\b", re.IGNORECASE
)

# Classes that sit under "Music" in the ontology (as bells/chimes) but are
# commonly sound effects. These are always kept. Edit as needed.
FORCE_KEEP_LABELS = {
    "Church bell",
    "Bicycle bell",
    "Wind chime",
}

# Classes describing the acoustic environment or the signal rather than a
# sound event (AudioSet's "Acoustic environment", "Noise" and "Sound
# reproduction" groups). Listed by display name and checked against the
# label list at load time, so a misspelt name is reported, not ignored.
EXCLUDE_NON_EVENT_LABELS = True
NON_EVENT_LABELS = {
    "Inside, small room", "Inside, large room or hall", "Inside, public space",
    "Outside, urban or manmade", "Outside, rural or natural",
    "Reverberation", "Echo", "Noise", "Environmental noise", "Static",
    "Mains hum", "Distortion", "Sidetone", "Cacophony", "White noise",
    "Pink noise", "Throbbing", "Vibration", "Silence", "Sine wave",
    "Sound effect",
}

# FSD50K vocabulary (its 200 classes), used to limit ancestor expansion to
# labels the references can contain. Optional: if missing, the labels seen in
# the evaluation references are used instead.
FSD50K_VOCAB_CSV = Path("source_datasets/FSD50K/FSD50K.ground_truth/vocabulary.csv")


# ══════════════════════════════════════════════════════════════════════════════
# AudioSet metadata
# ══════════════════════════════════════════════════════════════════════════════
def _download_text(url: str, cache_path: Path) -> str:
    """
    Download a text file once and cache it locally for offline reuse.

    Args:
        url:        Where to download the file from.
        cache_path: Local copy; used instead of downloading if it exists.

    Returns:
        The file's contents as a string.
    """
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    with urllib.request.urlopen(url, timeout=15) as resp:
        content = resp.read().decode("utf-8")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(content, encoding="utf-8")
    return content


def load_audioset_labels() -> tuple[list[str], list[str]]:
    """
    Load AudioSet class names and ontology IDs, ordered by class index.

    Tries, in order: the local cache (downloading the CSV on first use), then
    the copy bundled with panns_inference. Raises if neither works, because
    placeholder names would silently break the speech/music filter.

    The IDs are needed to map FSD50K labels onto CNN14's classes and to apply
    the ontology-based filter; the names are what the pipeline reports.

    Returns:
        (labels, ids): two lists of length 527.
    """
    # 1. Local cache or download
    try:
        content = _download_text(AUDIOSET_LABELS_URL, LABELS_CSV_PATH)
        # Place each class at its index, so position i matches CNN14's
        # i-th output score.
        labels = [""] * NUM_CLASSES
        ids    = [""] * NUM_CLASSES
        for row in csv.DictReader(io.StringIO(content)):
            idx = int(row["index"])
            labels[idx] = row["display_name"]
            ids[idx]    = row["mid"]
        print("[ACM] AudioSet labels loaded.")
        return labels, ids
    except Exception as e:
        print(f"[ACM] Could not load label CSV ({e}). Trying panns_inference ...")

    # 2. panns_inference's own copy
    try:
        from panns_inference import config as panns_config
        labels, ids = list(panns_config.labels), list(panns_config.ids)
        if len(labels) == NUM_CLASSES and len(ids) == NUM_CLASSES:
            print("[ACM] AudioSet labels loaded from panns_inference.")
            return labels, ids
    except Exception as e:
        print(f"[ACM] panns_inference labels unavailable ({e}).")

    raise RuntimeError(
        "Could not load AudioSet class labels. Place class_labels_indices.csv "
        f"in '{METADATA_DIR}/' or check your internet connection."
    )


def build_excluded_indices(labels: list[str], ids: list[str]) -> set[int]:
    """
    Work out which of the 527 class indices are speech- or music-related.

    Uses the AudioSet ontology to collect every descendant of
    EXCLUDED_ROOT_IDS, plus any label matching EXCLUDED_KEYWORDS.
    FORCE_KEEP_LABELS are never excluded.

    Args:
        labels: Class names, ordered by CNN14 output index.
        ids:    Ontology IDs in the same order.

    Returns:
        Set of output indices to ignore.
    """
    excluded_ids: set[str] = set()

    try:
        ontology = json.loads(_download_text(AUDIOSET_ONTOLOGY_URL, ONTOLOGY_PATH))
        # Map each ontology node to the IDs of its direct children.
        children = {node["id"]: node.get("child_ids", []) for node in ontology}

        # Depth-first walk down from each excluded root, collecting every
        # node below it. The "already seen" check stops nodes that have
        # several parents from being visited twice.
        stack = list(EXCLUDED_ROOT_IDS)
        while stack:
            node_id = stack.pop()
            if node_id in excluded_ids:
                continue
            excluded_ids.add(node_id)
            stack.extend(children.get(node_id, []))
        print(f"[ACM] Ontology loaded: {len(excluded_ids)} speech/music nodes.")
    except Exception as e:
        print(f"[ACM] Warning: ontology unavailable ({e}). "
              "Falling back to keyword filtering only.")

    # Translate the excluded ontology nodes into CNN14 output indices. The
    # ontology also contains nodes that are not among the 527 output classes;
    # those simply never match.
    excluded = set()
    for i, (label, mid) in enumerate(zip(labels, ids)):
        if label in FORCE_KEEP_LABELS:
            continue
        if mid in excluded_ids or _EXCLUDED_KEYWORD_RE.search(label):
            excluded.add(i)
    n_speech_music = len(excluded)

    # Acoustic-environment / signal classes (see NON_EVENT_LABELS).
    if EXCLUDE_NON_EVENT_LABELS:
        missing = NON_EVENT_LABELS - set(labels)
        if missing:
            print(f"[ACM] Warning: NON_EVENT_LABELS not in the class list: {sorted(missing)}")
        excluded |= {i for i, label in enumerate(labels) if label in NON_EVENT_LABELS}

    print(f"[ACM] Excluding {len(excluded)} of {len(labels)} classes "
          f"({n_speech_music} speech/music, {len(excluded) - n_speech_music} non-event).")
    return excluded


def load_ancestor_map(labels: list[str], ids: list[str]) -> dict[str, set[str]]:
    """
    Every CNN14 class name → the names of all its ontology ancestors that are
    also CNN14 classes (a class can have several parents).

    Returns an empty dict (hierarchy-aware scores skipped) if the ontology
    cannot be loaded.
    """
    try:
        ontology = json.loads(_download_text(AUDIOSET_ONTOLOGY_URL, ONTOLOGY_PATH))
    except Exception as e:
        print(f"[ACM] Ontology unavailable ({e}); hierarchy-aware scores skipped.")
        return {}
    parents: dict[str, set[str]] = {}
    for node in ontology:
        for child in node.get("child_ids", []):
            parents.setdefault(child, set()).add(node["id"])
    mid_to_name = dict(zip(ids, labels))

    ancestors = {}
    for name, mid in zip(labels, ids):
        seen, stack = set(), list(parents.get(mid, ()))
        while stack:
            m = stack.pop()
            if m not in seen:
                seen.add(m)
                stack.extend(parents.get(m, ()))
        ancestors[name] = {mid_to_name[m] for m in seen if m in mid_to_name}
    return ancestors


def load_fsd50k_vocabulary(labels: list[str], ids: list[str]) -> set[str] | None:
    """FSD50K's classes as CNN14 display names, or None if vocabulary.csv is missing."""
    if not FSD50K_VOCAB_CSV.exists():
        return None
    mid_to_name = dict(zip(ids, labels))
    vocab = set()
    with open(FSD50K_VOCAB_CSV, encoding="utf-8") as f:
        for row in csv.reader(f):          # index, label, mid (no header)
            if len(row) >= 3 and row[2] in mid_to_name:
                vocab.add(mid_to_name[row[2]])
    return vocab


def hierarchy_aware_metrics(references: dict[str, set[str]],
                            predictions: dict[str, set[str]],
                            ancestors: dict[str, set[str]],
                            vocabulary: set[str]) -> dict:
    """
    The two hierarchy-aware scores described in the module docstring.

    Args:
        references, predictions: as for compute_multilabel_metrics().
        ancestors:  output of load_ancestor_map().
        vocabulary: labels a reference can contain (FSD50K classes); ancestors
                    outside it are not added, since no reference could match them.

    Returns:
        {"ancestor_expanded": {...}, "leaf_only": {...}}, each with micro,
        macro and samples averages (per-file and per-label tables omitted).
    """
    expanded = {
        name: pred | {a for p in pred for a in ancestors.get(p, ()) if a in vocabulary}
        for name, pred in predictions.items()
    }
    leaf_refs = {
        name: {r for r in ref if not any(r in ancestors.get(o, ()) for o in ref if o != r)}
        for name, ref in references.items()
    }
    out = {}
    for key, refs, preds in (("ancestor_expanded", references, expanded),
                             ("leaf_only", leaf_refs, predictions)):
        m = compute_multilabel_metrics(refs, preds)
        out[key] = {avg: m[avg] for avg in ("micro", "macro", "samples")}
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Model and inference
# ══════════════════════════════════════════════════════════════════════════════
def load_cnn14_model():
    """Load CNN14 (AudioSet-pretrained) via panns_inference, on GPU if available."""
    try:
        from panns_inference import AudioTagging
    except ImportError:
        raise ImportError(
            "panns_inference is not installed. Run: pip install panns_inference"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ACM] Loading CNN14 via panns_inference on {device} ...")
    model = AudioTagging(checkpoint_path=str(CHECKPOINT_PATH), device=device)
    print("[ACM] CNN14 loaded successfully.")
    return model


def load_and_resample_audio(audio_path: Path) -> np.ndarray:
    """
    Load an audio file as mono and resample to 32 kHz.

    The evaluation clips are already 32 kHz, so they are not resampled;
    other inputs are converted to match CNN14's training data.
    """
    audio, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def classify_audio_file(model, audio_path: Path, labels: list[str],
                        excluded_indices: set[int]) -> list[dict]:
    """
    Run CNN14 on one file and return its retained sound event labels.

    Steps: threshold → remove speech/music classes → rank → keep top-K.
    Speech and music are removed before the top-K cut, so all K places are
    available for genuine sound events.

    Args:
        model:            Loaded CNN14 (panns_inference AudioTagging).
        audio_path:       Audio file to classify.
        labels:           Class names, ordered by output index.
        excluded_indices: Output indices of speech/music classes to ignore.

    Returns:
        List of {"label": str, "score": float}, highest score first.
    """
    print(f"[ACM] Classifying: {audio_path.name}")
    audio = load_and_resample_audio(audio_path)

    # CNN14 downsamples the time axis 32-fold, so very short inputs (under
    # roughly 0.3 s) leave no frames for its final pooling layer. Pad them
    # with silence to MIN_INPUT_SECONDS. Only affects unmixed FSD50K clips
    # in the clean baseline; combined clips are always 30 s.
    min_len = int(MIN_INPUT_SECONDS * SAMPLE_RATE)
    if len(audio) < min_len:
        audio = np.pad(audio, (0, min_len - len(audio)))

    # panns_inference expects a batch, so add a batch dimension of 1. It
    # returns clip-level scores and an embedding (the embedding is unused).
    clipwise_output, _ = model.inference(audio[np.newaxis, :])
    # One score per class, each an independent probability (sigmoid output),
    # so several classes can score highly at once.
    scores = clipwise_output[0]   # shape: (527,)

    # Threshold and remove speech/music classes, then rank by score and keep
    # the TOP_K_LABELS highest.
    kept = [
        (labels[i], float(scores[i]))
        for i in range(len(labels))
        if float(scores[i]) > CONFIDENCE_THRESH and i not in excluded_indices
    ]
    kept.sort(key=lambda x: x[1], reverse=True)
    kept = kept[:TOP_K_LABELS]

    return [{"label": lbl, "score": round(score, 4)} for lbl, score in kept]


def save_sound_event_labels(detections: list[dict], audio_path: Path,
                            output_dir: Path = SOUND_LABELS_DIR,
                            extra: dict | None = None) -> Path:
    """
    Save detected sound event labels to <output_dir>/<stem>.json.

    Args:
        detections: Output of classify_audio_file().
        audio_path: The audio file that was classified.
        output_dir: Folder to save into.
        extra:      Additional fields to store, e.g. the reference labels in
                    evaluation mode (removed by the fusion stage).

    Returns:
        Path of the saved JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (audio_path.stem + ".json")

    # "detections" keeps the scores; "keywords" is the plain list of labels.
    # "source_file" is the key the fusion stage uses to match branch outputs.
    payload = {
        "source_file":          audio_path.name,
        "model":                "CNN14 (PANNs, pretrained AudioSet)",
        "confidence_threshold": CONFIDENCE_THRESH,
        "top_k":                TOP_K_LABELS,
        "detections":           detections,
        "keywords":             [d["label"] for d in detections],
    }
    if extra:
        payload.update(extra)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[ACM] Labels saved: {output_path}")
    return output_path


def get_audio_files(directory: Path = INPUT_AUDIO_DIR) -> list[Path]:
    """Retrieve all supported audio files from a directory."""
    if not directory.exists():
        print(f"[ACM] Warning: Input directory '{directory}' not found.")
        return []

    # Sorted so that files are always processed in the same order.
    audio_files = sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not audio_files:
        print(f"[ACM] No supported audio files found in '{directory}'.")
    else:
        print(f"[ACM] Found {len(audio_files)} audio file(s) to classify.")
    return audio_files


# ══════════════════════════════════════════════════════════════════════════════
# Testing mode
# ══════════════════════════════════════════════════════════════════════════════
def run_testing_mode() -> dict[str, list[dict]]:
    """
    Classify every audio file in input_audio_files/ and save the labels.

    Returns:
        Dictionary mapping audio filename → list of detection dicts
        ([] for files that could not be classified).
    """
    results: dict[str, list[dict]] = {}
    audio_files = get_audio_files(INPUT_AUDIO_DIR)
    if not audio_files:
        return results

    # Set up once: class names, the speech/music filter and the model.
    labels, ids = load_audioset_labels()
    excluded = build_excluded_indices(labels, ids)
    model = load_cnn14_model()

    for audio_path in audio_files:
        # An error on one file is reported and the remaining files are still
        # processed.
        try:
            detections = classify_audio_file(model, audio_path, labels, excluded)
            save_sound_event_labels(detections, audio_path, SOUND_LABELS_DIR)
            results[audio_path.name] = detections
            print(f"[ACM] Keywords: {[d['label'] for d in detections]}")
        except Exception as e:
            print(f"[ACM] Error processing '{audio_path.name}': {e}")
            results[audio_path.name] = []

    print(f"\n[ACM] Testing mode complete. Processed {len(results)} file(s).")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation mode
# ══════════════════════════════════════════════════════════════════════════════
def load_evaluation_dataset() -> list[tuple[Path, set[str]]]:
    """
    Load (audio_path, reference_labels) pairs from the evaluation dataset
    built by dataset_builder.py (FSD50K ground truth).

    FSD50K's label names differ in spelling from AudioSet's, but both use the
    AudioSet ontology IDs, so labels are converted to CNN14's display names
    through those IDs. Labels outside CNN14's 527 classes can't be predicted
    and are left out.

    Returns:
        List of (combined clip path, set of reference label names).
    """
    from dataset_builder import load_metadata_records

    labels, ids = load_audioset_labels()
    mid_to_name = dict(zip(ids, labels))   # ontology ID → CNN14 display name

    dataset, dropped = [], 0
    for audio_path, meta in load_metadata_records(EVAL_DATASET_DIR):
        mids = (meta.get("sfx") or {}).get("ground_truth_mids", [])
        names = {mid_to_name[m] for m in mids if m in mid_to_name}
        dropped += sum(1 for m in mids if m not in mid_to_name)
        if names:
            dataset.append((audio_path, names))

    print(f"[ACM-Eval] Loaded {len(dataset)} evaluation sample(s); "
          f"{dropped} label(s) outside CNN14's 527 classes left out.")
    return dataset


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """
    Precision, recall, F1 from counts (0.0 where undefined).

    precision = TP / (TP + FP)   share of reported labels that are correct
    recall    = TP / (TP + FN)   share of reference labels that were found
    F1        = harmonic mean of precision and recall
    """
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def compute_multilabel_metrics(references: dict[str, set[str]],
                               predictions: dict[str, set[str]]) -> dict:
    """
    Multi-label precision, recall and F1.

      - micro:   pooled TP/FP/FN over all files and labels (headline figure)
      - macro:   unweighted mean over every label that appears in the
                 references or predictions
      - samples: mean of per-file scores
      - per_file / per_label breakdowns

    Precision reflects spurious detections (FP); recall reflects missed
    sound events (FN).

    Args:
        references:  {clip filename: set of reference labels}.
        predictions: {clip filename: set of predicted labels}.

    Returns:
        Dictionary with "micro", "macro" and "samples" averages and the
        "per_file" and "per_label" breakdowns.
    """
    per_file = {}
    label_counts: dict[str, list[int]] = {}   # label → [tp, fp, fn]
    tot_tp = tot_fp = tot_fn = 0

    for name, ref in references.items():
        pred = predictions.get(name, set())
        # Set operations: correct = in both, spurious = predicted only,
        # missed = reference only.
        tp, fp, fn = len(ref & pred), len(pred - ref), len(ref - pred)
        tot_tp, tot_fp, tot_fn = tot_tp + tp, tot_fp + fp, tot_fn + fn

        p, r, f = _prf(tp, fp, fn)
        per_file[name] = {
            "precision": p, "recall": r, "f1": f,
            "tp": tp, "fp": fp, "fn": fn,
            "reference": sorted(ref), "predicted": sorted(pred),
        }

        # Add this file's outcome to the running counts for each label
        # involved (True/False add as 1/0).
        for lbl in ref | pred:
            c = label_counts.setdefault(lbl, [0, 0, 0])
            c[0] += lbl in ref and lbl in pred
            c[1] += lbl in pred and lbl not in ref
            c[2] += lbl in ref and lbl not in pred

    per_label = {}
    for lbl, (tp, fp, fn) in sorted(label_counts.items()):
        p, r, f = _prf(tp, fp, fn)
        per_label[lbl] = {"precision": p, "recall": r, "f1": f,
                          "tp": tp, "fp": fp, "fn": fn}

    # Micro: one P/R/F1 from the counts pooled over all files and labels.
    micro_p, micro_r, micro_f = _prf(tot_tp, tot_fp, tot_fn)
    n_files, n_labels = len(per_file), len(per_label)

    # Macro and samples: plain averages of the per-label and per-file scores.
    def _mean(d: dict, key: str, n: int) -> float:
        return sum(v[key] for v in d.values()) / n if n else 0.0

    return {
        "micro":   {"precision": micro_p, "recall": micro_r, "f1": micro_f,
                    "tp": tot_tp, "fp": tot_fp, "fn": tot_fn},
        "macro":   {k: _mean(per_label, k, n_labels)
                    for k in ("precision", "recall", "f1")},
        "samples": {k: _mean(per_file, k, n_files)
                    for k in ("precision", "recall", "f1")},
        "per_file":  per_file,
        "per_label": per_label,
    }


def run_evaluation_mode() -> dict[str, list[dict]]:
    """
    Classify the evaluation dataset and score the predictions with
    precision, recall and F1.

    Speech/music classes are also removed from the reference annotations,
    since this branch deliberately never predicts them.

    Returns:
        Dictionary mapping audio filename → list of detection dicts
        (same shape as testing mode, so main.py's summary still works).
    """
    results: dict[str, list[dict]] = {}
    dataset = load_evaluation_dataset()
    if not dataset:
        print("[ACM-Eval] No evaluation samples. Nothing to evaluate.")
        return results

    labels, ids = load_audioset_labels()
    excluded = build_excluded_indices(labels, ids)
    excluded_names = {labels[i] for i in excluded}   # same filter, by name
    model = load_cnn14_model()

    references:  dict[str, set[str]] = {}
    predictions: dict[str, set[str]] = {}
    no_reference = 0   # clips left with no reference label after filtering

    for audio_path, ref_labels in dataset:
        name = audio_path.name
        # Remove speech/music labels from the reference too, so the branch is
        # not penalised for labels it is designed never to output.
        ref = set(ref_labels) - excluded_names

        try:
            detections = classify_audio_file(model, audio_path, labels, excluded)
        except Exception as e:
            print(f"[ACM-Eval] Error classifying '{name}': {e}")
            detections = []   # a failed file counts as all misses

        # Always save the output: the pipeline uses it downstream.
        results[name] = detections
        save_sound_event_labels(detections, audio_path, EVAL_OUTPUT_DIR,
                                extra={"reference": sorted(ref)})

        # Score only clips that keep at least one reference label after the
        # speech/music filter (the same rule as the clean baseline), so mixed
        # and clean results are computed over the same clips.
        if not ref:
            no_reference += 1
            continue
        references[name] = ref
        predictions[name] = {d["label"] for d in detections}

    if no_reference:
        print(f"[ACM-Eval] {no_reference} clip(s) had no reference label left after "
              "speech/music filtering and were not scored.")

    # ── Score all clips and save the summary ──────────────────────────────
    metrics = compute_multilabel_metrics(references, predictions)
    ancestors = load_ancestor_map(labels, ids)
    vocabulary = load_fsd50k_vocabulary(labels, ids)
    if vocabulary is None:
        print(f"[ACM-Eval] {FSD50K_VOCAB_CSV} not found; using the labels seen in "
              "the references as the vocabulary for ancestor expansion.")
        vocabulary = set().union(*references.values()) if references else set()
    hierarchy = (hierarchy_aware_metrics(references, predictions, ancestors, vocabulary)
                 if ancestors else {})
    summary = {
        "model":                "CNN14 (PANNs, pretrained AudioSet)",
        "confidence_threshold": CONFIDENCE_THRESH,
        "top_k":                TOP_K_LABELS,
        "non_event_labels_excluded": EXCLUDE_NON_EVENT_LABELS,
        "files_evaluated":      len(references),
        "files_without_reference": no_reference,
        **metrics,
        "hierarchy_aware":      hierarchy,
    }

    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    for avg in ("micro", "macro", "samples"):
        m = summary[avg]
        print(f"[ACM-Eval] {avg:<7} P = {m['precision']:.4f}  "
              f"R = {m['recall']:.4f}  F1 = {m['f1']:.4f}")
    for key, block in hierarchy.items():
        m = block["micro"]
        print(f"[ACM-Eval] {key:<17} micro P = {m['precision']:.4f}  "
              f"R = {m['recall']:.4f}  F1 = {m['f1']:.4f}")
    print(f"[ACM-Eval] Results saved: {EVAL_RESULTS_PATH}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline entry
# ══════════════════════════════════════════════════════════════════════════════
def run_audio_classification_pipeline(mode: str = MODE_TESTING) -> dict[str, list[dict]]:
    """
    Run the sound event branch in the chosen mode.

    Args:
        mode: "testing" (default) or "evaluation".

    Returns:
        Dictionary mapping audio filename → list of detection dicts.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown ACM mode '{mode}'. Choose from {VALID_MODES}.")

    print(f"[ACM] Mode: {mode}")
    if mode == MODE_EVALUATION:
        return run_evaluation_mode()
    return run_testing_mode()


# ── Standalone entry point ─────────────────────────────────────────────────────
# Runs only when the file is executed directly, not when main.py imports it.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN14 (PANNs) sound event module")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: classify input_audio_files/ (default); "
                             "evaluation: classify the dataset and compute P/R/F1")
    args = parser.parse_args()
    run_audio_classification_pipeline(args.mode)