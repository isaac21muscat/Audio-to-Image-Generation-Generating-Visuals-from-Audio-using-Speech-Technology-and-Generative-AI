"""
dataset_builder.py
------------------
Builds the synthetic multi-source evaluation dataset, and the threshold
tuning set, using the same mixing procedure.

Why a synthetic dataset: no public dataset provides speech, sound events and
music in one recording with separate ground truth for each. Mixing three
single-modality sources keeps each source's own labels exact, so every
branch of the pipeline can be scored against its own reference.

Each combined clip mixes three sources, each keeping its own labels:
  - Dialogue:      LibriSpeech test-clean + dev-clean  (reference transcriptions)
                   (the tuning set also draws on dev-other)
  - Sound effects: FSD50K eval split                    (AudioSet-ontology labels)
  - Music:         GTZAN held-out subset   (the 10% test split not used to
                                            fine-tune DistilHuBERT-GTZAN)
                   or GTZAN training split (tuning set only, --music-split train)

Mixing
------
  - All layers are resampled to SAMPLE_RATE and fitted to DURATION_SECONDS:
      dialogue      padded with silence (never looped or trimmed, so the
                    reference transcription stays exact for WER)
      sound effect  looped or trimmed
      music         looped or trimmed
  - Loudness is measured over non-silent parts only. Dialogue is set to
    DIALOGUE_LEVEL_DBFS; sound effects and music are set SFX_GAIN_DB and
    MUSIC_GAIN_DB relative to it, so speech stays the dominant foreground.
  - If the summed mix would clip, the whole mix is scaled down together,
    which keeps the relative levels intact.
  - A share of clips (NO_MUSIC_FRACTION) is built without a music layer,
    so the music-presence gate has true negatives to be evaluated on.

Source reuse
------------
  - Dialogue and sound-effect clips are never reused within a dataset.
  - Music clips are reused when more music clips are needed than the pool
    holds (e.g. 800 music clips from the 100 held-out GTZAN clips). Reuse is
    balanced: each pass through the pool is reshuffled, so every music clip
    is used the same number of times (+/- 1), each time with different
    dialogue and sound effects. The pass number is stored as
    music.reuse_index in the metadata.

Disjoint datasets
-----------------
  --exclude-dataset DIR (repeatable) skips every dialogue and sound-effect
  clip already used by the dataset in DIR. Music disjointness is controlled
  by --music-split: the evaluation set uses the held-out split, the tuning
  set the training split. tune_gate_threshold.py checks the result.

Filtering
---------
  - LibriSpeech: utterances between MIN_DIALOGUE_SECONDS and DURATION_SECONDS.
  - FSD50K: clips with any label under the Speech, Singing or Music ontology
    nodes are excluded (the same ontology filter as the CNN14 branch), as
    are clips with no label that CNN14 can output. Unlike the CNN14 branch,
    no keyword filter is applied here; the branch applies it to the
    reference labels at scoring time, and clips left with no reference
    label are skipped there (files_without_reference).

Reproducibility
---------------
  Every random choice comes from one random.Random(seed), and the source
  pools are read in a fixed (sorted) order before shuffling. The same seed
  and the same source files therefore give the same dataset. Changing the
  order of the rng calls in build_dataset() changes the dataset.

Output
------
  <output-dir>/
    audio/<dialogue_id>_<sfx_id>_<music_id>.wav   (music_id = "nomusic" if absent)
    metadata/<same stem>.json                     (ground truth + mix parameters)
    dataset_info.json                             (build settings, for the record)

Source data (see SOURCE_DIR below for expected locations)
-----------
  LibriSpeech test-clean, dev-clean
  (+ dev-other for the tuning set)  : openslr.org/12, extract into source_datasets/
  FSD50K eval                       : Zenodo, extract into source_datasets/FSD50K/
  GTZAN                             : downloaded automatically (needs `datasets<4`)

Usage
-----
  # Evaluation set: 1000 clips (default), held-out GTZAN music
  python dataset_builder.py

  # Evaluation set disjoint from an existing tuning set
  python dataset_builder.py --exclude-dataset tuning_dataset

  # Tuning set: 200 clips, GTZAN training music, disjoint from the eval set
  # (dev-other is added because the eval set uses up most clean utterances)
  python dataset_builder.py --n 200 --seed 7 --music-split train \
      --librispeech-subsets test-clean dev-clean dev-other \
      --output-dir tuning_dataset --exclude-dataset evaluation_dataset

  python dataset_builder.py --librispeech-subsets test-clean   # one subset only
  python dataset_builder.py --overwrite                        # replace a dataset
"""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


# ── Source dataset locations ───────────────────────────────────────────────────
SOURCE_DIR       = Path("source_datasets")
LIBRISPEECH_ROOT = SOURCE_DIR / "LibriSpeech"           # contains test-clean/, dev-clean/
# Default subsets for the evaluation set. test-clean alone has too few
# 10–30 s utterances for 1000 clips, so dev-clean is added.
LIBRISPEECH_SUBSETS = ("test-clean", "dev-clean")
FSD50K_AUDIO_DIR = SOURCE_DIR / "FSD50K" / "FSD50K.eval_audio"
FSD50K_GT_CSV    = SOURCE_DIR / "FSD50K" / "FSD50K.ground_truth" / "eval.csv"

# GTZAN split: reproduces the 90/10 split used to fine-tune
# sanchit-gandhi/distilhubert-finetuned-gtzan (Hugging Face Audio Course).
# Using the same seed and test size recovers exactly the clips the genre
# classifier never saw during fine-tuning.
GTZAN_HF_NAME    = "marsyas/gtzan"
GTZAN_SPLIT_SEED = 42
GTZAN_TEST_SIZE  = 0.1
MUSIC_SPLIT_HELDOUT = "heldout"   # evaluation set: not seen by the classifier
MUSIC_SPLIT_TRAIN   = "train"     # tuning set only: the classifier's training clips
MUSIC_SPLITS        = (MUSIC_SPLIT_HELDOUT, MUSIC_SPLIT_TRAIN)

# ── Output locations ───────────────────────────────────────────────────────────
OUTPUT_DIR      = Path("evaluation_dataset")
AUDIO_SUBDIR    = "audio"
METADATA_SUBDIR = "metadata"
NO_MUSIC_ID     = "nomusic"   # stands in for the music id in file names

# ── Build settings ─────────────────────────────────────────────────────────────
N_SAMPLES            = 1000
SEED                 = 42
NO_MUSIC_FRACTION    = 0.2     # share of clips built without a music layer

SAMPLE_RATE          = 32000   # CNN14's native rate; other models resample to 16 kHz
DURATION_SECONDS     = 30      # matches GTZAN clip length and the genre window
MIN_DIALOGUE_SECONDS = 10      # shorter utterances would leave mostly silence

DIALOGUE_LEVEL_DBFS  = -20.0   # dialogue loudness (non-silent parts)
SFX_GAIN_DB          = -10.0   # sound effects relative to dialogue
MUSIC_GAIN_DB        = -12.0   # music relative to dialogue
PEAK_LIMIT           = 0.99    # scale the whole mix down if it would exceed this


# ══════════════════════════════════════════════════════════════════════════════
# Audio helpers
# ══════════════════════════════════════════════════════════════════════════════
def _to_db(value: float) -> float:
    """Convert a linear amplitude to dB (floored at 1e-12 to avoid log(0))."""
    return float(20 * np.log10(max(value, 1e-12)))


def active_rms(x: np.ndarray, sr: int = SAMPLE_RATE,
               silence_dbfs: float = -60.0) -> float:
    """
    RMS over the 50 ms frames louder than silence_dbfs.

    Measuring only the active frames means that silence padding (dialogue)
    or quiet gaps (sparse sound effects) do not make a clip seem quieter
    than it is, so the target levels are applied to what is actually heard.

    Args:
        x:            mono signal.
        sr:           its sample rate.
        silence_dbfs: frames at or below this level are ignored.

    Returns:
        RMS of the active frames. Falls back to the RMS of the whole signal
        if it is shorter than one frame or has no active frames.
    """
    frame = int(0.05 * sr)
    n = len(x) // frame
    if n == 0:
        return float(np.sqrt(np.mean(x ** 2)))
    # One RMS value per frame (any trailing partial frame is dropped).
    frame_rms = np.sqrt(np.mean(x[:n * frame].reshape(n, frame) ** 2, axis=1))
    active = frame_rms[frame_rms > 10 ** (silence_dbfs / 20)]
    if active.size == 0:
        return float(np.sqrt(np.mean(x ** 2)))
    return float(np.sqrt(np.mean(active ** 2)))


def set_level(x: np.ndarray, target_dbfs: float) -> tuple[np.ndarray, float]:
    """
    Scale a signal so its active RMS equals target_dbfs.

    Args:
        x:           mono signal.
        target_dbfs: target level of the non-silent parts, in dBFS.

    Returns:
        (scaled signal, gain applied in dB).

    Raises:
        ValueError: if the clip is effectively silent (it cannot be levelled;
                    build_dataset() then skips the sample).
    """
    level = active_rms(x)
    if level < 1e-5:
        raise ValueError("clip is effectively silent")
    gain_db = target_dbfs - _to_db(level)
    return x * (10 ** (gain_db / 20)), gain_db


def fit_length(x: np.ndarray, n: int, loop: bool) -> np.ndarray:
    """
    Fit a signal to exactly n samples.

    Longer signals are trimmed. Shorter ones are repeated end to end
    (loop=True) or padded with trailing silence (loop=False).
    """
    if len(x) >= n:
        return x[:n]
    if loop:
        # -(-n // len(x)) is ceil(n / len(x)): enough repeats to cover n.
        return np.tile(x, -(-n // len(x)))[:n]
    return np.pad(x, (0, n - len(x)))


def load_audio_file(path: Path) -> np.ndarray:
    """Load an audio file as mono float32 at SAMPLE_RATE."""
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return audio.astype(np.float32)


def resample_array(array: np.ndarray, orig_sr: int) -> np.ndarray:
    """
    Resample an in-memory array to mono float32 at SAMPLE_RATE.

    Used for GTZAN, which the datasets library returns as decoded arrays
    rather than files. Multi-channel input is averaged down to mono.
    """
    array = np.asarray(array, dtype=np.float32)
    if array.ndim > 1:
        array = array.mean(axis=-1)
    if orig_sr != SAMPLE_RATE:
        array = librosa.resample(array, orig_sr=orig_sr, target_sr=SAMPLE_RATE)
    return array.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Source pools
# ══════════════════════════════════════════════════════════════════════════════
def load_librispeech_pool(subsets: tuple[str, ...] = LIBRISPEECH_SUBSETS) -> list[dict]:
    """
    Collect the usable LibriSpeech utterances from the given subsets.

    An utterance is usable if it lasts between MIN_DIALOGUE_SECONDS and
    DURATION_SECONDS: long enough to be mostly speech, and short enough to
    fit the clip without trimming (which would break the reference text).

    Args:
        subsets: LibriSpeech subset folder names under LIBRISPEECH_ROOT.

    Returns:
        One dict per utterance: id, path, subset, transcription, duration.

    Raises:
        FileNotFoundError: if a subset folder is missing.
    """
    pool = []
    for subset in subsets:
        subset_dir = LIBRISPEECH_ROOT / subset
        if not subset_dir.exists():
            raise FileNotFoundError(
                f"LibriSpeech '{subset}' not found at '{subset_dir}'. Download "
                f"{subset}.tar.gz from openslr.org/12 and extract it into source_datasets/."
            )

        count = 0
        # Sorted, so the pool order (and so the seeded shuffle) is reproducible.
        # Each chapter folder has one *.trans.txt: "<utterance_id> <TEXT>" per line.
        for trans_file in sorted(subset_dir.rglob("*.trans.txt")):
            for line in trans_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                utt_id, text = line.split(" ", 1)
                flac = trans_file.parent / f"{utt_id}.flac"
                if not flac.exists():
                    continue
                # sf.info reads only the header, so this is fast.
                duration = sf.info(str(flac)).duration
                if MIN_DIALOGUE_SECONDS <= duration <= DURATION_SECONDS:
                    pool.append({"id": utt_id, "path": flac, "subset": subset,
                                 "transcription": text.strip(), "duration": duration})
                    count += 1
        print(f"[Dataset] LibriSpeech {subset}: {count} usable utterances "
              f"({MIN_DIALOGUE_SECONDS}–{DURATION_SECONDS} s).")

    print(f"[Dataset] LibriSpeech total: {len(pool)} usable utterances.")
    return pool


def _speech_music_mids() -> tuple[set[str], set[str]]:
    """
    Ontology IDs used to filter FSD50K.

    The ontology helpers and constants are imported from the CNN14 branch,
    so the dataset and the branch always share one definition of
    "speech or music".

    Returns:
        (excluded_mids, audioset_527_mids)
        excluded_mids:     every ontology node under Speech, Singing or Music,
                           minus the classes the CNN14 branch deliberately
                           keeps (FORCE_KEEP_LABELS, e.g. bells and chimes).
        audioset_527_mids: the IDs of the 527 classes CNN14 can output.
    """
    from audio_classification_module import (
        AUDIOSET_ONTOLOGY_URL, ONTOLOGY_PATH, EXCLUDED_ROOT_IDS,
        FORCE_KEEP_LABELS, _download_text, load_audioset_labels,
    )

    labels, ids = load_audioset_labels()
    ontology = json.loads(_download_text(AUDIOSET_ONTOLOGY_URL, ONTOLOGY_PATH))
    children = {node["id"]: node.get("child_ids", []) for node in ontology}

    # Depth-first walk collecting each root and all of its descendants.
    excluded, stack = set(), list(EXCLUDED_ROOT_IDS)
    while stack:
        mid = stack.pop()
        if mid not in excluded:
            excluded.add(mid)
            stack.extend(children.get(mid, []))

    keep = {mid for lbl, mid in zip(labels, ids) if lbl in FORCE_KEEP_LABELS}
    return excluded - keep, set(ids)


def load_fsd50k_pool() -> list[dict]:
    """
    Collect the usable FSD50K eval clips.

    A clip is usable if none of its labels is speech or music (those layers
    come from LibriSpeech and GTZAN, so a speech or music sound effect would
    blur the ground truth), and at least one label is a class CNN14 can
    output (otherwise the branch could never be scored on it).

    Returns:
        One dict per clip: id, path, labels (FSD50K names), mids (ontology IDs).

    Raises:
        FileNotFoundError: if the FSD50K audio folder or ground-truth CSV is missing.
    """
    if not FSD50K_GT_CSV.exists() or not FSD50K_AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"FSD50K not found (expected '{FSD50K_GT_CSV}' and '{FSD50K_AUDIO_DIR}'). "
            "Download the eval audio and ground truth from Zenodo and extract them "
            "into source_datasets/FSD50K/."
        )

    excluded_mids, audioset_mids = _speech_music_mids()
    pool, skipped_speech_music, skipped_no_label = [], 0, 0

    # eval.csv columns: fname, labels, mids (labels and mids comma-separated,
    # in matching order). Its row order is fixed, so the pool is reproducible.
    with open(FSD50K_GT_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels = row["labels"].split(",")
            mids = row["mids"].split(",")

            if any(m in excluded_mids for m in mids):
                skipped_speech_music += 1
                continue
            if not any(m in audioset_mids for m in mids):
                skipped_no_label += 1
                continue

            path = FSD50K_AUDIO_DIR / f"{row['fname']}.wav"
            if path.exists():
                pool.append({"id": row["fname"], "path": path,
                             "labels": labels, "mids": mids})

    print(f"[Dataset] FSD50K: {len(pool)} usable clips "
          f"({skipped_speech_music} skipped for speech/music, "
          f"{skipped_no_label} with no CNN14-compatible label).")
    return pool


def load_gtzan_pool(split: str = MUSIC_SPLIT_HELDOUT) -> list[dict]:
    """
    Load one side of the GTZAN 90/10 split (seed 42) used to fine-tune
    DistilHuBERT-GTZAN.

    Args:
        split: "heldout" for the 10% test side (never seen by the genre
               classifier; evaluation set), or "train" for the 90% training
               side (tuning set only).

    Returns:
        One dict per recording: id (e.g. "blues.00012"), source_file, genre,
        and the decoded audio (array, sr). Unreadable recordings are skipped.

    Requires `pip install "datasets<4"` (later versions dropped the loading
    script that marsyas/gtzan relies on).
    """
    if split not in MUSIC_SPLITS:
        raise ValueError(f"Unknown music split '{split}'. Choose from {MUSIC_SPLITS}.")
    try:
        from datasets import load_dataset
    except ModuleNotFoundError:
        raise ImportError('The datasets library is needed: pip install "datasets<4"')

    print("[Dataset] Loading GTZAN from Hugging Face (first run downloads ~1.2 GB) ...")
    ds = load_dataset(GTZAN_HF_NAME, "all", trust_remote_code=True)
    # Same call, seed and test size as the fine-tuning recipe, so the
    # held-out side is exactly the classifier's unseen test clips.
    parts = ds["train"].train_test_split(
        seed=GTZAN_SPLIT_SEED, shuffle=True, test_size=GTZAN_TEST_SIZE
    )
    part = parts["test"] if split == MUSIC_SPLIT_HELDOUT else parts["train"]
    genre_names = part.features["genre"].names

    pool = []
    for i in range(len(part)):
        try:
            example = part[i]   # audio is decoded on access
        except Exception as e:   # GTZAN contains at least one corrupt file
            print(f"[Dataset] Skipping unreadable GTZAN clip #{i}: {e}")
            continue

        source = example.get("file") or f"gtzan_{i}"
        pool.append({
            "id":     Path(source).stem,              # e.g. "blues.00012"
            "source_file": Path(source).name,
            "genre":  genre_names[example["genre"]],  # class index → genre name
            "array":  example["audio"]["array"],
            "sr":     example["audio"]["sampling_rate"],
        })

    print(f"[Dataset] GTZAN {split}: {len(pool)} clips "
          f"(test_size={GTZAN_TEST_SIZE}, seed={GTZAN_SPLIT_SEED}).")
    return pool


def load_gtzan_heldout_pool() -> list[dict]:
    """Backward-compatible alias: the held-out GTZAN clips."""
    return load_gtzan_pool(MUSIC_SPLIT_HELDOUT)


# Backward-compatible alias for older scripts (test-clean only).
LIBRISPEECH_DIR = LIBRISPEECH_ROOT / "test-clean"


def _gtzan_subset_label(split: str) -> str:
    """Human-readable description of a GTZAN split, stored in the metadata."""
    side = "held-out test split" if split == MUSIC_SPLIT_HELDOUT else "training split"
    return f"{side} (test_size={GTZAN_TEST_SIZE}, seed={GTZAN_SPLIT_SEED})"


# ══════════════════════════════════════════════════════════════════════════════
# Exclusion of sources used by another dataset
# ══════════════════════════════════════════════════════════════════════════════
def load_used_source_ids(dataset_dirs: list[Path]) -> tuple[set[str], set[str]]:
    """
    Collect the dialogue and sound-effect sources used by other datasets.

    Args:
        dataset_dirs: dataset folders (each with a metadata/ subfolder).

    Returns:
        (dialogue_ids, sfx_ids): source file stems, which match the "id"
        fields of the LibriSpeech and FSD50K pools.

    Raises:
        FileNotFoundError: if a folder has no metadata/ subfolder.
    """
    dialogue_ids, sfx_ids = set(), set()
    for dataset_dir in dataset_dirs:
        meta_dir = Path(dataset_dir) / METADATA_SUBDIR
        if not meta_dir.exists():
            raise FileNotFoundError(f"No metadata found at '{meta_dir}' to exclude.")
        n = 0
        for meta_path in meta_dir.glob("*.json"):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            dialogue = meta.get("dialogue") or {}
            sfx = meta.get("sfx") or {}
            # e.g. "1089-134686-0000.flac" → "1089-134686-0000"
            if dialogue.get("source_file"):
                dialogue_ids.add(Path(dialogue["source_file"]).stem)
            if sfx.get("source_file"):
                sfx_ids.add(Path(sfx["source_file"]).stem)
            n += 1
        print(f"[Dataset] Excluding sources of {n} clip(s) in '{dataset_dir}'.")
    return dialogue_ids, sfx_ids


# ══════════════════════════════════════════════════════════════════════════════
# Mixing
# ══════════════════════════════════════════════════════════════════════════════
def build_mix(dialogue: dict, sfx: dict, music: dict | None) -> tuple[np.ndarray, dict]:
    """
    Mix one combined clip from its sources.

    Args:
        dialogue: a LibriSpeech pool entry.
        sfx:      an FSD50K pool entry.
        music:    a GTZAN pool entry, or None for a no-music clip.

    Returns:
        (mono float32 waveform of DURATION_SECONDS at SAMPLE_RATE,
         mix parameters recorded in the metadata).

    Raises:
        ValueError: if a source is effectively silent (from set_level).
    """
    n = DURATION_SECONDS * SAMPLE_RATE

    # Dialogue: pad with silence, never loop or trim, so the reference
    # transcription matches exactly what is spoken. Levelling measures only
    # the speech, so the padding does not affect the gain.
    d = load_audio_file(dialogue["path"])
    d_seconds = len(d) / SAMPLE_RATE
    d, _ = set_level(fit_length(d, n, loop=False), DIALOGUE_LEVEL_DBFS)

    # Sound effect: loop or trim. Looping keeps the event present for the
    # whole clip; its labels stay valid because the content is unchanged.
    s = load_audio_file(sfx["path"])
    s_seconds = len(s) / SAMPLE_RATE
    s, _ = set_level(fit_length(s, n, loop=True), DIALOGUE_LEVEL_DBFS + SFX_GAIN_DB)

    mix = d + s

    m_seconds = None
    if music is not None:
        # Music: loop or trim (GTZAN clips are ~30 s, so usually a trim).
        m = resample_array(music["array"], music["sr"])
        m_seconds = len(m) / SAMPLE_RATE
        m, _ = set_level(fit_length(m, n, loop=True), DIALOGUE_LEVEL_DBFS + MUSIC_GAIN_DB)
        mix = mix + m

    # Prevent clipping without changing the relative levels: one scale
    # factor for the whole mix, recorded as peak_normalisation_db.
    peak = float(np.max(np.abs(mix)))
    norm_db = 0.0
    if peak > PEAK_LIMIT:
        scale = PEAK_LIMIT / peak
        mix = mix * scale
        norm_db = _to_db(scale)

    params = {
        "duration_seconds":        DURATION_SECONDS,
        "sample_rate":             SAMPLE_RATE,
        "dialogue_level_dbfs":     DIALOGUE_LEVEL_DBFS,
        "sfx_gain_db":             SFX_GAIN_DB,       # relative to dialogue
        "music_gain_db":           MUSIC_GAIN_DB if music is not None else None,
        "dialogue_source_seconds": round(d_seconds, 3),
        "dialogue_padded":         d_seconds < DURATION_SECONDS,
        "sfx_source_seconds":      round(s_seconds, 3),
        "sfx_looped":              s_seconds < DURATION_SECONDS,
        "music_source_seconds":    round(m_seconds, 3) if m_seconds else None,
        "music_looped":            (m_seconds < DURATION_SECONDS) if m_seconds else None,
        "peak_normalisation_db":   round(norm_db, 3),   # 0.0 = no scaling needed
    }
    return mix.astype(np.float32), params


def build_metadata(combined_file: str, dialogue: dict, sfx: dict,
                   music: dict | None, music_split: str, reuse_index: int | None,
                   mix_params: dict) -> dict:
    """
    Ground-truth record for one combined clip.

    Source labels are copied unchanged; each branch's evaluation mode reads
    its own section (dialogue, sfx or music) as the reference.

    Args:
        combined_file: file name of the mixed clip.
        dialogue, sfx, music: the pool entries used (music None if absent).
        music_split:   GTZAN split the music came from.
        reuse_index:   how many times this music clip was used before.
        mix_params:    as returned by build_mix().

    Returns:
        The metadata dict saved as metadata/<stem>.json.
    """
    return {
        "combined_file": combined_file,
        "contains_music": music is not None,   # ground truth for the music gate
        "dialogue": {
            "source_dataset": "LibriSpeech",
            "source_subset":  dialogue["subset"],
            "source_file":    dialogue["path"].name,
            "ground_truth_transcription": dialogue["transcription"],
        },
        "sfx": {
            "source_dataset": "FSD50K",
            "source_subset":  "eval",
            "source_file":    sfx["path"].name,
            "ground_truth_labels": sfx["labels"],   # FSD50K names, unchanged
            "ground_truth_mids":   sfx["mids"],     # AudioSet ontology IDs
        },
        "music": None if music is None else {
            "source_dataset": "GTZAN",
            "source_subset":  _gtzan_subset_label(music_split),
            "source_file":    music["source_file"],
            "ground_truth_genre": music["genre"],
            "reuse_index":    reuse_index,   # 0 = first use of this clip, 1 = second, ...
        },
        "mix_parameters": mix_params,
    }


def balanced_music_sequence(musics: list[dict], n_music: int,
                            rng: random.Random) -> list[tuple[dict, int]]:
    """
    Order in which music clips are used, with balanced reuse.

    The pool is shuffled and used in full before any clip is used again;
    each new pass is reshuffled. Every clip is therefore used the same
    number of times (+/- 1, as the last pass may be partial), and genres
    stay in the same proportions as the pool.

    Args:
        musics:  the GTZAN pool.
        n_music: number of music clips needed.
        rng:     the build's random generator.

    Returns:
        n_music (music_clip, reuse_index) pairs; reuse_index is the pass number.
    """
    sequence, reuse_index = [], 0
    while len(sequence) < n_music:
        order = list(musics)
        rng.shuffle(order)
        sequence.extend((m, reuse_index) for m in order)
        reuse_index += 1
    return sequence[:n_music]


# ══════════════════════════════════════════════════════════════════════════════
# Build
# ══════════════════════════════════════════════════════════════════════════════
def build_dataset(n_samples: int = N_SAMPLES, seed: int = SEED,
                  no_music_fraction: float = NO_MUSIC_FRACTION,
                  overwrite: bool = False,
                  output_dir: Path = OUTPUT_DIR,
                  librispeech_subsets: tuple[str, ...] = LIBRISPEECH_SUBSETS,
                  music_split: str = MUSIC_SPLIT_HELDOUT,
                  exclude_datasets: list[Path] | None = None) -> None:
    """
    Build a dataset into output_dir.

    Args:
        n_samples:           number of combined clips.
        seed:                random seed for every choice in the build.
        no_music_fraction:   share of clips built without music.
        overwrite:           replace an existing dataset in output_dir.
        output_dir:          where to write audio/, metadata/ and dataset_info.json.
        librispeech_subsets: LibriSpeech subsets to draw dialogue from.
        music_split:         "heldout" (evaluation) or "train" (tuning only).
        exclude_datasets:    datasets whose dialogue and sfx sources must not be reused.

    Exits with a message (SystemExit) if the build is impossible, before
    any existing dataset is deleted.
    """
    output_dir = Path(output_dir)
    audio_dir = output_dir / AUDIO_SUBDIR
    meta_dir = output_dir / METADATA_SUBDIR
    exclude_datasets = [Path(p) for p in (exclude_datasets or [])]

    # Excluding the dataset being rebuilt would exclude its own sources.
    if any(p.resolve() == output_dir.resolve() for p in exclude_datasets):
        raise SystemExit("[Dataset] --exclude-dataset cannot be the output directory.")

    if audio_dir.exists() and any(audio_dir.iterdir()):
        if not overwrite:
            raise SystemExit(f"[Dataset] '{output_dir}' already contains a dataset. "
                             "Use --overwrite to replace it.")

    # One generator for the whole build. The order of the rng calls below
    # (shuffle dialogue, shuffle sfx, shuffle has_music, music sequence)
    # defines the dataset for a given seed; changing it changes the dataset.
    rng = random.Random(seed)
    dialogues = load_librispeech_pool(librispeech_subsets)
    sfxs      = load_fsd50k_pool()
    musics    = load_gtzan_pool(music_split)

    if exclude_datasets:
        used_dialogue, used_sfx = load_used_source_ids(exclude_datasets)
        n_d, n_s = len(dialogues), len(sfxs)
        dialogues = [d for d in dialogues if d["id"] not in used_dialogue]
        sfxs = [s for s in sfxs if s["id"] not in used_sfx]
        print(f"[Dataset] After exclusion: dialogue {n_d} -> {len(dialogues)}, "
              f"sfx {n_s} -> {len(sfxs)}.")

    # Shuffled once and then consumed in order: each dialogue and sound
    # effect is used at most once (no reuse within a dataset).
    for pool in (dialogues, sfxs):
        rng.shuffle(pool)

    # Exactly round(n * fraction) no-music clips, at random positions.
    n_no_music = round(n_samples * no_music_fraction)
    has_music = [False] * n_no_music + [True] * (n_samples - n_no_music)
    rng.shuffle(has_music)
    n_music = sum(has_music)

    if len(dialogues) < n_samples or len(sfxs) < n_samples:
        raise SystemExit(f"[Dataset] Not enough source clips for {n_samples} samples "
                         f"(dialogue: {len(dialogues)}, sfx: {len(sfxs)}). "
                         "Add LibriSpeech subsets with --librispeech-subsets, "
                         "or reduce --n.")
    if n_music > 0 and not musics:
        raise SystemExit("[Dataset] No music clips available.")
    if n_music > len(musics):
        uses = n_music / len(musics)
        print(f"[Dataset] Note: {n_music} music clips needed from {len(musics)} unique "
              f"GTZAN clips; each is reused about {uses:.1f} times with different "
              "dialogue and sound effects.")

    # Only clear the old dataset once the build is known to be possible.
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
        shutil.rmtree(meta_dir, ignore_errors=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    music_seq = iter(balanced_music_sequence(musics, n_music, rng))
    d_iter = iter(dialogues)
    s_iter = iter(sfxs)

    built, failed = 0, 0
    for i, include_music in enumerate(has_music):
        # Sources are drawn before mixing, so a failed sample still uses up
        # its dialogue, sfx and music slot; the dataset then has fewer than
        # n_samples clips (reported as n_failed in dataset_info.json).
        dialogue, sfx = next(d_iter), next(s_iter)
        music, reuse_index = (next(music_seq) if include_music else (None, None))

        # The file name encodes the three sources, so each clip is traceable.
        stem = f"{dialogue['id']}_{sfx['id']}_{music['id'] if music else NO_MUSIC_ID}"
        combined_file = f"{stem}.wav"

        try:
            mix, params = build_mix(dialogue, sfx, music)
        except Exception as e:
            print(f"[Dataset] Skipping sample {i + 1} ({stem}): {e}")
            failed += 1
            continue

        # 16-bit PCM WAV: lossless, and readable by every model in the pipeline.
        sf.write(str(audio_dir / combined_file), mix, SAMPLE_RATE, subtype="PCM_16")
        with open(meta_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(build_metadata(combined_file, dialogue, sfx, music,
                                     music_split, reuse_index, params),
                      f, indent=2, ensure_ascii=False)

        built += 1
        print(f"[Dataset] ({built}/{n_samples}) {combined_file}")

    # Summary of what was actually built (read back from the metadata, so
    # it reflects the files on disk rather than the plan).
    records = [json.loads(p.read_text(encoding="utf-8")) for p in meta_dir.glob("*.json")]
    music_records = [r for r in records if r["contains_music"]]
    unique_music = {r["music"]["source_file"] for r in music_records}
    genre_counts: dict[str, int] = {}
    for r in music_records:
        g = r["music"]["ground_truth_genre"]
        genre_counts[g] = genre_counts.get(g, 0) + 1
    subset_counts: dict[str, int] = {}
    for r in records:
        s = r["dialogue"]["source_subset"]
        subset_counts[s] = subset_counts.get(s, 0) + 1

    info = {
        "n_requested":          n_samples,
        "n_built":              built,
        "n_failed":             failed,
        "n_with_music":         len(music_records),
        "n_unique_music_clips": len(unique_music),
        "music_clips_per_genre": dict(sorted(genre_counts.items())),
        "dialogue_per_subset":  dict(sorted(subset_counts.items())),
        "seed":                 seed,
        "no_music_fraction":    no_music_fraction,
        "sample_rate":          SAMPLE_RATE,
        "duration_seconds":     DURATION_SECONDS,
        "min_dialogue_seconds": MIN_DIALOGUE_SECONDS,
        "dialogue_level_dbfs":  DIALOGUE_LEVEL_DBFS,
        "sfx_gain_db":          SFX_GAIN_DB,
        "music_gain_db":        MUSIC_GAIN_DB,
        "excluded_datasets":    [str(p) for p in exclude_datasets],
        "sources": {
            "dialogue": "LibriSpeech " + " + ".join(librispeech_subsets),
            "sfx":      "FSD50K eval (speech/music-labelled clips excluded)",
            "music":    f"GTZAN {_gtzan_subset_label(music_split)} ({GTZAN_HF_NAME})",
        },
    }
    with open(output_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"\n[Dataset] Done: {built} clip(s) built, {failed} skipped. "
          f"Saved to '{output_dir}'.")
    print(f"[Dataset] Music: {len(music_records)} clips from {len(unique_music)} "
          f"unique GTZAN recordings. Dialogue per subset: {subset_counts}.")


# ══════════════════════════════════════════════════════════════════════════════
# Reading the dataset (used by each module's evaluation mode)
# ══════════════════════════════════════════════════════════════════════════════
def load_metadata_records(dataset_dir: Path = OUTPUT_DIR) -> list[tuple[Path, dict]]:
    """
    Load every combined clip of a dataset together with its ground truth.

    Each metadata file names its audio file (combined_file); clips whose
    audio is missing are skipped with a warning.

    Args:
        dataset_dir: dataset folder (default: the evaluation set).

    Returns:
        (audio_path, metadata) pairs, sorted by metadata file name.
        An empty list if the dataset does not exist.
    """
    audio_dir = dataset_dir / AUDIO_SUBDIR
    meta_dir = dataset_dir / METADATA_SUBDIR

    if not meta_dir.exists():
        print(f"[Dataset] No evaluation dataset found at '{dataset_dir}'. "
              "Run: python dataset_builder.py")
        return []

    records = []
    for meta_path in sorted(meta_dir.glob("*.json")):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        audio_path = audio_dir / meta["combined_file"]
        if audio_path.exists():
            records.append((audio_path, meta))
        else:
            print(f"[Dataset] Warning: audio missing for '{meta_path.name}', skipping.")
    return records


# ── Standalone entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the multi-source evaluation dataset")
    parser.add_argument("--n", type=int, default=N_SAMPLES,
                        help=f"number of combined clips (default {N_SAMPLES})")
    parser.add_argument("--seed", type=int, default=SEED,
                        help=f"random seed (default {SEED})")
    parser.add_argument("--no-music-fraction", type=float, default=NO_MUSIC_FRACTION,
                        help=f"share of clips without music (default {NO_MUSIC_FRACTION})")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help=f"where to write the dataset (default {OUTPUT_DIR})")
    parser.add_argument("--librispeech-subsets", nargs="+", default=list(LIBRISPEECH_SUBSETS),
                        help="LibriSpeech subsets to draw dialogue from "
                             f"(default {' '.join(LIBRISPEECH_SUBSETS)})")
    parser.add_argument("--music-split", choices=MUSIC_SPLITS, default=MUSIC_SPLIT_HELDOUT,
                        help="GTZAN split for music: heldout (evaluation set, default) "
                             "or train (tuning set only)")
    parser.add_argument("--exclude-dataset", type=Path, action="append", default=[],
                        help="skip dialogue/sfx clips used by the dataset in this "
                             "directory (repeatable)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing dataset")
    args = parser.parse_args()
    build_dataset(args.n, args.seed, args.no_music_fraction, args.overwrite,
                  args.output_dir, tuple(args.librispeech_subsets),
                  args.music_split, args.exclude_dataset)