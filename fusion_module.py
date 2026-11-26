"""
fusion_module.py
----------------
Late, symbolic feature fusion.

Stage 4 of the pipeline (see main.py). Combines the three branch outputs for
each audio file into one structured JSON record, which the prompt generation
stage reads. No model is used.

  speech        from asr_module                   (transcriptions/)
  sound_events  from audio_classification_module  (sound_event_labels/)
  music         from genre_classification_module  (genre_labels/)

Fusion strategy (Section 4.3)
-----------------------------
The branches output discrete, interpretable symbols (a transcript, labels, a
genre decision), and no paired data exists to train a learned fusion, so the
outputs are aggregated without weighting, re-ranking or cross-branch
interaction. Semantic integration is left to the LLM.

  - Branch outputs are matched by the source audio file's stem, the naming
    convention every stage follows.
  - Fields are carried over unchanged, so each branch's result stays
    traceable in the fused record.
  - A branch that produced no output for a file is recorded as null, which
    distinguishes a missing result from a branch that ran and found nothing
    (e.g. an empty transcription or no sound events).
  - Only the fields each branch produces in normal use are kept (an allow-
    list per branch). Everything added in evaluation mode, i.e. ground truth,
    scores against it and speaker metadata such as gender, is therefore never
    passed on, so the prompt generation stage has no access to the reference
    answers.

The prompt stage does not give this record to the LLM as is: it builds a
reduced view from it (prompt_generation_module.build_llm_input()).

Two run modes
-------------
  testing     Reads the branches' top-level output folders and writes to
              fused_outputs/. Default.
  evaluation  Reads their evaluation/ subfolders and writes to
              fused_outputs/evaluation/.

Usage
-----
  python fusion_module.py                    # testing mode
  python fusion_module.py --mode evaluation
"""

import argparse
import json
from pathlib import Path


# ── Run modes ──────────────────────────────────────────────────────────────────
MODE_TESTING    = "testing"
MODE_EVALUATION = "evaluation"
VALID_MODES     = (MODE_TESTING, MODE_EVALUATION)

# ── Directory paths ────────────────────────────────────────────────────────────
TRANSCRIPTIONS_DIR = Path("transcriptions")       # asr_module
SOUND_LABELS_DIR   = Path("sound_event_labels")   # audio_classification_module
GENRE_LABELS_DIR   = Path("genre_labels")         # genre_classification_module
FUSED_OUTPUT_DIR   = Path("fused_outputs")        # read by prompt_generation_module
EVAL_SUBDIR        = "evaluation"

# ── Fields carried over from each branch (allow-lists) ─────────────────────────
# Anything not listed, in particular every evaluation-only field (reference,
# WER, ground-truth labels, speaker ID and gender), is dropped.
SPEECH_FIELDS = ("model", "transcription", "detected_language")
SOUND_FIELDS  = ("model", "confidence_threshold", "top_k", "keywords", "detections")
MUSIC_FIELDS  = ("music_model", "genre_model", "genre_backend", "thresholds", "status",
                 "music_presence", "music_detected", "top_genre", "raw_top_genre",
                 "confidence", "entropy", "all_scores")


def _load_branch(directory: Path) -> dict[str, dict]:
    """
    Per-file outputs of one branch, keyed by file stem.

    Only JSON files with a "source_file" field are branch outputs; summary
    files in the same folder (e.g. asr_wer_results.json) are skipped.
    """
    outputs = {}
    if not directory.exists():
        print(f"[Fusion] Warning: '{directory}' not found; this branch will be null.")
        return outputs
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[Fusion] Skipping unreadable file '{path}': {e}")
            continue
        if isinstance(data, dict) and "source_file" in data:
            outputs[path.stem] = data
    return outputs


def _keep(record: dict | None, fields: tuple[str, ...]) -> dict | None:
    """The allowed fields of a branch output, or None if the branch has no output."""
    if record is None:
        return None
    return {k: record[k] for k in fields if k in record}


def fuse(stem: str, speech: dict | None, sound: dict | None, music: dict | None) -> dict:
    """
    Fused record for one file.

    The source file name is taken from whichever branch has an output for it
    (all three use the same audio file name).
    """
    source = next((r["source_file"] for r in (speech, sound, music) if r), f"{stem}.wav")
    # In clean mode the ASR records the LibriSpeech file as source_file; the
    # combined clip's name is the one the other branches use.
    if speech and speech.get("combined_file"):
        source = speech["combined_file"]
    return {
        "source_file":  source,
        "speech":       _keep(speech, SPEECH_FIELDS),
        "sound_events": _keep(sound, SOUND_FIELDS),
        "music":        _keep(music, MUSIC_FIELDS),
    }


def run_fusion_pipeline(mode: str = MODE_TESTING) -> dict[str, dict]:
    """
    Fuse the three branch outputs for every file and save one record per file.

    Args:
        mode: "testing" (default) or "evaluation".

    Returns:
        Dictionary mapping source audio filename → fused record.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown fusion mode '{mode}'. Choose from {VALID_MODES}.")
    print(f"[Fusion] Mode: {mode}")

    sub = EVAL_SUBDIR if mode == MODE_EVALUATION else ""
    speech = _load_branch(TRANSCRIPTIONS_DIR / sub)
    sound  = _load_branch(SOUND_LABELS_DIR / sub)
    music  = _load_branch(GENRE_LABELS_DIR / sub)
    output_dir = FUSED_OUTPUT_DIR / sub

    stems = sorted(set(speech) | set(sound) | set(music))
    if not stems:
        print("[Fusion] No branch outputs found. Nothing to fuse.")
        return {}

    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    incomplete = 0
    for stem in stems:
        record = fuse(stem, speech.get(stem), sound.get(stem), music.get(stem))
        missing = [k for k in ("speech", "sound_events", "music") if record[k] is None]
        if missing:
            incomplete += 1
            print(f"[Fusion] {stem}: no output from {', '.join(missing)} (set to null).")
        with open(output_dir / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        results[record["source_file"]] = record

    print(f"[Fusion] Fused {len(results)} file(s) into '{output_dir}'"
          f"{f'; {incomplete} with a missing branch' if incomplete else ''}.")
    return results


# ── Standalone entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Late, symbolic fusion of the branch outputs")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: top-level folders (default); "
                             "evaluation: the evaluation/ subfolders")
    args = parser.parse_args()
    run_fusion_pipeline(args.mode)