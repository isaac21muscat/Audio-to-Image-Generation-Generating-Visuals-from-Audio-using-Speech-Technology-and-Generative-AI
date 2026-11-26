"""
asr_module.py
-------------
Automatic Speech Recognition module using OpenAI Whisper (base).

Stage 1 of the pipeline (see main.py). Produces one JSON file per audio file
containing its transcription, which the fusion stage passes on to the LLM.

Three run modes
---------------
  testing     Transcribes every supported audio file in input_audio_files/
              and saves the results to transcriptions/. No references are
              needed. This is the default mode.

  evaluation  Transcribes the combined (mixed) clips of the evaluation dataset
              and scores each transcription with Word Error Rate (WER) against
              the LibriSpeech reference transcription. Results are saved to
              transcriptions/evaluation/.

  clean       Clean reference condition. Transcribes the original, unmixed
              LibriSpeech utterance underlying each evaluation clip and scores
              it against the same reference, so that the difference from the
              evaluation mode isolates the effect of mixing. Results are saved
              to transcriptions/clean_reference/.

Decoding
--------
Decoding is greedy (temperature 0, no temperature fallback) and does not
condition on previously decoded text, so the same audio always produces the
same transcription on the same hardware and software, and repetition loops on
noisy or musical input are reduced.

Silence hallucination filter
----------------------------
On long stretches without speech (e.g. the silence padding of the evaluation
clips, or any pause in real audio) Whisper can produce invented, repeated
text. With SUPPRESS_SILENCE_HALLUCINATION on (default), Whisper computes
word timestamps and skips segments that follow a silent gap longer than
HALLUCINATION_SILENCE_SECONDS and look like hallucinations (Whisper's own
hallucination_silence_threshold option). Run with --no-silence-filter to
reproduce the original behaviour, e.g. for a before/after comparison:

  python asr_module.py --mode evaluation --no-silence-filter --tag nofilter

Ablations
---------
--model selects another Whisper size (e.g. small) and --tag writes the
results to transcriptions/<mode>_<tag>/, so ablation runs never overwrite
the outputs the rest of the pipeline reads.

The spoken language is auto-detected by default. The detected language is
recorded for every file, and in the evaluation modes any clip whose detected
language differs from the reference language (English) is flagged and counted.
Pass --language en to fix the language instead.

No explicit noise reduction is applied before transcription: Whisper's
robustness to noise, accents and recording conditions comes from its
large-scale weakly supervised training data, not from inference-time
preprocessing.

Usage
-----
  python asr_module.py                          # testing mode
  python asr_module.py --mode evaluation
  python asr_module.py --mode clean
  python asr_module.py --mode evaluation --language en
  python asr_module.py --mode evaluation --model small --tag small

  from asr_module import run_asr_pipeline
  run_asr_pipeline()                            # testing mode
  run_asr_pipeline(mode="evaluation")
  run_asr_pipeline(mode="clean")

Requires: pip install openai-whisper jiwer
"""

import argparse
import json
from pathlib import Path

import torch
import whisper
from whisper.normalizers import EnglishTextNormalizer


# ── Run modes ──────────────────────────────────────────────────────────────────
# See the module docstring for what each mode does.
MODE_TESTING    = "testing"
MODE_EVALUATION = "evaluation"
MODE_CLEAN      = "clean"
VALID_MODES     = (MODE_TESTING, MODE_EVALUATION, MODE_CLEAN)

# ── Directory paths ────────────────────────────────────────────────────────────
INPUT_AUDIO_DIR     = Path("input_audio_files")             # testing mode input
TRANSCRIPTIONS_DIR  = Path("transcriptions")                # testing mode output

EVAL_DATASET_DIR    = Path("evaluation_dataset")            # combined clips + metadata
EVAL_OUTPUT_DIR     = TRANSCRIPTIONS_DIR / "evaluation"     # evaluation mode output
EVAL_RESULTS_PATH   = EVAL_OUTPUT_DIR / "asr_wer_results.json"   # WER summary, mixed

CLEAN_OUTPUT_DIR    = TRANSCRIPTIONS_DIR / "clean_reference"  # clean mode output
CLEAN_RESULTS_PATH  = CLEAN_OUTPUT_DIR / "asr_wer_results.json"  # WER summary, clean

# Root of the LibriSpeech download (the folder containing SPEAKERS.TXT and the
# test-clean/ and dev-clean/ subsets). Used to locate the unmixed utterances
# for the clean condition and to look up speaker gender for the bias analysis.
LIBRISPEECH_DIR     = Path("source_datasets/LibriSpeech")
SPEAKERS_FILE       = LIBRISPEECH_DIR / "SPEAKERS.TXT"

# ── Supported audio formats ────────────────────────────────────────────────────
# Files with other extensions in input_audio_files/ are ignored. Whisper
# decodes all of these through ffmpeg.
SUPPORTED_EXTENSIONS = {".mp3", ".mp4", ".wav", ".m4a", ".flac", ".ogg", ".webm"}

# ── Whisper model and decoding settings ────────────────────────────────────────
# "base" was chosen to keep inference time low across the 1,000 evaluation
# clips and their clean references, and because its published LibriSpeech
# test-clean WER (5.0%) gives a direct check that the scoring reproduces the
# model's known performance. Memory is not the constraint: the stages run one
# at a time, and larger sizes (e.g. "small", "medium") fit on an 8 GB GPU.
# Use --model to run another size as an ablation.
WHISPER_MODEL_SIZE = "base"

# None = auto-detect (default); "en" = fix the language to English.
DEFAULT_LANGUAGE = None

# Language of the LibriSpeech references, used to flag misdetections.
REFERENCE_LANGUAGE = "en"

# Decoding settings passed to model.transcribe():
#   temperature 0.0              greedy decoding. Passing a single value (not
#                                Whisper's default tuple of temperatures)
#                                disables the fallback to random sampling when
#                                a segment fails Whisper's quality checks, so
#                                the output is deterministic.
#   condition_on_previous_text   False: each 30 s window is decoded without the
#                                previous window's text as context, which stops
#                                one bad window from triggering a repetition
#                                loop in the next.
DECODE_OPTIONS = {
    "temperature": 0.0,
    "condition_on_previous_text": False,
}

# Silence hallucination filter (see the module docstring). Whisper's
# hallucination_silence_threshold only takes effect with word timestamps,
# so both are set together. 2 s is long enough not to cut normal pauses
# between sentences in read speech.
SUPPRESS_SILENCE_HALLUCINATION = True
HALLUCINATION_SILENCE_SECONDS  = 2.0


def decode_options(suppress_hallucination: bool = SUPPRESS_SILENCE_HALLUCINATION) -> dict:
    """The options passed to model.transcribe(), with or without the silence filter."""
    opts = dict(DECODE_OPTIONS)
    if suppress_hallucination:
        opts["word_timestamps"] = True
        opts["hallucination_silence_threshold"] = HALLUCINATION_SILENCE_SECONDS
    return opts


# Run-time settings, changed by the command-line options (see the entry
# point). Module-level so every function records the settings actually used.
RUN_SETTINGS = {"model_size": WHISPER_MODEL_SIZE,
                "suppress_hallucination": SUPPRESS_SILENCE_HALLUCINATION}

# Random seed. With greedy decoding no randomness is used, so this is only a
# safeguard in case sampling is ever re-enabled.
SEED = 0

# ── Text normalisation for WER ─────────────────────────────────────────────────
# Whisper's English normaliser: lower-cases, removes punctuation and symbols,
# and standardises numbers ("twenty one" / "21"), British/American spellings
# and contractions, following the evaluation protocol of the Whisper paper.
# The references are all English (LibriSpeech), so the English normaliser
# is appropriate.
_normalizer = EnglishTextNormalizer()


# ══════════════════════════════════════════════════════════════════════════════
# Shared: model loading and transcription
# ══════════════════════════════════════════════════════════════════════════════
def load_whisper_model(model_size: str | None = None) -> whisper.Whisper:
    """Load the Whisper model (default: the run's model size) onto the GPU if available, otherwise the CPU."""
    model_size = model_size or RUN_SETTINGS["model_size"]
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        device = "cuda"
        print(f"[ASR] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("[ASR] Using CPU")

    print(f"[ASR] Loading Whisper model: '{model_size}' ...")
    # Load the weights on the CPU first, then move the model to the chosen
    # device. This avoids device errors when the checkpoint is loaded straight
    # onto the GPU, and works the same way on machines without one.
    model = whisper.load_model(model_size, device="cpu")
    model = model.to(device)
    print("[ASR] Model loaded successfully.")
    return model


def transcribe_audio_file(model: whisper.Whisper, audio_path: Path,
                          language: str | None = DEFAULT_LANGUAGE) -> dict:
    """
    Transcribe a single audio file using the provided Whisper model.

    Whisper loads and resamples the file itself (to 16 kHz mono), splits it
    into 30-second windows and decodes them in turn; no preprocessing is
    applied here.

    Args:
        model:      Loaded Whisper model.
        audio_path: Audio file to transcribe.
        language:   Language code such as "en", or None to auto-detect.

    Returns:
        {"text": <transcription>, "language": <detected or fixed language>}
    """
    print(f"[ASR] Transcribing: {audio_path.name}")
    # Half precision (fp16) is faster on a GPU but not supported on the CPU.
    # model.device is e.g. torch.device("cuda:0"); compare its type, not the object.
    use_fp16 = model.device.type == "cuda"
    result = model.transcribe(str(audio_path), fp16=use_fp16,
                              language=language,
                              **decode_options(RUN_SETTINGS["suppress_hallucination"]))
    return {
        "text":     result["text"].strip(),
        # Whisper reports the language it used: the detected one when
        # auto-detecting, otherwise the one that was passed in.
        "language": result.get("language", language),
    }


def save_transcription(text: str, audio_path: Path,
                       output_dir: Path = TRANSCRIPTIONS_DIR,
                       extra: dict | None = None,
                       stem: str | None = None) -> Path:
    """
    Save a transcription to <output_dir>/<stem>.json.

    `stem` defaults to the audio file's stem. In clean mode it is set to the
    combined clip's stem, so mixed and clean results pair up by filename.

    Args:
        text:       The transcription.
        audio_path: The audio file that was transcribed.
        output_dir: Folder to save into.
        extra:      Additional fields to store, e.g. the reference and WER
                    scores in the evaluation modes.
        stem:       Output filename without extension (see above).

    Returns:
        Path of the saved JSON file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / ((stem or audio_path.stem) + ".json")

    # Fields every transcription file has. "source_file" is the key the
    # fusion stage uses to match this output with the other branches'.
    payload = {
        "source_file":   audio_path.name,
        "model":         f"Whisper {RUN_SETTINGS['model_size']}",
        "transcription": text,
    }
    if extra:
        payload.update(extra)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[ASR] Transcription saved: {json_path}")
    return json_path


def get_audio_files(directory: Path = INPUT_AUDIO_DIR) -> list[Path]:
    """Retrieve all supported audio files from a directory."""
    if not directory.exists():
        print(f"[ASR] Warning: Input directory '{directory}' not found.")
        return []

    audio_files = [
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not audio_files:
        print(f"[ASR] No supported audio files found in '{directory}'.")
    else:
        print(f"[ASR] Found {len(audio_files)} audio file(s) to process.")

    # Sorted so that files are always processed in the same order.
    return sorted(audio_files)


# ══════════════════════════════════════════════════════════════════════════════
# Testing mode
# ══════════════════════════════════════════════════════════════════════════════
def run_testing_mode(language: str | None = DEFAULT_LANGUAGE) -> dict[str, str]:
    """
    Transcribe every audio file in input_audio_files/ and save the results.
    No reference transcriptions are used.

    Args:
        language: Language code such as "en", or None to auto-detect.

    Returns:
        Dictionary mapping audio filename → transcription text
        ("" for files that could not be transcribed).
    """
    results = {}
    audio_files = get_audio_files(INPUT_AUDIO_DIR)
    if not audio_files:
        return results

    # Load the model once and reuse it for every file.
    model = load_whisper_model()

    for audio_path in audio_files:
        # An error on one file (e.g. a corrupt download) is reported and
        # recorded as an empty transcription, and the remaining files are
        # still processed.
        try:
            out = transcribe_audio_file(model, audio_path, language)
            save_transcription(out["text"], audio_path, TRANSCRIPTIONS_DIR,
                               extra={"detected_language": out["language"]})
            results[audio_path.name] = out["text"]
        except Exception as e:
            print(f"[ASR] Error processing '{audio_path.name}': {e}")
            results[audio_path.name] = ""

    print(f"\n[ASR] Testing mode complete. Processed {len(results)} file(s).")
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation helpers: dataset, speaker metadata, WER
# ══════════════════════════════════════════════════════════════════════════════
def load_speaker_genders(speakers_file: Path = SPEAKERS_FILE) -> dict[str, str]:
    """
    Parse LibriSpeech's SPEAKERS.TXT into {speaker_id: "M" | "F"}.
    Lines look like:  1089 | M | test-clean | 25.06 | Name
    Returns an empty dict (with a warning) if the file is missing.
    """
    genders = {}
    if not speakers_file.exists():
        print(f"[ASR-Eval] Warning: '{speakers_file}' not found; "
              "speaker gender will be recorded as null.")
        return genders

    with open(speakers_file, encoding="utf-8") as f:
        for line in f:
            # Lines starting with ";" are comments (the file's header).
            if line.startswith(";") or "|" not in line:
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2 and parts[0]:
                genders[parts[0]] = parts[1].upper()
    return genders


def speaker_id_from_utterance(utterance_id: str) -> str:
    """LibriSpeech utterance IDs are <speaker>-<chapter>-<utterance>."""
    return utterance_id.split("-")[0]


def load_evaluation_dataset() -> list[dict]:
    """
    Load evaluation samples from the dataset built by dataset_builder.py.

    Each sample is a dict with:
        combined_path    path to the mixed clip
        reference        LibriSpeech reference transcription
        source_file      LibriSpeech source file as stored in the metadata
        utterance_id     LibriSpeech utterance ID (e.g. 1089-134686-0000)
        speaker_id       LibriSpeech speaker ID
        speaker_gender   "M", "F" or None
    """
    from dataset_builder import load_metadata_records

    genders = load_speaker_genders()
    dataset = []
    # Each record pairs a combined clip with its ground-truth metadata.
    for audio_path, meta in load_metadata_records(EVAL_DATASET_DIR):
        dialogue = meta.get("dialogue") or {}
        reference = dialogue.get("ground_truth_transcription")
        if not reference:
            continue   # no speech reference: cannot be scored

        source_file = dialogue.get("source_file") or ""
        # Utterance ID from the source file if available, otherwise from the
        # first field of the combined filename ({speech_id}_{sfx_id}_{music_id}).
        utterance_id = (Path(source_file).stem if source_file
                        else audio_path.stem.split("_")[0])
        speaker_id = speaker_id_from_utterance(utterance_id)

        dataset.append({
            "combined_path":  audio_path,
            "reference":      reference,
            "source_file":    source_file,
            "utterance_id":   utterance_id,
            "speaker_id":     speaker_id,
            "speaker_gender": genders.get(speaker_id),
        })

    print(f"[ASR-Eval] Loaded {len(dataset)} evaluation sample(s).")
    return dataset


def resolve_librispeech_path(source_file: str, utterance_id: str) -> Path | None:
    """
    Locate the original LibriSpeech utterance for the clean condition.
    Tries the stored path as-is, then relative to LIBRISPEECH_DIR, then
    searches LIBRISPEECH_DIR for <utterance_id>.flac. The metadata stores
    only the file name, so the search is what normally finds the file; it
    covers every subset (test-clean, dev-clean) without knowing which one
    the utterance came from.

    Returns:
        Path to the .flac file, or None if it cannot be found.
    """
    if source_file:
        p = Path(source_file)
        if p.is_file():
            return p
        if (LIBRISPEECH_DIR / p).is_file():
            return LIBRISPEECH_DIR / p

    if LIBRISPEECH_DIR.exists():
        matches = list(LIBRISPEECH_DIR.rglob(f"{utterance_id}.flac"))
        if matches:
            return matches[0]
    return None


def compute_wer(reference: str, hypothesis: str) -> dict:
    """
    Compute WER between a reference and a hypothesis transcription.

    WER = (S + D + I) / N, where S, D and I are word substitutions, deletions
    and insertions, and N is the number of words in the reference.
    Both texts are normalised with Whisper's English normaliser first.
    An empty hypothesis (e.g. a failed transcription) counts as all deletions.
    Per-file WER can exceed 1.0 when there are many insertions.

    Returns:
        Dictionary with the WER and its components: substitutions, deletions,
        insertions, hits (correct words) and reference_words (N).
    """
    import jiwer   # imported here so testing mode does not need it installed

    # Normalise both texts the same way, so that formatting differences
    # (case, punctuation, "21" vs "twenty one") are not counted as errors.
    ref_norm = _normalizer(reference).strip()
    hyp_norm = _normalizer(hypothesis).strip()

    if not ref_norm:
        raise ValueError("Reference transcription is empty after normalisation.")

    n_ref = len(ref_norm.split())

    # jiwer cannot align against an empty string, so handle an empty
    # hypothesis directly: every reference word is a deletion.
    if not hyp_norm:
        return {
            "wer": 1.0, "substitutions": 0, "deletions": n_ref,
            "insertions": 0, "hits": 0, "reference_words": n_ref,
        }

    # Align the two word sequences (minimum edit distance) and count the
    # substitutions, deletions and insertions needed to turn one into the other.
    out = jiwer.process_words(ref_norm, hyp_norm)
    return {
        "wer":             out.wer,
        "substitutions":   out.substitutions,
        "deletions":       out.deletions,
        "insertions":      out.insertions,
        "hits":            out.hits,
        "reference_words": out.hits + out.substitutions + out.deletions,
    }


def _aggregate(scores: list[dict]) -> dict:
    """
    Corpus WER, mean per-file WER and error totals for a list of scores.

    Corpus WER pools errors and words over all files, so long utterances
    weigh more; mean WER averages the per-file WERs, so every file weighs
    the same. Both are reported because they can differ noticeably.
    """
    tot_s = sum(s["substitutions"]   for s in scores)
    tot_d = sum(s["deletions"]       for s in scores)
    tot_i = sum(s["insertions"]      for s in scores)
    tot_n = sum(s["reference_words"] for s in scores)
    return {
        "files":           len(scores),
        "corpus_wer":      (tot_s + tot_d + tot_i) / tot_n if tot_n else None,
        "mean_wer":        sum(s["wer"] for s in scores) / len(scores) if scores else None,
        "substitutions":   tot_s,
        "deletions":       tot_d,
        "insertions":      tot_i,
        "reference_words": tot_n,
    }


def summarise_wer(per_file: dict[str, dict], condition: str,
                  language: str | None) -> dict:
    """
    Aggregate per-file WER scores.
      - corpus_wer: total errors / total reference words (standard ASR figure)
      - mean_wer:   unweighted mean of per-file WERs
      - by_gender:  the same figures split by speaker gender (bias analysis)
      - language_mismatches / failed_transcriptions: diagnostic counts
    The settings used (model, condition, language, normaliser, decoding) are
    stored alongside, so every results file records how it was produced.

    Args:
        per_file:  {combined clip filename: score record} from _run_scored_mode().
        condition: "evaluation" or "clean", stored in the summary.
        language:  Language setting used, stored in the summary.

    Returns:
        Summary dictionary, saved as asr_wer_results.json.
    """
    scores = list(per_file.values())

    # Group by speaker gender ("M", "F", or "unknown" if SPEAKERS.TXT had no
    # entry) and compute the same aggregate figures for each group.
    by_gender = {}
    for gender in sorted({s.get("speaker_gender") or "unknown" for s in scores}):
        group = [s for s in scores if (s.get("speaker_gender") or "unknown") == gender]
        by_gender[gender] = _aggregate(group)

    overall = _aggregate(scores)
    return {
        "model":                 f"Whisper {RUN_SETTINGS['model_size']}",
        "condition":             condition,
        "language_setting":      language or "auto-detect",
        "normaliser":            "whisper.normalizers.EnglishTextNormalizer",
        "decode_options":        decode_options(RUN_SETTINGS["suppress_hallucination"]),
        "files_evaluated":       overall["files"],
        "corpus_wer":            overall["corpus_wer"],
        "mean_wer":              overall["mean_wer"],
        "substitutions":         overall["substitutions"],
        "deletions":             overall["deletions"],
        "insertions":            overall["insertions"],
        "reference_words":       overall["reference_words"],
        "language_mismatches":   sum(1 for s in scores if s.get("language_mismatch")),
        "failed_transcriptions": sum(1 for s in scores if s.get("failed")),
        "by_gender":             by_gender,
        "per_file":              per_file,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation and clean reference modes
# ══════════════════════════════════════════════════════════════════════════════
def _run_scored_mode(condition: str, output_dir: Path, results_path: Path,
                     language: str | None) -> dict[str, str]:
    """
    Shared loop for the evaluation (mixed) and clean reference conditions.
    Both use the same references and metrics; only the audio differs.
    Results are keyed by the combined clip's filename in both conditions,
    so the two can be paired per clip.

    For each clip: choose the audio (mixed clip or original utterance),
    transcribe it, score it against the reference, and save the
    transcription with its scores. A summary over all clips is saved at
    the end.

    Args:
        condition:    MODE_EVALUATION or MODE_CLEAN.
        output_dir:   Folder for the per-clip JSON files.
        results_path: Path of the summary JSON file.
        language:     Language code, or None to auto-detect.

    Returns:
        Dictionary mapping combined clip filename → transcription text.
    """
    tag = "[ASR-Eval]" if condition == MODE_EVALUATION else "[ASR-Clean]"
    results = {}
    dataset = load_evaluation_dataset()
    if not dataset:
        print(f"{tag} No evaluation samples. Nothing to evaluate.")
        return results

    model = load_whisper_model()
    per_file = {}   # combined clip filename → score record

    for sample in dataset:
        combined_path = sample["combined_path"]
        key = combined_path.name

        # ── Choose the audio to transcribe ────────────────────────────────
        # Clean mode uses the original LibriSpeech utterance; evaluation
        # mode uses the mixed clip. The reference is the same in both.
        if condition == MODE_CLEAN:
            audio_path = resolve_librispeech_path(sample["source_file"],
                                                  sample["utterance_id"])
            if audio_path is None:
                print(f"{tag} Could not locate LibriSpeech utterance "
                      f"'{sample['utterance_id']}' for '{key}'; skipped.")
                continue
        else:
            audio_path = combined_path

        # ── Transcribe ────────────────────────────────────────────────────
        # A failed transcription is kept and scored as an empty hypothesis
        # (all words deleted) rather than dropped, so failures count
        # against the model instead of silently improving its score.
        failed = False
        detected_language = None
        try:
            out = transcribe_audio_file(model, audio_path, language)
            hypothesis = out["text"]
            detected_language = out["language"]
        except Exception as e:
            print(f"{tag} Error transcribing '{audio_path.name}': {e}")
            hypothesis = ""   # a failed transcription counts as all deletions
            failed = True
        results[key] = hypothesis

        # ── Score against the reference ───────────────────────────────────
        try:
            scores = compute_wer(sample["reference"], hypothesis)
        except Exception as e:
            print(f"{tag} Error scoring '{key}': {e}")
            continue   # e.g. empty reference: the clip cannot be scored

        # Per-clip record: WER scores plus the speaker information needed
        # for the bias analysis and the language check.
        record = {
            **scores,
            "utterance_id":      sample["utterance_id"],
            "speaker_id":        sample["speaker_id"],
            "speaker_gender":    sample["speaker_gender"],
            "detected_language": detected_language,
            "language_mismatch": (detected_language is not None
                                  and detected_language != REFERENCE_LANGUAGE),
            "failed":            failed,
        }
        per_file[key] = record

        # ── Save the transcription with its reference and scores ──────────
        # Saved under the combined clip's stem in both conditions. The
        # reference and scores are evaluation-only fields, which the fusion
        # stage removes before the record reaches the LLM.
        save_transcription(hypothesis, audio_path, output_dir,
                           extra={"combined_file": key,
                                  "condition":     condition,
                                  "reference":     sample["reference"],
                                  **record},
                           stem=combined_path.stem)
        flag = "  [language mismatch]" if record["language_mismatch"] else ""
        print(f"{tag} {key}: WER = {scores['wer']:.4f}{flag}")

    if not per_file:
        print(f"{tag} No files could be scored.")
        return results

    # ── Summary over all clips ────────────────────────────────────────────
    summary = summarise_wer(per_file, condition, language)

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print the headline figures to the console.
    print(f"\n{tag} Corpus WER: {summary['corpus_wer']:.4f} "
          f"(S={summary['substitutions']}, D={summary['deletions']}, "
          f"I={summary['insertions']}, N={summary['reference_words']}) "
          f"over {summary['files_evaluated']} file(s)")
    print(f"{tag} Mean per-file WER: {summary['mean_wer']:.4f}")
    for gender, g in summary["by_gender"].items():
        print(f"{tag}   {gender}: corpus WER {g['corpus_wer']:.4f} "
              f"over {g['files']} file(s)")
    print(f"{tag} Language mismatches: {summary['language_mismatches']}, "
          f"failed transcriptions: {summary['failed_transcriptions']}")
    print(f"{tag} Results saved: {results_path}")
    return results


def _tagged(directory: Path, tag: str | None) -> Path:
    """<directory>_<tag> for ablation runs, so they never overwrite the main outputs."""
    return directory.with_name(f"{directory.name}_{tag}") if tag else directory


def run_evaluation_mode(language: str | None = DEFAULT_LANGUAGE,
                        tag: str | None = None) -> dict[str, str]:
    """Transcribe and score the combined (mixed) evaluation clips."""
    out = _tagged(EVAL_OUTPUT_DIR, tag)
    return _run_scored_mode(MODE_EVALUATION, out, out / EVAL_RESULTS_PATH.name, language)


def run_clean_mode(language: str | None = DEFAULT_LANGUAGE,
                   tag: str | None = None) -> dict[str, str]:
    """Transcribe and score the unmixed LibriSpeech utterances (clean reference)."""
    out = _tagged(CLEAN_OUTPUT_DIR, tag)
    return _run_scored_mode(MODE_CLEAN, out, out / CLEAN_RESULTS_PATH.name, language)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline entry
# ══════════════════════════════════════════════════════════════════════════════
def run_asr_pipeline(mode: str = MODE_TESTING,
                     language: str | None = DEFAULT_LANGUAGE,
                     tag: str | None = None) -> dict[str, str]:
    """
    Run the ASR branch in the chosen mode.

    Args:
        mode:     "testing" (default), "evaluation" or "clean".
        language: None to auto-detect (default), or a language code such as "en".
        tag:      evaluation/clean only: write to <folder>_<tag> (ablation runs).

    Returns:
        Dictionary mapping audio filename → transcription text.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown ASR mode '{mode}'. Choose from {VALID_MODES}.")

    print(f"[ASR] Mode: {mode} | language: {language or 'auto-detect'} | "
          f"model: {RUN_SETTINGS['model_size']} | silence filter: "
          f"{'on' if RUN_SETTINGS['suppress_hallucination'] else 'off'}")
    if mode == MODE_EVALUATION:
        return run_evaluation_mode(language, tag)
    if mode == MODE_CLEAN:
        return run_clean_mode(language, tag)
    return run_testing_mode(language)


# ── Standalone entry point ─────────────────────────────────────────────────────
# Runs only when the file is executed directly (python asr_module.py), not
# when main.py imports it.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Whisper ASR module")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: transcribe input_audio_files/ (default); "
                             "evaluation: transcribe the mixed dataset clips and "
                             "compute WER; clean: transcribe the unmixed "
                             "LibriSpeech utterances and compute WER")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE,
                        help="language code to fix (e.g. 'en'); "
                             "omit to auto-detect")
    parser.add_argument("--model", default=WHISPER_MODEL_SIZE,
                        help=f"Whisper size (default {WHISPER_MODEL_SIZE}); "
                             "e.g. small or medium for an ablation")
    parser.add_argument("--no-silence-filter", action="store_true",
                        help="disable the silence hallucination filter "
                             "(reproduces the original decoding)")
    parser.add_argument("--tag", default=None,
                        help="evaluation/clean: write to transcriptions/<mode>_<tag>/ "
                             "instead of the folder the pipeline reads")
    args = parser.parse_args()
    RUN_SETTINGS["model_size"] = args.model
    RUN_SETTINGS["suppress_hallucination"] = not args.no_silence_filter
    if (args.model != WHISPER_MODEL_SIZE or args.no_silence_filter) and not args.tag \
            and args.mode != MODE_TESTING:
        print("[ASR] Warning: non-default settings without --tag will overwrite the "
              "outputs the rest of the pipeline reads.")
    run_asr_pipeline(args.mode, args.language, args.tag)