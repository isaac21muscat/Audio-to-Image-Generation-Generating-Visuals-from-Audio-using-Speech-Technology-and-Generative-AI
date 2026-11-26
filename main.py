"""
main.py
-------
Project skeleton and entry point.
Orchestrates the pipeline by calling individual modules in sequence.

Stages
------
  1. Automatic Speech Recognition                  (asr_module)
  2. Sound Event Detection / CNN14 PANNs           (audio_classification_module)
  3. Music Gate (AST) + Genre (DistilHuBERT-GTZAN) (genre_classification_module)
  4. Music Mood Detection                          (mood_detection_module)
  5. Feature Fusion (late, symbolic)               (fusion_module)
  6. Prompt Generation (Llama 3.1 8B-Instruct)     (prompt_generation_module)
  7. Image Generation (SDXL)                       (image_generation_module)

Add new pipeline stages by importing their modules and
calling them inside run_pipeline().

NOTE: Stage 4 is temporarily commented out.
"""

import argparse
import gc
import sys
from pathlib import Path

import torch

# ── Module imports ─────────────────────────────────────────────────────────────
from asr_module                   import run_asr_pipeline
from audio_classification_module  import run_audio_classification_pipeline
from genre_classification_module  import run_genre_classification_pipeline
# from mood_detection_module        import run_mood_detection_pipeline
from fusion_module                import run_fusion_pipeline
from prompt_generation_module     import run_prompt_generation_pipeline
from image_generation_module      import run_image_generation_pipeline


# ── Run mode (applies to every stage) ──────────────────────────────────────────
# Default; override on the command line: python main.py --mode evaluation
PIPELINE_MODE = "testing"   # "testing" or "evaluation"


# ── Directory setup ────────────────────────────────────────────────────────────
INPUT_AUDIO_DIR    = Path("input_audio_files")
TRANSCRIPTIONS_DIR = Path("transcriptions")
SOUND_LABELS_DIR   = Path("sound_event_labels")
GENRE_LABELS_DIR   = Path("genre_labels")
# MOOD_LABELS_DIR    = Path("mood_labels")
FUSED_OUTPUT_DIR   = Path("fused_outputs")
PROMPTS_OUTPUT_DIR = Path("generated_prompts")
IMAGES_OUTPUT_DIR  = Path("generated_images")


def setup_directories() -> None:
    """Create required project directories if they do not already exist."""
    INPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    TRANSCRIPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    SOUND_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    GENRE_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    # MOOD_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    FUSED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROMPTS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[Main] Directories verified.")


def free_gpu_memory(stage: str) -> None:
    """
    Release GPU memory held by the previous stage's model.

    Each stage's model goes out of scope when its function returns, but
    PyTorch keeps the memory reserved until it is explicitly released.
    On an 8 GB GPU this is needed so Llama and SDXL have room to load.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        used_gb  = torch.cuda.memory_allocated() / 1024**3
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[Main] GPU memory freed after {stage}: "
              f"{used_gb:.2f} GB still in use of {total_gb:.1f} GB")


def run_pipeline() -> None:
    """
    Master pipeline controller.
    Each stage calls the relevant module's entry function.
    Add or remove stages here as the project grows.
    """
    print(f"[Main] ── Starting pipeline ({PIPELINE_MODE} mode) ──────────────────")

    # ── Stage 1: Automatic Speech Recognition ─────────────────────────────────
    print("\n[Main] Stage 1: Automatic Speech Recognition")
    asr_results = run_asr_pipeline(mode=PIPELINE_MODE)
    free_gpu_memory("ASR")

    # ── Stage 2: Sound Event Detection (CNN14 PANNs) ──────────────────────────
    print("\n[Main] Stage 2: Sound Event Detection (CNN14 PANNs)")
    acm_results = run_audio_classification_pipeline(mode=PIPELINE_MODE)
    free_gpu_memory("sound event detection")

    # ── Stage 3: Music Gate + Genre Classification ────────────────────────────
    print("\n[Main] Stage 3: Music Gate (AST) + Genre (DistilHuBERT-GTZAN)")
    genre_results = run_genre_classification_pipeline(mode=PIPELINE_MODE)
    free_gpu_memory("music analysis")

    # ── Stage 4: Music Mood Detection ─────────────────────────────────────────
    # print("\n[Main] Stage 4: Music Mood Detection")
    # mood_results = run_mood_detection_pipeline()
    # free_gpu_memory("mood detection")

    # ── Stage 5: Feature Fusion ───────────────────────────────────────────────
    # (CPU only: reads and writes JSON, no model)
    print("\n[Main] Stage 5: Feature Fusion")
    fusion_results = run_fusion_pipeline(mode=PIPELINE_MODE)

    # ── Stage 6: Prompt Generation ────────────────────────────────────────────
    print("\n[Main] Stage 6: Prompt Generation (Llama 3.1 8B-Instruct)")
    prompt_results = run_prompt_generation_pipeline(mode=PIPELINE_MODE)
    free_gpu_memory("prompt generation")

    # ── Stage 7: Image Generation ─────────────────────────────────────────────
    print("\n[Main] Stage 7: Image Generation (SDXL)")
    image_results = run_image_generation_pipeline(mode=PIPELINE_MODE)
    free_gpu_memory("image generation")

    # ── Pipeline summary ───────────────────────────────────────────────────────
    print("\n[Main] ── Pipeline complete ──────────────────────────────────────")

    asr_ok    = sum(1 for v in asr_results.values()    if v)
    acm_ok    = sum(1 for v in acm_results.values()    if v)
    genre_ok  = sum(1 for v in genre_results.values()  if v)
    # mood_ok   = sum(1 for v in mood_results.values()   if v)
    fusion_ok = sum(1 for v in fusion_results.values() if v)
    prompt_ok = sum(1 for v in prompt_results.values() if v)
    image_ok  = sum(1 for v in image_results.values()  if v)

    print(f"[Main] ASR    — Transcribed : {asr_ok}    / {len(asr_results)}    file(s)")
    print(f"[Main] ACM    — Classified  : {acm_ok}    / {len(acm_results)}    file(s)")
    print(f"[Main] Genre  — Analysed    : {genre_ok}  / {len(genre_results)}  file(s)")
    # print(f"[Main] Mood   — Detected    : {mood_ok}   / {len(mood_results)}   file(s)")
    print(f"[Main] Fusion — Fused       : {fusion_ok} / {len(fusion_results)} file(s)")
    print(f"[Main] Prompt — Generated   : {prompt_ok} / {len(prompt_results)} file(s)")
    print(f"[Main] Image  — Generated   : {image_ok}  / {len(image_results)}  file(s)")


def main() -> None:
    """Application entry point."""
    global PIPELINE_MODE
    parser = argparse.ArgumentParser(description="Run the full audio-to-image pipeline")
    parser.add_argument("--mode", choices=("testing", "evaluation"), default=PIPELINE_MODE,
                        help="testing: input_audio_files/ (default); "
                             "evaluation: the evaluation dataset")
    PIPELINE_MODE = parser.parse_args().mode

    print("[Main] Initialising project ...")
    setup_directories()

    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\n[Main] Interrupted by user. Exiting.")
        sys.exit(0)
    except Exception as e:
        print(f"[Main] Unhandled error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()