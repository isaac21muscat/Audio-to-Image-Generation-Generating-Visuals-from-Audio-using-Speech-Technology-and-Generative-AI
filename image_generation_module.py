"""
image_generation_module.py
--------------------------
Image generation with Stable Diffusion XL (SDXL base 1.0).

Each LLM-generated prompt (from prompt_generation_module) is passed to SDXL
unchanged as its text conditioning input, producing one image per input
audio file.

For traceability, each image is saved using the source audio file's name
stem, the same convention as every earlier stage:
    input_audio_files/example_audio.wav  →  generated_images/example_audio.png

A small sidecar file (example_audio.json) records the prompt and the
generation settings used, so every image can be reproduced exactly.

Reproducibility: a fixed seed is used for every image, so the same prompt
always produces the same image.

Memory: SDXL does not fit fully on an 8 GB GPU, so by default each part of
the model is moved onto the GPU only while it is in use (LOW_VRAM_MODE).

Two run modes
-------------
  testing     Reads generated_prompts/ and writes to generated_images/. Default.
  evaluation  Reads generated_prompts/evaluation/ and writes to
              generated_images/evaluation/. No metrics are computed here.

Requirements
------------
  pip install diffusers accelerate transformers safetensors

Usage
-----
  python image_generation_module.py                    # testing mode
  python image_generation_module.py --mode evaluation
"""

import argparse
import gc
import json
from pathlib import Path

import torch


# ── Run modes ──────────────────────────────────────────────────────────────────
MODE_TESTING    = "testing"
MODE_EVALUATION = "evaluation"
VALID_MODES     = (MODE_TESTING, MODE_EVALUATION)

# ── Directory paths ────────────────────────────────────────────────────────────
PROMPTS_INPUT_DIR  = Path("generated_prompts")   # from prompt_generation_module
IMAGES_OUTPUT_DIR  = Path("generated_images")
EVAL_SUBDIR        = "evaluation"
IMAGE_FORMAT       = "png"

# ── Model configuration ────────────────────────────────────────────────────────
SDXL_MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"

# Moves each part of SDXL onto the GPU only while it is in use. Needed on
# GPUs with less than ~12 GB; slightly slower. Set False on larger GPUs.
LOW_VRAM_MODE = True

# ── Generation settings ────────────────────────────────────────────────────────
IMAGE_WIDTH         = 1024    # SDXL's native resolution
IMAGE_HEIGHT        = 1024
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE      = 7.0     # how strongly the image follows the prompt
SEED                = 42      # fixed seed → same prompt gives the same image


# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════
def load_sdxl(model_name: str = SDXL_MODEL_NAME):
    """Load the SDXL base pipeline, configured for the available hardware."""
    from diffusers import StableDiffusionXLPipeline

    # Release memory left over from earlier stages (e.g. Llama).
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Image] Loading SDXL '{model_name}' ...")

    if torch.cuda.is_available():
        print(f"[Image] Using GPU: {torch.cuda.get_device_name(0)}")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )
        if LOW_VRAM_MODE:
            print("[Image] Low-VRAM mode: model parts moved to GPU only when used.")
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    else:
        print("[Image] Warning: no GPU found. Generation on CPU will be very slow.")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_name, torch_dtype=torch.float32, use_safetensors=True
        )

    # Decode the image in tiles to keep peak memory low.
    pipe.vae.enable_tiling()

    pipe.set_progress_bar_config(disable=False)
    print("[Image] SDXL loaded successfully.")
    return pipe


# ══════════════════════════════════════════════════════════════════════════════
# Generation
# ══════════════════════════════════════════════════════════════════════════════
def count_prompt_tokens(pipe, prompt: str) -> tuple[int, int]:
    """
    Number of tokens in the prompt, and the text encoders' limit (77).
    Anything beyond the limit is cut off by SDXL's text encoders.
    """
    n_tokens = len(pipe.tokenizer(prompt)["input_ids"])
    return n_tokens, pipe.tokenizer.model_max_length


def generate_image(pipe, prompt: str):
    """Generate one image from a prompt, using the fixed seed."""
    # A CPU generator gives the same result regardless of GPU/offload settings.
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    result = pipe(
        prompt=prompt,
        width=IMAGE_WIDTH,
        height=IMAGE_HEIGHT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    )
    return result.images[0]


# ══════════════════════════════════════════════════════════════════════════════
# Input / output
# ══════════════════════════════════════════════════════════════════════════════
def load_prompts(input_dir: Path) -> list[dict]:
    """Load every generated prompt file (JSON with 'source_file' and 'prompt')."""
    if not input_dir.exists():
        print(f"[Image] Warning: '{input_dir}' not found.")
        return []

    records = []
    for json_path in sorted(input_dir.glob("*.json")):
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[Image] Skipping unreadable file '{json_path}': {e}")
            continue
        if isinstance(data, dict) and "source_file" in data and "prompt" in data:
            records.append(data)

    if not records:
        print(f"[Image] No prompts found in '{input_dir}'.")
    else:
        print(f"[Image] Found {len(records)} prompt(s).")
    return records


def save_image(image, prompt: str, source_file: str, output_dir: Path,
               n_tokens: int, token_limit: int) -> Path:
    """
    Save the image as <stem>.png, plus a <stem>.json sidecar recording the
    prompt and settings used.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source_file).stem

    image_path = output_dir / f"{stem}.{IMAGE_FORMAT}"
    image.save(image_path)

    sidecar = {
        "source_file": source_file,
        "image_file":  image_path.name,
        "model":       SDXL_MODEL_NAME,
        "prompt":      prompt,
        "prompt_tokens":    n_tokens,
        "prompt_truncated": n_tokens > token_limit,
        "generation": {
            "width":               IMAGE_WIDTH,
            "height":              IMAGE_HEIGHT,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale":      GUIDANCE_SCALE,
            "seed":                SEED,
        },
    }
    with open(output_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)

    print(f"[Image] Image saved: {image_path}")
    return image_path


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline entry
# ══════════════════════════════════════════════════════════════════════════════
def run_image_generation_pipeline(mode: str = MODE_TESTING,
                                  overwrite: bool = False) -> dict[str, str]:
    """
    Generate one image per LLM prompt.

    Images that already exist (image and sidecar both present, generated from
    the same prompt) are skipped, so an interrupted run can be resumed.

    Args:
        mode:      "testing" (default) or "evaluation".
        overwrite: regenerate images that already exist.

    Returns:
        Dictionary mapping source audio filename → saved image path
        ("" on error or empty prompt).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown image mode '{mode}'. Choose from {VALID_MODES}.")

    print(f"[Image] Mode: {mode}")
    if mode == MODE_EVALUATION:
        input_dir  = PROMPTS_INPUT_DIR / EVAL_SUBDIR
        output_dir = IMAGES_OUTPUT_DIR / EVAL_SUBDIR
    else:
        input_dir, output_dir = PROMPTS_INPUT_DIR, IMAGES_OUTPUT_DIR

    results: dict[str, str] = {}
    records = load_prompts(input_dir)
    if not records:
        return results

    # Resume: skip images already generated from the same prompt.
    todo = []
    for record in records:
        stem = Path(record["source_file"]).stem
        image_path = output_dir / f"{stem}.{IMAGE_FORMAT}"
        sidecar_path = output_dir / f"{stem}.json"
        if not overwrite and image_path.exists() and sidecar_path.exists():
            try:
                with open(sidecar_path, encoding="utf-8") as f:
                    done_prompt = json.load(f).get("prompt")
            except Exception:
                done_prompt = None
            if done_prompt == record["prompt"]:
                results[record["source_file"]] = str(image_path)
                continue
        todo.append(record)

    if len(todo) < len(records):
        print(f"[Image] {len(records) - len(todo)} image(s) already exist and are "
              f"skipped; {len(todo)} to generate.")
    if not todo:
        return results

    pipe = load_sdxl()

    for k, record in enumerate(todo, start=1):
        source_file = record["source_file"]
        prompt = record["prompt"]

        if not prompt:
            print(f"[Image] Skipping '{source_file}': empty prompt.")
            results[source_file] = ""
            continue
        print(f"[Image] ({k}/{len(todo)})")

        print(f"[Image] Generating image for: {source_file}")
        try:
            n_tokens, limit = count_prompt_tokens(pipe, prompt)
            if n_tokens > limit:
                print(f"[Image]   Warning: prompt is {n_tokens} tokens; SDXL uses "
                      f"only the first {limit}. The rest is ignored.")

            image = generate_image(pipe, prompt)
            image_path = save_image(image, prompt, source_file, output_dir,
                                    n_tokens, limit)
            results[source_file] = str(image_path)
        except Exception as e:
            print(f"[Image] Error processing '{source_file}': {e}")
            results[source_file] = ""

    print(f"\n[Image] Image generation complete. Processed {len(results)} file(s).")
    return results


# ── Standalone entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SDXL image generation")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: use generated_prompts/ (default); "
                             "evaluation: use generated_prompts/evaluation/")
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate images that already exist")
    args = parser.parse_args()
    run_image_generation_pipeline(args.mode, args.overwrite)