"""
prompt_generation_module.py
---------------------------
LLM-based prompt construction.

Each fused JSON record (from fusion_module) is passed to Llama 3.1
8B-Instruct, run locally, to produce a single visual scene description for
a text-to-image diffusion model.

The model receives:
  - a fixed system prompt defining its role, content constraints and output
    format (SYSTEM_PROMPT below), and
  - the fused JSON record for one file, as the user message.

The model's response is saved as the image generation prompt without further
modification (only surrounding whitespace is trimmed).

Prompt length
-------------
SDXL's text encoders read at most 77 tokens; anything beyond is ignored.
The system prompt therefore limits the output to PROMPT_WORD_LIMIT words and
asks for the most important content first. Each prompt's length is measured
with SDXL's own CLIP tokenizer and recorded (fits_clip_limit), but the prompt
itself is never cut or altered.

Decoding is greedy (no sampling), so the same input always gives the same
prompt, keeping the pipeline reproducible.

Two run modes
-------------
  testing     Reads fused_outputs/ and writes to generated_prompts/. Default.
  evaluation  Reads fused_outputs/evaluation/ and writes to
              generated_prompts/evaluation/. No metrics are computed at this
              stage; prompts are assessed through the image generation stage.

Requirements
------------
  pip install transformers accelerate bitsandbytes

  Llama 3.1 is a gated model: accept the licence on its Hugging Face page,
  then run `hf auth login` once on this machine.

Usage
-----
  python prompt_generation_module.py                    # testing mode
  python prompt_generation_module.py --mode evaluation
"""

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ── Run modes ──────────────────────────────────────────────────────────────────
MODE_TESTING    = "testing"
MODE_EVALUATION = "evaluation"
VALID_MODES     = (MODE_TESTING, MODE_EVALUATION)

# ── Directory paths ────────────────────────────────────────────────────────────
FUSED_INPUT_DIR    = Path("fused_outputs")        # from fusion_module
PROMPTS_OUTPUT_DIR = Path("generated_prompts")
EVAL_SUBDIR        = "evaluation"

# ── Model configuration ────────────────────────────────────────────────────────
LLM_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

# 8B parameters need ~16 GB of GPU memory in 16-bit precision. On smaller GPUs
# (e.g. 8 GB) load in 4-bit NF4 quantization instead (~6 GB, needs bitsandbytes).
LOAD_IN_4BIT = True

# ── Prompt length ──────────────────────────────────────────────────────────────
# SDXL's CLIP text encoders read at most 77 tokens (75 of actual text, plus a
# start and end marker). About 50 English words fits safely.
PROMPT_WORD_LIMIT = 50
CLIP_TOKENIZER    = "openai/clip-vit-large-patch14"   # same tokenizer SDXL uses
CLIP_TOKEN_LIMIT  = 77

# ── Generation settings ────────────────────────────────────────────────────────
# Safety cap only; the word limit in the system prompt does the real limiting.
# Kept above the target so an overlong answer isn't cut off mid-sentence.
MAX_NEW_TOKENS = 120
DO_SAMPLE      = False   # greedy decoding → deterministic, reproducible output
SEED           = 42

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are given a structured JSON record describing the content of an audio "
    "clip, extracted from three separate sources: transcribed speech, detected "
    "sound events, and music genre information. Your task is to write a single, "
    "vivid, visually descriptive prompt suitable for a text-to-image diffusion "
    "model, that captures the scene implied by this audio.\n\n"
    "Rules:\n"
    "(1) Only describe elements supported by the JSON input. Do not invent "
    "people, objects, or settings that are not implied by the data.\n"
    "(2) Describe sound-derived elements visually, not acoustically, for "
    "example, describe a detected dog bark as a dog, not as \"the sound of a "
    "dog.\"\n"
    "(3) If the music field indicates no music was detected, do not reference "
    "music, genre, or mood in the output.\n"
    "(4) If the JSON fields conflict or provide only partial information, "
    "prioritise the clearest and most concrete evidence available.\n"
    "(5) Return only the final image generation prompt, as a single paragraph "
    f"of no more than {PROMPT_WORD_LIMIT} words, with no explanation or "
    "additional text. Describe the main subject and setting first, followed "
    "by secondary details."
)


# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════
def load_llm(model_name: str = LLM_MODEL_NAME):
    """
    Load Llama 3.1 8B-Instruct and its tokenizer.

    On GPU: 4-bit NF4 if LOAD_IN_4BIT, otherwise 16-bit (bfloat16 where
    supported). On CPU: float32; works but is very slow and needs ~32 GB RAM.
    """
    # Release memory left over from earlier stages.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Prompt] Loading LLM '{model_name}' ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if torch.cuda.is_available():
        print(f"[Prompt] Using GPU: {torch.cuda.get_device_name(0)}")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        if LOAD_IN_4BIT:
            from transformers import BitsAndBytesConfig
            print("[Prompt] Loading in 4-bit (NF4) precision.")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                ),
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=dtype, device_map="auto"
            )
    else:
        print("[Prompt] Warning: no GPU found. Running on CPU will be very slow.")
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)

    model.eval()
    print("[Prompt] LLM loaded successfully.")
    return tokenizer, model


def load_clip_tokenizer():
    """Load the CLIP tokenizer SDXL uses, to measure prompt length (tiny download)."""
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained(CLIP_TOKENIZER)


# ══════════════════════════════════════════════════════════════════════════════
# Prompt generation
# ══════════════════════════════════════════════════════════════════════════════
def build_messages(fused_record: dict) -> list[dict]:
    """System prompt + the fused JSON record as the user message."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": json.dumps(fused_record, indent=2,
                                                 ensure_ascii=False)},
    ]


@torch.no_grad()
def generate_prompt(tokenizer, model, fused_record: dict) -> str:
    """Run the LLM on one fused record and return its response."""
    inputs = tokenizer.apply_chat_template(
        build_messages(fused_record),
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        temperature=None,   # unset the model's default sampling settings,
        top_p=None,         # which don't apply to greedy decoding
        pad_token_id=tokenizer.eos_token_id,
    )

    # Keep only the newly generated tokens, not the input.
    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def measure_prompt(clip_tokenizer, prompt: str) -> dict:
    """Word count and CLIP token count of a prompt (measurement only)."""
    n_tokens = len(clip_tokenizer(prompt)["input_ids"])   # includes start/end markers
    return {
        "word_count":      len(prompt.split()),
        "clip_tokens":     n_tokens,
        "fits_clip_limit": n_tokens <= CLIP_TOKEN_LIMIT,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Input / output
# ══════════════════════════════════════════════════════════════════════════════
def load_fused_records(input_dir: Path) -> list[dict]:
    """Load every fused record (JSON files with a 'source_file' field)."""
    if not input_dir.exists():
        print(f"[Prompt] Warning: '{input_dir}' not found.")
        return []

    records = []
    for json_path in sorted(input_dir.glob("*.json")):
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[Prompt] Skipping unreadable file '{json_path}': {e}")
            continue
        if isinstance(data, dict) and "source_file" in data:
            records.append(data)

    if not records:
        print(f"[Prompt] No fused records found in '{input_dir}'.")
    else:
        print(f"[Prompt] Found {len(records)} fused record(s).")
    return records


def save_prompt(prompt: str, source_file: str, output_dir: Path,
                length: dict) -> Path:
    """Save a generated prompt to <output_dir>/<stem>.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / (Path(source_file).stem + ".json")

    payload = {
        "source_file": source_file,
        "model":       LLM_MODEL_NAME,
        "generation": {
            "max_new_tokens":    MAX_NEW_TOKENS,
            "do_sample":         DO_SAMPLE,
            "load_in_4bit":      LOAD_IN_4BIT,
            "prompt_word_limit": PROMPT_WORD_LIMIT,
        },
        "prompt": prompt,
        **length,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"[Prompt] Prompt saved: {json_path}")
    return json_path


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline entry
# ══════════════════════════════════════════════════════════════════════════════
def run_prompt_generation_pipeline(mode: str = MODE_TESTING,
                                   overwrite: bool = False) -> dict[str, str]:
    """
    Generate one image prompt per fused record.

    Prompts that already exist are skipped, so an interrupted run can be
    resumed (decoding is greedy, so regenerating would give the same prompt).

    Args:
        mode:      "testing" (default) or "evaluation".
        overwrite: regenerate prompts that already exist.

    Returns:
        Dictionary mapping source audio filename → generated prompt
        ("" on error).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown prompt mode '{mode}'. Choose from {VALID_MODES}.")

    print(f"[Prompt] Mode: {mode}")
    if mode == MODE_EVALUATION:
        input_dir  = FUSED_INPUT_DIR / EVAL_SUBDIR
        output_dir = PROMPTS_OUTPUT_DIR / EVAL_SUBDIR
    else:
        input_dir, output_dir = FUSED_INPUT_DIR, PROMPTS_OUTPUT_DIR

    results: dict[str, str] = {}
    records = load_fused_records(input_dir)
    if not records:
        return results

    # Resume: skip records whose prompt file already exists.
    todo = []
    for record in records:
        existing = output_dir / (Path(record["source_file"]).stem + ".json")
        if not overwrite and existing.exists():
            try:
                with open(existing, encoding="utf-8") as f:
                    results[record["source_file"]] = json.load(f).get("prompt", "")
                continue
            except Exception:
                pass
        todo.append(record)
    if len(todo) < len(records):
        print(f"[Prompt] {len(records) - len(todo)} prompt(s) already exist and are "
              f"skipped; {len(todo)} to generate.")
    if not todo:
        return results

    torch.manual_seed(SEED)
    tokenizer, model = load_llm()
    clip_tokenizer = load_clip_tokenizer()
    over_limit = 0

    for record in todo:
        source_file = record["source_file"]
        print(f"[Prompt] Generating prompt for: {source_file}")
        try:
            prompt = generate_prompt(tokenizer, model, record)
            length = measure_prompt(clip_tokenizer, prompt)
            save_prompt(prompt, source_file, output_dir, length)
            results[source_file] = prompt

            print(f"[Prompt]   → {prompt}")
            print(f"[Prompt]   {length['word_count']} words, "
                  f"{length['clip_tokens']} CLIP tokens")
            if not length["fits_clip_limit"]:
                over_limit += 1
                print(f"[Prompt]   Warning: exceeds SDXL's {CLIP_TOKEN_LIMIT}-token "
                      "limit; the end of this prompt will be ignored by SDXL.")
        except Exception as e:
            print(f"[Prompt] Error processing '{source_file}': {e}")
            results[source_file] = ""

    print(f"\n[Prompt] Prompt generation complete. Processed {len(results)} file(s); "
          f"{over_limit} exceeded the CLIP token limit.")
    return results


# ── Standalone entry point ─────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Llama 3.1 8B-Instruct prompt generation")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: use fused_outputs/ (default); "
                             "evaluation: use fused_outputs/evaluation/")
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate prompts that already exist")
    args = parser.parse_args()
    run_prompt_generation_pipeline(args.mode, args.overwrite)