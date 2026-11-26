"""
prompt_generation_module.py
---------------------------
LLM-based prompt construction.

Stage 5 of the pipeline (see main.py). Reads the fused records written by
the fusion stage and writes one image prompt per audio file, which the image
generation stage passes to SDXL.

What the LLM sees
-----------------
The fused record (from fusion_module) keeps every branch output unchanged,
for traceability. The LLM is NOT given that record as it is. It is given a
reduced view built by build_llm_input(), containing only the evidence about
the audio:

  speech        the transcription, or null if the branch produced none
  sound_events  the detected sound event labels, most confident first
                (scores, thresholds and model names are left out)
  music         {"music": "none"}                          no_music
                {"music": "present", "genre": "unknown"}   uncertain
                {"music": "present", "genre": "<genre>"}   genre accepted

Two reasons. (1) Bookkeeping fields (model names, thresholds, top_k) are not
evidence about the scene and can only distract the model. (2) For a genre
rejected as "uncertain", the fused record still carries the classifier's top
guess and full score distribution; given those, the LLM named the rejected
genre in about a quarter of such prompts, undoing the reject option. In the
reduced view a rejected genre is simply unknown. The reduced view is saved
with each prompt (llm_input), so what the LLM saw is always on record.

The model receives a fixed system prompt (SYSTEM_PROMPT) and the reduced
view as the user message. Its response is saved as the image prompt without
further modification (only surrounding whitespace is trimmed).

Prompt length
-------------
SDXL's text encoders read at most 77 tokens; anything beyond is ignored.
The system prompt therefore limits the output to PROMPT_WORD_LIMIT words and
asks for the most important content first. Each prompt's length is measured
with SDXL's own CLIP tokenizer and recorded (fits_clip_limit), but the prompt
itself is never cut or altered.

Decoding is greedy (no sampling), so the same input always gives the same
prompt, keeping the pipeline reproducible.

The LLM has no access to the audio and no measure of how reliable each
branch's output is, so it treats every transcription, sound event and genre
it is given as fact.

Run modes
---------
  testing     Reads fused_outputs/ and writes to generated_prompts/. Default.
  evaluation  Reads fused_outputs/evaluation/ and writes to
              generated_prompts/evaluation/. No metrics are
              computed here; see evaluation.py.

Requirements
------------
  pip install transformers accelerate bitsandbytes

  Llama 3.1 is a gated model: accept the licence on its Hugging Face page,
  then run `hf auth login` once on this machine.

Usage
-----
  python prompt_generation_module.py                    # testing mode
  python prompt_generation_module.py --mode evaluation --overwrite

  --overwrite is needed to regenerate prompts that already exist (e.g. after
  changing the system prompt or the reduced view).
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
FUSED_INPUT_DIR    = Path("fused_outputs")        # from fusion_module
PROMPTS_OUTPUT_DIR = Path("generated_prompts")    # read by image_generation_module
EVAL_SUBDIR        = "evaluation"                 # subfolder used in evaluation mode


def prompt_dir(mode: str) -> Path:
    """Output folder for a run mode."""
    return PROMPTS_OUTPUT_DIR / EVAL_SUBDIR if mode == MODE_EVALUATION else PROMPTS_OUTPUT_DIR


# ── Model configuration ────────────────────────────────────────────────────────
# Open-weight, instruction-tuned model, run locally (no API, no usage cost).
LLM_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

# 8B parameters need ~16 GB of GPU memory in 16-bit precision. On smaller GPUs
# (e.g. 8 GB) load in 4-bit NF4 quantization instead (~6 GB, needs bitsandbytes).
# NF4 ("4-bit NormalFloat") is a 4-bit format designed for the roughly normal
# distribution of neural network weights, at a small cost in output quality.
LOAD_IN_4BIT = True

# ── Prompt length ──────────────────────────────────────────────────────────────
# SDXL's CLIP text encoders read at most 77 tokens (75 of actual text, plus a
# start and end marker). About 50 English words fits safely.
PROMPT_WORD_LIMIT = 50
CLIP_TOKENIZER    = "openai/clip-vit-large-patch14"   # same tokenizer SDXL uses
CLIP_TOKEN_LIMIT  = 77   # including the start and end markers

# ── Generation settings ────────────────────────────────────────────────────────
# Safety cap only; the word limit in the system prompt does the real limiting.
# Kept above the target so an overlong answer isn't cut off mid-sentence.
# Counted in Llama tokens, which are not the same as CLIP tokens.
MAX_NEW_TOKENS = 120
DO_SAMPLE      = False   # greedy decoding → deterministic, reproducible output
SEED           = 42      # unused by greedy decoding; a safeguard if sampling is enabled

# ── System prompt ──────────────────────────────────────────────────────────────
# Fixed instructions sent before every record (Section 4.4.1 of the
# dissertation). It defines the model's role, constrains the content to what
# the input supports (rules 1-4) and fixes the output format and length
# (rule 5), so the response can be passed to SDXL without any parsing.
# Rules 2 and 3 refer to the fields of the reduced view (build_llm_input()).
SYSTEM_PROMPT = (
    "You are given a structured JSON record describing the content of an audio "
    "clip, extracted from three separate sources: transcribed speech, detected "
    "sound events, and music information. Your task is to write a single, "
    "vivid, visually descriptive prompt suitable for a text-to-image diffusion "
    "model, that captures the scene implied by this audio.\n\n"
    "Rules:\n"
    "(1) Only describe elements supported by the JSON input. Do not invent "
    "people, objects, or settings that are not implied by the data.\n"
    "(2) Describe sound-derived elements visually, not acoustically: describe "
    "the visible source of a sound, for example a detected dog bark as a dog. "
    "Do not use words such as \"sound\", \"noise\", \"heard\", \"echo\" or "
    "\"audible\".\n"
    "(3) If \"music\" is \"none\", do not reference music, genre, or mood in "
    "the output. If the genre is \"unknown\", you may show that music is "
    "playing, but do not name or imply a genre.\n"
    "(4) If the JSON fields conflict or provide only partial information, "
    "prioritise the clearest and most concrete evidence available.\n"
    "(5) Return only the final image generation prompt, as a single paragraph "
    f"of no more than {PROMPT_WORD_LIMIT} words, with no explanation or "
    "additional text. Describe the main subject and setting first, followed "
    "by secondary details."
)


# ══════════════════════════════════════════════════════════════════════════════
# What the LLM sees: the reduced view of a record
# ══════════════════════════════════════════════════════════════════════════════
def _speech_text(fused: dict) -> str | None:
    """Transcription from a fused record, or None if the branch gave none."""
    speech = fused.get("speech")
    if not isinstance(speech, dict):
        return None
    text = (speech.get("transcription") or "").strip()
    return text or None


def _event_labels(fused: dict) -> list[str] | None:
    """
    Sound event labels from a fused record, most confident first, or None if
    the branch produced no output. An empty list means it ran and found none.
    """
    events = fused.get("sound_events")
    if not isinstance(events, dict):
        return None
    if events.get("detections") is not None:
        dets = sorted(events["detections"], key=lambda d: d.get("score", 0), reverse=True)
        return [d["label"] for d in dets]
    return list(events.get("keywords") or [])


def _music_view(status: str | None, genre: str | None) -> dict | None:
    """The music field of the reduced view (see the module docstring)."""
    if status is None:
        return None
    if status == "no_music":
        return {"music": "none"}
    if status == "genre" and genre:
        return {"music": "present", "genre": display_genre(genre)}
    return {"music": "present", "genre": "unknown"}   # uncertain


def display_genre(genre: str) -> str:
    """Readable genre name ("hiphop" → "hip-hop")."""
    return "hip-hop" if genre == "hiphop" else genre


def build_llm_input(fused: dict) -> dict:
    """
    Reduced view of a fused record: only the evidence about the audio.

    The rejected top guess of an "uncertain" genre, every score and every
    model or threshold field are deliberately left out.
    """
    music = fused.get("music")
    music_view = None
    if isinstance(music, dict):
        status = music.get("status")
        # Only an accepted genre is ever read; raw_top_genre and all_scores
        # are never passed on.
        music_view = _music_view(status, music.get("top_genre") if status == "genre" else None)
    return {
        "speech":       _speech_text(fused),
        "sound_events": _event_labels(fused),
        "music":        music_view,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════
def load_llm(model_name: str = LLM_MODEL_NAME):
    """
    Load Llama 3.1 8B-Instruct and its tokenizer.

    On GPU: 4-bit NF4 if LOAD_IN_4BIT, otherwise 16-bit (bfloat16 where
    supported). On CPU: float32; works but is very slow and needs ~32 GB RAM.

    Llama 3.1 is a gated model: the first call downloads it from Hugging Face
    and fails unless its licence has been accepted and `hf auth login` run.

    Returns:
        (tokenizer, model)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Release memory left over from earlier stages.
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[Prompt] Loading LLM '{model_name}' ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if torch.cuda.is_available():
        print(f"[Prompt] Using GPU: {torch.cuda.get_device_name(0)}")
        # Precision used for the computations themselves. bfloat16 has the same
        # range as float32 and is less prone to overflow; older GPUs lack it.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        if LOAD_IN_4BIT:
            from transformers import BitsAndBytesConfig
            print("[Prompt] Loading in 4-bit (NF4) precision.")
            # Weights are stored in 4-bit NF4 and converted to `dtype` on the
            # fly for each computation. device_map="auto" places the layers on
            # the GPU, spilling to the CPU only if they do not fit.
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

    model.eval()   # inference mode (e.g. disables dropout)
    print("[Prompt] LLM loaded successfully.")
    return tokenizer, model


def load_clip_tokenizer():
    """
    Load the CLIP tokenizer SDXL uses, to measure prompt length (tiny download).

    Only the tokenizer is loaded, not the CLIP model, so this needs no GPU.
    """
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained(CLIP_TOKENIZER)


# ══════════════════════════════════════════════════════════════════════════════
# Prompt generation
# ══════════════════════════════════════════════════════════════════════════════
def build_messages(llm_input: dict) -> list[dict]:
    """
    System prompt + the reduced view as the user message.

    The view is passed as indented JSON text; the field names (speech,
    sound_events, music) tell the model which stream each value comes from.
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": json.dumps(llm_input, indent=2,
                                                 ensure_ascii=False)},
    ]


@torch.no_grad()   # no gradients needed for inference: saves memory and time
def generate_prompt(tokenizer, model, llm_input: dict) -> str:
    """
    Run the LLM on one reduced view and return its response.

    Args:
        tokenizer, model: Output of load_llm().
        llm_input:        Output of build_llm_input().

    Returns:
        The model's response with surrounding whitespace removed.
    """
    # Format the messages with Llama 3.1's chat template (its special role and
    # turn markers) and tokenise them. add_generation_prompt=True appends the
    # marker that starts the assistant's reply, so the model answers rather
    # than continuing the user message.
    inputs = tokenizer.apply_chat_template(
        build_messages(llm_input),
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
        # Llama has no padding token; reuse the end-of-sequence token to
        # avoid a warning (only one sequence is generated, so nothing is padded).
        pad_token_id=tokenizer.eos_token_id,
    )

    # generate() returns the input followed by the reply; keep only the reply.
    # skip_special_tokens drops markers such as the end-of-turn token.
    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def measure_prompt(clip_tokenizer, prompt: str) -> dict:
    """
    Word count and CLIP token count of a prompt (measurement only).

    The prompt is not changed: a prompt over the limit is recorded as such
    and passed to SDXL in full, which then ignores the tokens beyond 77.

    Returns:
        {"word_count", "clip_tokens", "fits_clip_limit"}
    """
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
    """
    Load every fused record (JSON files with a 'source_file' field).

    Files are read in sorted order, so records are always processed in the
    same order. Unreadable files are reported and skipped.

    Returns:
        List of fused records.
    """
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
                length: dict, llm_input: dict) -> Path:
    """
    Save a generated prompt to <output_dir>/<stem>.json.

    The generation settings and the exact input the prompt was built from
    (llm_input) are stored with each prompt, so every
    file records how it was produced.

    Returns:
        Path of the saved JSON file.
    """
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
        "llm_input": llm_input,
        "prompt":    prompt,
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
        mode:       "testing" (default) or "evaluation".
        overwrite:  regenerate prompts that already exist.

    Returns:
        Dictionary mapping source audio filename → generated prompt
        ("" on error).
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown prompt mode '{mode}'. Choose from {VALID_MODES}.")

    print(f"[Prompt] Mode: {mode}")
    input_dir = FUSED_INPUT_DIR / EVAL_SUBDIR if mode == MODE_EVALUATION else FUSED_INPUT_DIR
    output_dir = prompt_dir(mode)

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
                pass   # unreadable existing file: generate the prompt again
        todo.append(record)
    if len(todo) < len(records):
        print(f"[Prompt] {len(records) - len(todo)} prompt(s) already exist and are "
              f"skipped; {len(todo)} to generate. Use --overwrite to regenerate them.")
    if not todo:
        return results   # nothing left to generate: skip loading the model

    torch.manual_seed(SEED)
    tokenizer, model = load_llm()
    clip_tokenizer = load_clip_tokenizer()
    over_limit = 0   # prompts longer than SDXL's 77-token limit

    # An error on one record is reported and recorded as an empty prompt
    # (which the image stage skips), and the others are still processed.
    for record in todo:
        source_file = record["source_file"]
        print(f"[Prompt] Generating prompt for: {source_file}")
        try:
            view = build_llm_input(record)
            prompt = generate_prompt(tokenizer, model, view)

            length = measure_prompt(clip_tokenizer, prompt)
            save_prompt(prompt, source_file, output_dir, length, view)
            results[source_file] = prompt

            print(f"[Prompt]   -> {prompt}")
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
# Runs only when the file is executed directly, not when main.py imports it.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Llama 3.1 8B-Instruct prompt generation")
    parser.add_argument("--mode", choices=VALID_MODES, default=MODE_TESTING,
                        help="testing: use fused_outputs/ (default); "
                             "evaluation: use fused_outputs/evaluation/")
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate prompts that already exist")
    args = parser.parse_args()
    run_prompt_generation_pipeline(args.mode, args.overwrite)
