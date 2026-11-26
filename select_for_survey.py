"""
select_for_survey.py
--------------------
Selects the clips for the human evaluation (Experiment 8) and builds the
survey list.

Design
------
  - N_CLIPS clips (24) are drawn at random from the evaluation clips that have
    a generated image. No stratification by genre, speaker gender or any
    other attribute is applied.
  - Half of them (12) are shown with their own image ("matched"), the other
    half (12) with an image generated from another clip ("mismatched").
    Which clips are matched is also decided at random.
  - The mismatched clips swap images among themselves (no clip keeps its own
    image), so every image in the survey appears exactly once.
  - All participants see the same single list, in one fixed random order.

Every random choice uses one random.Random(SEED), so the same evaluation
outputs and seed always give the same survey.

Output (survey/)
----------------
  survey_list.csv   one row per item, in presentation order
  design.json       settings, sample and mismatch pairs, for the record

Usage: python select_for_survey.py
"""

import csv
import json
import random
from pathlib import Path

META_DIR   = Path("evaluation_dataset/metadata")
AUDIO_DIR  = Path("evaluation_dataset/audio")
IMAGES_DIR = Path("generated_images/evaluation")
OUT        = Path("survey")

SEED      = 11
N_CLIPS   = 24
N_MATCHED = 12   # the remaining N_CLIPS - N_MATCHED are mismatched


def load_clips() -> list[dict]:
    """Every evaluation clip that has a generated image, in a fixed (sorted) order."""
    clips = []
    for p in sorted(META_DIR.glob("*.json")):
        if not (IMAGES_DIR / f"{p.stem}.png").exists():
            continue
        meta = json.loads(p.read_text(encoding="utf-8"))
        music = meta.get("music")
        clips.append({
            "stem":       p.stem,
            "audio":      meta["combined_file"],
            "true_genre": music["ground_truth_genre"] if music else "none",
        })
    return clips


def derangement(items: list[str], rng: random.Random) -> list[str]:
    """A random reordering of `items` in which no item stays in its place."""
    while True:
        shuffled = items[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(items, shuffled)):
            return shuffled


def main() -> None:
    rng = random.Random(SEED)
    clips = load_clips()
    if len(clips) < N_CLIPS:
        raise SystemExit(f"[Survey] Only {len(clips)} clips have images in "
                         f"'{IMAGES_DIR}' (need {N_CLIPS}).")

    sample = rng.sample(clips, N_CLIPS)          # random clips
    matched = sample[:N_MATCHED]                 # sample order is already random
    mismatched = sample[N_MATCHED:]

    stems = [c["stem"] for c in mismatched]
    pairs = dict(zip(stems, derangement(stems, rng)))   # clip → clip whose image is shown

    items = []
    for c in matched:
        items.append({**c, "condition": "matched", "image_from_clip": c["stem"]})
    for c in mismatched:
        items.append({**c, "condition": "mismatched", "image_from_clip": pairs[c["stem"]]})
    rng.shuffle(items)                           # one fixed presentation order

    rows = [{
        "item_no":         k,
        "condition":       it["condition"],
        "clip_stem":       it["stem"],
        "audio_file":      str(AUDIO_DIR / it["audio"]),
        "image_from_clip": it["image_from_clip"],
        "image_file":      str(IMAGES_DIR / f"{it['image_from_clip']}.png"),
        "true_genre":      it["true_genre"],
    } for k, it in enumerate(items, start=1)]

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "survey_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "design.json", "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "n_clips": N_CLIPS, "n_matched": N_MATCHED,
                   "n_mismatched": N_CLIPS - N_MATCHED,
                   "items": rows, "mismatch_pairs": pairs}, f, indent=2)

    print(f"[Survey] {N_CLIPS} clips ({N_MATCHED} matched, {N_CLIPS - N_MATCHED} "
          f"mismatched) saved to '{OUT}/survey_list.csv'.")


if __name__ == "__main__":
    main()
