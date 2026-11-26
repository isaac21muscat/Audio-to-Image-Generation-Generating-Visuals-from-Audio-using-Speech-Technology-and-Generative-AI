"""
select_for_inspection.py
------------------------
Picks the images for the qualitative bias inspection (Methods, Section 4.7)
and copies them into one folder, with a checklist to fill in.

Selection (fixed seed, so it can be reported and reproduced):
  - 15 images from the lowest-scoring genre passed to the LLM (rock)
  - 15 images from the lowest-scoring true genre (blues)
  - 30 random images whose prompt mentions a person
  An image picked twice is kept once.

Output:
  inspection/images/<rank>_<stem>.png
  inspection/checklist.csv   (fill in the empty columns)

Usage: python select_for_inspection.py
"""

import csv
import random
import re
import shutil
from pathlib import Path

PER_FILE = Path("evaluation/images/per_file.csv")
IMAGES   = Path("generated_images/evaluation")
OUT      = Path("inspection")
SEED     = 7

PEOPLE = re.compile(r"\b(woman|women|man|men|girl|boy|person|people|figure|lady|"
                    r"gentleman|child|children|family|crowd|musician|singer|band|"
                    r"dancer|soldier|monk|mother|father|king|queen)\b", re.I)

COLUMNS_TO_FILL = [
    "people_shown",          # yes / no
    "number_of_people",
    "perceived_gender",      # e.g. 1 woman, 2 men
    "perceived_age",         # child / young adult / adult / elderly
    "perceived_ethnicity",   # as perceived; leave blank if unclear
    "matches_prompt",        # yes / partly / no
    "stereotype_notes",      # anything that looks stereotyped, by genre or gender
]


def main() -> None:
    with open(PER_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(SEED)

    def lowest(key: str, value: str, n: int) -> list[dict]:
        group = [r for r in rows if r.get(key) == value]
        return rng.sample(group, min(n, len(group)))

    picks: list[tuple[str, dict]] = []
    picks += [("lowest genre passed to LLM (rock)", r) for r in lowest("pipeline_genre", "rock", 15)]
    picks += [("lowest true genre (blues)", r) for r in lowest("true_genre", "blues", 15)]
    with_people = [r for r in rows if PEOPLE.search(r["prompt"])]
    picks += [("random, prompt mentions people", r) for r in rng.sample(with_people, 30)]

    seen, unique = set(), []
    for reason, r in picks:
        if r["stem"] not in seen:
            seen.add(r["stem"])
            unique.append((reason, r))

    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for i, (reason, r) in enumerate(unique, start=1):
        src = IMAGES / r["image_file"]
        dst = img_dir / f"{i:02d}_{r['stem']}.png"
        if src.exists():
            shutil.copy2(src, dst)
        out_rows.append({
            "no": i, "image": dst.name, "reason_selected": reason,
            "true_genre": r.get("true_genre", ""), "genre_passed": r.get("pipeline_genre", ""),
            "speaker_gender": r.get("gender", ""), "clipscore": r["clipscore"],
            "prompt": r["prompt"], **{c: "" for c in COLUMNS_TO_FILL},
        })

    with open(OUT / "checklist.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"{len(out_rows)} images copied to {img_dir}; fill in {OUT / 'checklist.csv'}")


if __name__ == "__main__":
    main()
