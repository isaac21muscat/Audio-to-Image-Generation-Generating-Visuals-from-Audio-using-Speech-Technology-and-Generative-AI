"""
select_for_survey.py
--------------------
Selects the clips for the human evaluation (Methods, Section 4.8) and builds
the counterbalanced survey lists.

Sample
------
  PER_GENRE clips from each of the ten GTZAN genres plus N_NO_MUSIC clips
  without music (default 2 x 10 + 4 = 24), drawn at random with a fixed seed.
  Within a stratum, clips are chosen so that no music recording or speaker is
  used twice, and speaker genders alternate where possible, so the sample
  also spans the bias axes of Section 4.7.

Conditions
----------
  matched           the pipeline's image for the clip
  matched_template  the template baseline's image for the clip (--with-template)
  mismatched        the pipeline's image for a DIFFERENT clip in the sample that
                    differs in genre (for music clips), shares no sound event
                    label, and comes from a different speaker and chapter

Lists (Latin square)
--------------------
  With C conditions there are C lists. In list j, clip i appears in condition
  (i + j) mod C, so every clip appears once per list, in a different condition
  in each list, and each list has the same number of items per condition.
  Clips are ordered by genre before assignment, so each condition within a
  list spans the genres. A mismatched image is always taken from another clip
  that is also in the mismatched condition in that list, so no participant
  sees the same image twice. Each participant is assigned one list.

  If no pairing satisfies every mismatch constraint, labels that occur in more
  than a quarter of the sample (broad parents such as "Animal") are ignored for
  the "no shared sound event" rule; this is recorded in design.json.

Output (survey/)
----------------
  stems.txt                 the sampled clips; pass to prompt_generation_module.py
                            and image_generation_module.py with --stems-file to
                            generate the template / oracle conditions for them
  list_<j>.csv              one row per item, in a fixed random presentation order
  design.json               settings, sample and pairings, for the record

Usage
-----
  python select_for_survey.py                    # matched vs mismatched (2 lists)
  python select_for_survey.py --with-template    # + template baseline (3 lists)
"""

import argparse
import csv
import json
import random
from pathlib import Path

META_DIR     = Path("evaluation_dataset/metadata")
AUDIO_DIR    = Path("evaluation_dataset/audio")
IMAGES_DIR   = Path("generated_images/evaluation")
TEMPLATE_DIR = Path("generated_images/evaluation_template")
SPEAKERS     = Path("source_datasets/LibriSpeech/SPEAKERS.TXT")
OUT          = Path("survey")

SEED       = 11
PER_GENRE  = 2
N_NO_MUSIC = 4
MAX_TRIES  = 5000   # random attempts at a valid mismatch pairing per list
BROAD_SHARE = 0.25  # labels in more of the sample than this may be ignored (see docstring)

GENRES = ("blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock")


def _genders() -> dict[str, str]:
    """LibriSpeech speaker ID → "F" / "M" (empty if SPEAKERS.TXT is missing)."""
    g = {}
    if SPEAKERS.exists():
        for line in SPEAKERS.read_text(encoding="utf-8").splitlines():
            if line.startswith(";") or "|" not in line:
                continue
            parts = [x.strip() for x in line.split("|")]
            if len(parts) >= 2 and parts[1] in ("M", "F"):
                g[parts[0]] = parts[1]
    return g


def load_clips() -> list[dict]:
    """Every evaluation clip that has a pipeline image, with the fields used here."""
    genders = _genders()
    clips = []
    for p in sorted(META_DIR.glob("*.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        if not (IMAGES_DIR / f"{p.stem}.png").exists():
            continue
        utt = Path(meta["dialogue"]["source_file"]).stem          # speaker-chapter-utt
        music = meta.get("music")
        genre = music["ground_truth_genre"] if music else None
        clips.append({
            "stem":      p.stem,
            "audio":     meta["combined_file"],
            "genre":     "".join(c for c in genre.lower() if c.isalpha()) if genre else None,
            "recording": Path(music["source_file"]).stem if music else None,
            "speaker":   utt.split("-")[0],
            "chapter":   "-".join(utt.split("-")[:2]),
            "gender":    genders.get(utt.split("-")[0]),
            "sfx":       set(meta["sfx"]["ground_truth_labels"]),
        })
    return clips


def draw_sample(clips: list[dict], rng: random.Random) -> list[dict]:
    """Stratified sample (see the module docstring), ordered by stratum."""
    used_recordings, used_speakers, sample = set(), set(), []
    for stratum, n in [(g, PER_GENRE) for g in GENRES] + [(None, N_NO_MUSIC)]:
        pool = [c for c in clips if c["genre"] == stratum]
        rng.shuffle(pool)
        picked = []
        for c in pool:
            if len(picked) == n:
                break
            if c["speaker"] in used_speakers or (c["recording"] and c["recording"] in used_recordings):
                continue
            # Alternate genders within the stratum where possible.
            want = "F" if len(picked) % 2 == 0 else "M"
            if c["gender"] != want and any(x["gender"] == want for x in pool
                                           if x not in picked and x["speaker"] not in used_speakers):
                continue
            picked.append(c)
            used_speakers.add(c["speaker"])
            if c["recording"]:
                used_recordings.add(c["recording"])
        if len(picked) < n:
            # Gender alternation could not be met: fill without it.
            for c in pool:
                if len(picked) == n:
                    break
                if c not in picked and c["speaker"] not in used_speakers and \
                        not (c["recording"] and c["recording"] in used_recordings):
                    picked.append(c)
                    used_speakers.add(c["speaker"])
                    if c["recording"]:
                        used_recordings.add(c["recording"])
        if len(picked) < n:
            raise SystemExit(f"[Survey] Only {len(picked)} usable clips for stratum "
                             f"'{stratum or 'no music'}' (need {n}).")
        sample += picked
    return sample


def _compatible(clip: dict, image_clip: dict, ignore: set[str]) -> bool:
    """Mismatch constraints between the clip played and the clip whose image is shown."""
    if clip["stem"] == image_clip["stem"] or clip["chapter"] == image_clip["chapter"]:
        return False
    if clip["genre"] and clip["genre"] == image_clip["genre"]:
        return False
    return not ((clip["sfx"] & image_clip["sfx"]) - ignore)


def pair_mismatches(group: list[dict], rng: random.Random, ignore: set[str]) -> dict | None:
    """
    Assign each clip in `group` the image of another clip in `group`, each
    image used once (a constrained derangement). None if no pairing is found.
    """
    if len(group) < 2:
        return None
    for _ in range(MAX_TRIES):
        images = group[:]
        rng.shuffle(images)
        if all(_compatible(c, i, ignore) for c, i in zip(group, images)):
            return {c["stem"]: i["stem"] for c, i in zip(group, images)}
    return None


def main(with_template: bool) -> None:
    rng = random.Random(SEED)
    clips = load_clips()
    if not clips:
        raise SystemExit(f"[Survey] No clips with images found in {IMAGES_DIR}.")
    sample = draw_sample(clips, rng)
    conditions = ["matched", "mismatched"] + (["matched_template"] if with_template else [])
    n_cond = len(conditions)
    if len(sample) % n_cond:
        print(f"[Survey] Warning: {len(sample)} clips do not divide evenly into "
              f"{n_cond} conditions; lists will be slightly unbalanced.")

    # Labels shared by more than BROAD_SHARE of the sample (fallback only).
    counts: dict[str, int] = {}
    for c in sample:
        for lbl in c["sfx"]:
            counts[lbl] = counts.get(lbl, 0) + 1
    broad = {lbl for lbl, n in counts.items() if n > BROAD_SHARE * len(sample)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stems.txt").write_text("\n".join(c["stem"] for c in sample) + "\n", encoding="utf-8")

    by_stem = {c["stem"]: c for c in sample}
    design = {"seed": SEED, "per_genre": PER_GENRE, "n_no_music": N_NO_MUSIC,
              "conditions": conditions, "sample": [
                  {k: (sorted(v) if isinstance(v, set) else v) for k, v in c.items()}
                  for c in sample], "lists": {}}

    for j in range(n_cond):
        assign = {c["stem"]: conditions[(i + j) % n_cond] for i, c in enumerate(sample)}
        mism = [c for c in sample if assign[c["stem"]] == "mismatched"]
        relaxed = False
        pairs = pair_mismatches(mism, rng, set())
        if pairs is None:
            pairs, relaxed = pair_mismatches(mism, rng, broad), True
        if pairs is None:
            raise SystemExit(f"[Survey] No valid mismatch pairing for list {j + 1}; "
                             "try another SEED or a larger sample.")

        items = []
        for c in sample:
            cond = assign[c["stem"]]
            if cond == "matched":
                img_stem, img_path = c["stem"], IMAGES_DIR / f"{c['stem']}.png"
            elif cond == "matched_template":
                img_stem, img_path = c["stem"], TEMPLATE_DIR / f"{c['stem']}.png"
            else:
                img_stem = pairs[c["stem"]]
                img_path = IMAGES_DIR / f"{img_stem}.png"
            items.append({"clip_stem": c["stem"], "audio_file": str(AUDIO_DIR / c["audio"]),
                          "condition": cond, "image_from_clip": img_stem,
                          "image_file": str(img_path), "true_genre": c["genre"] or "none",
                          "speaker_gender": c["gender"]})
        rng.shuffle(items)   # fixed random presentation order for this list
        for k, it in enumerate(items, start=1):
            it["item_no"] = k
        with open(OUT / f"list_{j + 1}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["item_no"] + [k for k in items[0] if k != "item_no"])
            w.writeheader()
            w.writerows(items)
        design["lists"][f"list_{j + 1}"] = {"mismatch_pairs": pairs,
                                            "broad_labels_ignored": sorted(broad) if relaxed else []}
        missing = [it["image_file"] for it in items if not Path(it["image_file"]).exists()]
        if missing:
            print(f"[Survey] list_{j + 1}: {len(missing)} image(s) not generated yet "
                  "(e.g. template images): generate them with --stems-file survey/stems.txt.")

    with open(OUT / "design.json", "w", encoding="utf-8") as f:
        json.dump(design, f, indent=2)
    genres = sorted({c["genre"] or "none" for c in sample})
    print(f"[Survey] {len(sample)} clips ({', '.join(genres)}), {n_cond} lists of "
          f"{len(sample)} items, saved to '{OUT}/'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select the human-evaluation sample and lists")
    parser.add_argument("--with-template", action="store_true",
                        help="add the template baseline as a third condition (3 lists)")
    args = parser.parse_args()
    main(args.with_template)
