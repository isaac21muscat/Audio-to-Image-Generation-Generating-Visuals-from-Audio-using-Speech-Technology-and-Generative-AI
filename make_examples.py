"""
make_examples.py
----------------
Builds the End-to-End Examples figure: selected evaluation clips traced
through every stage, with ground truth beside each branch's output.

Each row: generated image | ground truth vs pipeline output for speech,
sound events and music | prompt | CLIPScore.

Output: evaluation/images/pipeline_traces.png and .pdf
Usage:  python make_examples.py
"""

import csv
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import INK, INK_2, _save, _style

# (heading, combined-clip stem)
EXAMPLES = [
    ("Success", "174-50561-0007_406613_country.00052"),
    ("Partial success: wrong genre", "4992-41806-0002_24003_hiphop.00057"),
    ("Failure: speech hallucination propagated", "2300-131720-0017_337200_nomusic"),
    ("Failure: errors in every branch", "1919-142785-0005_344603_jazz.00064"),
]

META     = Path("evaluation_dataset/metadata")
ASR      = Path("transcriptions/evaluation")
ACM      = Path("sound_event_labels/evaluation")
GENRE    = Path("genre_labels/evaluation")
PROMPTS  = Path("generated_prompts/evaluation")
IMAGES   = Path("generated_images/evaluation")
CLIPCSV  = Path("evaluation/images/per_file.csv")
OUT      = Path("evaluation/images/pipeline_traces")


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def wrap(label: str, text: str, width: int = 78, limit: int = 260) -> str:
    text = textwrap.shorten(text or "-", limit, placeholder=" ...")
    return textwrap.fill(f"{label}: {text}", width, subsequent_indent="    ")


def main() -> None:
    _style()
    clip = {}
    if CLIPCSV.exists():
        with open(CLIPCSV, encoding="utf-8") as f:
            clip = {r["stem"]: float(r["clipscore"]) for r in csv.DictReader(f)}

    fig, axes = plt.subplots(len(EXAMPLES), 2, figsize=(11, 3.6 * len(EXAMPLES)),
                             gridspec_kw={"width_ratios": [1, 1.9]})
    for (heading, stem), (ax_img, ax_txt) in zip(EXAMPLES, axes):
        meta, asr = load(META / f"{stem}.json"), load(ASR / f"{stem}.json")
        acm, gen = load(ACM / f"{stem}.json"), load(GENRE / f"{stem}.json")
        prm = load(PROMPTS / f"{stem}.json")

        img = IMAGES / f"{stem}.png"
        if img.exists():
            ax_img.imshow(plt.imread(img))
        ax_img.axis("off")
        ax_txt.axis("off")

        music = meta.get("music") or {}
        true_music = music.get("ground_truth_genre", "no music")
        status = gen.get("status")
        if status == "genre":
            out_music = gen.get("top_genre")
        elif status == "uncertain":
            out_music = f"uncertain (top guess {gen.get('raw_top_genre')})"
        else:
            out_music = "no music"

        lines = [
            wrap("Reference speech", (meta.get("dialogue") or {}).get(
                "ground_truth_transcription", "").capitalize()),
            wrap(f"Transcribed (WER {asr.get('wer', float('nan')):.0%})",
                 asr.get("transcription", "")),
            wrap("Sound events, true", ", ".join((meta.get("sfx") or {}).get(
                "ground_truth_labels", [])).replace("_", " ")),
            wrap("Sound events, detected", ", ".join(acm.get("keywords", [])) or "none"),
            wrap("Music", f"true {true_music}; pipeline {out_music}"),
            wrap("Prompt", prm.get("prompt", ""), limit=400),
        ]
        score = clip.get(stem)
        title = f"{heading}" + (f"   (CLIPScore {score:.3f})" if score is not None else "")
        ax_txt.text(0, 1, title, transform=ax_txt.transAxes, va="top",
                    fontsize=10, fontweight="bold", color=INK)
        ax_txt.text(0, 0.9, "\n\n".join(lines), transform=ax_txt.transAxes,
                    va="top", fontsize=7.6, color=INK_2)

    _save(fig, OUT)
    print(f"Saved {OUT}.png and {OUT}.pdf")


if __name__ == "__main__":
    main()
