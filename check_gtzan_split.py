"""
check_gtzan_split.py
--------------------
Sanity check for the GTZAN held-out split.

dataset_builder.py recreates the 90/10 split used to fine-tune
sanchit-gandhi/distilhubert-finetuned-gtzan (same seed and test size) and
takes the evaluation set's music only from the 10% held-out side. This
script checks that the recreated split really is the held-out one.

How: the genre classifier is run on the ~100 held-out GTZAN recordings on
their own (no dialogue, no sound effects, no mixing), and its top-1
accuracy is reported.
  - If these recordings were excluded from fine-tuning, accuracy should be
    close to the evaluation accuracy on the model card (the card's figure
    was measured on the same held-out side).
  - If the split did not match, some of these recordings would be training
    data, and accuracy would be far above the model card figure (close to
    the model's training accuracy).

Notes
-----
  - Accuracy here is plain top-1: the music-presence gate and the reject
    option are not applied, to match how the model card figure is measured.
  - Audio is resampled straight from GTZAN's native rate to 16 kHz. In the
    pipeline it first passes through the dataset's 32 kHz WAV files; the
    small resampling difference does not affect the check.
  - evaluation.py computes the same clean baseline (per recording) for the
    Evaluation chapter; this script is the stand-alone version, with a
    per-clip printout.

Usage
-----
  python check_gtzan_split.py
  python check_gtzan_split.py --genre-backend ast   # clean accuracy of the AST classifier
"""

import argparse

import librosa
import numpy as np

from dataset_builder import load_gtzan_heldout_pool
from genre_classification_module import (
    load_genre_model, classify_genre, normalise_genre, SAMPLE_RATE,
)


def main(backend: str | None = None) -> None:
    """Classify every held-out GTZAN recording and print overall and per-genre accuracy."""
    pool = load_gtzan_heldout_pool()   # decoded arrays at GTZAN's native rate
    classifier = load_genre_model(backend)
    if classifier.get("backend") != "distilhubert":
        # The split check only applies to the GTZAN-fine-tuned model; for the
        # AST backend this is simply its clean accuracy on the held-out clips.
        print("[Check] Note: genre backend is not DistilHuBERT-GTZAN; the result is a "
              "clean-accuracy figure, not a check of the fine-tuning split.")

    correct = 0
    per_genre: dict[str, list[int]] = {}   # genre → [correct, total]

    for i, clip in enumerate(pool, start=1):
        # Same preparation as the pipeline: mono float32 at 16 kHz.
        audio = np.asarray(clip["array"], dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        audio = librosa.resample(audio, orig_sr=clip["sr"], target_sr=SAMPLE_RATE)

        # Both labels are normalised (e.g. "hip-hop" → "hiphop") before comparing.
        true_genre = normalise_genre(clip["genre"])
        # classify_genre() returns genres sorted by probability, so the
        # first key is the top-1 prediction.
        predicted = next(iter(classify_genre(classifier, audio)))
        hit = predicted == true_genre

        correct += hit   # True counts as 1
        stats = per_genre.setdefault(true_genre, [0, 0])
        stats[0] += hit
        stats[1] += 1

        print(f"[{i:3d}/{len(pool)}] {clip['id']:<18} true={true_genre:<10} "
              f"predicted={predicted:<10} {'OK' if hit else '--'}")

    # Per-genre counts are small (about 6–15 recordings each), so treat
    # them as indicative only.
    print("\nPer-genre accuracy:")
    for genre, (c, n) in sorted(per_genre.items()):
        print(f"  {genre:<10} {c}/{n}")

    print(f"\nClean held-out accuracy: {correct}/{len(pool)} = {correct / len(pool):.3f}")
    print("Compare with the evaluation accuracy on the model card for "
          "sanchit-gandhi/distilhubert-finetuned-gtzan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean accuracy on the held-out GTZAN recordings")
    parser.add_argument("--genre-backend", choices=("distilhubert", "ast"), default=None,
                        help="genre classifier (default: GENRE_BACKEND in genre_classification_module)")
    main(parser.parse_args().genre_backend)