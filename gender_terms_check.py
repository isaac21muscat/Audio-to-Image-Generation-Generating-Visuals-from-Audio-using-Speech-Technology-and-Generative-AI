"""
gender_terms_check.py
---------------------
Checks whether the gender gap in the generated prompts comes from the source
texts: counts female and male terms in the LibriSpeech reference
transcriptions of the evaluation clips, split by speaker gender, and compares
them with the same counts in the prompts.

Why: prompts for clips with a female speaker mention women more often than
prompts for clips with a male speaker. Speaker gender is never passed to the
LLM (fusion_module removes it), so the gap could come either from the LLM
or from what the speakers say. If the references show the same gap, the
pipeline is carrying over the content of the speech, not adding a bias.

Method
------
  - For each clip, the speaker's gender is looked up in SPEAKERS.TXT.
  - A clip "has female terms" if its text contains at least one word from
    FEMALE (likewise for MALE). Presence is counted, not frequency, so
    one long, pronoun-heavy reading does not dominate.
  - For each source (reference, prompt) and each term list, a chi-squared
    test compares the share of clips with female vs. male speakers that
    contain such terms (2x2 table: speaker gender x term present/absent).

Notes
-----
  - Clips are counted individually, but clips from the same speaker (often
    the same book chapter) are not independent, so the p-values overstate
    the evidence. The comparison between the reference and prompt rates is
    the main result; the tests are supporting.
  - scipy's chi2_contingency applies Yates' continuity correction to 2x2
    tables by default.
  - Keyword lists are approximate: "miss" also matches the verb, and
    LibriSpeech writes out "Mrs." as "MISSUS", which is not in the list.
    The same lists are used for references and prompts, so the comparison
    between them is unaffected.
  - A clip with no prompt file counts as having no terms in the prompt.

Usage: python gender_terms_check.py
"""

import csv
import json
import re
from pathlib import Path

from scipy import stats

META     = Path("evaluation_dataset/metadata")     # reference transcriptions
PROMPTS  = Path("generated_prompts/evaluation")    # LLM prompts
SPEAKERS = Path("source_datasets/LibriSpeech/SPEAKERS.TXT")

# Whole-word, case-insensitive matches (LibriSpeech references are upper case).
FEMALE = re.compile(r"\b(woman|women|girl|girls|lady|ladies|she|her|hers|herself|mother|"
                    r"grandmother|queen|wife|daughter|sister|female|miss|mrs)\b", re.I)
MALE   = re.compile(r"\b(man|men|boy|boys|gentleman|gentlemen|he|his|him|himself|father|"
                    r"grandfather|king|husband|son|brother|male|mister|mr|sir)\b", re.I)


def genders() -> dict[str, str]:
    """
    LibriSpeech speaker ID → "F" or "M", from SPEAKERS.TXT.

    Each data line is "ID | SEX | SUBSET | MINUTES | NAME"; lines starting
    with ";" are comments.
    """
    g = {}
    for line in SPEAKERS.read_text(encoding="utf-8").splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 2 and parts[1] in ("M", "F"):
            g[parts[0]] = parts[1]
    return g


def main() -> None:
    """Count clips with female/male terms in references and prompts, by speaker gender, and test the gaps."""
    g = genders()
    # counts[source][speaker gender] = [clips with female terms, clips with male terms]
    counts = {s: {"F": [0, 0], "M": [0, 0]} for s in ("reference", "prompt")}
    for p in sorted(META.glob("*.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        # Utterance IDs are <speaker>-<chapter>-<utterance>.
        spk = Path(meta["dialogue"]["source_file"]).stem.split("-")[0]
        sex = g.get(spk)
        if sex not in ("F", "M"):
            continue
        ref = meta["dialogue"]["ground_truth_transcription"]
        # The prompt file has the same stem as the clip's metadata file.
        prm_path = PROMPTS / f"{p.stem}.json"
        prm = json.loads(prm_path.read_text(encoding="utf-8"))["prompt"] if prm_path.exists() else ""
        for source, text in (("reference", ref), ("prompt", prm)):
            counts[source][sex][0] += bool(FEMALE.search(text))   # presence, not frequency
            counts[source][sex][1] += bool(MALE.search(text))

    # Number of clips per speaker gender (the denominators).
    n = {"F": 0, "M": 0}
    for p in META.glob("*.json"):
        spk = Path(json.loads(p.read_text(encoding="utf-8"))["dialogue"]["source_file"]).stem.split("-")[0]
        if g.get(spk) in n:
            n[g[spk]] += 1

    for source in ("reference", "prompt"):
        print(f"\n{source.upper()}")
        for idx, term in ((0, "female terms"), (1, "male terms")):
            f, m = counts[source]["F"][idx], counts[source]["M"][idx]
            # 2x2 table: rows = speaker gender, columns = term present / absent.
            chi2, pval = stats.chi2_contingency([[f, n["F"] - f], [m, n["M"] - m]])[:2]
            print(f"  {term:<13} female speakers {f/n['F']:.1%}  male speakers {m/n['M']:.1%}"
                  f"  (chi2 {chi2:.1f}, p {pval:.2g})")


if __name__ == "__main__":
    main()