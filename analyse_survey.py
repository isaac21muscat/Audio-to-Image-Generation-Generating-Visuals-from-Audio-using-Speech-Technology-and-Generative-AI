"""
analyse_survey.py
-----------------
Analysis of the human evaluation (Experiment 8) from the Tally export.

Design: 24 clips in a fixed order. Odd-numbered items show the clip's own
image (matched); even-numbered items show an image generated from another
even-numbered clip (mismatched). The audio of every item is the clip listed
in CLIPS, in survey order.

Reports
  - participants, listening setups, check-clip answers, AI familiarity
  - correspondence and quality per condition (median, IQR, mean, SD)
  - Wilcoxon signed-rank on per-participant condition means, with the
    matched-pairs rank-biserial correlation
  - per-stream audibility ("did not hear") and Yes/Partly/No per condition
  - Krippendorff's alpha (ordinal ratings, nominal stream answers)
  - per-clip mean ratings
  - Spearman rho between matched clips' mean rating and CLIPScore
    (needs evaluation/images/per_file.csv; skipped if missing)
  - everything repeated without participants who did not report every
    component of the check clip or who reported noisy surroundings

Only aggregate values are written, as required by the data management plan
(Survey/Forms/4_data_management_plan.pdf). The raw export is kept off-line in
Survey/Responses/ and is not part of the repository.

Usage
  python analyse_survey.py [path/to/export.csv]
  (default: the newest .csv in Survey/Responses/;
   writes Survey/Results/survey_results.json)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    import krippendorff
except ImportError:
    krippendorff = None

CLIPS = [
    "84-121123-0024_81207_rock.00046", "84-121123-0026_376507_hiphop.00068",
    "121-123852-0000_364343_reggae.00040", "121-123852-0002_146873_classical.00028",
    "121-123852-0003_317533_nomusic", "121-123852-0004_35384_hiphop.00098",
    "121-123859-0000_167201_pop.00057", "121-123859-0001_57587_blues.00055",
    "121-123859-0003_350679_disco.00046", "121-127105-0023_336754_nomusic",
    "121-127105-0024_219004_hiphop.00025", "121-127105-0027_153578_nomusic",
    "121-127105-0031_166921_classical.00027", "121-127105-0035_212956_metal.00072",
    "174-50561-0001_174229_metal.00053", "174-50561-0007_406613_country.00052",
    "174-50561-0008_235506_hiphop.00008", "174-50561-0010_132821_reggae.00040",
    "174-50561-0013_360648_nomusic", "174-50561-0015_410243_pop.00059",
    "1272-135031-0024_383788_jazz.00094", "1272-141231-0002_26188_pop.00054",
    "1272-141231-0010_403541_country.00060", "1284-1180-0008_240276_pop.00059",
]
CONDITION = ["matched" if i % 2 == 0 else "mismatched" for i in range(24)]   # item 1 = index 0
HAS_MUSIC = [not c.endswith("nomusic") for c in CLIPS]

# Components of the check clip, as answer options (edit if the clip differs).
CHECK_EXPECTED = {"Someone speaking", "Music"}
TEST_BEFORE = pd.Timestamp("2026-11-20")   # submissions before launch are tests
PER_FILE = Path("evaluation/images/per_file.csv")
RESPONSES_DIR = Path("Survey/Responses")
RESULTS = Path("Survey/Results/survey_results.json")

MATCH = "How well does the image reflect what you hear in the audio? (1=Not at all, 5=Completely)"
QUAL = "How would you rate the quality of the image itself, regardless of the audio? (1=Very poor, 5=Excellent)"
SPEECH = "Is the spoken content reflected in the image?"
SOUND = "Are the background sounds reflected in the image?"
MUSIC = "Is the music reflected in the image?"
CHECK = "Which of the following did you hear? Select all that apply."
SURR = "How would you describe your surroundings?"
DEVICE = "What are you using to listen?"
FAMIL = "How familiar are you with generative AI tools, such as ChatGPT, Midjourney or DALL-E?"


def col(base: str, i: int) -> str:
    return base if i == 1 else f"{base} ({i})"


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["Do you agree to take part in this study?"] == "Yes"]
    # Tally exports dates as "2026-11-27 09:26:15" or "27/11/2026 09:26"
    # depending on the export; parse both instead of comparing text.
    submitted = pd.to_datetime(df["Submitted at"], format="mixed", dayfirst=True)
    return df[submitted >= TEST_BEFORE].reset_index(drop=True)


def matrix(df, base, numeric=False):
    m = np.array([[df.loc[r, col(base, i)] for i in range(1, 25)] for r in range(len(df))], dtype=object)
    return m.astype(float) if numeric else m


def rank_biserial(a, b):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def summary(x):
    x = np.asarray(x, dtype=float).ravel()
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"median": med, "iqr": [q1, q3], "mean": x.mean(), "sd": x.std(ddof=1)}


def compare(m):
    """Per-participant condition means → Wilcoxon + rank-biserial."""
    mi = np.array([c == "matched" for c in CONDITION])
    a, b = m[:, mi].mean(1), m[:, ~mi].mean(1)
    res = stats.wilcoxon(a, b) if np.any(a != b) else None
    return {"matched": summary(m[:, mi]), "mismatched": summary(m[:, ~mi]),
            "participants_higher_matched": int((a > b).sum()),
            "W": float(res.statistic) if res else None, "p": float(res.pvalue) if res else None,
            "r_rb": rank_biserial(a, b)}


def alpha(m, level):
    if krippendorff is None or m.shape[0] < 2:
        return None
    return float(krippendorff.alpha(reliability_data=m, level_of_measurement=level))


def streams(df):
    out = {}
    for name, base in (("speech", SPEECH), ("sound", SOUND), ("music", MUSIC)):
        m = matrix(df, base)
        present = [True] * 24 if name != "music" else HAS_MUSIC
        rows = {}
        for cond in ("matched", "mismatched"):
            idx = [i for i in range(24) if CONDITION[i] == cond and present[i]]
            vals = m[:, idx].ravel()
            heard = [v for v in vals if not str(v).startswith("I did not hear")]
            rows[cond] = {"responses": len(vals),
                          "did_not_hear": int(len(vals) - len(heard)),
                          **{k: sum(v == k for v in heard) for k in ("Yes", "Partly", "No")}}
            rows[cond]["yes_share_of_heard"] = rows[cond]["Yes"] / len(heard) if heard else None
        # per participant share of Yes (of heard), matched vs mismatched
        def yes_share(r, cond):
            v = [m[r, i] for i in range(24) if CONDITION[i] == cond and present[i]
                 and not str(m[r, i]).startswith("I did not hear")]
            return np.mean([x == "Yes" for x in v]) if v else np.nan
        a = np.array([yes_share(r, "matched") for r in range(len(df))])
        b = np.array([yes_share(r, "mismatched") for r in range(len(df))])
        ok = ~np.isnan(a) & ~np.isnan(b)
        res = stats.wilcoxon(a[ok], b[ok]) if ok.sum() and np.any(a[ok] != b[ok]) else None
        rows["yes_test"] = {"n": int(ok.sum()), "p": float(res.pvalue) if res else None,
                            "r_rb": rank_biserial(a[ok], b[ok])}
        code = {"Yes": 2, "Partly": 1, "No": 0}
        num = np.array([[code.get(v, np.nan) for v in r] for r in m], dtype=float)
        rows["alpha_nominal"] = alpha(num, "nominal")
        if name == "music":
            nm = [i for i in range(24) if not HAS_MUSIC[i]]
            rows["no_music_clips_answered_did_not_hear"] = int(sum(str(v).startswith("I did not hear")
                                                                   for v in m[:, nm].ravel()))
            rows["no_music_clip_responses"] = int(m[:, nm].size)
        out[name] = rows
    return out


def analyse(df):
    match, qual = matrix(df, MATCH, True), matrix(df, QUAL, True)
    res = {"participants": len(df),
           "correspondence": compare(match), "quality": compare(qual),
           "alpha_correspondence": alpha(match, "ordinal"),
           "alpha_quality": alpha(qual, "ordinal"),
           "streams": streams(df),
           "per_clip": [{"item": i + 1, "clip": CLIPS[i], "condition": CONDITION[i],
                         "mean_correspondence": round(float(match[:, i].mean()), 2),
                         "mean_quality": round(float(qual[:, i].mean()), 2)} for i in range(24)]}
    mi = [i for i in range(24) if CONDITION[i] == "matched"]
    mm = [i for i in range(24) if CONDITION[i] == "mismatched"]
    res["per_clip_range"] = {"matched": [float(match[:, mi].mean(0).min()), float(match[:, mi].mean(0).max())],
                             "mismatched": [float(match[:, mm].mean(0).min()), float(match[:, mm].mean(0).max())]}
    if PER_FILE.exists():
        pf = pd.read_csv(PER_FILE).set_index("stem")["clipscore"]
        pairs = [(match[:, i].mean(), pf[CLIPS[i]]) for i in mi if CLIPS[i] in pf]
        rho, p = stats.spearmanr(*zip(*pairs))
        res["spearman_clipscore_matched"] = {"rho": float(rho), "p": float(p), "n": len(pairs)}
    return res


def main(path):
    df = load(path)
    info = {
        "participants": len(df),
        "device": df[DEVICE].value_counts().to_dict(),
        "surroundings": df[SURR].value_counts().to_dict(),
        "familiarity": df[FAMIL].value_counts().to_dict(),
        "check_answers": df[CHECK].value_counts().to_dict(),
    }
    heard_all = df[CHECK].fillna("").apply(lambda s: CHECK_EXPECTED <= {x.strip() for x in s.split(",")})
    strict = df[heard_all & (df[SURR] != "Noisy")].reset_index(drop=True)
    out = {"sample": info, "all": analyse(df),
           "strict": {"excluded": int(len(df) - len(strict)), **analyse(strict)}}
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=2, default=float))
    print(f"\nSaved to '{RESULTS}'.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        exports = sorted(RESPONSES_DIR.glob("*.csv"), key=lambda f: f.stat().st_mtime)
        if not exports:
            raise SystemExit(f"No survey export (.csv) found in '{RESPONSES_DIR}'.")
        path = str(exports[-1])
    print(f"Reading '{path}'")
    main(path)
