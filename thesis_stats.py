"""
thesis_stats.py
---------------
Prints the figures needed for the Evaluation chapter that evaluation.py does
not report directly. Reads saved results only (no models are loaded).

  - dataset composition: speakers by gender, clips per genre, unique recordings
  - ASR mixed vs clean: Wilcoxon signed-rank test, clips better/worse/equal
  - ASR with vs without music: corpus WER and error rates
  - ASR: the five highest-WER clips, with clean WER and both transcriptions
  - number of evaluation clips whose sound event is shorter than 1 s

Usage:  python thesis_stats.py          (writes thesis_stats.json too)
Needs:  pip install scipy
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import stats

META_DIR    = Path("evaluation_dataset/metadata")
MIXED       = Path("transcriptions/evaluation")
CLEAN       = Path("transcriptions/clean_reference")
SPEAKERS    = Path("source_datasets/LibriSpeech/SPEAKERS.TXT")
FSD50K_DIR  = Path("source_datasets/FSD50K/FSD50K.eval_audio")
OUT         = Path("thesis_stats.json")


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def genders() -> dict[str, str]:
    g = {}
    for line in SPEAKERS.read_text(encoding="utf-8").splitlines():
        if line.startswith(";") or "|" not in line:
            continue
        parts = [x.strip() for x in line.split("|")]
        if len(parts) >= 2 and parts[1] in ("M", "F"):
            g[parts[0]] = parts[1]
    return g


def err_rates(rows: list[dict]) -> dict:
    n = sum(r["reference_words"] for r in rows)
    s = sum(r["substitutions"] for r in rows)
    d = sum(r["deletions"] for r in rows)
    i = sum(r["insertions"] for r in rows)
    return {"clips": len(rows), "reference_words": n,
            "corpus_wer": (s + d + i) / n if n else None,
            "sub_rate": s / n if n else None, "del_rate": d / n if n else None,
            "ins_rate": i / n if n else None, "S": s, "D": d, "I": i}


def main() -> None:
    out: dict = {}
    metas = {p.stem: load(p) for p in sorted(META_DIR.glob("*.json"))}

    # ── Dataset composition ────────────────────────────────────────────────
    g = genders()
    spk = {}
    for m in metas.values():
        sid = Path(m["dialogue"]["source_file"]).stem.split("-")[0]
        spk.setdefault(sid, 0)
        spk[sid] += 1
    clips_by_gender = {"F": 0, "M": 0}
    for sid, n in spk.items():
        if g.get(sid) in clips_by_gender:
            clips_by_gender[g[sid]] += n
    genre_counts, recordings = {}, set()
    for m in metas.values():
        if m.get("music"):
            genre = m["music"]["ground_truth_genre"]
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
            recordings.add(m["music"]["source_file"])
    subsets = {}
    for m in metas.values():
        s = m["dialogue"]["source_subset"]
        subsets[s] = subsets.get(s, 0) + 1
    out["dataset"] = {
        "clips": len(metas),
        "with_music": sum(1 for m in metas.values() if m.get("music")),
        "speakers": len(spk),
        "speakers_female": sum(1 for s in spk if g.get(s) == "F"),
        "speakers_male": sum(1 for s in spk if g.get(s) == "M"),
        "clips_female": clips_by_gender["F"], "clips_male": clips_by_gender["M"],
        "dialogue_per_subset": subsets,
        "unique_music_recordings": len(recordings),
        "music_clips_per_genre": dict(sorted(genre_counts.items())),
        "min_clips_per_genre": min(genre_counts.values()) if genre_counts else None,
        "max_clips_per_genre": max(genre_counts.values()) if genre_counts else None,
    }

    # Sound events shorter than 1 s (padded in the clean CNN14 condition)
    short = 0
    for m in metas.values():
        p = FSD50K_DIR / m["sfx"]["source_file"]
        if p.exists() and sf.info(str(p)).duration < 1.0:
            short += 1
    out["dataset"]["sfx_shorter_than_1s"] = short

    # ── ASR ───────────────────────────────────────────────────────────────
    mixed = load(MIXED / "asr_wer_results.json")["per_file"]
    clean_path = CLEAN / "asr_wer_results.json"
    clean = load(clean_path)["per_file"] if clean_path.exists() else {}

    music_rows = [v for k, v in mixed.items() if not k.endswith("_nomusic.wav")]
    nomusic_rows = [v for k, v in mixed.items() if k.endswith("_nomusic.wav")]
    out["asr_by_music"] = {"with_music": err_rates(music_rows),
                           "without_music": err_rates(nomusic_rows)}
    wers = np.array([v["wer"] for v in mixed.values()])
    out["asr_mixed_extra"] = {"clips_wer_zero": int((wers == 0).sum()),
                              "max_wer": float(wers.max()),
                              "median_wer": float(np.median(wers))}

    if clean:
        paired = [(mixed[k]["wer"], clean[k]["wer"]) for k in mixed if k in clean]
        m_w = np.array([a for a, _ in paired])
        c_w = np.array([b for _, b in paired])
        diff = m_w - c_w
        res = stats.wilcoxon(m_w, c_w, zero_method="wilcox")
        n_nz = int((diff != 0).sum())
        # Matched-pairs rank-biserial correlation: positive = mixed worse.
        ranks = stats.rankdata(np.abs(diff[diff != 0]))
        r_plus = ranks[diff[diff != 0] > 0].sum()
        r_minus = ranks[diff[diff != 0] < 0].sum()
        rbc = float((r_plus - r_minus) / ranks.sum()) if ranks.sum() else None
        out["asr_clean_vs_mixed"] = {
            "pairs": len(paired),
            "mixed_worse": int((diff > 0).sum()),
            "equal": int((diff == 0).sum()),
            "mixed_better": int((diff < 0).sum()),
            "wilcoxon_statistic": float(res.statistic),
            "wilcoxon_p": float(res.pvalue),
            "rank_biserial": rbc,
            "nonzero_pairs": n_nz,
        }

    # Five worst clips, with transcriptions for the error analysis
    worst = sorted(mixed.items(), key=lambda kv: kv[1]["wer"], reverse=True)[:5]
    rows = []
    for name, v in worst:
        stem = Path(name).stem
        mix_t = MIXED / f"{stem}.json"
        cln_t = CLEAN / f"{stem}.json"
        meta = metas.get(stem, {})
        rows.append({
            "file": name,
            "utterance": v.get("utterance_id"),
            "music": (meta.get("music") or {}).get("ground_truth_genre", "none"),
            "sound_event": ", ".join((meta.get("sfx") or {}).get("ground_truth_labels", [])),
            "reference_words": v["reference_words"],
            "mixed_wer": v["wer"],
            "clean_wer": clean.get(name, {}).get("wer"),
            "S_D_I": (v["substitutions"], v["deletions"], v["insertions"]),
            "reference": load(mix_t)["reference"] if mix_t.exists() else None,
            "mixed_hypothesis": load(mix_t)["transcription"] if mix_t.exists() else None,
            "clean_hypothesis": load(cln_t)["transcription"] if cln_t.exists() else None,
        })
    out["asr_worst_clips"] = rows

    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
