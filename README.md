# Audio-to-Image Generation: Generating Visuals from Audio using Speech Technology and Generative AI

Code, evaluation scripts and results for an M.Sc. Artificial Intelligence dissertation (University of Malta, Faculty of ICT). The dissertation itself is included as [`Masters Dissertation.pdf`](Masters%20Dissertation.pdf), and the viva slides, with speaker notes, as [`Viva Presentation Slides/Presentation Slides.pptx`](Viva%20Presentation%20Slides/Presentation%20Slides.pptx).

The pipeline takes an audio recording that mixes **speech, sound events and music**. It analyses each source separately, merges the results into a structured JSON record and asks a large language model to write a prompt for a text-to-image model. The result is one image per recording.

```
audio ─┬─ ASR (Whisper base) ──────────────────────────── transcript ───┐
       ├─ Sound event detection (PANNs CNN14) ─────────── labels ───────┼─ late symbolic fusion (JSON)
       └─ Music gate (AST) → genre (DistilHuBERT-GTZAN) ─ genre ────────┘          │
                                                                                   ▼
                                                    Llama 3.1 8B-Instruct → prompt → SDXL → image
```

## Main results

On 1,000 synthetic 30-second clips that mix LibriSpeech speech, FSD50K sound events and held-out GTZAN music (Chapter 5 of the dissertation):

| Component | Metric | Unmixed source | Mixed clips |
|---|---|---|---|
| Speech (Whisper base, silence filter) | Corpus WER | 4.69% | 9.25% |
| Sound events (CNN14) | Micro F1 | 0.416 | 0.292 |
| Music gate (AST, threshold 0.144) | F1 / ROC-AUC | – | 0.994 / 0.993 |
| Genre (DistilHuBERT, used by the pipeline) | Top-1 accuracy, before reject option | 0.830 | 0.311 |
| Genre (AST, comparison only) | Top-1 accuracy, before reject option | 0.720 | 0.560 |
| Prompts (Llama 3.1 8B) | Within SDXL's 77-token limit | – | 99.0% |
| Images (SDXL) | Mean CLIPScore (image vs. its prompt) | – | 0.858 |

CLIPScore did not register the errors made before image generation, and genre accuracy varied strongly between genres. Full results, the bias analysis and the human evaluation are reported in the dissertation.

## Pipeline stages

| Stage | Module | Model | Output folder |
|---|---|---|---|
| 1. Speech recognition | `asr_module.py` | Whisper base: greedy decoding, silence hallucination filter (2 s) | `transcriptions/` |
| 2. Sound event detection | `audio_classification_module.py` | PANNs CNN14 (AudioSet). Threshold 0.10, top 10; speech, music and environment classes removed | `sound_event_labels/` |
| 3. Music analysis | `genre_classification_module.py` | AST music gate (threshold 0.144), then DistilHuBERT fine-tuned on GTZAN, with a reject option (confidence ≥ 0.4, entropy ≤ 2.5 bits) | `genre_labels/` |
| 4. Fusion | `fusion_module.py` | None: allow-list merge of the branch outputs; evaluation-only fields are removed | `fused_outputs/` |
| 5. Prompt generation | `prompt_generation_module.py` | Llama 3.1 8B-Instruct, 4-bit NF4, greedy decoding, 50-word limit. It sees only a reduced view of the fused record (transcript, sound event labels, music `none`/`unknown`/genre) | `generated_prompts/` |
| 6. Image generation | `image_generation_module.py` | Stable Diffusion XL base 1.0: 1024×1024, 30 steps, CFG 7.0, seed 42 | `generated_images/` |

Every stage names its output after the input audio file (`clip.wav` → `clip.json` / `clip.png`), so any image can be traced back through every stage. In evaluation mode, each stage writes to an `evaluation/` subfolder of its output folder instead.

## Installation

Requires Python 3.10 or later and an NVIDIA GPU. The results were produced with Python 3.14 and PyTorch 2.13 (CUDA 13.2) on an 8 GB laptop GPU: Llama is loaded in 4-bit and SDXL uses CPU offloading. [FFmpeg](https://ffmpeg.org/) must be on your `PATH` for Whisper.

```bash
git clone https://github.com/isaac21muscat/Audio-to-Image-Generation-Generating-Visuals-from-Audio-using-Speech-Technology-and-Generative-AI.git
cd Audio-to-Image-Generation-Generating-Visuals-from-Audio-using-Speech-Technology-and-Generative-AI
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` pins the exact environment, including the CUDA 13.2 builds of PyTorch from the PyTorch package index. For another CUDA version, install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/) and remove the `torch` and `torchvision` lines.

**Llama 3.1 is a gated model.** Accept the licence on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), then log in once:

```bash
hf auth login
```

All other model weights download automatically on first use. The CNN14 checkpoint (`Cnn14_mAP=0.431.pth`) is saved in the project folder.

## Running the pipeline on your own audio

Put audio files (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.webm` or `.mp4`) in `input_audio_files/`. Three short test clips are included. Then run:

```bash
python main.py
```

Each stage processes every file in turn and frees GPU memory before the next stage starts. The images are saved in `generated_images/`. Each image has a `.json` sidecar that records its prompt and generation settings.

Each stage can also be run on its own, for example `python prompt_generation_module.py`. The prompt and image stages skip files they have already processed; pass `--overwrite` to regenerate them.

## Reproducing the evaluation

### 1. Download the source corpora

The evaluation clips are built from three public datasets. Their licences do not allow the audio to be redistributed here, so they must be downloaded separately into `source_datasets/`:

| Corpus | Used for | Where to put it |
|---|---|---|
| [LibriSpeech](https://www.openslr.org/12) test-clean and dev-clean (plus dev-other for the tuning set) | Speech and reference transcripts | `source_datasets/LibriSpeech/` (keep `SPEAKERS.TXT`) |
| [FSD50K](https://zenodo.org/records/4060432) eval audio and ground truth | Sound events and labels | `source_datasets/FSD50K/FSD50K.eval_audio/` and `FSD50K.ground_truth/` |
| [GTZAN](https://huggingface.co/datasets/marsyas/gtzan) | Music and genre labels | Downloaded automatically (needs `pip install "datasets<4"`) |

### 2. Build the datasets

```bash
# Evaluation set: 1,000 clips of 30 s (800 with music, 200 without), seed 42
python dataset_builder.py

# Tuning set for the music gate: 200 clips, disjoint from the evaluation set
python dataset_builder.py --n 200 --seed 7 --music-split train \
    --librispeech-subsets test-clean dev-clean dev-other \
    --output-dir tuning_dataset --exclude-dataset evaluation_dataset
```

Speech is set to −20 dBFS, with sound events 10 dB below it and music 12 dB below it. The music comes only from the 100 GTZAN recordings that were held out when DistilHuBERT was fine-tuned. `python check_gtzan_split.py` confirms that the recreated split matches. The same seed and the same source files always produce the same dataset.

### 3. Tune the music gate (optional: the chosen threshold is already set)

```bash
python tune_gate_threshold.py      # writes threshold_tuning/
```

### 4. Run the pipeline in evaluation mode

```bash
python main.py --mode evaluation

# Comparison runs (Sections 5.2.4 and 5.5.4); they write to separate folders
python asr_module.py --mode clean                                           # Whisper on the unmixed speech
python asr_module.py --mode evaluation --no-silence-filter --tag nofilter   # → transcriptions/evaluation_nofilter/
python genre_classification_module.py --mode evaluation --genre-backend ast --tag ast   # → genre_labels/evaluation_ast/
```

Each branch scores itself against the ground truth in the dataset metadata. The ASR branch reports WER, the sound event branch precision, recall and F1, and the music branch the gate's F1 and genre accuracy with coverage. The prompt stage saves the exact reduced view it gave the LLM with each prompt (`llm_input`).

### 5. Collect metrics and figures

```bash
python evaluation.py                       # all metrics → evaluation/summary.json and figures
python evaluation.py --baselines --images  # clean-audio baselines, CLIPScore and bias analysis (loads models)
```

Figures are saved as both `.png` and `.pdf`.

### 6. Figures for each experiment

| Experiment | Scripts |
|---|---|
| 1. Speech recognition | `thesis_stats.py` |
| 2. Sound event detection | `e2_summary.py`, `e2_split.py` |
| 3–4. Music gate and genre classification | `e34_summary.py`, `check_gtzan_split.py` |
| 5. Prompt generation | `e5_summary.py` |
| 6. Image generation | `e6_summary.py`, `make_examples.py` |
| 7. Bias | `gender_terms_check.py`, `select_for_inspection.py` (writes `inspection/` with a checklist for manual coding) |
| 8. Human evaluation | `analyse_survey.py` (writes `Survey/Results/survey_results.json`) |

These scripts only read saved results, and each prints the figures reported in the dissertation. Their outputs are included (`thesis_stats.json`, `e2_summary.json`, `e34_summary.json`, `e5_summary.json`, `e6_summary.json`). The survey analysis needs the raw survey export, which under the study's data management plan is kept off-line and not included; only its aggregate results (`Survey/Results/survey_results.json`) are published. The comparisons with the first evaluation run (before the silence filter, the removal of acoustic-environment classes and the reduced LLM input) read a local `archive_v1/` folder that is not included, and are skipped when it is missing.

## Repository layout

```
Masters Dissertation.pdf         the dissertation
Viva Presentation Slides/        viva presentation slides, with speaker notes
main.py                          runs the full pipeline
asr_module.py                    stage 1: Whisper
audio_classification_module.py   stage 2: CNN14
genre_classification_module.py   stage 3: AST gate + DistilHuBERT
fusion_module.py                 stage 4: fusion
prompt_generation_module.py      stage 5: Llama 3.1
image_generation_module.py       stage 6: SDXL
dataset_builder.py               builds the evaluation and tuning sets
evaluation.py                    metrics and figures
e*_summary.py, e2_split.py, thesis_stats.py, check_gtzan_split.py,
gender_terms_check.py, tune_gate_threshold.py, make_examples.py,
select_for_inspection.py, analyse_survey.py   analysis scripts

input_audio_files/      test clips for main.py
evaluation_dataset/     metadata of the 1,000 evaluation clips (audio not included)
tuning_dataset/         metadata of the 200 tuning clips (audio not included)
transcriptions/  sound_event_labels/  genre_labels/  fused_outputs/  generated_prompts/
                        saved outputs of every stage (evaluation runs in evaluation/ subfolders;
                        clean_reference/, evaluation_nofilter/ and evaluation_ast/ hold the
                        comparison runs)
evaluation/             metrics, tables and figures
threshold_tuning/       gate threshold tuning results
metadata/               cached AudioSet class list and ontology
Survey/Images/          the 24 images used in the human evaluation (audio not included)
Survey/Forms/           information letter, consent form, survey and data management plan
Survey/Results/         aggregate results of the human evaluation (raw responses not included)
```

## Generated images

The 1,000 evaluation images (1.6 GB, each with a JSON sidecar recording its prompt and generation settings) are too large for this repository and are archived on Zenodo:

**[Download the generated images](https://doi.org/10.5281/zenodo.24578523)** (DOI: 10.5281/zenodo.24578523)

Extract `generated_images_evaluation.zip` in the repository root; its images go to `generated_images/evaluation/`. They are needed by the scripts that read images: `evaluation.py --images`, `make_examples.py` and `select_for_inspection.py`.

## Licences of models and data

This repository contains code and derived results only. The models and corpora remain under their own licences: Llama 3.1 (Llama 3.1 Community License), SDXL (CreativeML Open RAIL++-M), Whisper (MIT), PANNs (MIT), LibriSpeech (CC BY 4.0), FSD50K (Creative Commons licences per clip) and GTZAN (research use).

## Citation

Muscat, I. (2026). *Audio-to-Image Generation: Generating Visuals from Audio using Speech Technology and Generative AI* (M.Sc. dissertation). University of Malta.
