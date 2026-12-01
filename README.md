# Agreement Is Not Faithfulness

[![Homepage](https://img.shields.io/badge/Homepage-project%20page-2a78d6)](https://Nadia-Mas.github.io/agreement-not-faithfulness/)
[![Paper](https://img.shields.io/badge/Paper-manuscript%20in%20preparation-a3a29c)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-1baf7a)](LICENSE)

Code for **"Agreement Is Not Faithfulness: Testing the Text and Visual Explanations of Chest X-ray VLMs"**
(manuscript in preparation, not yet submitted).

A vision-language model can explain a chest X-ray answer in two ways: in **text**, by naming the anatomical
regions that support it, and **visually**, through an attribution map. This repository contains:

- **A causal framework** that measures how much the two explanations agree (RQ1), tests both by occluding the
  regions each one selects against same-size random and anatomical controls (RQ2), and asks whether low
  agreement flags wrong answers (RQ3).
- **The full pipeline** used in the paper, from the PhysioNet source data to every table and figure, with the
  frozen protocol under which the held-out test split was run once.

Main findings (4 open VLMs, 1,622 MS-CXR questions, held-out test split):

- The regions a model **names** are causally used: hiding them removes more support for the answer than a
  same-size random box on **67–86%** of questions. The box favoured by input×gradient does so on **50–66%**;
  the words are the better guide for three of four models (for NEXUS the two are about equal).
- Text and attribution agree above a matched baseline, but strongly only for MedGemma-1.5; **30–47%** of
  agreeing cases are not faithful.
- Low agreement does **not** flag wrong answers (AUROC 0.42–0.55); the model's own confidence does better
  for three of four models (0.69–0.78).

## Install

```bash
git clone https://github.com/Nadia-Mas/agreement-not-faithfulness.git
cd agreement-not-faithfulness
conda create -n afn python=3.10 -y && conda activate afn
pip install -r requirements.txt
export PYTHONPATH=$PWD/afn
```

**Data (not redistributed).** All data come from PhysioNet and require credentialed access under its data
use agreement. Download:

| Dataset | Version | What we use |
|---|---|---|
| [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) | 2.1.0 | images, CheXpert and NegBio labels |
| [MS-CXR](https://physionet.org/content/ms-cxr/) | 1.1.0 | finding boxes and patient-disjoint splits |
| [Chest ImaGenome](https://physionet.org/content/chest-imagenome/) | 1.0.0 | 36 anatomical region boxes per image |

Then point the code at your copies and at a working directory:

```bash
export AFN_ROOT=/path/to/workdir                      # all outputs go here
export AFN_MIMIC_CXR_JPG=/path/to/mimic-cxr-jpg/2.1.0
export AFN_MS_CXR_CSV=/path/to/ms-cxr/1.1.0/MS_CXR_Local_Alignment_v1.1.0.csv
export AFN_CHEST_IMAGENOME=/path/to/chest-imagenome/1.0.0/silver_dataset/scene_graph
export AFN_HF_CACHE=/path/to/hf_cache
```

**Models.** The exact model revisions are pinned. MedGemma is gated on Hugging Face; accept its terms and run
`huggingface-cli login` first.

```bash
python scripts/data/download_models.py     # MedGemma-1.5 4B, NEXUS 7B, Qwen3-VL-8B, MedGemma-1 4B
```

## Reproducing the main results

One command runs everything, in the order used in the paper:

```bash
bash run_all.sh 0        # GPU id
```

It runs the following steps. Every step is resumable and refuses to run again over a changed protocol.

```bash
# 1. Data: images, splits and boxes -> one question per (image, finding)
python scripts/data/phase1_prepare.py          # MS-CXR manifest and patient-disjoint splits
python scripts/data/extract_anatomy.py         # Chest ImaGenome region boxes
python scripts/data/prepare_phase3_anatomy.py  # clip boxes to the image
python scripts/data/build_cases.py             # positive and report-negative questions
python scripts/data/build_questions.py         # v4 prompt with the 36 region names

# 2. Per split (FV_SPLIT=trainval, then test) and per model
for m in medgemma nexus qwen3vl8b medgemma4b; do
  FV_SPLIT=trainval python scripts/run/q2_gen.py $m       # answer + named regions (greedy, float32)
  FV_SPLIT=trainval python scripts/run/attr_full.py $m    # input x gradient attribution
  FV_SPLIT=trainval python scripts/run/occ_full.py $m     # occlusion of the named regions
  FV_SPLIT=trainval python scripts/run/occ_control.py $m  # random, other-anatomy and attribution-box controls
done
FV_SPLIT=trainval python scripts/analysis/rq1.py           # RQ1 agreement
FV_SPLIT=trainval python scripts/analysis/rq23.py          # RQ2 causal test, RQ3 error detection

# 3. Freeze the protocol, then run the test split once with FV_SPLIT=test
touch $AFN_ROOT/experiments/faithfulness_v1/v4_36regions/TEST_PROTOCOL_FROZEN
```

The test split is locked in code until the freeze file exists. Thresholds for the test split are read from
the train+val results, never recomputed on test.

Compute: on one NVIDIA H200, about 1 GPU-hour per model for the test split and about 6 for train+val.

**Figures.** `scripts/analysis/fig_data.py` collects per-question numbers (no identifiers) for both splits;
`scripts/figures/make_figures.py` draws Figures 2–6. `make_fig_triangle.py` draws the concept figure (no data). The overview (Figure 1) is drawn on a real test X-ray by
`make_fig1_real.py` (`make_fig1.py` is a cartoon version without patient data). Figures 1 and 7 show real
X-rays: `make_fig7_examples.py` writes it to a private folder of your choice, so that you can check the data
use agreement before publishing it.

## Frozen protocol

[`protocol/DECISIONS.md`](protocol/DECISIONS.md) logs every design decision with its date, and
[`protocol/TEST_PROTOCOL.md`](protocol/TEST_PROTOCOL.md) is the protocol frozen before the single test run,
including the agreement thresholds and the SHA-256 of each script. The scripts here are those frozen
scripts with one change: hard-coded server paths were replaced by [`afn/paths.py`](afn/paths.py), so their
hashes differ from the protocol. Re-running the analysis from this repository on the original outputs
reproduces the frozen results exactly (see [`results/`](results/)).

## Repository layout

```
afn/                 shared code: paths, model registry, scoring, response parsing
scripts/data/        data preparation and model download
scripts/run/         generation, attribution, occlusion and controls (GPU)
scripts/analysis/    RQ1-RQ3 statistics and figure data (CPU)
scripts/figures/     paper figures
scripts/development/ attribution sanity checks and the occlusion-size check, kept for provenance;
                     they read development-pilot outputs that are not part of this pipeline
protocol/            decision log and frozen test protocol
results/             aggregate results for both splits (no per-question data): rq1_summary.json,
                     rq23_summary.json and attribution_summary.json (written by attr_full.py; includes
                     the outer-cell share of attribution cited in Section 4.3)
docs/                project website (GitHub Pages)
```

**Not included, by design:** images, reports, model responses and any per-question records, which are
derived from PhysioNet data. The list of development patients (patients seen in early pilots) is also not
shared; without it `build_questions.py` marks no patient as development, which affects only the
"non-development patients" robustness row.

## Citation

```bibtex
@misc{masoumi2026agreement,
  title  = {Agreement Is Not Faithfulness: Testing the Text and Visual Explanations of Chest X-ray VLMs},
  author = {Masoumi, Fatemeh Sadat and Aranya, OFM Riaz Rahman and Desai, Kevin},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```
