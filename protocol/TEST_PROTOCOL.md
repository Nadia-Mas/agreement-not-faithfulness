# Test-split protocol (FROZEN 2026-11-28, by user decision "Freeze the protocol and run the test set")

Written 2026-11-28, before any test-split model output exists. The test split (229 questions: 169 positive,
60 report-negative; no development patients) is run **once**. Nothing below may change after the freeze;
any later change is reported as a deviation.

## What runs
- Models (4): medgemma (MedGemma-1.5-4B-it), medgemma4b (MedGemma-1 4B-it), qwen3vl8b (Qwen3-VL-8B-Instruct),
  nexus (uAI-NEXUS-MedVLM-1.0a-7B-RL), at the commits in `code/common_full.py` / `models_extra.py`. MedVLM-R1 excluded.
- Steps, each with `FV_SPLIT=test`, outputs in `*_test` folders:
  1. `q2_gen.py` — Q2 v4 prompt, prefill `{"answer": "`, greedy, max 512 new tokens, float32, eager.
     Verified to reproduce stored train+val generations token-for-token (3/3 per model, 2026-11-28).
  2. `attr_full.py` — input x gradient (signed, token resolution and 8x8).
  3. `occ_full.py` — gray-fill occlusion: whole image, 4x4 blocks, listed-region union, attribution/random k-cells.
  4. `occ_control.py` — 3 random solid rectangles, <=3 other-anatomy sets, best-attribution rectangle.
  5. `rq1.py`, then `rq23.py`.

## Unit and exclusions (unchanged from train+val)
- Usable response: answer in {yes, no, uncertain}, readable region list, and the only format problem (if any) is a
  missing explanation (`common_full.parse`). All other format errors are excluded and their rate is reported.
- RQ1/RQ2 unit: usable answer yes/uncertain with >=1 listed region that has a valid Chest ImaGenome box and
  non-zero attribution support.
- RQ3 unit: usable "yes" answers with listed regions; wrong = report-negative question.

## Primary metrics (one per RQ, per model; 95% CI by patient-cluster bootstrap, 2,000 reps, seed 5243)
- **RQ1:** mean attribution share inside the listed regions minus the shifted-pairing null share.
  Agreement is "above chance" if the CI excludes 0.
- **RQ2:** (a) mean of e_text − e_rect (listed regions vs. median of 3 random same-size solid rectangles);
  (b) P(faithful | high agreement) − P(faithful | low agreement), where faithful = e_text > all 3 random
  rectangles and high agreement = share >= the model's **train+val** median share (thresholds below, fixed now).
- **RQ3:** AUROC of low agreement (−share) for wrong vs. correct "yes" answers; compared with AUROC of low
  confidence (−|s|). 0.5 = no signal.

Agreement thresholds (train+val median share, frozen): medgemma 0.2727, nexus 0.2279, qwen3vl8b 0.1841, medgemma4b 0.1806.

## Secondary (reported, not used for conclusions)
Pointing-game hit rate, enrichment, token-resolution share, other-anatomy control, best-attribution rectangle,
4x4 block maps, non-development subset, per-finding breakdowns.

## Reporting rules
- Report all four models, every primary metric, with CIs, whatever the direction. A null result is reported as such.
- Small test cells (e.g. few wrong "yes" answers per model) are reported with their counts; no metric is dropped
  for being noisy.
- Train+val results are labelled exploratory; only test results are confirmatory.

## Frozen code (sha256)
- `code/common_full.py`: 30fdc79595da8bea266265f4293b0ff39c8fbb2f1905756c6f95f568112be45e
- `code/models_extra.py`: ac2be15427be0209a2654aaea2877f6ad3e1e17d1b5725065b8b323f34e304c9
- `code/q2_gen.py`: fdf87e0e3b4971f05398f8b83dce9fedf84ccf26237ad520296c7c18d79a3e63
- `code/attr_full.py`: 5792919bf4d1016ee87d39d99a8242b5539214ab4c13a0d783e12c20687baf6a
- `code/occ_full.py`: e62ab004269f0d76b58406f3391bbd349cb4b283156bb3eb3cb8129bcaba9d44
- `code/occ_control.py`: 55268e7eca40d6a3b0050d9337dcadc42e1ace0ccdef0b51298dd8d9617004f6
- `code/rq1.py`: 50a1c00e7181842f782ba9fbfe4afd30f15b0ebdcf4f26d9e141073afe008d7e
- `code/rq23.py`: 93def7a64da78abccb898c0cab6412092f09389fd2369ab2910be8306add8c73

## State at freeze
Train+val RQ1, RQ2 and RQ3 were computed and seen before the freeze (exploratory). No test-split model output existed.
