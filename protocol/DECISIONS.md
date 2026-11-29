# Decisions log: faithfulness_v1

Dated user decisions. Append new entries; do not rewrite old ones.

## 2026-11-25
1. **Data:** full dataset, including multi-label images. Unit = one (image, finding) question: 1,131 positive, 491 report-negative (CheXpert and NegBio both 0). `single_label/` (963 images) is only an optional sensitivity check.
2. **Prompt:** v4 = v2 wording with all 36 Chest ImaGenome regions, per-question fixed shuffled order, prefill `{"answer": "`. Settings: float32, greedy, eager attention.
3. **Models (5):** medgemma-1.5-4b-it, uAI-NEXUS-MedVLM-1.0a-7B-RL, medgemma-4b-it, Qwen3-VL-8B-Instruct, MedVLM-R1. Qwen2.5-VL-3B and LLaVA-NeXT dropped after the 60-question pilot. Choices were made after seeing development and train/val results; the report must say so.
4. **MedVLM-R1 Q2:** skipped, then re-added the same day so all five models have Q2 train+val.
5. **Missing explanations:** responses are kept as generated. No follow-up or re-asking. If answer and regions are readable but `explanation` is missing, the response is USED for RQ1–RQ3 and flagged "no explanation"; it is excluded only from the regions-vs-explanation check. If answer or regions are unreadable, it is a format failure and excluded. Missing-explanation rates are reported per model. Applies to all five models.
6. **Text labels:** the user completed labels37 (37 Q1 explanations, 10 patients, one annotator). Frozen lexical-anatomy-v3 scored P 0.90, R 0.74, F1 0.81. The extractor must not be tuned on these labels.
7. *(Internal server-access note, removed from the public copy.)*

## Pending (not decided)
- (decided, item 8)
- Occlusion window and fill (larger-area check not run).
- RQ3 data: all non-development questions plus a test-only result (recommended), or test only.
- (decided, item 10)
- Thresholds, metrics and exclusions to freeze before the single test run.

## 2026-11-25 (later)
8. **Attribution method approved:** input x gradient, computed at the image tokens entering the language model (plus deepstack embeds for Qwen3-VL), stored signed at token resolution and area-resampled to 8x8. Rollout and gradient-weighted rollout are dropped (failed sanity checks). Script: code/attr_full.py.
9. **Go for the larger-area occlusion check** (code/occ_check_v4.py; 10 development cases; 4x4 blocks gray and blur, 2x2 quadrants, deletion of top/bottom/random k cells) **and for the full runs**.
10. **Models for full RQ1-RQ3 and test:** medgemma-1.5-4b-it, NEXUS, Qwen3-VL-8B, medgemma-4b-it. MedVLM-R1 is excluded because it never answers "no" on train+val (Q2 results stay in the report).
11. Full occlusion design waits for the check result (window size, fill, and whether to add targeted region/deletion occlusion).
12. **Occlusion check result (10 dev cases, 4 models):** larger blocks do not rescue map-level agreement (4x4 rank corr. with input x gradient, medians -0.16 to 0.34; other-case baseline about 0); 4x4 occlusion only partly equals the sum of its 8x8 cells (medians 0.45-0.79). Deletion of the top-8 attribution cells removes more support than random 8 cells for medgemma-1.5, NEXUS and Qwen3-VL (median 1.8 vs 0.3, 0.9 vs 0.0, 4.2 vs 2.1); weak for medgemma-4b-it (1.0 vs 0.3). n=10, so indicative only.
13. **Full occlusion design (code/occ_full.py):** gray fill; per question: whole image, 4x4 block map, occlusion of the union of the listed regions' boxes (text), area-matched top attribution cells and 3 area-matched random sets, plus fixed k=8 top/bottom/3 random. Metric: support removed for the model's own answer. Grid-map correlation is secondary; region/deletion effects are primary for RQ2.

## 2026-11-28
14. **Correction:** MedVLM-R1 is not "never no": on train+val it answered "no" on 16 of 1,393 questions (7 positives, 9 negatives); 245 responses are unreadable JSON. Exclusion from the full analysis stands (it cannot separate positives from negatives), but the wording "never answers no" in item 10 is wrong.
15. **Usable-response rule implemented in one place** (`common_full.parse`, implements item 5). Earlier scripts excluded any response with a format error, which dropped medgemma-4b-it's 135 missing-explanation responses. All 135 are "no" with empty regions, so RQ1 and text occlusion are unchanged; they count for accuracy and RQ3. Their 135 occ_full records were regenerated (old ones kept in occ_full/medgemma4b/superseded_missing_expl/).
16. **Fair occlusion controls (code/occ_control.py, user "go"):** per question with a text mask, 3 random solid rectangles of the same area and aspect, up to 3 sets of other Chest ImaGenome regions of similar area (0.75-1.33x, <25% overlap), and the best-attribution solid rectangle of the same size.
17. **RQ1 method (code/rq1.py):** unit = question with yes/uncertain, usable, >=1 listed region with a box. Attribution support = positive part of sign(s) x input-x-gradient at 8x8. Primary metric = attribution share inside the union of listed-region boxes, compared with a shifted-pairing null (same text map, another question's attribution, same model); secondary = pointing game, enrichment, token-resolution share. Patient-cluster bootstrap 2,000.
18. **Clarifies item 14:** under the usable-response rule, MedVLM-R1 never answers "no" (1,113 usable: 769/769 positives and 344/344 negatives "yes"); all 16 of its "no" answers are unusable (e.g. "no" with a non-empty region list, or broken JSON). Report wording: "never answered no in a usable response".
19. **Test protocol frozen** (user: "Freeze the protocol and run the test set", 2026-11-28). See TEST_PROTOCOL.md (thresholds and code sha256 recorded; lock file v4_36regions/TEST_PROTOCOL_FROZEN). Test split run once for medgemma, nexus, qwen3vl8b, medgemma4b.
20. **Test split run once** (2026-11-28, 10:54-11:56), four models, all steps completed without failure; code hashes unchanged from the freeze; no deviations from TEST_PROTOCOL.md. Results in *_test folders, rq1_test/, rq23_test/.
