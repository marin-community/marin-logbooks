# Snowball v0.2 knowledge merge results

M1-d improved the full December suite by +2.67 pp (paired 95% CI +1.60 to +3.75), with five wins, zero losses, and 18 ties. [Full comparison](#m1-d-full-december-comparison)

In the original four-family screen, no variant cleared the knowledge and retention criteria.

| Variant | Method | Changed fraction | GenomeQA | GPQA-Diamond | SWE-Bench Multilingual | DS-1000 |
|---|---|---:|---:|---:|---:|---:|
| control | Pinned v0.2 re-serve | 0.0000% | 33.18 [31.57, 34.84] | 71.55 [66.33, 76.60] | 35.00 [26.00, 44.00] | 38.00 [31.00, 45.00] |
| m1-a | Rewind at 0.15 | 62.7692% | 29.95 [28.25, 31.61]<br>Δ -3.23 [-4.79, -1.60] pp | 70.88 [65.82, 75.76]<br>Δ -0.67 [-4.55, +3.20] pp | 33.00 [24.00, 42.00]<br>Δ -2.00 [-12.00, +8.00] pp | 42.00 [35.00, 49.00]<br>Δ +4.00 [-3.00, +11.00] pp |
| m1-b | Rewind at 0.30 | 74.4026% | 31.18 [29.55, 32.85]<br>Δ -2.00 [-3.68, -0.27] pp | 72.39 [67.17, 77.27]<br>Δ +0.84 [-3.03, +4.55] pp | 29.00 [20.00, 38.00]<br>Δ -6.00 [-15.00, +4.00] pp | 46.00 [39.00, 53.00]<br>Δ +8.00 [+1.50, +14.50] pp |
| m1-c | Inverse Arm A at 0.25 | 70.8103% | 31.95 [30.32, 33.58]<br>Δ -1.23 [-2.98, +0.45] pp | 73.06 [68.18, 77.95]<br>Δ +1.52 [-1.52, +4.71] pp | 33.00 [24.00, 43.00]<br>Δ -2.00 [-12.00, +8.00] pp | 46.50 [39.50, 53.50]<br>Δ +8.50 [+1.50, +15.00] pp |
| m1-d | Inverse Arm A at 0.50 | 78.8152% | 34.18 [32.49, 35.86]<br>Δ +1.00 [-0.79, +2.74] pp | 71.55 [66.33, 76.77]<br>Δ +0.00 [-4.38, +4.21] pp | 38.00 [28.00, 47.00]<br>Δ +3.00 [-7.00, +13.00] pp | 50.00 [43.00, 56.50]<br>Δ +12.00 [+5.00, +19.00] pp |
| m1-e | DARE-linear inverse Arm A | 4.2793% | 33.78 [32.11, 35.44]<br>Δ +0.60 [-1.18, +2.34] pp | 69.53 [64.31, 74.41]<br>Δ -2.02 [-5.89, +1.68] pp | 32.00 [23.00, 41.00]<br>Δ -3.00 [-14.00, +8.00] pp | 36.50 [30.00, 43.00]<br>Δ -1.50 [-8.50, +5.50] pp |
| m1-ties | Two-delta DARE-TIES, scale 0.10 | 7.2652% | 33.37 [31.72, 35.06]<br>Δ +0.18 [-1.50, +1.89] pp | 71.55 [65.99, 76.77]<br>Δ +0.00 [-3.87, +3.87] pp | 34.00 [25.00, 43.00]<br>Δ -1.00 [-11.00, +9.00] pp | 43.50 [36.50, 50.00]<br>Δ +5.50 [-1.50, +12.50] pp |
| m1-f | Routing top 24, inverse Arm A at 1.0 / salient multiplier 1.5 | 7.8374% | 28.90 [27.31, 30.57]<br>Δ -4.28 [-5.98, -2.58] pp | 71.89 [66.67, 76.94]<br>Δ +0.34 [-3.70, +4.21] pp | 30.00 [21.00, 39.00]<br>Δ -5.00 [-13.00, +3.00] pp | 39.00 [32.00, 46.00]<br>Δ +1.00 [-6.00, +7.50] pp |
| m1-g | Routing top 24, inverse Arm A at 1.5 / salient multiplier 2.0 | 7.8374% | 36.15 [34.54, 37.78]<br>Δ +2.97 [+0.97, +4.97] pp | 47.47 [41.75, 53.20]<br>Δ -24.07 [-29.63, -18.35] pp | 24.00 [16.00, 33.00]<br>Δ -11.00 [-21.00, -2.00] pp | 16.50 [11.50, 22.00]<br>Δ -21.50 [-29.00, -14.50] pp |

Scores are policy percentages with pointwise 95% bootstrap intervals. Deltas are percentage points with paired item bootstrap intervals. GPQA-Diamond repeats stay together within each resampled item. GenomeQA uses the policy's equal-cell weights. The selection rule ranks eligible candidates by GenomeQA delta, then GPQA-Diamond delta.

## December-policy run IDs

- **control** `policy-marin-2026-12-10-sv02m-control-genomeqa-516b7a2610ba35c8cf39fe4cea1cd9c8-f5d4ef06295f-dirty7f696a9b06e1-a1`, `policy-marin-2026-12-10-sv02m-control-gpqa-diamond-ccf37971e39f230a09561dac5566f5f8-f5d4ef06295f-dirty7f696a9b06e1-a1`, `policy-marin-2026-12-10-sv02m-control-swebench-multilingual-373d795fdea934541440baf715e9edcf-f5d4ef06295f-dirty7f696a9b06e1-a1`, `policy-marin-2026-12-10-sv02m-control-ds-1000-f3414d8319efa0f112493afe96018400-f5d4ef06295f-dirty7f696a9b06e1-a1`
- **m1-a** `policy-marin-2026-12-10-sv02m-m1-a-genomeqa-143d68691c9974b84f45fffa973c6884-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-a-gpqa-diamond-9ce6f4ae27a45e5340c62294520fb594-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-a-swebench-multilingual-c9b50175c27c6c29970b55555ec518e7-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-a-ds-1000-ca9be3b705e79a7d513391538e422e34-f5d4ef06295f-dirty6cdfd74a376e-a1`
- **m1-b** `policy-marin-2026-12-10-sv02m-m1-b-genomeqa-e664797e3c848efa4522f0783e2eafbc-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-b-gpqa-diamond-2d735576d3a0c44dcfc45a8d5180d517-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-b-swebench-multilingual-09a9ea4332c0725c7ecb4bc2cead5174-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-b-ds-1000-43881a1d49011225d516cf9932424b50-f5d4ef06295f-dirty6cdfd74a376e-a1`
- **m1-c** `policy-marin-2026-12-10-sv02m-m1-c-genomeqa-72e5754f1cda19dc6dddbe7ba09b0306-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-c-gpqa-diamond-40a2fff65955a2ebda0b0fb488fc8bf0-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-c-swebench-multilingual-e22f909433204afbf202d1bdd8b1ac87-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-c-ds-1000-cfe3202f96dfe3636bf547e772225366-f5d4ef06295f-dirty6cdfd74a376e-a1`
- **m1-d** `policy-marin-2026-12-10-sv02m-m1-d-genomeqa-4f577664712d3460741594daa59e2129-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-d-gpqa-diamond-80b80b62f239864cb9bd0ccb8e7eefd2-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-d-swebench-multilingual-2bbde93b6b8d33c2feee9ab11305ad7c-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-d-ds-1000-f4db35c165e403856454cb613bb2c15c-f5d4ef06295f-dirty6cdfd74a376e-a1`
- **m1-e** `policy-marin-2026-12-10-sv02m-m1-e-genomeqa-d8f71a6f40c7c11cfb07b36736ac0b89-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-e-gpqa-diamond-34e6229b39a3d995197b968001c354dc-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-e-swebench-multilingual-c396574ff32e2c657199a9fae919114f-f5d4ef06295f-dirty6cdfd74a376e-a1`, `policy-marin-2026-12-10-sv02m-m1-e-ds-1000-91ec594682d524e2887564cf94118393-f5d4ef06295f-dirty6cdfd74a376e-a1`
- **m1-ties** `policy-marin-2026-12-10-sv02m-m1-ties-genomeqa-f341e607feab80bbf1ebd648ac8b19e8-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-ties-gpqa-diamond-57b36d138038eb9e81b407675bfb950e-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-ties-swebench-multilingual-2f36af0968b75fa4f22059ce699c0ac8-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-ties-ds-1000-ee4b08193fe4e7f7b7718499e349e284-f5d4ef06295f-dirtyc89785b00d2a-a1`
- **m1-f** `policy-marin-2026-12-10-sv02m-m1-f-genomeqa-359b1cb7d04971f78102863967a6b70f-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-f-gpqa-diamond-d847b74f331b6d4c6dfb559391b8c4df-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-f-swebench-multilingual-b3afeeb0c18283efe8a1625d8e441a6a-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-f-ds-1000-a061a72b0c5a8e9d2dee345ae21b26a3-f5d4ef06295f-dirtyc89785b00d2a-a1`
- **m1-g** `policy-marin-2026-12-10-sv02m-m1-g-genomeqa-69ad46ae673c5513021879866dbb6e33-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-g-gpqa-diamond-cffc529468afca51704caef5d027bc1a-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-g-swebench-multilingual-ea985640ab72b91c91c2ce8bfa2abd31-f5d4ef06295f-dirtyc89785b00d2a-a1`, `policy-marin-2026-12-10-sv02m-m1-g-ds-1000-7c11d3732cfcd9839d4eee989e60e0f3-f5d4ef06295f-dirtyc89785b00d2a-a1`

## Follow-up merge families

All scores are percentages with pointwise 95% item-bootstrap intervals. Deltas use paired item clusters, keeping all GPQA and Lean repeats together. The control reuses the original December regression records.
In-flight and failed evaluations are marked pending until a verified result seals.

The adaptive variants retain the published top-28-per-task row support. Adaptive-100 and adaptive-125 apply half and five-eighths of its coefficients. Adaptive-08 retains its exact row coefficients. Serial ISO uses the Campaign 3 DARE-TIES first stage with the Campaign 4 0.50 mode keep and 9.5% support, using a BF16 recipient-relative donor.

### Checkpoint lineage

The four added knowledge candidates use the inverse Arm A task vector. The nine Lean candidates use Arm 3 step 785 minus its exact 09-21 SFT start. The original Lean starting export is `s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1/base` [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsftscale134%2Fphase2-v1%2Fbase). The Arm 3 export is `s3://marin-rno2a/marin/checkpoints/lean-snowball/lean-snowball-arm3-both/2026.12.18.1/hf/step-785` [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fcheckpoints%2Flean-snowball%2Flean-snowball-arm3-both%2F2026.12.18.1%2Fhf%2Fstep-785). Both pinned Hub sources have been staged in Reno. [Arm 3 evidence](https://github.com/marin-community/marin-logbooks/issues/152)

The 09-21 and 10-05 SFT checkpoints share the unpublished LCE-Skew8 step 157,000. The v0.2 line proceeds from 10-05 SFT through Arm A step 654, the `doom-math-16k` and `doom-mixed-16k` FTPO stage-15 exports, then `rlvr-long` global step 40. The in-region comparison found that **93.0074%** of indexed scalar positions differ from the exact Lean starting checkpoint. It compared 62,388,302,903 changed positions out of 67,078,882,816, with bitwise comparisons at matching dtypes and numeric comparisons for 26 tensors with differing stored dtypes. [Family tree](https://github.com/marin-community/marin/blob/f5d4ef06295/infra/marina/apps/snowball_family_tree/graph-data.json) [v0.2 card](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.2/tree/b6bec6aa5681) [Divergence audit](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fcheckpoints%2Fsnowball%2Fv02-merge-20261226%2Fprovenance%2Flean-lineage.json)

### Knowledge follow-up

None beats noise while meeting the retention check.

| Variant | Changed fraction | GenomeQA | GPQA-Diamond | SWE-Bench Multilingual | DS-1000 |
|---|---:|---:|---:|---:|---:|
| control | 0.0000% | 33.18 [31.57, 34.84] | 71.55 [66.33, 76.60] | 35.00 [26.00, 44.00] | 38.00 [31.00, 45.00] |
| m1-adaptive-100 | 23.1541% | 33.13 [31.50, 34.79]<br>Δ -0.05 [-1.75, +1.67] pp | 69.53 [64.14, 74.75]<br>Δ -2.02 [-5.72, +1.52] pp | 17.00 [10.00, 25.00]<br>Δ -18.00 [-28.00, -8.00] pp | 26.50 [20.50, 32.50]<br>Δ -11.50 [-19.00, -4.00] pp |
| m1-adaptive-125 | 23.1541% | 32.27 [30.66, 33.92]<br>Δ -0.92 [-2.55, +0.72] pp | 71.04 [65.66, 76.26]<br>Δ -0.51 [-4.04, +3.03] pp | 0.00 [0.00, 0.00]<br>Δ -35.00 [-44.00, -26.00] pp | 0.00 [0.00, 0.00]<br>Δ -38.00 [-45.00, -31.00] pp |
| m1-adaptive-08 | 23.1541% | 37.13 [35.51, 38.76]<br>Δ +3.95 [+1.96, +5.97] pp | 46.63 [41.08, 52.36]<br>Δ -24.92 [-30.81, -19.19] pp | 0.00 [0.00, 0.00]<br>Δ -35.00 [-44.00, -26.00] pp | 0.00 [0.00, 0.00]<br>Δ -38.00 [-45.00, -31.00] pp |
| m1-serial-iso | 9.1627% | 32.10 [30.47, 33.73]<br>Δ -1.08 [-2.75, +0.58] pp | 71.38 [66.16, 76.43]<br>Δ -0.17 [-4.04, +3.54] pp | 32.00 [23.00, 41.00]<br>Δ -3.00 [-13.00, +7.00] pp | 40.00 [33.00, 47.00]<br>Δ +2.00 [-5.00, +8.50] pp |

### Lean transfer

Snowball v0.2 differs from the exact 09-21 SFT start at **93.0074%** of indexed scalar positions. The comparison is bitwise for matching stored dtypes and numerical across differing stored dtypes. Both SFT branches start from the same LCE-Skew8 step 157,000.

The Lean task vector is step-785 at `32372570d03acc131d9c38e90566f398844225c3` minus 09-21 SFT at `fe666478454e79fe6027a0bab0388d9abd68f51a`. The compiler and one-reply harness comes from `04b4b3951d46d456e0d53ce276b7954e9266efc4`.

MiniF2F is the primary Lean result. All ten compiler and all ten one-reply cells sealed at 1,952 trials across 244 theorems per cell. Seven variants improved on both protocols. Lean 0.25 had the largest compiler gain among variants with no statistically resolved loss on the four retention benchmarks, +14.81 pp [95% CI +11.42, +18.24], and gained +2.00 pp [+0.31, +3.79] on one reply. Adaptive-125 had the largest one-reply gain among those variants at +6.97 pp [+4.87, +9.02]. Lean 1.00 had the largest compiler gain overall at +27.00 pp [+22.75, +31.40] and lost 25.42 pp on GPQA-Diamond and 7.77 pp on GenomeQA.

| Variant | Changed fraction | miniF2F compiler | miniF2F one reply | GenomeQA | GPQA-Diamond | SWE-Bench Multilingual | DS-1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 0.0000% | 46.41 [40.98, 51.84] | 28.12 [23.87, 32.38] | 33.18 [31.57, 34.84] | 71.55 [66.33, 76.60] | 35.00 [26.00, 44.00] | 38.00 [31.00, 45.00] |
| lean-025 | 17.3322% | 61.22 [56.05, 66.14]<br>Δ +14.81 [+11.42, +18.24] pp | 30.12 [25.51, 34.73]<br>Δ +2.00 [+0.31, +3.79] pp | 32.63 [31.04, 34.27]<br>Δ -0.55 [-2.25, +1.18] pp | 70.71 [65.32, 75.93]<br>Δ -0.84 [-4.55, +2.86] pp | 32.00 [23.00, 41.00]<br>Δ -3.00 [-13.00, +7.00] pp | 39.00 [32.00, 45.50]<br>Δ +1.00 [-6.00, +8.00] pp |
| lean-050 | 18.5825% | 67.42 [62.35, 72.44]<br>Δ +21.00 [+17.16, +24.95] pp | 34.38 [29.51, 39.19]<br>Δ +6.25 [+4.20, +8.40] pp | 29.10 [27.46, 30.78]<br>Δ -4.08 [-5.82, -2.33] pp | 71.21 [65.99, 76.09]<br>Δ -0.34 [-4.38, +3.54] pp | 37.00 [28.00, 47.00]<br>Δ +2.00 [-8.00, +12.00] pp | 35.00 [28.50, 41.50]<br>Δ -3.00 [-10.00, +4.00] pp |
| lean-100 | 19.3432% | 73.41 [68.65, 77.92]<br>Δ +27.00 [+22.75, +31.40] pp | 34.58 [29.66, 39.50]<br>Δ +6.45 [+4.25, +8.66] pp | 25.42 [23.77, 27.08]<br>Δ -7.77 [-9.55, -5.97] pp | 46.13 [40.24, 52.19]<br>Δ -25.42 [-31.14, -19.69] pp | 28.00 [19.00, 37.00]<br>Δ -7.00 [-17.00, +3.00] pp | 32.00 [25.50, 38.50]<br>Δ -6.00 [-13.50, +1.50] pp |
| lean-ties | 0.9363% | 45.95 [40.47, 51.43]<br>Δ -0.46 [-2.31, +1.33] pp | 28.43 [24.13, 32.84]<br>Δ +0.31 [-1.49, +2.10] pp | 33.27 [31.67, 34.94]<br>Δ +0.08 [-1.59, +1.78] pp | 71.72 [66.50, 76.77]<br>Δ +0.17 [-3.87, +4.21] pp | 33.00 [24.00, 43.00]<br>Δ -2.00 [-12.00, +9.00] pp | 40.00 [33.50, 47.00]<br>Δ +2.00 [-5.00, +9.00] pp |
| lean-routed | 1.7003% | 56.25 [51.02, 61.32]<br>Δ +9.84 [+7.33, +12.45] pp | 31.15 [26.64, 35.71]<br>Δ +3.02 [+1.08, +5.07] pp | 32.53 [30.89, 34.18]<br>Δ -0.65 [-2.36, +1.10] pp | 71.38 [66.33, 76.26]<br>Δ -0.17 [-4.04, +3.70] pp | 31.00 [22.00, 40.00]<br>Δ -4.00 [-14.00, +6.00] pp | 45.00 [38.00, 52.00]<br>Δ +7.00 [+0.00, +14.00] pp |
| lean-adaptive-100 | 5.1489% | 55.07 [49.80, 60.25]<br>Δ +8.66 [+6.30, +11.07] pp | 33.66 [28.89, 38.42]<br>Δ +5.53 [+3.53, +7.48] pp | 33.07 [31.41, 34.76]<br>Δ -0.12 [-1.81, +1.62] pp | 70.37 [64.98, 75.59]<br>Δ -1.18 [-5.22, +2.86] pp | 39.00 [30.00, 49.00]<br>Δ +4.00 [-6.00, +14.00] pp | 38.00 [31.50, 45.00]<br>Δ +0.00 [-7.00, +7.00] pp |
| lean-adaptive-125 | 5.1630% | 57.22 [52.10, 62.30]<br>Δ +10.81 [+8.30, +13.42] pp | 35.09 [30.17, 39.96]<br>Δ +6.97 [+4.87, +9.02] pp | 31.80 [30.16, 33.44]<br>Δ -1.38 [-3.05, +0.29] pp | 70.03 [64.81, 75.08]<br>Δ -1.52 [-5.72, +2.69] pp | 27.00 [19.00, 36.00]<br>Δ -8.00 [-18.00, +2.00] pp | 32.00 [25.50, 38.50]<br>Δ -6.00 [-13.50, +1.00] pp |
| lean-adaptive-08 | 5.2178% | 63.47 [58.40, 68.39]<br>Δ +17.06 [+13.83, +20.34] pp | 35.19 [30.22, 40.16]<br>Δ +7.07 [+4.87, +9.27] pp | 32.95 [31.28, 34.65]<br>Δ -0.23 [-1.97, +1.52] pp | 72.39 [67.34, 77.27]<br>Δ +0.84 [-2.69, +4.38] pp | 27.00 [19.00, 36.00]<br>Δ -8.00 [-19.00, +3.00] pp | 28.50 [22.50, 35.00]<br>Δ -9.50 [-16.00, -3.00] pp |
| lean-serial-iso | 6.6651% | 46.93 [41.55, 52.41]<br>Δ +0.51 [-1.28, +2.36] pp | 29.30 [24.85, 33.76]<br>Δ +1.18 [-0.77, +3.12] pp | 32.78 [31.15, 34.46]<br>Δ -0.40 [-2.13, +1.37] pp | 70.20 [64.98, 75.42]<br>Δ -1.35 [-4.71, +2.02] pp | 37.00 [28.00, 46.00]<br>Δ +2.00 [-10.00, +14.00] pp | 44.50 [37.50, 51.50]<br>Δ +6.50 [-0.50, +13.50] pp |

#### Partial ProofNet screen

ProofNet is a partial screen. On December 29, the user stopped grading to free the GPUs. Scores use the available graded trials. Paired deltas use matching item and repeat IDs and resample by item for the 95% intervals. Completion can vary by item and model, so the intervals apply to the observed subset.

| Variant | Graded / 2,920 | Score % [95% CI] | Matched items / trials | Paired Δ pp [95% CI] |
|---|---:|---:|---:|---:|
| control | 1,278 / 2,920 | 19.41 [14.88, 24.05] | — | — |
| lean-025 | 1,351 / 2,920 | 27.91 [22.59, 33.56] | 164 / 1,277 | +7.75 [+4.89, +10.76] |
| lean-050 | 1,588 / 2,920 | 31.36 [26.32, 36.50] | 164 / 1,277 | +10.73 [+7.74, +13.87] |
| lean-100 | 1,966 / 2,920 | 42.73 [37.65, 47.89] | 164 / 1,277 | +21.38 [+17.45, +25.53] |
| lean-ties † | 1,126 / 2,920 | 19.09 [14.10, 24.35] | 144 / 1,126 | +1.15 [-1.00, +3.38] |
| lean-routed | 1,307 / 2,920 | 28.84 [23.24, 34.79] | 163 / 1,270 | +8.66 [+5.86, +11.58] |
| lean-adaptive-100 | 1,588 / 2,920 | 29.53 [24.65, 34.67] | 164 / 1,278 | +8.06 [+5.21, +11.03] |
| lean-adaptive-125 | 1,616 / 2,920 | 32.43 [27.30, 37.80] | 164 / 1,278 | +11.27 [+8.35, +14.36] |
| lean-adaptive-08 | 1,234 / 2,920 | 31.93 [26.09, 37.93] | 158 / 1,232 | +12.66 [+9.69, +15.86] |
| lean-serial-iso † | 987 / 2,920 | 19.96 [14.40, 25.71] | 125 / 987 | +0.81 [-1.31, +2.91] |

† These grades precede the TIES and Serial ISO skips under the miniF2F eligibility rule.

Archived score record and FineStore commits `s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/lean-evals/proofnet-partial-20261229.json`. [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsnowball-v02-merge-20261226%2Flean-evals%2Fproofnet-partial-20261229.json)

### Follow-up run IDs

- **control** `policy-marin-2026-12-10-sv02m-control-gpqa-diamond-ccf37971e39f230a09561dac5566f5f8-f5d4ef06295f-dirty7f696a9b06e1-a1`, `policy-marin-2026-12-10-sv02m-control-genomeqa-516b7a2610ba35c8cf39fe4cea1cd9c8-f5d4ef06295f-dirty7f696a9b06e1-a1`, `policy-marin-2026-12-10-sv02m-control-ds-1000-f3414d8319efa0f112493afe96018400-f5d4ef06295f-dirty7f696a9b06e1-a1`, `policy-marin-2026-12-10-sv02m-control-swebench-multilingual-373d795fdea934541440baf715e9edcf-f5d4ef06295f-dirty7f696a9b06e1-a1`, `sv02m-control-compiler-minif2f-compiler-avg8-b7fc870e350358408c2d2629e79044c1`, `sv02m-control-compiler-proofnet-verified-compiler-avg8-14302471546750d89aa42efc0bc7b181`, `sv02m-control-one-reply-daytona10-minif2f-avg8-7a5308c2afba5451a4511846d6f3c92c`
- **lean-025** `policy-marin-2026-12-10-sv02m-lean-025-gpqa-diamond-08c2399c4dde125eb371712e66164684-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-025-genomeqa-574e94fc3872af247d3fc81a5b6ddbf9-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-025-ds-1000-28330ea409665f3969554d818eefa1d6-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-025-swebench-multilingual-3ea5a1406abe847a5d537f517c8c31ad-165c7a9bb254-a1`, `sv02m-lean-025-compiler-minif2f-compiler-avg8-762d7902fec055d8add7aa3c9536ec4c`, `sv02m-lean-025-compiler-proofnet-verified-compiler-avg8-72d9a2ed47d954c4b7fe8712a0370d6d`, `sv02m-lean-025-one-reply-daytona10-minif2f-avg8-2f8502c8266b5ca4ba4b25455c187c80`
- **lean-050** `policy-marin-2026-12-10-sv02m-lean-050-ds-1000-3b9ffdbf2db0053146b9db3d6ca81356-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-050-swebench-multilingual-9f3158e25c9d32e39986bbf80aee6358-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-050-gpqa-diamond-b1ed80dbace57580411d05da3b79ce8e-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-050-genomeqa-14289305290306f5395fa8d913239bc5-165c7a9bb254-a1`, `sv02m-lean-050-compiler-minif2f-compiler-avg8-207370d4eb3a57e8adf1ddb1dbaeedd3`, `sv02m-lean-050-compiler-proofnet-verified-compiler-avg8-0a8e0457249c56b593485897adcc753f`, `sv02m-lean-050-one-reply-daytona10-minif2f-avg8-41fd3645c13e5d00a4e3c4e94fce6a63`
- **lean-100** `policy-marin-2026-12-10-sv02m-lean-100-gpqa-diamond-4a8c33ab9119ca738da3fd23b613ea20-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-100-genomeqa-7628689a685d36b65475fee5da4c72fb-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-100-ds-1000-ed052ee082159cd18d393a1fca34e799-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-100-swebench-multilingual-b45fa3a01844d8ea56245df6ab7bfcdb-165c7a9bb254-a1`, `sv02m-lean-100-compiler-minif2f-compiler-avg8-ab7e322946b15b09be4684f6e7ea8ae4`, `sv02m-lean-100-compiler-proofnet-verified-compiler-avg8-09bf7d634abd5135a24b50c919c8e2b8`, `sv02m-lean-100-one-reply-daytona10-minif2f-avg8-599ef1dfd6f55561b218abaf7744a173`
- **lean-adaptive-08** `policy-marin-2026-12-10-sv02m-lean-adaptive-08-gpqa-diamond-288ab541fbd0faea05168e7b6ee07c8c-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-08-genomeqa-0c8a800aa452e1643eb3dfa5e20c49f3-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-08-ds-1000-8997d0fc58480f8abee56be58d82dab6-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-08-swebench-multilingual-665cd46d878f2bd87474fea051e9d2d1-165c7a9bb254-a1`, `sv02m-lean-adaptive-08-compiler-minif2f-compiler-avg8-f19bd3cf9c075fea8172afa1041ad643`, `sv02m-lean-adaptive-08-compiler-proofnet-verified-compiler-avg8-740ad68f663656b5a19f13c798737687`, `sv02m-lean-adaptive-08-one-reply-daytona10-minif2f-avg8-ed475272e3435f1eab0443edfee1bd68`
- **lean-adaptive-100** `policy-marin-2026-12-10-sv02m-lean-adaptive-100-gpqa-diamond-54c31d8a0c523aab341edcd524a53b77-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-100-ds-1000-37a65e8307539974534d114b0940f732-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-100-swebench-multilingual-ede5f3a58dcccde0643928d607a27ea6-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-100-genomeqa-3ad5c1c87f2a407158f8150e19cfb58e-165c7a9bb254-a1`, `sv02m-lean-adaptive-100-compiler-minif2f-compiler-avg8-b00158a21e72537ba841290fae3c8785`, `sv02m-lean-adaptive-100-compiler-proofnet-verified-compiler-avg8-90209985a5795a8295f8c557e3817e6e`, `sv02m-lean-adaptive-100-one-reply-daytona10-minif2f-avg8-7431a060422459079b95793c44389a39`
- **lean-adaptive-125** `policy-marin-2026-12-10-sv02m-lean-adaptive-125-gpqa-diamond-829015e11add05cd24d59a8edd4beb21-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-125-genomeqa-eb01e4eec62bed6fa6cb32b139a7edd2-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-125-ds-1000-39376a9d9020c61554842227138fd423-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-adaptive-125-swebench-multilingual-853113b29813598b930cbb3bbf510885-165c7a9bb254-a1`, `sv02m-lean-adaptive-125-compiler-minif2f-compiler-avg8-12535939c4ac5dfeb62dc690a153100e`, `sv02m-lean-adaptive-125-compiler-proofnet-verified-compiler-avg8-3ad242005c3e5095b6f7b42e610e9803`, `sv02m-lean-adaptive-125-one-reply-daytona10-minif2f-avg8-f897d4c8db5e57d8a949fd84d5f79c30`
- **lean-routed** `policy-marin-2026-12-10-sv02m-lean-routed-gpqa-diamond-663119500108d7d3dbd2e515cd17b9f1-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-routed-genomeqa-d6a3196ba19ef1ce62cd136097c03610-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-routed-ds-1000-eed123c232e423d1ea7f0dfc8fc744b4-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-routed-swebench-multilingual-7125133318f7feadae5df62de8a4193d-165c7a9bb254-a1`, `sv02m-lean-routed-compiler-minif2f-compiler-avg8-58e9aae2a9765ddf89f3c6081a71ce1b`, `sv02m-lean-routed-compiler-proofnet-verified-compiler-avg8-44aeb91f13fa54d1922c4482d777bb4f`, `sv02m-lean-routed-one-reply-daytona10-minif2f-avg8-756e870a6e245dfc95e4e0c5ee25e15b`
- **lean-serial-iso** `policy-marin-2026-12-10-sv02m-lean-serial-iso-gpqa-diamond-e3ed21b540162d2f1571fa28cfd9ece1-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-serial-iso-genomeqa-42581598d797675535cde2441d4c89f9-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-serial-iso-ds-1000-07617e0b1af0c594be5de8a1350c17c0-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-serial-iso-swebench-multilingual-8ee61887f81738056d7bdfdbae624045-165c7a9bb254-a1`, `sv02m-lean-serial-iso-compiler-minif2f-compiler-avg8-19af3e5ae03a546fb8353452c651d717`, `sv02m-lean-serial-iso-compiler-proofnet-verified-compiler-avg8-04f4269e5fdb5a058513ced391343f69`, `sv02m-lean-serial-iso-one-reply-daytona10-minif2f-avg8-28cef9b5b57159efa5f09b6feaac31cf`
- **lean-ties** `policy-marin-2026-12-10-sv02m-lean-ties-gpqa-diamond-8092ed8aa7ea16f687e57d08bc38b150-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-ties-genomeqa-08cdc0c87b2a501515a54137e7f7a49b-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-ties-ds-1000-2fabb5429529edcfc2188cb653986856-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-lean-ties-swebench-multilingual-881804197d995f548f08c42ddd1d84d4-165c7a9bb254-a1`, `sv02m-lean-ties-compiler-minif2f-compiler-avg8-dad7de58d57a57ceb7ec965fb1ef875a`, `sv02m-lean-ties-compiler-proofnet-verified-compiler-avg8-2608d9df78b35ed69694ae7fb5321931`, `sv02m-lean-ties-one-reply-daytona10-minif2f-avg8-52b023efc0a255c5ae1fb664c7985bbf`
- **m1-adaptive-08** `policy-marin-2026-12-10-sv02m-m1-adaptive-08-gpqa-diamond-5bedac68d26597c848eb6a5a07139eb9-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-08-genomeqa-dd015141701065225b58a1e50a6f5e4b-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-08-ds-1000-ed259c94ac68330aa3071ec7af8275b2-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-08-swebench-multilingual-317a8ca374449706f1ae1f4ade9f1627-165c7a9bb254-a1`
- **m1-adaptive-100** `policy-marin-2026-12-10-sv02m-m1-adaptive-100-gpqa-diamond-36f035542cc56b74ad25d8ad865c1fab-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-100-genomeqa-fb79def24bcfaa1a296558acd20e6e9d-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-100-ds-1000-e12d0001924c33594d10efb207927b2e-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-100-swebench-multilingual-65e26240e7a6b54cf0794c2bc9677929-165c7a9bb254-a1`
- **m1-adaptive-125** `policy-marin-2026-12-10-sv02m-m1-adaptive-125-gpqa-diamond-179d73490b2a73a87effa6e0e7636908-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-125-genomeqa-144fe32e9eb0f366b91ebd9d42441d4f-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-125-ds-1000-61673912e077e0d5bd85cb0e9da47006-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-adaptive-125-swebench-multilingual-16c6c5fd713c4bb42106e6bb250e17bb-165c7a9bb254-a1`
- **m1-serial-iso** `policy-marin-2026-12-10-sv02m-m1-serial-iso-gpqa-diamond-7b77e0cec8157add520f6dec1b654a2d-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-serial-iso-genomeqa-42e48c6cbe90f67ad6b7ab4e6261acfc-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-serial-iso-ds-1000-ec07885ab7b9200408738c9047870042-165c7a9bb254-a1`, `policy-marin-2026-12-10-sv02m-m1-serial-iso-swebench-multilingual-b1faa1fb930f10a9db82010eda0099eb-165c7a9bb254-a1`

## Evaluation coverage on December 27

At 02:34 Eastern on December 28, all **88 requested December records** and **all 10 Lean one-reply records** were valid. All 20 Lean compiler cells were running. The lane covers four of the 23 December card benchmarks per variant. V / R / I means valid / running or queued / invalid.

| Variant | Valid | Running or queued | Invalid | Not launched | Lean V / R / I |
|---|---:|---:|---:|---:|---:|
| control | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| m1-a | 4 | 0 | 0 | 19 | — |
| m1-b | 4 | 0 | 0 | 19 | — |
| m1-c | 4 | 0 | 0 | 19 | — |
| m1-d | 4 | 0 | 0 | 19 | — |
| m1-e | 4 | 0 | 0 | 19 | — |
| m1-f | 4 | 0 | 0 | 19 | — |
| m1-g | 4 | 0 | 0 | 19 | — |
| m1-ties | 4 | 0 | 0 | 19 | — |
| m1-adaptive-100 | 4 | 0 | 0 | 19 | — |
| m1-adaptive-125 | 4 | 0 | 0 | 19 | — |
| m1-adaptive-08 | 4 | 0 | 0 | 19 | — |
| m1-serial-iso | 4 | 0 | 0 | 19 | — |
| lean-025 | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-050 | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-100 | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-ties | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-routed | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-adaptive-100 | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-adaptive-125 | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-adaptive-08 | 4 | 0 | 0 | 19 | 1 / 2 / 0 |
| lean-serial-iso | 4 | 0 | 0 | 19 | 1 / 2 / 0 |

## M1-d full December comparison

M1-d improved the December suite average by **2.67 percentage points** (paired 95% CI **+1.60 to +3.75**) against Snowball v0.2. All 23 families passed the frozen policy verifier. Five families improved, zero regressed, and 18 had intervals that included zero. The largest gains were FrontierScience Olympiad (+19.00 pp), SuperGPQA (+8.04 pp), SWE-Bench Pro Hard (+7.84 pp), LiveCodeBench (+6.16 pp), and GPQA-Diamond (+5.22 pp).

The GPQA-Diamond gain supports partial knowledge recovery. GenomeQA improved by 1.38 pp (95% CI −0.37 to +3.17), leaving that recovery unresolved. DS-1000 scored −1.00 pp on the frozen rerun (95% CI −7.50 to +5.50), compared with +12.00 pp in the four-family screen. The suite supports M1-d as a better overall model on this evaluation. The intervals measure uncertainty across items from one run per model.

| Benchmark | M1-d | v0.2 | Paired items | Paired delta [95% CI], pp | Result |
|---|---:|---:|---:|---:|---|
| arc-agi-2 | 3.06% | 2.08% | 167 | +0.97 [-2.04, +4.17] | tie |
| ds-1000 | 43.50% | 44.50% | 200 | -1.00 [-7.50, +5.50] | tie |
| facts-grounding-v2 | 24.53% | 23.71% | 856 | +0.82 [-2.45, +3.97] | tie |
| frontierscience-olympiad | 55.00% | 36.00% | 100 | +19.00 [+9.00, +29.00] | win |
| frontierscience-research | 6.67% | 1.67% | 60 | +5.00 [+0.00, +11.67] | tie |
| genomeqa | 34.52% | 33.13% | 5,200 | +1.38 [-0.37, +3.17] | tie |
| gpqa-diamond | 75.42% | 70.20% | 198 | +5.22 [+1.85, +8.75] | win |
| ifbench | 51.67% | 52.33% | 300 | -0.67 [-6.67, +5.33] | tie |
| imo-answerbench | 78.07% | 78.88% | 399 | -0.81 [-3.13, +1.57] | tie |
| imo-proofbench | 42.26% | 43.45% | 60 | -1.19 [-5.95, +3.39] | tie |
| livecodebench | 86.73% | 80.57% | 1,055 | +6.16 [+4.17, +8.15] | win |
| longbench-v2 | 42.35% | 43.14% | 503 | -0.80 [-5.37, +3.78] | tie |
| mrcr | 29.34% | 28.42% | 1,196 | +0.92 [-1.10, +2.95] | tie |
| multichallenge | 39.10% | 38.72% | 266 | +0.38 [-6.39, +6.77] | tie |
| ot-tblite | 29.34% | 30.55% | 100 | -1.20 [-7.86, +5.52] | tie |
| pdbthink | 26.32% | 27.49% | 88 | -1.17 [-6.11, +3.89] | tie |
| physics-verified | 61.79% | 57.97% | 602 | +3.82 [+0.00, +7.64] | tie |
| simpleqa-verified | 10.00% | 8.40% | 1,000 | +1.60 [-0.30, +3.50] | tie |
| supergpqa-2500 | 50.84% | 42.80% | 2,500 | +8.04 [+6.40, +9.76] | win |
| swebench-multilingual | 34.00% | 33.00% | 100 | +1.00 [-8.00, +10.00] | tie |
| swebench-pro-hard | 15.69% | 7.84% | 51 | +7.84 [+1.96, +15.69] | win |
| swebench-science | 11.02% | 7.63% | 118 | +3.39 [-0.85, +8.47] | tie |
| tb2 | 17.11% | 14.34% | 89 | +2.68 [-1.58, +7.31] | tie |

The score columns are the official primary scores. Deltas use matched trials and 10,000 paired bootstrap draws clustered by item, including all repeats. The aggregate gives every family equal weight. An interval containing zero counts as a tie. Intervals are pointwise.

- Paired results `s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/december-m1d-paired.json` [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsnowball-v02-merge-20261226%2Fdecember-m1d-paired.json)
- M1-d primary score export `s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/december-m1d-primary-scores.json` [Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-rno2a%2Fmarin%2Fexperiments%2Fsnowball-v02-merge-20261226%2Fdecember-m1d-primary-scores.json)

## ProofNet screening on December 29

ProofNet eligibility requires a paired 95% interval strictly above zero on at least one miniF2F protocol. Seven variants qualified on the sealed one-reply protocol. Lean TIES did not qualify on either protocol. Its one-reply delta was +0.31 pp [−1.49, +2.10]. Its compiler delta was −1.01 pp [−3.08, +0.95] on 1,686 matched trials across 216 theorems. The compiler comparison is provisional because the control archive had 1,686 of 1,952 grades. The standalone TIES ProofNet root was cancelled. Serial ISO also did not qualify. Its one-reply delta was +1.18 pp [−0.77, +3.12]. Its compiler delta was +0.53 pp [−1.48, +2.56] on the same provisional 1,686-trial control comparison. Its standalone ProofNet retry was cancelled. Control ProofNet and the seven eligible variants remain in the matrix.

## ProofNet throughput after the December 29 handoff

All retained ProofNet cells resumed their original archives in Reno with 48 concurrent trials and two H100×8 inference replicas using identical serving settings. The before window spans roughly one hour. The 08:46 Eastern after sample covers 101–120 minutes per run, beginning with the first archive sample at concurrency 48. Linear ETAs use the observed rate for the remaining grades.

| ProofNet arm | Before grades/h | After grades/h | After window | Graded | ETA from after rate |
|---|---:|---:|---:|---:|---:|
| control | 18 | 54 | 105 min | 930/2,920 | 36.7 h |
| lean-025 | 32 | 36 | 101 min | 1,131/2,920 | 49.9 h |
| lean-050 | 41 | 50 | 101 min | 1,187/2,920 | 35.0 h |
| lean-100 | 40 | 63 | 120 min | 1,530/2,920 | 21.9 h |
| lean-routed | 31 | 53 | 105 min | 933/2,920 | 37.5 h |
| lean-adaptive-100 | 48 | 61 | 101 min | 1,216/2,920 | 28.0 h |
| lean-adaptive-125 | 44 | 58 | 101 min | 1,214/2,920 | 29.2 h |
| lean-adaptive-08 | 30 | 60 | 101 min | 881/2,920 | 33.8 h |

All eight retained cells graded faster in the longer sample. The longest projected runtime fell from about 115 hours at the before rates to 50 hours. Lean 0.25’s first 30-minute window contained six completions. Both replicas had at least 98.8% GPU SM utilization in a five-second probe, and the evaluator used two CPU cores and 21 GiB of 160 GiB with zero throttled periods. The measured 0.25 pace rose to 36 grades per hour as its trials completed. Rates can change as the runs move through their remaining trials.

## ProofNet concurrency baseline on December 29

The benchmark uses 2,920 trials per variant. The baseline window ran from 10:56
to 12:13 Eastern with 48 trial slots and two H100×8 replicas per variant. The
ETA divides the remaining grades by the observed rate. Output length counts all
generated tokens across the agent's turns in completed trials.

| Variant | Graded | Grades/hour | ETA (h) | Mean output tokens per trial |
|---|---:|---:|---:|---:|
| control | 1,090 | 51.3 | 35.7 | 207,501 |
| lean-025 | 1,350 | 41.2 | 38.1 | 220,237 |
| lean-050 | 1,401 | 54.4 | 27.9 | 213,222 |
| lean-100 | 1,812 | 68.4 | 16.2 | 167,964 |
| lean-routed | 1,110 | 63.0 | 28.7 | 208,198 |
| lean-adaptive-100 | 1,400 | 49.8 | 30.6 | 215,305 |
| lean-adaptive-125 | 1,437 | 67.6 | 21.9 | 211,181 |
| lean-adaptive-08 | 1,051 | 39.6 | 47.1 | 208,182 |

Each replica was sampled four times over approximately 21 seconds. The running
column is the mean across samples and all DP ranks. Waiting is the peak summed
queue, KV is the peak across ranks, and token throughput uses the change in
the summed generation counter. The frozen engine uses TP1, DP8, and expert
parallelism. The largest observed per-rank KV usage was 23.66%, with zero
waiting requests on every replica.

| Variant | Replica | Running | Waiting | Peak KV (%) | Output tokens/s |
|---|---:|---:|---:|---:|---:|
| control | 0 | 17.75 | 0 | 12.97 | 1,641 |
| control | 1 | 29.50 | 0 | 23.66 | 2,038 |
| lean-025 | 0 | 23.00 | 0 | 15.42 | 1,964 |
| lean-025 | 1 | 22.00 | 0 | 11.51 | 1,735 |
| lean-050 | 0 | 26.00 | 0 | 12.83 | 2,111 |
| lean-050 | 1 | 20.25 | 0 | 16.62 | 1,678 |
| lean-100 | 0 | 28.50 | 0 | 17.55 | 1,590 |
| lean-100 | 1 | 14.25 | 0 | 8.35 | 963 |
| lean-adaptive-08 | 0 | 20.00 | 0 | 14.38 | 1,710 |
| lean-adaptive-08 | 1 | 25.75 | 0 | 19.10 | 1,626 |
| lean-adaptive-100 | 0 | 13.00 | 0 | 9.05 | 1,278 |
| lean-adaptive-100 | 1 | 32.50 | 0 | 19.29 | 1,674 |
| lean-adaptive-125 | 0 | 15.50 | 0 | 10.90 | 1,246 |
| lean-adaptive-125 | 1 | 31.50 | 0 | 16.66 | 2,325 |
| lean-routed | 0 | 15.75 | 0 | 6.23 | 1,725 |
| lean-routed | 1 | 31.00 | 0 | 15.04 | 2,511 |

### Full compiler miniF2F control

The control sealed 1,952 trials across 244 theorems on December 29. With the full paired compiler baseline, TIES was −0.46 pp [−2.31, +1.33] and Serial ISO was +0.51 pp [−1.28, +2.36]. Both paired intervals include zero. Their ProofNet skips stand.

### ProofNet progress through 13:35 Eastern

The baseline used 10:56–12:13 Eastern. The seven continuing Reno runs used
48 trial slots in the 12:13–13:35 follow-up window. Their projected times
divide remaining trials by the observed rate. Lean 0.25 is awaiting the
128-slot pilot.

| Variant | Grades of 2,920 | Baseline grades/hour | Current grades/hour | ETA (h) |
|---|---:|---:|---:|---:|
| Control | 1,175 | 51.3 | 62.8 | 27.8 |
| Lean 0.25 | 1,351 | 41.2 | Pending | Pending |
| Lean 0.50 | 1,487 | 54.4 | 63.6 | 22.5 |
| Lean 1.00 | 1,872 | 68.4 | 44.3 | 23.6 |
| Routed | 1,189 | 63.0 | 58.4 | 29.6 |
| Adaptive-100 | 1,481 | 49.8 | 59.9 | 24.0 |
| Adaptive-125 | 1,513 | 67.6 | 56.2 | 25.0 |
| Adaptive-08 | 1,129 | 39.6 | 57.6 | 31.1 |

Both 08a GB200 replicas reached readiness. The frozen local grader needs
amd64 OCI support, and the USERNS CPU canary also landed on aarch64. The
02a fallback copied and verified the same checkpoint, corpus, and archived
trials. Kueue held both batch-priority H100 replica requests on GPU quota.
