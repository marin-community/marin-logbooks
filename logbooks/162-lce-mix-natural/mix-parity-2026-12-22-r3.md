# Built parity of the 200B LCE mix, revision r3 (measured 2026-12-22)

Measured by `/benfeuer/lcemix-stats-r3` (`python experiments/lce_mix_natural/mix.py stats`) against
every cache the mix reads after the second #161 band top-up (v5): 92 cuts, 149 cut-stage rows.
Published artifact: `s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22-r3/` (`length_stats.json`,
`data.json`, `data-262k.json`, `mix/SUMMARY.md`); the table below is what `/benfeuer/lcemix-mixman-r3`
printed from that published artifact.

## What changed from r2

The #161 lane published `prod_v1_band_topup_v5`: 1.156B measured Marin tokens in 5,803 contexts, all
inside (131,072, 262,144]. It is tokenized into a third B2 cache
(`.../caches/crossrepo/prod_v1_band_topup_v5@2026.12.22`, 5,803 documents) and enters the mix as two
extra cuts — the 128k stage's (128k, 256k] cut and the 256k stage's 131k+ cut — so B2's target is
re-split by measured supply across all three caches. Nothing is resampled, capped, stitched or
duplicated.

| B2 stage | r2 supply (B) | r3 supply (B) | r2 passes | r3 passes |
| --- | --- | --- | --- | --- |
| 32k | 6.21 | 6.21 | 0.97 | 0.97 |
| 64k | 16.51 | 16.51 | 0.55 | 0.55 |
| 128k | 9.33 | 10.49 | 1.07 | **0.95** |
| 256k | 9.39 | 10.55 | 0.53 | 0.47 |

## Totals

| component | planned (B) | §3 target (B) | passes by stage |
| --- | --- | --- | --- |
| A | 90.01 | 90.0 | 0.30 - 0.87 |
| B1 | 29.99 | 30.0 | 0.27 - 0.63 |
| B2 | 30.00 | 30.0 | 0.47 - 0.97 |
| C | 30.00 | 30.0 | 0.97 |
| D | 19.99 | 20.0 | 0.04 - 0.20 |
| **total** | **199.99** | **200.0** | |

Stage totals: 32k 49.99B, 64k 60.00B, 128k 60.00B, 256k 29.99B — the §3 curriculum 50/60/60/30.

## Per component and stage

| component | stage | supply (B) | planned (B) | passes |
| --- | --- | --- | --- | --- |
| A | 32k | 63.50 | 20.00 | 0.31 |
| A | 64k | 47.99 | 27.00 | 0.56 |
| A | 128k | 34.63 | 30.00 | 0.87 |
| A | 256k | 43.60 | 13.01 | 0.30 |
| B1 | 32k | 32.74 | 9.00 | 0.27 |
| B1 | 64k | 22.06 | 8.99 | 0.41 |
| B1 | 128k | 19.15 | 8.01 | 0.42 |
| B1 | 256k | 6.36 | 3.99 | 0.63 |
| B2 | 32k | 6.21 | 6.00 | 0.97 |
| B2 | 64k | 16.51 | 9.00 | 0.55 |
| B2 | 128k | 10.49 | 9.99 | 0.95 |
| B2 | 256k | 10.55 | 5.00 | 0.47 |
| C | 32k | 5.17 | 5.00 | 0.97 |
| C | 64k | 9.29 | 9.01 | 0.97 |
| C | 128k | 10.31 | 10.00 | 0.97 |
| C | 256k | 6.19 | 5.99 | 0.97 |
| D | 32k | 50.33 | 9.99 | 0.20 |
| D | 64k | 50.33 | 6.00 | 0.12 |
| D | 128k | 50.33 | 2.00 | 0.04 |
| D | 256k | 50.33 | 2.00 | 0.04 |

## Deviations that matter

1. **No cut in the mix is above one pass.** The highest is 0.97, on B2's 32k cut and on every C cut.
   r1's 6.90-pass B2 32k cut and r2's 1.07-pass B2 128k cut are both retired.
2. **B2's 128k stage is 0.95 passes**: 10.49B of supply (6.81 prod_v1 + 2.52 first top-up + 1.16 v5)
   against a 10.0B target, matching the coordinator's own expectation of about 10.49B.
3. **The 22.5B multilingual share is still 0.00B.** No `finepdfs` language subset is in the A band
   plan; closing it is a re-planned A band-0 build, not a reallocation.
4. **Planned tokens are unchanged** from r1 and r2 (A 90.01 / B1 29.99 / B2 30.00 / C 30.00 / D 19.99 =
   199.99B; stages 49.99 / 60.00 / 60.00 / 29.99), so r3 changes supply, not the decided shares.

## Full parity table

| stage | component | cache | documents | supply (B) | planned (B) | passes | weight |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32k | A | institutional_books__32k | (32,768, 65,536] | 0.80 | 0.25 | 0.31 | 0.0050 |
| 32k | A | dolma4pdfs__32k | (32,768, 65,536] | 38.44 | 12.10 | 0.31 | 0.2421 |
| 32k | A | finepdfs__32k | (32,768, 65,536] | 20.88 | 6.58 | 0.31 | 0.1315 |
| 32k | A | sec-edgar__32k | (32,768, 65,536] | 0.61 | 0.19 | 0.31 | 0.0039 |
| 32k | A | ghalogs_public__32k | (32,768, 65,536] | 2.23 | 0.70 | 0.31 | 0.0141 |
| 32k | A | cp_project_gutenberg__32k | (32,768, 65,536] | 0.07 | 0.02 | 0.31 | 0.0005 |
| 32k | A | cp_pre_1929_books__32k | (32,768, 65,536] | 0.15 | 0.05 | 0.31 | 0.0010 |
| 32k | A | cp_doab__32k | (32,768, 65,536] | 0.02 | 0.01 | 0.31 | 0.0002 |
| 32k | A | cp_library_of_congress__32k | (32,768, 65,536] | 0.16 | 0.05 | 0.31 | 0.0010 |
| 32k | A | cp_biodiversity__32k | (32,768, 65,536] | 0.09 | 0.03 | 0.31 | 0.0006 |
| 32k | A | cp_caselaw__32k | (32,768, 65,536] | 0.05 | 0.02 | 0.31 | 0.0003 |
| 32k | B1 | swe-rebench-contree__32k | (32,768, 65,536] | 4.07 | 1.12 | 0.27 | 0.0224 |
| 32k | B1 | starcoder2_documentation__32k | (32,768, 65,536] | 0.07 | 0.02 | 0.27 | 0.0004 |
| 32k | B1 | starcoder2_ir_cpp__32k | (32,768, 65,536] | 5.68 | 1.56 | 0.27 | 0.0312 |
| 32k | B1 | starcoder2_ir_python__32k | (32,768, 65,536] | 0.89 | 0.24 | 0.27 | 0.0049 |
| 32k | B1 | starcoder2_ir_rust__32k | (32,768, 65,536] | 0.38 | 0.11 | 0.27 | 0.0021 |
| 32k | B1 | starcoder2_ir_low_resource__32k | (32,768, 65,536] | 0.36 | 0.10 | 0.27 | 0.0020 |
| 32k | B1 | eai-taxonomy-code-w-dclm__32k | (32,768, 65,536] | 19.46 | 5.35 | 0.27 | 0.1069 |
| 32k | B1 | dolma_code_prose__32k | (32,768, 65,536] | 1.83 | 0.50 | 0.27 | 0.0100 |
| 32k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.01 | 0.20 | 0.0002 |
| 32k | D | dolma4pdfs_replay | (-1, 32,768] | 18.80 | 3.73 | 0.20 | 0.0747 |
| 32k | D | finepdfs_replay | (-1, 32,768] | 15.59 | 3.10 | 0.20 | 0.0619 |
| 32k | D | sec-edgar_replay | (-1, 32,768] | 0.63 | 0.13 | 0.20 | 0.0025 |
| 32k | D | ghalogs_public_replay | (-1, 32,768] | 0.33 | 0.07 | 0.20 | 0.0013 |
| 32k | D | cp_project_gutenberg_replay | (-1, 32,768] | 0.01 | 0.00 | 0.20 | 0.0000 |
| 32k | D | cp_pre_1929_books_replay | (-1, 32,768] | 0.01 | 0.00 | 0.20 | 0.0001 |
| 32k | D | cp_doab_replay | (-1, 32,768] | 0.02 | 0.00 | 0.20 | 0.0001 |
| 32k | D | cp_library_of_congress_replay | (-1, 32,768] | 0.02 | 0.00 | 0.20 | 0.0001 |
| 32k | D | cp_biodiversity_replay | (-1, 32,768] | 0.01 | 0.00 | 0.20 | 0.0000 |
| 32k | D | cp_caselaw_replay | (-1, 32,768] | 0.41 | 0.08 | 0.20 | 0.0016 |
| 32k | D | swe-rebench-contree_replay | (-1, 32,768] | 0.24 | 0.05 | 0.20 | 0.0009 |
| 32k | D | starcoder2_documentation_replay | (-1, 32,768] | 0.01 | 0.00 | 0.20 | 0.0000 |
| 32k | D | starcoder2_ir_cpp_replay | (-1, 32,768] | 0.60 | 0.12 | 0.20 | 0.0024 |
| 32k | D | starcoder2_ir_python_replay | (-1, 32,768] | 0.06 | 0.01 | 0.20 | 0.0002 |
| 32k | D | starcoder2_ir_rust_replay | (-1, 32,768] | 0.00 | 0.00 | 0.20 | 0.0000 |
| 32k | D | starcoder2_ir_low_resource_replay | (-1, 32,768] | 0.03 | 0.01 | 0.20 | 0.0001 |
| 32k | D | eai-taxonomy-code-w-dclm_replay | (-1, 32,768] | 12.29 | 2.44 | 0.20 | 0.0488 |
| 32k | D | dolma_code_prose_replay | (-1, 32,768] | 1.21 | 0.24 | 0.20 | 0.0048 |
| 32k | B2 | crossrepo_prod_v1_topup__32k | (32,768, 65,536] | 0.87 | 0.84 | 0.97 | 0.0169 |
| 32k | B2 | crossrepo_band_topup__32k | (32,768, 65,536] | 5.34 | 5.16 | 0.97 | 0.1031 |
| 32k | C | synth_instance_recall__32k | (0, inf) | 2.06 | 1.99 | 0.97 | 0.0398 |
| 32k | C | synth_state_tracking__32k | (0, inf) | 0.78 | 0.76 | 0.97 | 0.0152 |
| 32k | C | synth_aggregation__32k | (0, inf) | 0.79 | 0.76 | 0.97 | 0.0153 |
| 32k | C | synth_doc_qa__32k | (0, inf) | 0.74 | 0.72 | 0.97 | 0.0143 |
| 32k | C | synth_structure_queries__32k | (0, inf) | 0.80 | 0.77 | 0.97 | 0.0155 |
| 64k | B1 | swe-rebench-contree__64k | (65,536, 131,072] | 5.84 | 2.38 | 0.41 | 0.0397 |
| 64k | B1 | starcoder2_documentation__64k | (65,536, 131,072] | 0.08 | 0.03 | 0.41 | 0.0006 |
| 64k | B1 | starcoder2_ir_cpp__64k | (65,536, 131,072] | 1.56 | 0.64 | 0.41 | 0.0106 |
| 64k | B1 | starcoder2_ir_python__64k | (65,536, 131,072] | 0.17 | 0.07 | 0.41 | 0.0012 |
| 64k | B1 | starcoder2_ir_rust__64k | (65,536, 131,072] | 0.43 | 0.17 | 0.41 | 0.0029 |
| 64k | B1 | starcoder2_ir_low_resource__64k | (65,536, 131,072] | 0.74 | 0.30 | 0.41 | 0.0050 |
| 64k | B1 | eai-taxonomy-code-w-dclm__64k | (65,536, 131,072] | 11.63 | 4.74 | 0.41 | 0.0791 |
| 64k | B1 | dolma_code_prose__64k | (65,536, 131,072] | 1.61 | 0.66 | 0.41 | 0.0109 |
| 64k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.01 | 0.12 | 0.0001 |
| 64k | D | dolma4pdfs_replay | (-1, 32,768] | 18.80 | 2.24 | 0.12 | 0.0373 |
| 64k | D | finepdfs_replay | (-1, 32,768] | 15.59 | 1.86 | 0.12 | 0.0310 |
| 64k | D | sec-edgar_replay | (-1, 32,768] | 0.63 | 0.08 | 0.12 | 0.0013 |
| 64k | D | ghalogs_public_replay | (-1, 32,768] | 0.33 | 0.04 | 0.12 | 0.0007 |
| 64k | D | cp_project_gutenberg_replay | (-1, 32,768] | 0.01 | 0.00 | 0.12 | 0.0000 |
| 64k | D | cp_pre_1929_books_replay | (-1, 32,768] | 0.01 | 0.00 | 0.12 | 0.0000 |
| 64k | D | cp_doab_replay | (-1, 32,768] | 0.02 | 0.00 | 0.12 | 0.0000 |
| 64k | D | cp_library_of_congress_replay | (-1, 32,768] | 0.02 | 0.00 | 0.12 | 0.0000 |
| 64k | D | cp_biodiversity_replay | (-1, 32,768] | 0.01 | 0.00 | 0.12 | 0.0000 |
| 64k | D | cp_caselaw_replay | (-1, 32,768] | 0.41 | 0.05 | 0.12 | 0.0008 |
| 64k | D | swe-rebench-contree_replay | (-1, 32,768] | 0.24 | 0.03 | 0.12 | 0.0005 |
| 64k | D | starcoder2_documentation_replay | (-1, 32,768] | 0.01 | 0.00 | 0.12 | 0.0000 |
| 64k | D | starcoder2_ir_cpp_replay | (-1, 32,768] | 0.60 | 0.07 | 0.12 | 0.0012 |
| 64k | D | starcoder2_ir_python_replay | (-1, 32,768] | 0.06 | 0.01 | 0.12 | 0.0001 |
| 64k | D | starcoder2_ir_rust_replay | (-1, 32,768] | 0.00 | 0.00 | 0.12 | 0.0000 |
| 64k | D | starcoder2_ir_low_resource_replay | (-1, 32,768] | 0.03 | 0.00 | 0.12 | 0.0001 |
| 64k | D | eai-taxonomy-code-w-dclm_replay | (-1, 32,768] | 12.29 | 1.47 | 0.12 | 0.0244 |
| 64k | D | dolma_code_prose_replay | (-1, 32,768] | 1.21 | 0.14 | 0.12 | 0.0024 |
| 64k | A | longmino_64k_128k__64k | (65,536, inf) | 47.99 | 27.00 | 0.56 | 0.4500 |
| 64k | B2 | crossrepo_prod_v1_topup__64k | (65,536, 131,072] | 16.51 | 9.00 | 0.55 | 0.1500 |
| 64k | C | synth_instance_recall__64k | (0, inf) | 3.71 | 3.59 | 0.97 | 0.0599 |
| 64k | C | synth_state_tracking__64k | (0, inf) | 1.41 | 1.37 | 0.97 | 0.0228 |
| 64k | C | synth_aggregation__64k | (0, inf) | 1.42 | 1.38 | 0.97 | 0.0230 |
| 64k | C | synth_doc_qa__64k | (0, inf) | 1.31 | 1.27 | 0.97 | 0.0211 |
| 64k | C | synth_structure_queries__64k | (0, inf) | 1.44 | 1.40 | 0.97 | 0.0233 |
| 128k | B1 | swe-rebench-contree__128k | (131,072, 262,144] | 8.77 | 3.66 | 0.42 | 0.0610 |
| 128k | B1 | starcoder2_documentation__128k | (131,072, 262,144] | 0.08 | 0.04 | 0.42 | 0.0006 |
| 128k | B1 | starcoder2_ir_cpp__128k | (131,072, 262,144] | 0.12 | 0.05 | 0.42 | 0.0008 |
| 128k | B1 | starcoder2_ir_python__128k | (131,072, 262,144] | 0.01 | 0.01 | 0.42 | 0.0001 |
| 128k | B1 | starcoder2_ir_rust__128k | (131,072, 262,144] | 0.04 | 0.02 | 0.42 | 0.0003 |
| 128k | B1 | starcoder2_ir_low_resource__128k | (131,072, 262,144] | 0.44 | 0.18 | 0.42 | 0.0031 |
| 128k | B1 | eai-taxonomy-code-w-dclm__128k | (131,072, 262,144] | 8.17 | 3.41 | 0.42 | 0.0568 |
| 128k | B1 | dolma_code_prose__128k | (131,072, 262,144] | 1.52 | 0.64 | 0.42 | 0.0106 |
| 128k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.00 | 0.04 | 0.0000 |
| 128k | D | dolma4pdfs_replay | (-1, 32,768] | 18.80 | 0.75 | 0.04 | 0.0124 |
| 128k | D | finepdfs_replay | (-1, 32,768] | 15.59 | 0.62 | 0.04 | 0.0103 |
| 128k | D | sec-edgar_replay | (-1, 32,768] | 0.63 | 0.03 | 0.04 | 0.0004 |
| 128k | D | ghalogs_public_replay | (-1, 32,768] | 0.33 | 0.01 | 0.04 | 0.0002 |
| 128k | D | cp_project_gutenberg_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 128k | D | cp_pre_1929_books_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 128k | D | cp_doab_replay | (-1, 32,768] | 0.02 | 0.00 | 0.04 | 0.0000 |
| 128k | D | cp_library_of_congress_replay | (-1, 32,768] | 0.02 | 0.00 | 0.04 | 0.0000 |
| 128k | D | cp_biodiversity_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 128k | D | cp_caselaw_replay | (-1, 32,768] | 0.41 | 0.02 | 0.04 | 0.0003 |
| 128k | D | swe-rebench-contree_replay | (-1, 32,768] | 0.24 | 0.01 | 0.04 | 0.0002 |
| 128k | D | starcoder2_documentation_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 128k | D | starcoder2_ir_cpp_replay | (-1, 32,768] | 0.60 | 0.02 | 0.04 | 0.0004 |
| 128k | D | starcoder2_ir_python_replay | (-1, 32,768] | 0.06 | 0.00 | 0.04 | 0.0000 |
| 128k | D | starcoder2_ir_rust_replay | (-1, 32,768] | 0.00 | 0.00 | 0.04 | 0.0000 |
| 128k | D | starcoder2_ir_low_resource_replay | (-1, 32,768] | 0.03 | 0.00 | 0.04 | 0.0000 |
| 128k | D | eai-taxonomy-code-w-dclm_replay | (-1, 32,768] | 12.29 | 0.49 | 0.04 | 0.0081 |
| 128k | D | dolma_code_prose_replay | (-1, 32,768] | 1.21 | 0.05 | 0.04 | 0.0008 |
| 128k | A | longmino_128k_256k__128k | (131,072, inf) | 34.63 | 30.00 | 0.87 | 0.5000 |
| 128k | B2 | crossrepo_prod_v1_topup__128k | (131,072, 262,144] | 6.81 | 6.49 | 0.95 | 0.1082 |
| 128k | B2 | crossrepo_band_topup__128k | (131,072, 262,144] | 2.52 | 2.40 | 0.95 | 0.0401 |
| 128k | B2 | crossrepo_band_topup_v5__128k | (131,072, 262,144] | 1.16 | 1.10 | 0.95 | 0.0184 |
| 128k | C | synth_instance_recall__128k | (0, inf) | 4.12 | 4.00 | 0.97 | 0.0667 |
| 128k | C | synth_state_tracking__128k | (0, inf) | 1.57 | 1.52 | 0.97 | 0.0254 |
| 128k | C | synth_aggregation__128k | (0, inf) | 1.58 | 1.53 | 0.97 | 0.0255 |
| 128k | C | synth_doc_qa__128k | (0, inf) | 1.44 | 1.40 | 0.97 | 0.0233 |
| 128k | C | synth_structure_queries__128k | (0, inf) | 1.60 | 1.55 | 0.97 | 0.0259 |
| 256k | B1 | swe-rebench-contree__256k | (262,144, inf) | 5.73 | 3.60 | 0.63 | 0.1201 |
| 256k | B1 | starcoder2_documentation__256k | (262,144, inf) | 0.04 | 0.02 | 0.63 | 0.0008 |
| 256k | B1 | eai-taxonomy-code-w-dclm__256k | (262,144, inf) | 0.35 | 0.22 | 0.63 | 0.0074 |
| 256k | B1 | dolma_code_prose__256k | (262,144, inf) | 0.24 | 0.15 | 0.63 | 0.0050 |
| 256k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.00 | 0.04 | 0.0001 |
| 256k | D | dolma4pdfs_replay | (-1, 32,768] | 18.80 | 0.75 | 0.04 | 0.0249 |
| 256k | D | finepdfs_replay | (-1, 32,768] | 15.59 | 0.62 | 0.04 | 0.0206 |
| 256k | D | sec-edgar_replay | (-1, 32,768] | 0.63 | 0.03 | 0.04 | 0.0008 |
| 256k | D | ghalogs_public_replay | (-1, 32,768] | 0.33 | 0.01 | 0.04 | 0.0004 |
| 256k | D | cp_project_gutenberg_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 256k | D | cp_pre_1929_books_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 256k | D | cp_doab_replay | (-1, 32,768] | 0.02 | 0.00 | 0.04 | 0.0000 |
| 256k | D | cp_library_of_congress_replay | (-1, 32,768] | 0.02 | 0.00 | 0.04 | 0.0000 |
| 256k | D | cp_biodiversity_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 256k | D | cp_caselaw_replay | (-1, 32,768] | 0.41 | 0.02 | 0.04 | 0.0005 |
| 256k | D | swe-rebench-contree_replay | (-1, 32,768] | 0.24 | 0.01 | 0.04 | 0.0003 |
| 256k | D | starcoder2_documentation_replay | (-1, 32,768] | 0.01 | 0.00 | 0.04 | 0.0000 |
| 256k | D | starcoder2_ir_cpp_replay | (-1, 32,768] | 0.60 | 0.02 | 0.04 | 0.0008 |
| 256k | D | starcoder2_ir_python_replay | (-1, 32,768] | 0.06 | 0.00 | 0.04 | 0.0001 |
| 256k | D | starcoder2_ir_rust_replay | (-1, 32,768] | 0.00 | 0.00 | 0.04 | 0.0000 |
| 256k | D | starcoder2_ir_low_resource_replay | (-1, 32,768] | 0.03 | 0.00 | 0.04 | 0.0000 |
| 256k | D | eai-taxonomy-code-w-dclm_replay | (-1, 32,768] | 12.29 | 0.49 | 0.04 | 0.0163 |
| 256k | D | dolma_code_prose_replay | (-1, 32,768] | 1.21 | 0.05 | 0.04 | 0.0016 |
| 256k | A | longmino_256k_512k__256k | (262,144, inf) | 19.30 | 5.76 | 0.30 | 0.1918 |
| 256k | A | longmino_512k_1M__256k | (262,144, inf) | 12.97 | 3.87 | 0.30 | 0.1289 |
| 256k | A | longmino_1M+__256k | (262,144, inf) | 11.33 | 3.38 | 0.30 | 0.1126 |
| 256k | B2 | crossrepo_prod_v1_topup__256k | (131,072, inf) | 6.86 | 3.25 | 0.47 | 0.1084 |
| 256k | B2 | crossrepo_band_topup__256k | (131,072, inf) | 2.53 | 1.20 | 0.47 | 0.0400 |
| 256k | B2 | crossrepo_band_topup_v5__256k | (131,072, inf) | 1.16 | 0.55 | 0.47 | 0.0183 |
| 256k | C | synth_instance_recall__256k | (0, inf) | 2.48 | 2.40 | 0.97 | 0.0801 |
| 256k | C | synth_state_tracking__256k | (0, inf) | 0.94 | 0.91 | 0.97 | 0.0304 |
| 256k | C | synth_aggregation__256k | (0, inf) | 0.95 | 0.92 | 0.97 | 0.0307 |
| 256k | C | synth_doc_qa__256k | (0, inf) | 0.86 | 0.83 | 0.97 | 0.0278 |
| 256k | C | synth_structure_queries__256k | (0, inf) | 0.96 | 0.93 | 0.97 | 0.0310 |
