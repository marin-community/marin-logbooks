# LCE 200B mix: measured band supply and parity

- caches measured: 164
- stage targets (B): 50, 60, 60, 30

| stage | component | cache | documents | supply (B) | planned (B) | passes | weight |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 32k | A | institutional_books__32k | (32,768, 65,536] | 0.80 | 0.19 | 0.24 | 0.0038 |
| 32k | A | dolma4pdfs__32k | (32,768, 65,536] | 38.43 | 9.08 | 0.24 | 0.1816 |
| 32k | A | finepdfs__32k | (32,768, 65,536] | 20.87 | 4.93 | 0.24 | 0.0986 |
| 32k | A | sec-edgar__32k | (32,768, 65,536] | 0.61 | 0.15 | 0.24 | 0.0029 |
| 32k | A | ghalogs_public__32k | (32,768, 65,536] | 2.23 | 0.53 | 0.24 | 0.0106 |
| 32k | A | cp_project_gutenberg__32k | (32,768, 65,536] | 0.07 | 0.02 | 0.24 | 0.0003 |
| 32k | A | cp_pre_1929_books__32k | (32,768, 65,536] | 0.15 | 0.04 | 0.24 | 0.0007 |
| 32k | A | cp_doab__32k | (32,768, 65,536] | 0.02 | 0.01 | 0.24 | 0.0001 |
| 32k | A | cp_library_of_congress__32k | (32,768, 65,536] | 0.16 | 0.04 | 0.24 | 0.0008 |
| 32k | A | cp_biodiversity__32k | (32,768, 65,536] | 0.09 | 0.02 | 0.24 | 0.0004 |
| 32k | A | cp_caselaw__32k | (32,768, 65,536] | 0.05 | 0.01 | 0.24 | 0.0002 |
| 32k | B1 | swe-rebench-contree__32k | (32,768, 65,536] | 4.07 | 1.12 | 0.28 | 0.0224 |
| 32k | B1 | starcoder2_documentation__32k | (32,768, 65,536] | 0.07 | 0.02 | 0.28 | 0.0004 |
| 32k | B1 | starcoder2_ir_cpp__32k | (32,768, 65,536] | 5.68 | 1.56 | 0.28 | 0.0313 |
| 32k | B1 | starcoder2_ir_python__32k | (32,768, 65,536] | 0.89 | 0.24 | 0.28 | 0.0049 |
| 32k | B1 | starcoder2_ir_rust__32k | (32,768, 65,536] | 0.38 | 0.11 | 0.28 | 0.0021 |
| 32k | B1 | starcoder2_ir_low_resource__32k | (32,768, 65,536] | 0.36 | 0.10 | 0.28 | 0.0020 |
| 32k | B1 | eai-taxonomy-code-w-dclm__32k | (32,768, 65,536] | 19.42 | 5.34 | 0.28 | 0.1069 |
| 32k | B1 | dolma_code_prose__32k | (32,768, 65,536] | 1.83 | 0.50 | 0.28 | 0.0101 |
| 32k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.01 | 0.20 | 0.0002 |
| 32k | D | dolma4pdfs_replay | (-1, 32,768] | 18.79 | 3.73 | 0.20 | 0.0747 |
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
| 32k | A | finepdfs_arb_Arab__32k | (32,768, 65,536] | 0.34 | 0.14 | 0.42 | 0.0028 |
| 32k | A | finepdfs_ces_Latn__32k | (32,768, 65,536] | 0.74 | 0.31 | 0.42 | 0.0062 |
| 32k | A | finepdfs_cmn_Hani__32k | (32,768, 65,536] | 0.59 | 0.25 | 0.42 | 0.0049 |
| 32k | A | finepdfs_deu_Latn__32k | (32,768, 65,536] | 0.61 | 0.26 | 0.42 | 0.0051 |
| 32k | A | finepdfs_fra_Latn__32k | (32,768, 65,536] | 0.58 | 0.24 | 0.42 | 0.0048 |
| 32k | A | finepdfs_hun_Latn__32k | (32,768, 65,536] | 0.49 | 0.20 | 0.42 | 0.0041 |
| 32k | A | finepdfs_ind_Latn__32k | (32,768, 65,536] | 0.94 | 0.39 | 0.42 | 0.0079 |
| 32k | A | finepdfs_ita_Latn__32k | (32,768, 65,536] | 0.68 | 0.28 | 0.42 | 0.0057 |
| 32k | A | finepdfs_jpn_Jpan__32k | (32,768, 65,536] | 0.92 | 0.38 | 0.42 | 0.0077 |
| 32k | A | finepdfs_nld_Latn__32k | (32,768, 65,536] | 1.02 | 0.43 | 0.42 | 0.0085 |
| 32k | A | finepdfs_pol_Latn__32k | (32,768, 65,536] | 0.50 | 0.21 | 0.42 | 0.0042 |
| 32k | A | finepdfs_por_Latn__32k | (32,768, 65,536] | 0.42 | 0.18 | 0.42 | 0.0035 |
| 32k | A | finepdfs_ron_Latn__32k | (32,768, 65,536] | 0.75 | 0.32 | 0.42 | 0.0063 |
| 32k | A | finepdfs_rus_Cyrl__32k | (32,768, 65,536] | 0.59 | 0.25 | 0.42 | 0.0049 |
| 32k | A | finepdfs_spa_Latn__32k | (32,768, 65,536] | 0.73 | 0.31 | 0.42 | 0.0061 |
| 32k | A | finepdfs_swe_Latn__32k | (32,768, 65,536] | 1.06 | 0.44 | 0.42 | 0.0089 |
| 32k | A | finepdfs_tha_Thai__32k | (32,768, 65,536] | 0.59 | 0.25 | 0.42 | 0.0050 |
| 32k | A | finepdfs_ukr_Cyrl__32k | (32,768, 65,536] | 0.41 | 0.17 | 0.42 | 0.0034 |
| 64k | B1 | swe-rebench-contree__64k | (65,536, 131,072] | 5.84 | 2.38 | 0.41 | 0.0397 |
| 64k | B1 | starcoder2_documentation__64k | (65,536, 131,072] | 0.08 | 0.03 | 0.41 | 0.0006 |
| 64k | B1 | starcoder2_ir_cpp__64k | (65,536, 131,072] | 1.56 | 0.64 | 0.41 | 0.0106 |
| 64k | B1 | starcoder2_ir_python__64k | (65,536, 131,072] | 0.17 | 0.07 | 0.41 | 0.0012 |
| 64k | B1 | starcoder2_ir_rust__64k | (65,536, 131,072] | 0.43 | 0.18 | 0.41 | 0.0029 |
| 64k | B1 | starcoder2_ir_low_resource__64k | (65,536, 131,072] | 0.74 | 0.30 | 0.41 | 0.0050 |
| 64k | B1 | eai-taxonomy-code-w-dclm__64k | (65,536, 131,072] | 11.62 | 4.74 | 0.41 | 0.0791 |
| 64k | B1 | dolma_code_prose__64k | (65,536, 131,072] | 1.61 | 0.66 | 0.41 | 0.0109 |
| 64k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.01 | 0.12 | 0.0001 |
| 64k | D | dolma4pdfs_replay | (-1, 32,768] | 18.79 | 2.24 | 0.12 | 0.0373 |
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
| 64k | A | longmino_64k_128k__64k | (65,536, inf) | 47.92 | 21.00 | 0.44 | 0.3500 |
| 64k | B2 | crossrepo_prod_v1_topup__64k | (65,536, 131,072] | 16.50 | 9.00 | 0.55 | 0.1500 |
| 64k | C | synth_instance_recall__64k | (0, inf) | 3.71 | 3.59 | 0.97 | 0.0599 |
| 64k | C | synth_state_tracking__64k | (0, inf) | 1.41 | 1.37 | 0.97 | 0.0228 |
| 64k | C | synth_aggregation__64k | (0, inf) | 1.42 | 1.38 | 0.97 | 0.0230 |
| 64k | C | synth_doc_qa__64k | (0, inf) | 1.31 | 1.27 | 0.97 | 0.0211 |
| 64k | C | synth_structure_queries__64k | (0, inf) | 1.44 | 1.40 | 0.97 | 0.0233 |
| 64k | A | finepdfs_arb_Arab__64k | (65,536, 131,072] | 0.44 | 0.24 | 0.53 | 0.0039 |
| 64k | A | finepdfs_ces_Latn__64k | (65,536, 131,072] | 0.56 | 0.30 | 0.53 | 0.0049 |
| 64k | A | finepdfs_cmn_Hani__64k | (65,536, 131,072] | 0.61 | 0.33 | 0.53 | 0.0055 |
| 64k | A | finepdfs_deu_Latn__64k | (65,536, 131,072] | 0.56 | 0.30 | 0.53 | 0.0050 |
| 64k | A | finepdfs_fra_Latn__64k | (65,536, 131,072] | 0.59 | 0.32 | 0.53 | 0.0053 |
| 64k | A | finepdfs_hun_Latn__64k | (65,536, 131,072] | 0.50 | 0.27 | 0.53 | 0.0044 |
| 64k | A | finepdfs_ind_Latn__64k | (65,536, 131,072] | 0.80 | 0.43 | 0.53 | 0.0071 |
| 64k | A | finepdfs_ita_Latn__64k | (65,536, 131,072] | 0.63 | 0.34 | 0.53 | 0.0056 |
| 64k | A | finepdfs_jpn_Jpan__64k | (65,536, 131,072] | 0.75 | 0.40 | 0.53 | 0.0067 |
| 64k | A | finepdfs_nld_Latn__64k | (65,536, 131,072] | 0.79 | 0.42 | 0.53 | 0.0071 |
| 64k | A | finepdfs_pol_Latn__64k | (65,536, 131,072] | 0.45 | 0.24 | 0.53 | 0.0040 |
| 64k | A | finepdfs_por_Latn__64k | (65,536, 131,072] | 0.45 | 0.24 | 0.53 | 0.0040 |
| 64k | A | finepdfs_ron_Latn__64k | (65,536, 131,072] | 0.73 | 0.39 | 0.53 | 0.0065 |
| 64k | A | finepdfs_rus_Cyrl__64k | (65,536, 131,072] | 0.70 | 0.37 | 0.53 | 0.0062 |
| 64k | A | finepdfs_spa_Latn__64k | (65,536, 131,072] | 0.71 | 0.38 | 0.53 | 0.0063 |
| 64k | A | finepdfs_swe_Latn__64k | (65,536, 131,072] | 0.78 | 0.41 | 0.53 | 0.0069 |
| 64k | A | finepdfs_tha_Thai__64k | (65,536, 131,072] | 0.67 | 0.36 | 0.53 | 0.0060 |
| 64k | A | finepdfs_ukr_Cyrl__64k | (65,536, 131,072] | 0.53 | 0.28 | 0.53 | 0.0047 |
| 128k | B1 | swe-rebench-contree__128k | (131,072, 262,144] | 8.77 | 3.66 | 0.42 | 0.0610 |
| 128k | B1 | starcoder2_documentation__128k | (131,072, 262,144] | 0.08 | 0.04 | 0.42 | 0.0006 |
| 128k | B1 | starcoder2_ir_cpp__128k | (131,072, 262,144] | 0.12 | 0.05 | 0.42 | 0.0008 |
| 128k | B1 | starcoder2_ir_python__128k | (131,072, 262,144] | 0.01 | 0.01 | 0.42 | 0.0001 |
| 128k | B1 | starcoder2_ir_rust__128k | (131,072, 262,144] | 0.04 | 0.02 | 0.42 | 0.0003 |
| 128k | B1 | starcoder2_ir_low_resource__128k | (131,072, 262,144] | 0.44 | 0.18 | 0.42 | 0.0031 |
| 128k | B1 | eai-taxonomy-code-w-dclm__128k | (131,072, 262,144] | 8.16 | 3.41 | 0.42 | 0.0568 |
| 128k | B1 | dolma_code_prose__128k | (131,072, 262,144] | 1.52 | 0.64 | 0.42 | 0.0106 |
| 128k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.00 | 0.04 | 0.0000 |
| 128k | D | dolma4pdfs_replay | (-1, 32,768] | 18.79 | 0.75 | 0.04 | 0.0124 |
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
| 128k | A | longmino_128k_256k__128k | (131,072, inf) | 34.55 | 23.00 | 0.67 | 0.3833 |
| 128k | B2 | crossrepo_prod_v1_topup__128k | (131,072, 262,144] | 6.80 | 6.49 | 0.95 | 0.1082 |
| 128k | B2 | crossrepo_band_topup__128k | (131,072, 262,144] | 2.52 | 2.41 | 0.95 | 0.0401 |
| 128k | B2 | crossrepo_band_topup_v5__128k | (131,072, 262,144] | 1.16 | 1.10 | 0.95 | 0.0184 |
| 128k | C | synth_instance_recall__128k | (0, inf) | 4.12 | 4.00 | 0.97 | 0.0667 |
| 128k | C | synth_state_tracking__128k | (0, inf) | 1.57 | 1.52 | 0.97 | 0.0254 |
| 128k | C | synth_aggregation__128k | (0, inf) | 1.58 | 1.53 | 0.97 | 0.0255 |
| 128k | C | synth_doc_qa__128k | (0, inf) | 1.44 | 1.40 | 0.97 | 0.0233 |
| 128k | C | synth_structure_queries__128k | (0, inf) | 1.60 | 1.55 | 0.97 | 0.0259 |
| 128k | A | finepdfs_arb_Arab__128k | (131,072, 262,144] | 0.62 | 0.45 | 0.72 | 0.0074 |
| 128k | A | finepdfs_ces_Latn__128k | (131,072, 262,144] | 0.35 | 0.25 | 0.72 | 0.0042 |
| 128k | A | finepdfs_cmn_Hani__128k | (131,072, 262,144] | 0.55 | 0.40 | 0.72 | 0.0066 |
| 128k | A | finepdfs_deu_Latn__128k | (131,072, 262,144] | 0.44 | 0.32 | 0.72 | 0.0053 |
| 128k | A | finepdfs_fra_Latn__128k | (131,072, 262,144] | 0.49 | 0.35 | 0.72 | 0.0059 |
| 128k | A | finepdfs_hun_Latn__128k | (131,072, 262,144] | 0.54 | 0.39 | 0.72 | 0.0064 |
| 128k | A | finepdfs_ind_Latn__128k | (131,072, 262,144] | 0.47 | 0.34 | 0.72 | 0.0057 |
| 128k | A | finepdfs_ita_Latn__128k | (131,072, 262,144] | 0.55 | 0.39 | 0.72 | 0.0066 |
| 128k | A | finepdfs_jpn_Jpan__128k | (131,072, 262,144] | 0.46 | 0.33 | 0.72 | 0.0056 |
| 128k | A | finepdfs_nld_Latn__128k | (131,072, 262,144] | 0.55 | 0.40 | 0.72 | 0.0067 |
| 128k | A | finepdfs_pol_Latn__128k | (131,072, 262,144] | 0.37 | 0.27 | 0.72 | 0.0044 |
| 128k | A | finepdfs_por_Latn__128k | (131,072, 262,144] | 0.38 | 0.27 | 0.72 | 0.0046 |
| 128k | A | finepdfs_ron_Latn__128k | (131,072, 262,144] | 0.68 | 0.49 | 0.72 | 0.0081 |
| 128k | A | finepdfs_rus_Cyrl__128k | (131,072, 262,144] | 0.85 | 0.61 | 0.72 | 0.0101 |
| 128k | A | finepdfs_spa_Latn__128k | (131,072, 262,144] | 0.58 | 0.42 | 0.72 | 0.0069 |
| 128k | A | finepdfs_swe_Latn__128k | (131,072, 262,144] | 0.56 | 0.40 | 0.72 | 0.0067 |
| 128k | A | finepdfs_tha_Thai__128k | (131,072, 262,144] | 0.51 | 0.37 | 0.72 | 0.0061 |
| 128k | A | finepdfs_ukr_Cyrl__128k | (131,072, 262,144] | 0.77 | 0.56 | 0.72 | 0.0093 |
| 256k | B1 | swe-rebench-contree__256k | (262,144, inf) | 5.73 | 3.60 | 0.63 | 0.1202 |
| 256k | B1 | starcoder2_documentation__256k | (262,144, inf) | 0.04 | 0.02 | 0.63 | 0.0008 |
| 256k | B1 | eai-taxonomy-code-w-dclm__256k | (262,144, inf) | 0.35 | 0.22 | 0.63 | 0.0074 |
| 256k | B1 | dolma_code_prose__256k | (262,144, inf) | 0.24 | 0.15 | 0.63 | 0.0050 |
| 256k | D | institutional_books_replay | (-1, 32,768] | 0.06 | 0.00 | 0.04 | 0.0001 |
| 256k | D | dolma4pdfs_replay | (-1, 32,768] | 18.79 | 0.75 | 0.04 | 0.0249 |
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
| 256k | A | longmino_256k_512k__256k | (262,144, inf) | 19.23 | 3.79 | 0.20 | 0.1263 |
| 256k | A | longmino_512k_1M__256k | (262,144, inf) | 12.89 | 2.54 | 0.20 | 0.0847 |
| 256k | A | longmino_1M+__256k | (262,144, inf) | 11.02 | 2.17 | 0.20 | 0.0724 |
| 256k | B2 | crossrepo_prod_v1_topup__256k | (131,072, inf) | 6.85 | 3.25 | 0.47 | 0.1084 |
| 256k | B2 | crossrepo_band_topup__256k | (131,072, inf) | 2.53 | 1.20 | 0.47 | 0.0400 |
| 256k | B2 | crossrepo_band_topup_v5__256k | (131,072, inf) | 1.16 | 0.55 | 0.47 | 0.0183 |
| 256k | C | synth_instance_recall__256k | (0, inf) | 2.48 | 2.40 | 0.97 | 0.0801 |
| 256k | C | synth_state_tracking__256k | (0, inf) | 0.94 | 0.91 | 0.97 | 0.0304 |
| 256k | C | synth_aggregation__256k | (0, inf) | 0.95 | 0.92 | 0.97 | 0.0307 |
| 256k | C | synth_doc_qa__256k | (0, inf) | 0.86 | 0.83 | 0.97 | 0.0278 |
| 256k | C | synth_structure_queries__256k | (0, inf) | 0.96 | 0.93 | 0.97 | 0.0310 |
| 256k | A | finepdfs_arb_Arab__256k | (262,144, inf) | 0.78 | 0.28 | 0.36 | 0.0094 |
| 256k | A | finepdfs_ces_Latn__256k | (262,144, inf) | 0.38 | 0.14 | 0.36 | 0.0046 |
| 256k | A | finepdfs_cmn_Hani__256k | (262,144, inf) | 0.64 | 0.23 | 0.36 | 0.0077 |
| 256k | A | finepdfs_deu_Latn__256k | (262,144, inf) | 0.63 | 0.23 | 0.36 | 0.0075 |
| 256k | A | finepdfs_fra_Latn__256k | (262,144, inf) | 0.61 | 0.22 | 0.36 | 0.0073 |
| 256k | A | finepdfs_hun_Latn__256k | (262,144, inf) | 0.70 | 0.25 | 0.36 | 0.0084 |
| 256k | A | finepdfs_ind_Latn__256k | (262,144, inf) | 0.97 | 0.35 | 0.36 | 0.0117 |
| 256k | A | finepdfs_ita_Latn__256k | (262,144, inf) | 0.73 | 0.26 | 0.36 | 0.0087 |
| 256k | A | finepdfs_jpn_Jpan__256k | (262,144, inf) | 0.45 | 0.16 | 0.36 | 0.0054 |
| 256k | A | finepdfs_nld_Latn__256k | (262,144, inf) | 0.78 | 0.28 | 0.36 | 0.0094 |
| 256k | A | finepdfs_pol_Latn__256k | (262,144, inf) | 0.39 | 0.14 | 0.36 | 0.0047 |
| 256k | A | finepdfs_por_Latn__256k | (262,144, inf) | 0.78 | 0.28 | 0.36 | 0.0094 |
| 256k | A | finepdfs_ron_Latn__256k | (262,144, inf) | 0.94 | 0.34 | 0.36 | 0.0113 |
| 256k | A | finepdfs_rus_Cyrl__256k | (262,144, inf) | 1.09 | 0.39 | 0.36 | 0.0130 |
| 256k | A | finepdfs_spa_Latn__256k | (262,144, inf) | 0.76 | 0.28 | 0.36 | 0.0092 |
| 256k | A | finepdfs_swe_Latn__256k | (262,144, inf) | 0.63 | 0.23 | 0.36 | 0.0076 |
| 256k | A | finepdfs_tha_Thai__256k | (262,144, inf) | 0.42 | 0.15 | 0.36 | 0.0051 |
| 256k | A | finepdfs_ukr_Cyrl__256k | (262,144, inf) | 0.80 | 0.29 | 0.36 | 0.0095 |

## Multilingual share of A

| stage | multilingual planned (B) | target (B) |
| --- | --- | --- |
| 32k | 5.00 | 5.00 |
| 64k | 6.00 | 6.00 |
| 128k | 7.00 | 7.00 |
| 256k | 4.50 | 4.50 |

## Exact component-stage parity

Verified in `/benfeuer/lcemix-snowball-plan-r4` after manifest validation. The fixed-length manifest has 164 funded cuts and total weight 1.0. The curriculum has 221 cut-stage rows, exactly 200,000,000,000 planned tokens, and maximum individual cut pass count 0.97023649.

| Component | Stage | Retained supply (Marin tokens) | Planned tokens | Maximum cut passes |
| --- | --- | ---: | ---: | ---: |
| A | 32k | 75,440,221,394 | 20,000,000,000 | 0.418479 |
| A | 64k | 59,149,890,735 | 27,000,000,000 | 0.534261 |
| A | 128k | 44,266,875,126 | 30,000,000,000 | 0.720393 |
| A | 256k | 55,624,372,593 | 13,000,000,000 | 0.360160 |
| B1 | 32k | 32,713,460,140 | 9,000,000,000 | 0.275116 |
| B1 | 64k | 22,055,097,399 | 9,000,000,000 | 0.408069 |
| B1 | 128k | 19,162,046,543 | 8,000,000,000 | 0.417492 |
| B1 | 256k | 6,355,943,554 | 4,000,000,000 | 0.629332 |
| B2 | 32k | 6,211,629,827 | 6,000,000,000 | 0.965930 |
| B2 | 64k | 16,496,583,910 | 9,000,000,000 | 0.545567 |
| B2 | 128k | 10,476,181,464 | 10,000,000,000 | 0.954546 |
| B2 | 256k | 10,536,674,628 | 5,000,000,000 | 0.474533 |
| C | 32k | 5,171,186,219 | 5,000,000,000 | 0.966896 |
| C | 64k | 9,288,419,178 | 9,000,000,000 | 0.968949 |
| C | 128k | 10,310,024,441 | 10,000,000,000 | 0.969930 |
| C | 256k | 6,184,059,313 | 6,000,000,000 | 0.970236 |
| D | 32k | 50,334,857,753 | 10,000,000,000 | 0.198669 |
| D | 64k | 50,334,857,753 | 6,000,000,000 | 0.119202 |
| D | 128k | 50,334,857,753 | 2,000,000,000 | 0.039734 |
| D | 256k | 50,334,857,753 | 2,000,000,000 | 0.039734 |

The D replay pool supplies each stage, so its supply appears in four rows. Total planned tokens by component: A 90B, B1 30B, B2 30B, C 30B, D 20B. Stage targets are 50B, 60B, 60B and 30B.

| Multilingual stage | Retained supply (Marin tokens) | Planned tokens | Target tokens |
| --- | ---: | ---: | ---: |
| 32k | 11,948,020,193 | 5,000,000,000 | 5,000,000,000 |
| 64k | 11,230,475,817 | 6,000,000,000 | 6,000,000,000 |
| 128k | 9,716,916,398 | 7,000,000,000 | 7,000,000,000 |
| 256k | 12,494,454,855 | 4,500,000,000 | 4,500,000,000 |

Multilingual total planned: 22.5B, exact quota. Maximum cut pass count 0.97023649, so all 221 cut-stage rows are at or below one pass. 
