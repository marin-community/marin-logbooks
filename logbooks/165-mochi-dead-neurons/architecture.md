# Architecture comparisons on the dropless d512 proxy

Each arm uses paired seeds 0 and 1. Average the two seed differences for each of the same 128 documents, then report the mean and ±1.96 document standard errors in nats per predicted token. This interval excludes uncertainty over training seeds. Negative intact differences favor the intervention. Positive muting differences mean the intact model used the muted path.

- For MoE arms compare intact loss to the earlier pooled baseline. The 0–2 penalty measures routed outputs for the baseline and noshare, and the only remaining MLP path (shared) for sharedonly and realloc. The 9–11 penalty is routed only throughout. Report the fraction of layer-zero routed neurons with joint norm below 0.3 only where the routed path participates.
- For dense arms compare intact loss to uniform width. Both penalties remove the whole MLP output in the indicated layers, retaining attention and the residual. The fraction below 0.3 uses only active dense units. Their dimensions and initialization differ from routed units, so avoid direct comparisons of this threshold across architectures.
- The inactive-path check mutes a structurally absent path. Repeat evaluations can differ slightly even with an identically zero contribution. Use this check alongside the exact zero-gradient test for the disabled branch.

![Layerwise muting penalties and neuron norms](architecture-comparison.png)

### Step 512

| Training arm | Intact | Δ intact vs control | Δ seed 0 | Δ seed 1 | Mute 0–2 | Mute 9–11 | L0 < 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 5.23782 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.00065 ± 0.00073 | +0.01256 ± 0.00208 | 0.26% |
| noshare | 5.24208 | +0.00426 ± 0.00470 | -0.00223 | +0.01074 | +0.00390 ± 0.00098 | +0.01248 ± 0.00208 | 0.36% |
| sharedonly | 5.23485 | -0.00297 ± 0.00508 | -0.01151 | +0.00556 | +0.01275 ± 0.00199 | +0.01408 ± 0.00213 | — |
| realloc | 5.22616 | -0.01166 ± 0.00528 | -0.01813 | -0.00518 | +0.01347 ± 0.00231 | +0.01516 ± 0.00203 | — |
| dense | 5.31844 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.01941 ± 0.00389 | +0.01042 ± 0.00186 | 0.00% |
| densemid | 5.30893 | -0.00951 ± 0.00555 | -0.00084 | -0.01819 | +0.01193 ± 0.00222 | +0.01489 ± 0.00224 | 0.00% |
| denseearly | 5.35455 | +0.03611 ± 0.00716 | +0.04468 | +0.02753 | +0.02757 ± 0.00337 | +0.00746 ± 0.00115 | 0.00% |

realloc minus sharedonly on intact loss was -0.00868 ± 0.00464. Seed differences were -0.00663 and -0.01074.

densemid minus denseearly on intact loss was -0.04562 ± 0.00910. Seed differences were -0.04552 and -0.04572.

noshare inactive-path check -0.00006 ± 0.00007.

sharedonly inactive-path check +0.00006 ± 0.00007.

realloc inactive-path check -0.00000 ± 0.00008.

Dense single-layer penalties in layer order are 0.0044, 0.0022, 0.0014, 0.0015, 0.0011, 0.0014, 0.0009, 0.0009, 0.0012, 0.0016, 0.0022, 0.0018, 0.0022, 0.0016, 0.0012, 0.0009, 0.0010, 0.0011, 0.0015, 0.0016, 0.0023, 0.0033, 0.0044, 0.0069.

### Step 1,536

| Training arm | Intact | Δ intact vs control | Δ seed 0 | Δ seed 1 | Mute 0–2 | Mute 9–11 | L0 < 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 4.21306 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.00035 ± 0.00018 | +0.02015 ± 0.00272 | 4.23% |
| noshare | 4.22385 | +0.01079 ± 0.00586 | +0.01081 | +0.01077 | +0.00250 ± 0.00074 | +0.01974 ± 0.00281 | 6.81% |
| sharedonly | 4.21041 | -0.00264 ± 0.00525 | -0.00153 | -0.00376 | +0.01274 ± 0.00200 | +0.02227 ± 0.00293 | — |
| realloc | 4.21304 | -0.00002 ± 0.00691 | +0.00522 | -0.00526 | +0.01290 ± 0.00203 | +0.02004 ± 0.00273 | — |
| dense | 4.24604 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.01694 ± 0.00223 | +0.03741 ± 0.00318 | 12.08% |
| densemid | 4.25150 | +0.00545 ± 0.00487 | +0.00096 | +0.00995 | +0.01676 ± 0.00245 | +0.04211 ± 0.00356 | 1.95% |
| denseearly | 4.24360 | -0.00245 ± 0.00601 | +0.00093 | -0.00582 | +0.02505 ± 0.00325 | +0.03546 ± 0.00323 | 19.48% |

realloc minus sharedonly on intact loss was +0.00262 ± 0.00639. Seed differences were +0.00675 and -0.00150.

densemid minus denseearly on intact loss was +0.00790 ± 0.00672. Seed differences were +0.00003 and +0.01577.

noshare inactive-path check -0.00001 ± 0.00009.

sharedonly inactive-path check +0.00006 ± 0.00007.

realloc inactive-path check -0.00005 ± 0.00008.

Dense single-layer penalties in layer order are 0.0036, 0.0012, 0.0045, 0.0022, 0.0007, 0.0007, 0.0003, 0.0006, 0.0019, 0.0028, 0.0113, 0.0076, 0.0109, 0.0063, 0.0038, 0.0037, 0.0031, 0.0028, 0.0029, 0.0025, 0.0040, 0.0054, 0.0070, 0.0096.

### Step 3,072

| Training arm | Intact | Δ intact vs control | Δ seed 0 | Δ seed 1 | Mute 0–2 | Mute 9–11 | L0 < 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 3.91692 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.00082 ± 0.00036 | +0.02213 ± 0.00293 | 13.52% |
| noshare | 3.92658 | +0.00966 ± 0.00586 | +0.00785 | +0.01147 | +0.00389 ± 0.00113 | +0.02172 ± 0.00295 | 13.14% |
| sharedonly | 3.92859 | +0.01167 ± 0.00665 | +0.01322 | +0.01012 | +0.01769 ± 0.00219 | +0.02335 ± 0.00306 | — |
| realloc | 3.91868 | +0.00177 ± 0.00468 | +0.00856 | -0.00503 | +0.01214 ± 0.00138 | +0.02266 ± 0.00295 | — |
| dense | 3.95560 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.01658 ± 0.00240 | +0.04342 ± 0.00359 | 39.16% |
| densemid | 3.94970 | -0.00590 ± 0.00577 | -0.01450 | +0.00270 | +0.02573 ± 0.00348 | +0.05066 ± 0.00403 | 20.61% |
| denseearly | 3.94684 | -0.00877 ± 0.00587 | -0.01265 | -0.00488 | +0.02592 ± 0.00257 | +0.04021 ± 0.00364 | 43.29% |

realloc minus sharedonly on intact loss was -0.00991 ± 0.00623. Seed differences were -0.00466 and -0.01515.

densemid minus denseearly on intact loss was +0.00286 ± 0.00647. Seed differences were -0.00185 and +0.00758.

noshare inactive-path check -0.00000 ± 0.00008.

sharedonly inactive-path check -0.00002 ± 0.00008.

realloc inactive-path check -0.00008 ± 0.00008.

Dense single-layer penalties in layer order are 0.0014, 0.0008, 0.0090, 0.0032, 0.0006, 0.0005, 0.0001, 0.0011, 0.0024, 0.0042, 0.0110, 0.0100, 0.0112, 0.0079, 0.0066, 0.0069, 0.0051, 0.0043, 0.0043, 0.0045, 0.0063, 0.0094, 0.0136, 0.0140.

### Step 5,120

| Training arm | Intact | Δ intact vs control | Δ seed 0 | Δ seed 1 | Mute 0–2 | Mute 9–11 | L0 < 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 3.68429 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.00138 ± 0.00042 | +0.02865 ± 0.00328 | 47.19% |
| noshare | 3.68658 | +0.00229 ± 0.00547 | -0.00269 | +0.00727 | +0.00409 ± 0.00115 | +0.02855 ± 0.00314 | 26.01% |
| sharedonly | 3.68891 | +0.00462 ± 0.00597 | -0.00590 | +0.01513 | +0.02128 ± 0.00192 | +0.03247 ± 0.00319 | — |
| realloc | 3.68370 | -0.00059 ± 0.00601 | -0.00642 | +0.00525 | +0.01246 ± 0.00130 | +0.02979 ± 0.00314 | — |
| dense | 3.71201 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.02085 ± 0.00233 | +0.05072 ± 0.00372 | 50.98% |
| densemid | 3.71770 | +0.00569 ± 0.00619 | -0.00685 | +0.01824 | +0.08667 ± 0.01359 | +0.05557 ± 0.00383 | 31.45% |
| denseearly | 3.70951 | -0.00249 ± 0.00511 | -0.00166 | -0.00332 | +0.02870 ± 0.00213 | +0.05061 ± 0.00440 | 53.91% |

realloc minus sharedonly on intact loss was -0.00520 ± 0.00600. Seed differences were -0.00052 and -0.00988.

densemid minus denseearly on intact loss was +0.00819 ± 0.00558. Seed differences were -0.00519 and +0.02156.

noshare inactive-path check -0.00001 ± 0.00009.

sharedonly inactive-path check +0.00001 ± 0.00008.

realloc inactive-path check +0.00005 ± 0.00008.

Dense single-layer penalties in layer order are 0.0009, 0.0014, 0.0132, 0.0069, 0.0014, 0.0013, 0.0007, 0.0021, 0.0031, 0.0054, 0.0117, 0.0142, 0.0128, 0.0095, 0.0081, 0.0101, 0.0070, 0.0069, 0.0052, 0.0057, 0.0073, 0.0104, 0.0134, 0.0198.
