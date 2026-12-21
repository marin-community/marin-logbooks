# Architecture comparisons on the dropless d512 proxy

Each arm uses paired seeds 0 and 1. Average the two seed differences for each of the same 128 documents, then report the mean and ±1.96 document standard errors in nats per predicted token. This interval excludes uncertainty over training seeds. Negative intact differences favor the intervention. Positive muting differences mean the intact model used the muted path.

- For MoE arms compare intact loss to the earlier pooled baseline. The 0–2 penalty measures routed outputs for the baseline and noshare, and the only remaining MLP path (shared) for sharedonly and realloc. The 9–11 penalty is routed only throughout. Report the fraction of layer-zero routed neurons with joint norm below 0.3 only where the routed path participates.
- For dense arms compare intact loss to uniform width. Both penalties remove the whole MLP output in the indicated layers, retaining attention and the residual. The fraction below 0.3 uses only active dense units. Their dimensions and initialization differ from routed units, so avoid direct comparisons of this threshold across architectures.
- The inactive-path check mutes a structurally absent path. Repeat evaluations can differ slightly even with an identically zero contribution. Use this check alongside the exact zero-gradient test for the disabled branch.

### Step 512

| Training arm | Intact | Δ intact vs control | Δ seed 0 | Δ seed 1 | Mute 0–2 | Mute 9–11 | L0 < 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 5.23782 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.00065 ± 0.00073 | +0.01256 ± 0.00208 | 0.26% |
| noshare | 5.24208 | +0.00426 ± 0.00470 | -0.00223 | +0.01074 | +0.00390 ± 0.00098 | +0.01248 ± 0.00208 | 0.36% |
| sharedonly | 5.23485 | -0.00297 ± 0.00508 | -0.01151 | +0.00556 | +0.01275 ± 0.00199 | +0.01408 ± 0.00213 | — |
| realloc | 5.22616 | -0.01166 ± 0.00528 | -0.01813 | -0.00518 | +0.01347 ± 0.00231 | +0.01516 ± 0.00203 | — |

realloc minus sharedonly on intact loss was -0.00868 ± 0.00464. Seed differences were -0.00663 and -0.01074.

noshare inactive-path check -0.00006 ± 0.00007.

sharedonly inactive-path check +0.00006 ± 0.00007.

realloc inactive-path check -0.00000 ± 0.00008.

### Step 1,536

| Training arm | Intact | Δ intact vs control | Δ seed 0 | Δ seed 1 | Mute 0–2 | Mute 9–11 | L0 < 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 4.21306 | +0.00000 ± 0.00000 | +0.00000 | +0.00000 | +0.00035 ± 0.00018 | +0.02015 ± 0.00272 | 4.23% |
| noshare | 4.22385 | +0.01079 ± 0.00586 | +0.01081 | +0.01077 | +0.00250 ± 0.00074 | +0.01974 ± 0.00281 | 6.81% |
| sharedonly | 4.21041 | -0.00264 ± 0.00525 | -0.00153 | -0.00376 | +0.01274 ± 0.00200 | +0.02227 ± 0.00293 | — |
| realloc | 4.21304 | -0.00002 ± 0.00691 | +0.00522 | -0.00526 | +0.01290 ± 0.00203 | +0.02004 ± 0.00273 | — |

realloc minus sharedonly on intact loss was +0.00262 ± 0.00639. Seed differences were +0.00675 and -0.00150.

noshare inactive-path check -0.00001 ± 0.00009.

sharedonly inactive-path check +0.00006 ± 0.00007.

realloc inactive-path check -0.00005 ± 0.00008.
