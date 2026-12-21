# Proxy context and repetition probes

Use the [4,096-token probe](notebook.md) on the same 12 code and 12 web documents per seed. The final column is the change in the target logit minus the distractor logit. We exclude cases where both target IDs are equal. Choice reports the fraction favoring the correct token. The test covers a repeated passage at the training context length. It does not measure production tool use, reward or extrapolation.

Low removes all neurons below joint norm 0.3 across the model. Early and middle3 mute just the routed branches in layers 0–2 or 12–14. Changes subtract intact, in nats per token for losses. Each interval is ±1.96 paired document standard errors at fixed weights.

## Final controls

| Run | Arm | Loss | Δ loss | Δ last 128 | Δ web | Δ code | Valid | Choice | Δ margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ml5-base-s0-1221 | base | 3.40168 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 23 | 0.913 | +0.00000 ± 0.00000 |
| ml5-base-s0-1221 | early | 3.40154 | -0.00013 ± 0.00026 | +0.00038 ± 0.00082 | -0.00007 ± 0.00011 | -0.00020 ± 0.00052 | 23 | 0.913 | +0.00420 ± 0.02479 |
| ml5-base-s0-1221 | low | 3.40156 | -0.00012 ± 0.00011 | -0.00022 ± 0.00076 | -0.00013 ± 0.00012 | -0.00010 ± 0.00019 | 23 | 0.913 | +0.01032 ± 0.01865 |
| ml5-base-s0-1221 | middle3 | 3.41615 | +0.01447 ± 0.00661 | +0.01102 ± 0.01139 | +0.02579 ± 0.00740 | +0.00316 ± 0.00622 | 23 | 0.913 | -0.01894 ± 0.17954 |
| ml5-base-s1-1221 | base | 3.34828 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | +0.00000 ± 0.00000 | 23 | 0.87 | +0.00000 ± 0.00000 |
| ml5-base-s1-1221 | early | 3.34852 | +0.00024 ± 0.00026 | +0.00049 ± 0.00103 | +0.00036 ± 0.00039 | +0.00011 ± 0.00034 | 23 | 0.87 | +0.00552 ± 0.02457 |
| ml5-base-s1-1221 | low | 3.34839 | +0.00011 ± 0.00014 | -0.00016 ± 0.00078 | -0.00001 ± 0.00015 | +0.00023 ± 0.00022 | 23 | 0.87 | +0.00408 ± 0.01438 |
| ml5-base-s1-1221 | middle3 | 3.36316 | +0.01488 ± 0.00591 | +0.01144 ± 0.01065 | +0.02573 ± 0.00554 | +0.00403 ± 0.00576 | 23 | 0.826 | -0.09443 ± 0.18217 |
