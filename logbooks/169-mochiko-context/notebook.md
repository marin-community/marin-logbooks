---
title: "Predicting context gain from Mochiko extension runs"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/169"
related_issues: ["marin-community/marin#7181", "marin-community/marin#8701", "marin-community/marin#5401"]
research_branch: "codex/169-mochiko-context"
marin_base_revision: "89f85850977656e822aa7c4cc4d9d006f56ba62e"
archive_template_revision: "71d46a7fbf0bc4a234bff5c562b60b097151cdf3"
status: active
---

# Predicting context gain from Mochiko extension runs

## Question and decision criteria

How much does a fixed continuation benefit from evidence outside the original 4K window? For each target compute short minus long negative log likelihood in bits per UTF-8 byte (BPB). Measure each checkpoint's gain and the change from its parent. A better recipe must improve long-input loss and retain short-input quality. Pair by source document for uncertainty. Compare against a Qwen base model matched by active decoder size and report total size separately.

Fit the smaller rungs first. Freeze the predicted gains and uncertainty before scoring the d1536 extension checkpoints. Compare to carrying forward d1024's value. A useful forecast must also help allocate training compute. Test this separately by changing the extension budget at fixed width and comparing recipes at equal cost.

## Baseline

The [seed-0 recipe](https://github.com/marin-community/marin/blob/89f85850977656e822aa7c4cc4d9d006f56ba62e/experiments/grug/moe_hero_ep/mochiko.py) specifies four widths and four pre-SFT stages. The stages change both training data and positional settings. Their differences describe the full recipe. Use a fixed evaluation configuration as a control for position scaling.

## Entries

[23 December 2026](notebook-2026-12-23.md) covers the initial metric, rung experiments, data and attention ablations, forecast failures and the first direct extension runs. The experiments below continue that record. See the [launch manifest](launches.md) for run and data provenance.

### 2026-12-24 00:07 UTC - First prospective transfer using a scaled budget

Direct d1536 256 measured .598482/.569154/.029328 (4K/full/G4). The [128-origin forecasts](https://github.com/marin-community/marin-logbooks/commit/4282fb5dfe3debefd9dc179a866d6be6b8431fdb) using a common fraction of 4K training got .598376/.568981/.029395, with maximum error .000173. At equal raw steps the maximum error was .000671. Local inverse root, log and holding gave .000497, .001348 and .002936 respectively. The fraction scales the location on the curve at which the two donor changes are measured. The training treatment is a separate test.

The d1024 blend on 238 predicted .572418/.537125/.035293, measured .572245/.536703/.035542. Maximum error .000422. The raw three-save log and inverse-root fits miss the .0005 guard. Score the same two-donor, scale-normalized predictions on the 238 using donor scores at 8, 32, 64, 128, 256, 384, 512 and 768 after completing that ladder. The 256 measurement is known for this replication. Keep the 512 and 768 targets blind.

Update the forecasts from 256, retaining the original forecasts as primary.

| 512 forecast | Development | Other 238 |
| --- | --- | --- |
| Local inverse root | .598382/.567612/.030771 | .571980/.535393/.036587 |
| Local log | .598160/.566170/.031990 | .571823/.534384/.037440 |
| Donor fraction | .596893/.565992/.030902 | pending |
| Donor raw | .595132/.564628/.030505 | pending |

From 256 to 768 the fraction transfer gives .596837/.564941/.031896 on development.

**Parent normalization replay.** With no 65K pilot, parent-relative transfer improves d2048 gain MAE at 512 from .001560 (log width) to .001195. D1536 improves from .002976 to .001314 with only two donors. At neither size does a recipe match .0005 for all metrics. D2048 full MAE improves sharply from .021847 to .000614 since we already know its 16K quality. The following errors are means across the four recipes. Joint is the mean of the largest absolute error per recipe.

| D2048 observation | 4K | Full | G4 | Joint | Within .0005 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16K parent | .001182 | .000614 | .001195 | .001496 | 0/4 |
| 8 | .000536 | .001556 | .001680 | .001886 | 0/4 |
| 32 | .000311 | .001063 | .000947 | .001160 | 0/4 |
| 64 | .000176 | .000650 | .000627 | .000727 | 2/4 |
| 128 | .000230 | .000770 | .000738 | .000869 | 0/4 |
| 256 | .000344 | .000490 | .000294 | .000564 | 2/4 |

Use [parent_transfer](https://github.com/marin-community/marin-logbooks/commit/4982a63f078a28965e4a90f67ebb089bf40265c6) with the registered parent mapping. A longer pilot improves the average, but 128 is locally worse than 64. The shared-document results measure prediction on this distribution conditional on the recorded runs.

### 2026-12-24 00:14 UTC - Matched layouts at d1536 and scaled endpoints at smaller widths

At CP4 the staged 4× standard 512 result is .587970/.557409/.030561 and 16× standard is .587897/.556937/.030960. The frozen blend’s largest absolute errors are .000423 and .000795. The 4× inverse-root fit passed too. The 16× inverse-root and both log forecasts failed.

Holding the layout fixed, growing attention adds .001020 G4 [.000254, .001767] at 4× and .001011 [.000281, .001730] at 16×, with 4K costs of .000388 and .000215. Full changes are −.000632 [−.001260, .000002] and −.000796 [−.001467, −.000160]. Changing CP1 to CP4 in the standard controls alone increases full by .000388 at 4× and .000352 at 16×, enough to matter relative to our .0005 tolerance. Keep CP1 standards in the original replay and repeat the endpoint and speedup comparisons at CP4.

**Scaled training comparison.** At d768 use 128 updates, 24% of the nominal 65K phase. At d1024 use 256 (18%), at d1536 use 768 (18%) and at d2048 use 2048 (20%). On each, compare an ordinary endpoint and a linear cooldown over the final 16/32/64/192 updates to 1.55% of each peak. The smaller two use the original 768-update parent command plus `--cooldown 64 16 .0155 --cool-to-update 128` (1f69d044) and `--cooldown 128 32 .0155 --cool-to-update 256` (fb8f3edf). The comparison is paired at the same token count. The 768-update cooldown tests at the two smaller widths remain duration controls. Twelve focused training tests passed.

On the separate 238-document direct test, run `fresh_transfer` with both origins 128 and 256. Use the same fractional clock and compare the raw clock and local three-save fits. For d2048 use the exact 4K and full views across the two available score formats. Freeze d1536 at 512 and 768 before reading those scores. The d2048 analysis is a replay. Five synthetic tests passed.

The d2048 direct 3386 comparison (estimated equal FLOPs) on 238 changes 4K/full/G4 by +.000069/−.000333/+.000402 vs staged 2048 + 2048. The interval on full is [−.001028, .000421], G4 [−.000223, .001032]. At direct 3072, full is +.000197 [−.000442, .000880], G4 +.000157 [−.000360, .000702]. The comparison uses native scores without conditional rescaling.

### 2026-12-24 00:19 UTC - A successful direct doubling at d2048, conflicting clock evidence at d1536

The [pre-scoring evidence](https://github.com/marin-community/marin-logbooks/commit/3a6c325e195d0e3ce1789d88b4f5049e48c874d6) on the fresh panel now has the small-model donor saves. Use these predictions for d1536, before evaluating 512 or 768. Triples are 4K/full/G4.

| Origin | Clock | 512 | 768 |
| --- | --- | --- | --- |
| 128 | Fraction | .571512/.534233/.037279 | .571358/.533182/.038175 |
| 128 | Raw | .569961/.533974/.035987 | .568636/.531847/.036789 |
| 256 | Fraction | .571765/.534850/.036915 | .571610/.533799/.037811 |
| 256 | Raw | .570143/.534038/.036105 | .568818/.531912/.036907 |

At 256 the fraction comparison on 238 is retrospective. It missed full by −.000617 vs −.000064 for raw. Raw benefits from cancellation, with −.001385 on books and +.001257 on code. Fraction misses by −.001223 on books and −.000010 on code. Largest absolute error difference, raw minus fraction, was −.000434 [−.000832, .000554] on 238 and +.000498 [−.000818, .001316] on 79. The choice of clock is still open.

**D2048.** At direct 4096 the 2048-origin rate projection was .542327/.506219/.036109. Measured .542343/.506178/.036166. Error at most .000057 vs .001098 holding. The update-based inverse-root fit (.542326/.506213/.036113) also works. Check all intermediate targets. Compared with staged 2048 + 2048 at equal token count, Δ4K/full/G4 +.000364/−.000396/+.000759 on 79. On 238 the differences are +.000118/−.000468/+.000586 with G4 interval [−.000016, .001171]. D2048 direct G4 .038627 vs Qwen3.5-2B-Base .056466, with full BPB .478949 vs .557070. Direct G4 rises to .040646 after the existing conditional correction. The 189 real OpenAI MRCR answer bodies show a tradeoff. Direct raises full perplexity to 1.040952 vs 1.038908 for staged. The paired change in full BPB is +.000589 [.000400, .000786].

**Alternative treatments.** Averaging two independent d1024 16× growing shuffles at 256 loses to one at 512 by +.001090 full and −.000890 G4, charging both shuffles. The 4× standard also loses by +.000738 full and −.000844 G4. On d2048 direct, the temporal average at 1536/2048 changes full −.000118 and 4K −.000586, reducing gain by .000468.

The calibrated lexical head improves full on 79 at d768 by .004489 [.003216, .005910], at d2048 by .000583 [.000270, .000888], with short and 16K unchanged. At d2048 the fixed-candidate control isolates .000446 [.000160, .000731] from recent-context features. Adding this head on top of the existing conditional correction changes full +.000048 [−.000151, .000266]. Verify on 238 before further scaling. Do not add the two gains.

### 2026-12-24 00:25 UTC - Direct speed at equal tokens and a learned cache control

**Measured time.** The two segments of d2048 direct through 4096 took 17,836.985 seconds to the durable save, versus 15,341.224 for the equal-token staged run. Ratios (reference/candidate) are .827× estimated training FLOPs, .860× elapsed, .828× GPU task-hours. The more expensive long sequences explain why matching token count cannot be read as matching compute.

**AgenticBPB.** Over the same 16,386 calls, direct minus staged at equal tokens is +.000444 recent, +.000397 [.000262, .000521] full and +.000047 [−.000092, .000277] G4. The 16K loss increases by .000780. As with real MRCR, retain the staged reference. For direct at 4096 the frozen inverse-root forecast was .054883 gain, .125512 full and .180395 recent. Actual .055536/.125534/.181070. G4 on the real MRCR answer bodies was .396891, vs inverse-root .397454 and .396203 held. Holding answer perplexity at 1.041361 beats the inverse-root forecast 1.037245. Measured 1.040952.

**Matched layout.** Repeat `triple_forecast` and `recipe_savings` with `--matched-cp4`. Only d1536 standard changes. Use all six saves at CP4 and keep the original donor-selection rule. Compare 512 and the matched 256 stopping opportunity against the primary replay. Nine focused synthetic tests passed.

**Learned retrieval.** At d768 the calibrated lexical head also improves full on the other 238 documents by .003572 [.002896, .004289], but only .000864 beyond the matched control. On the earlier book and package holdout the changes are .002035 and .000568. The uncalibrated continuous cache was harmful in earlier transfers. Test whether a gate can select useful semantic and lexical probabilities. Use `joint_cache` on d768 direct 128 and d2048 standard 512. For each model fit on the screened 512-row archive, excluding 64-token matches to the fresh panels. Sample 512 predictor positions per row. Retain the last eighth as a training diagnostic. At each query, use only historical followers at least 16,896 positions old. The semantic distribution uses 64 nearest final hidden states. The lexical distribution pools all ties at the longest matching suffix (2 to 16 tokens). The learned mixture retains at least half the native probability. Controls are a constant mixture, each expert alone, and rotated historical followers. Normalize the whole distribution, including misses.

Compare on 79 against native with unchanged 4K and 16K. Treat ±.0005 full BPB as material. If useful, verify on 238 and test complementarity with the fixed conditional correction, which shares a repetition signal. Three CPU tests pass, including normalization over the entire vocabulary, future-token perturbations, and split independence. A synthetic two-device 65K forward also passed. The initial zero-mass gradient failure was fixed before launching.

### 2026-12-24 00:36 UTC - A second prospectively tested doubling and a test at 262K

**Transfer.** On 238 documents from d1536 256 to 512, the scaled budget predicted .571765/.534850/.036915. Actual .572022/.534745/.037278. Largest error .000363, compared with .001880 transferring equal steps. Difference −.001517 [−.002170, −.000452]. Local three-point log gets .000361 and inverse root .000691. On 79 documents those four errors are .000829/.002371/.001308/.000879. The scaled estimate of G4 is within .0005 on both sets, but the development losses miss. From 128 on 238, the scaled G4 forecast .037279 missed by just .000001, with both 4K and full errors slightly above .0005. On 79 it predicted .030969 vs .030683. At d2048, from 256 to 4096, the scaled transfer from d768 and d1024 misses full by −.003987 on 79 and −.002064 on 238. One-step performance is an unreliable guide to very long extrapolations.

Freeze local d1536 forecasts from 128/256/512 to 768. On 79 the three-point log prediction is .597070/.565179/.031891, inverse root .597319/.565915/.031404. On 238 log gives .571921/.533726/.038195, inverse root .571978/.534260/.037718. Keep the previous two origins.

**Parallel layout.** With CP4 throughout d1536 the log fit using the previous three observations predicts 512 G4 with MAE .000374 vs .000662 held. Log width predicts d2048 with MAE .001675, and mean smaller-model change from 256 gets .000280. The qualitative forecast result survives. Absolute speedup opportunities depend on the controls. At d1536 vs 4× CP4 standard, 16× growing reaches all three point thresholds at 128 (4× by updates), 16× standard and 4× growing at 256 (2×). Using the 16× growing run’s own endpoint gives 2×, as before. D2048 still offers no 2× opportunity against its standard 512 run.

**D2048 at 262K.** At 32 on the first 24 books the inherited 16× model improves G64 over its parent .001545 [−.000740, .004334], with 64K and full penalties .002533 and .000988. Check 75% interpolation, other documents and the quarter-rate run. Lock the `matched_exposure` estimates from 8/16/32 before starting the continuation.

| 262K updates | Method | 4K | 64K | Full | G4 | G64 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | Measured | .769038 | .746794 | .736497 | .032541 | .010298 |
| 64 | Exposure | .769093 | .746494 | .735114 | .033978 | .011379 |
| 64 | Steps | .770639 | .747761 | .735304 | .035335 | .012457 |
| 64 | Local rate | .769204 | .746027 | .735640 | .033564 | .010386 |
| 128 | Exposure | .768856 | .745933 | .734015 | .034841 | .011918 |
| 128 | Steps | .769419 | .746520 | .733680 | .035739 | .012840 |
| 128 | Local rate | .769322 | .745484 | .735035 | .034287 | .010449 |

**Longer direct extension.** Test whether the d2048 benefit over matched training survives beyond the current domain of the smaller models. Use the same direct 16× recipe from [train47](https://github.com/marin-community/marin-logbooks/commit/d20af9f26608c2dd13714f94c7e94782b13f4e32) and retain optimizer state. At d1024 continue 768 to 896/1024 (9b88341f), at d1536 continue 768 to 1024/1280/1536/1664/1792/2048/2304/2560 (28e69004). Subject to the cost of the 262K experiment, at d2048 continue 4096 in 256-step intervals through 6144 (d3b77102). Match approximately 2.8% of 4K pretraining at the top two widths, while ensuring all smaller donors support both endpoints. This equals roughly 60% of nominal 65K-only training. The direct schedule begins at 5% of peak and uses the combined 16K and 65K decay length.

The primary forecast averages two estimates equally. One adds the mean remaining change in the smaller donors interpolated at equal shares of pretraining. The other fits inverse square root on the recipient’s last three designated checkpoints. Compare against holding, direct log, inverse root alone, the two-point rate method and donor-only transfer. Freeze at 768 for d1536 and 4096 for d2048. Measure absolute errors for 4K, full and G4 separately and require all within .0005. No updates of these forecasts using later results. Also check how the score changes at nominally matched training work.

The [manifest](launches.md) covers 1,709 attempts through 00:31 UTC.

### 2026-12-24 00:44 UTC - What transfers with scale

**Scale the budget separately from the recipe.** The latest direct runs use a common stream construction, 16× weight and a single global attention rule. The peak learning rates and duration follow the Mochiko ladder. The scale-aware stopping and cooldown experiments vary duration with model size. None of those measures whether the best long-data odds or attention parameters change with width. For the longer budget test use `long_transfer` with the frozen blend above. Five focused synthetic tests passed. The equal-step staged ladder also changes the amount of earlier training relative to model size, so avoid interpreting its width effect as intrinsic.

**Inference intervention.** The learned retrieval gate with 64 neighbors and longest matching suffix improves full BPB on the 238 by .004445 [.003179, .005894] at d768 direct 128. It beats the constant gate by .002367, semantic retrieval alone by .000323, lexical alone by .003709 and a rotated-follower control by .004446. With the existing correction on both sides the improvement is .003056. At d2048 standard 4× 512 the development improvement is only .000387 [.000117, .000686], or .000306 with correction. Check d2048 on the 238. The endpoint, training treatment and relative budget also differ between these models.

**262K.** At d2048, inherited 16× after 32 steps on 96 other books vs the 65K parent increases G64 by .001392 [.000355, .002496]. The 64K loss goes up .002228, full goes up .000836 [−.000358, .002028]. On 72 other books G64 increases .001429 and full goes up .000005. On 63 projects G64 increases .000033 and full goes up .000553. The gain estimate on books still needs the shorter-loss guard.

### 2026-12-24 00:52 UTC - Does the best mixture change with size?

**Cooldown.** D2048 direct at 2048 with 192 final steps of linear decay yielded .542285/.507063/.035221 on 79. Relative to the unmodified run, the forecast change was −.000290/−.000225/−.000065 and measurement was −.000283/−.000212/−.000071. The .000490 full-loss cost vs staged 2048 + 2048 passes the .0005 point limit by .000010. On the other 238, the change vs unmodified direct was −.000542/−.000643/+.000101, with gain interval [−.000165, .000378]. The cost vs staged was +.000298/+.000600/−.000302. This fails on full loss. Compared with direct 2362 it differs by +.000235/+.000179/+.000056 on 238. The cooldown is a plausible cheaper way to reach the 2362 model but the intervals extend outside tolerance. At the scaled d768 and d1024 stops on 238, full improved .000406 and .000464 while gain fell .000125 and .000160.

**Training intervention.** Run the direct 4K to 65K path from [train47](https://github.com/marin-community/marin-logbooks/commit/d20af9f26608c2dd13714f94c7e94782b13f4e32). Vary length odds within each Harrier cell only. Use the same growing attention, 4,194,304 tokens per update, original optimizer state, size-dependent schedules, CP4 at d1536, and GB200 at d2048. The earlier d512 sweep saw saturation beyond 16×. Test whether shorter samples protect the smaller models from forgetting, and whether the best odds shift with size. This changes no shared datasets.

| Width | Save updates in the new pilots | 4× | 8× |
| --- | --- | --- | --- |
| d768 | 8, 32, 64, 128, 256 | 51b941fa | d08783fd |
| d1024 | 8, 32, 64, 128, 256, 384 | 593fc808 | 0b945e4e |
| d1536 | 128, 256, 512, 768, 1024 | 286a4a74 | 6b7ba32f |
| d2048 | 512, 1024, 1850, 2048 | a8f693b2 | 8008b133 |

Predict each treatment change from direct 16× at the same update. Average smaller models' paired changes interpolated in log steps at equal shares of 4K training. Compare nearest donor, zero change and raw update counts when covered. Freeze before scoring d1536 at 128/256/512/768 and d2048 at 512/1024/1850/2048. Use only earlier widths for the decision. Minimize full loss with at most .0005 cost in either short BPB or G4 vs fixed 16×. Break ties toward the higher weight. Compare with always 16×, always 8× and the best observed feasible weight. Report paired uncertainty, actual constraint failures and single-arm coverage if computing only one new d2048 intervention. The primary selection uses the 79 documents, with the 238 as an independent check of that decision.

### 2026-12-24 00:59 UTC - Train the model to choose among old tokens

**A later extrapolation.** For direct d1536 at 768, the measured 238-panel triple was .571084/.533253/.037832. From 256, fractional transfer gave .571610/.533799/.037811. The gain error is .000021 and the loss errors are .000526 and .000546. The maximum raw-step error was .002266. From 128 the fractional forecast's maximum error was .000344 vs .002448 raw.

**Beyond 65K.** On 24 books at d2048 262K update 64, G64 was .009869, below the .011379 exposure and .012457 step forecasts. Holding .010298 was better. Full loss .736023 vs .735509 in the parent, 64K .745892 vs .744261. The gain over the parent is compatible with zero.

**Choice objective.** The joint retrieval gate at d2048 on the 238 lowers full loss by .000183 [.000055, .000329]. Semantic retrieval alone accounts for all but .000009. To test whether the model can learn to distinguish plausible old tokens without inference changes, take labels whose most recent occurrence is in the same segment at least 16,384 tokens before the predictor. Use up to 128 per row, weighting for subsampling. Add 0.25 times cross-entropy with a detached output head and a fixed token denominator. Compare normalization over all equally eligible token IDs in that prefix with the full vocabulary on the same positions. Keep original language modeling loss, optimizer, data and inference fixed.

Run `--distant-choice restricted` or `unrestricted` on the 16× direct growing prescription. First d768 through 128 (0780f186, e2edaee2), then d1024 through 256 (e6a1080e, 01e80a2e) if informative. Save 8/32/64/128 when interior. Require a full-loss improvement with at most .0005 short cost and improved G4 before promoting. Compare at equal tokens and report any overhead. The six synthetic tests include CP4 normalization and gradients against enumeration, subsampling across layouts and a BF16 optimizer step. Six trainer checks passed. The previous full suite passed 482 tests with one skip. Seven synthetic checks of the separate `odds_transfer` forecasts passed.

### 2026-12-24 01:02 UTC - Register longer direct d1536 predictions

On 79 documents at 768, actual was .597337/.565713/.031624. From 256 the [fraction and raw projections](https://github.com/marin-community/marin-logbooks/blob/3bbe6537fd712d2b48f948745c27f6483608f43e/logbooks/169-mochiko-context/notebook.md) gave maximum errors .000772 and .002945. Raw got G4 nearly exactly because the errors on both losses were almost identical. The analogous 238-panel test favored fractional transfer on all three metrics. The later 128/256/512 log fit misses G4 by .000267 on development and .000363 on 238. Inverse root misses by .000220 and .000114, but misses both 238-panel losses by more than .0008. A good gain fit alone is insufficient for choosing when to stop.

Use [long_transfer](https://github.com/marin-community/marin-logbooks/blob/f8176c10fa740d554eef6d9c26c22bc2b2e32c1c/logbooks/169-mochiko-context/long_transfer.py) with `--recipient d1536` from 768. The SHA-256 of the output before reading any of these scores is `aaa0b3919fa941b082e617da0579d0580da18b8a3bf3c28f971b97420e763fb2`. Compare the frozen blend to simple extrapolations and fixed-fraction transfer. Each triple is 4K/full/G4.

| Update | Development | 238 documents |
| ---: | --- | --- |
| 1024 | .596971/.564943/.032028 | .570504/.532118/.038386 |
| 1280 | .596493/.564105/.032388 | .570203/.531499/.038704 |
| 1536 | .596063/.563355/.032708 | .570103/.531172/.038931 |
| 1664 | .595981/.563107/.032874 | .570018/.530951/.039067 |
| 1792 | .595908/.562882/.033026 | .569940/.530750/.039190 |
| 2048 | .595774/.562482/.033292 | .569800/.530394/.039406 |

### 2026-12-24 01:20 UTC - Predict a stop and distinguish the experiment cost

**Stop at a fixed forecast.** From the [768-origin estimates](https://github.com/marin-community/marin-logbooks/blob/a20f451e895d943a8766a40266436d442fb3ab7e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0102-utc---register-longer-direct-d1536-predictions), match d1536 direct 2048 by stopping at 1792. The predicted Δ4K/full/G4 is +.000134/+.000400/−.000266 on 79. On 238 it is +.000140/+.000356/−.000216. At 1664 the full penalty would be .000625 on 79 and .000557 on 238. Ratio 1.143× by tokens or analytic FLOPs. Using 5,319 seconds through 768 and 6.6 seconds per subsequent step with 180 seconds for restart gives a projected 1.138× elapsed. Expect no saving vs a 1536 endpoint. Run `long_stop` for these endpoints, plus 2560 and the later d2048 6144. Use the earliest feasible stop predicted on development for both panels and exclude later saves in verification. Three synthetic tests passed.

**Charge the retry.** D2048 cooled 2048 vs direct 2362 has a 1.153× token ratio on the resulting model path. Training through the intermediate save at 1850 and then running the fork took 9,091 s (159.8 GB200 hours). The full experiment also completed the unused parent suffix, costing 9,985 s (175.1 GB200 hours). Against the 2362 reference, 10,486 s and 183.4 GB200 hours, the measured ratio is 1.050× by time or 1.047× by GPU hours. Against staged the actual time ratio is 1.536× but that comparison missed the .0005 full-loss target on 238. D1024 short cooldown incurred an extra .846 H100 hours in its failed first attempt. The d1536 fork ran concurrently with the parent for 1,376 s, so actual combined GPU time and elapsed time differ materially.

**262K.** At d2048 128 the inherited model reached G64 .012510 vs exposure .011918 and local .010449. Relative to its parent the 24-book G64 improvement was .003758 [.000901, .007096]. Full improved .001609, but 4K and 64K cost .001407 and .002149. The 64K cost is more than half of the apparent gain. Check the other books, projects and slower rate before drawing conclusions.

### 2026-12-24 01:25 UTC - Quarter-rate predictions and a smoothing probe

At the ordinary rate on the other 72 books, d2048 update 128 increases G64 by .003297 [.001949, .004840]. Full improves .001682 [.000178, .003258]. 4K, 16K and 64K losses increase .001986, .002754 and .001616. On 24, forecast the quarter-rate arm from its own 8/16/32 observations using `matched_exposure`. Values are 4K/full/G4/64K/G64.

| Steps | Transfer by cumulative rate | Transfer by updates | Extrapolate local rate |
| ---: | --- | --- | --- |
| 64 | .769582/.736609/.032972/.748475/.011865 | .769953/.736670/.033283/.748766/.012096 | .768493/.737765/.030728/.747853/.010088 |
| 128 | .768551/.735025/.033526/.747378/.012353 | .768733/.735046/.033687/.747525/.012479 | .768592/.737695/.030897/.747891/.010196 |
| 256 | .768607/.733645/.034963/.747079/.013434 | .768925/.733774/.035151/.747371/.013598 | .768663/.737646/.031017/.747918/.010272 |

**Early choices.** Direct d768 at 128 with restricted vocabulary gave ΔG4 +.000170 and Δfull −.000194 on 79. On 238 these reversed to −.000195 and +.000052, with G4 interval [−.000398, .000008]. Against unrestricted on the same labels, G4 fell .000207 on 238 and full changed by −.000002. Stop the choice intervention. On the length odds check from d768 to d1024, the 79 selected 8× at 32 and 64, while 16× won both measurements. At d1024 128 the smaller-width prediction on both panels is 16×.

**Four saves.** Test temporal averaging on the direct pilot using the same 1.48 QK and .2 global ramp after 16K. [Qiao et al.](https://arxiv.org/abs/2610.29352) average under a constant learning rate. Our training uses decaying rates. Start at d768 and d1024 with 256/384/512/768, then d1536 with those saves and d2048 with 3072/3386/3584/4096. Compare an FP32 mean with the final save, decay fork and the midpoint where available. Report the cost of restoring all four checkpoints separately. Four CPU checks passed, including expert placement and delayed router corrections.

### 2026-12-24 01:27 UTC - Select long-document odds for d1536 at 128

Use [odds_transfer](https://github.com/marin-community/marin-logbooks/blob/f8176c10fa740d554eef6d9c26c22bc2b2e32c1c/logbooks/169-mochiko-context/odds_transfer.py) with `--recipient d1536 --targets 128`. SHA-256 before scoring `3407b1380a7857dc38e99ff9753e2251756af39755c01987367d158bd81b244e`. Apply the development choice **8×** to both panels. It wins 66.7% of paired document resamples on the forecast, conditional on the donors. If selected on the 238 it would win only 27.3% and the point choice would be 16×. Test that disagreement.

| Panel | Δ4K/full/G4 for 4× minus 16× | Δ4K/full/G4 for 8× minus 16× |
| --- | --- | --- |
| 79 | −.001057/−.000139/−.000918 | −.000594/−.000235/−.000358 |
| 238 | −.000523/+.000318/−.000841 | −.000248/+.000088/−.000336 |

At d1024 update 128, 16× won as predicted. The observed 8× differences were +.000230/+.000388/−.000158 and −.000414/+.000035/−.000449. At 32 and 64 the choice from the d768 development curve would have been wrong. The same 16× optimum at these three saves makes a useful control for adaptive selection.

**Other hypothesis.** At 262K update 128 with 75% of the change in weights from the parent, the 24-book G64 improvement is .002266 [.000255, .004686]. Full improves .002202 [−.000049, .004650]. 4K improves .001336 and 64K worsens .000064. Repeat on the other 72 and check whether the 16K window stays stable.

### 2026-12-24 01:33 UTC - Two longer predictions and a test at 1,024

**At d1536 1,024.** On 79 the measured 4K/full/G4 was .597000/.564501/.032499. The frozen blend had maximum absolute error .000470 vs .001212 for holding and .000404 for log. On 238 it was .571387/.532757/.038631. Blend error .000883 exceeded holding .000799, log .000739 and the integrated-rate model .000514. The short view accounts for the largest miss. Limit claims about transfer to specific budgets.

**Extend the table.** Run `long_transfer --recipient d1536 --extended-d1024` with the two later d1024 observations. The first six targets are byte-identical to the original. Digest `b4bcaed4ae8b9c41e9e4580014ee69f792b23ce414785d600e3f48f58bc662ba`. For 2304 the predictions are .595571/.562146/.033424 and .569608/.530056/.039553. For 2560 they are .595293/.561898/.033395 and .569393/.529724/.039670. Stop at 2304 for a predicted 1.111× by tokens, about 1.108× by elapsed including the restart. The inverse-root comparator would stop at 2048.

**Weight transfer.** At d1024 256 select 8× on development (forecast Δ4K/full/G4 −.000478/−.000081/−.000396). The 238 forecast would choose 16× (+.000259/+.000631/−.000373 for 8×). Use `odds_transfer --recipient d1024 --targets 8 32 64 128 256 --verify 8 32 64 128`. SHA-256 `6fee1b73b801c31e3a6dcbeb2d86b4abbffe07a8045fd45b57120fa13647681e`. At update 8 only raw transfer has support.

**262K.** At the default rate, 128 inherited updates improve full .001780 on 96 new books and .000976 on 63 new projects, while worsening 64K .001671 and .000399 respectively. At quarter rate on 24 books the 64-update gain over the 64K view was .010503, below both transfers. Maximum error exceeded .0028 for all methods.

**Other controls.** Averaging four saves at d768 changes G4 by −.001172 [−.001866, −.000527] relative to the final and changes full by +.000050. The midpoint of 512 and 768 beats four-way averaging on full by .001366 [.000741, .002060]. The CPU suite through f8176c10fa passed 500 tests with one skip.

### 2026-12-24 01:43 UTC - Is shuffle noise bigger than the scaling improvement?

**New experiment.** Existing bands resample paired documents. The same models and training shuffle recur in every draw. A .0003 BPB win on these models may vanish when the order of the training data changes. Keep the 4K model, optimizer, length distribution rule, attention, budgets and evaluator fixed. Vary the shuffled training data only. Pair the 8× and 16× arms at each of three seeds. The previous pilots used 65536. The additional seeds are 65537 and 65538. They are new training draws, with shared data and an identical base across seeds. They do not measure variability in pretraining.

Use [train](https://github.com/marin-community/marin-logbooks/blob/d5daec8bfc55831af8d29ee79ff8603c83fa8434/logbooks/169-mochiko-context/train.py) with `--direct-from-4k --phase 65k --attention growing --data-seed SEED --long-weight W --wandb-mode offline --version 2026.12.23`. Set the last save as `--updates` and preceding saves as `--at-update`. The final step is identical across new arms at each width. Pilot suffixes below are in order 8× seed 65537, 8× seed 65538, 16× seed 65537, 16× seed 65538.

| Width | Saves | Pilot ID suffixes |
| --- | --- | --- |
| 768 | 8, 32, 64, 128, 256 | a67c0350 56414960 5c9011ed 7bdfe500 |
| 1024 | 8, 32, 64, 128, 256, 384 | e143041f aa13be90 566a3a62 283eb797 |
| 1536 with mesh 4 4 | 128, 256, 512, 768 | 8bb8a118 611292e3 e92ea023 06371922 |

Score natural 4K/full/G4 on 79 and 238. Compare sample SD among the three paired treatment effects to the conditional document intervals. Report each sign and selection on its own. Two width transfers are possible. Use fractional progress to interpolate the signed paired effects on each smaller width, average over seeds and widths, and apply the existing full-loss choice with short cost and G4 deficit each ≤.0005. Diagnose sensitivity to replacing the single donor stream. Judge the two additional shuffles separately from the original. Since 4× is omitted, this is specifically a test of moving from 16× to 8×. Include the cost of exploratory seeds in the research cost, outside the single-path speed estimates.

**Replication at 262K.** At 75% interpolation on 72 books the full drop is .002523 [.001257, .003854], with 4K/16K/64K costs +.000115/+.001163/+.000240. G64 increases .002763 [.001506,.004121]. On 96 books and 63 projects, weight domains equally. Full improves .001931 versus .001378 at 100% and G64 increases .001797 versus .002413. The 4K/16K/64K changes are +.000716/+.000572/−.000133. The default at 100% costs +.001525/+.001828/+.001035. Fit a quadratic through 0, .75 and 1 on the 159. At .62 the estimated changes for 4K and 16K are about +.00041 and +.00013. Test .62 on those documents and report as reuse of development data. Separately, 24-book quarter-rate 128 vs full-rate 32 yields G64 +.001441 [−.000450, .003451]. At 128 the exposure maximum error .001015 beats steps .001163 and local .003112.

**Four saves.** At d1024 and d1536 four-way averaging reduces G4 by .001561 and .000978 at 768. Both intervals exclude zero. Full changes −.000498 and −.000191, with both intervals crossing zero. Early saves improve 4K by more than they help full.

### 2026-12-24 01:49 UTC - Predictions and actual retrieval

At d1024 256, 8× vs 16× costs .000902 full on 79. On 238 it helps full by .000613 but loses .000561 G4, outside the tolerance of .0005. The reference 16× won at 32, 64, 128 and 256. Run `odds_transfer --recipient d1536 --targets 128 256 512`, digest `9898a1aaedcb5232fe36f88a62274e26b11fe26b1a15afe54d3d95f470e42f71`. Select 8× at 256 (Δ4K/full/G4 −.000299/−.000044/−.000255 on 79, −.000102/+.000270/−.000371 on 238) and 16× at 512 (8× would give +.000265/+.000453/−.000188 on 79 and −.000116/+.000122/−.000238 on 238). Seven focused tests passed for `shuffle_variation`.

On 24 OpenAI MRCR conversations at 262K, score the answer body by teacher forcing with nonce and demonstrations given. With `mrcr_effect` on oracle262, full PPL improves from 1.04713 on the d2048 65K parent to 1.03878 after 128 steps at the ordinary rate and inherited attention. Full BPB falls .014166 → .011703, Δ−.002462 [−.003704, −.001511]. Recovery rises .95988 → .96484. Qwen3.5-2B-Base has .042478 BPB and .89611 recovery. Its G4 is larger, .434909 vs .395594. Use BPB across tokenizers and replicate on more tasks.

### 2026-12-24 01:52 UTC - Test higher odds and additional MRCR examples

The lower direct odds missed the target at d1024. Extend the grid upward. Compare 32× vs 16× using `odds_transfer --above` and keep the earlier 4×/8×/16× test separate. D768, d1024 and d1536 match the 8× update sets (pilot suffixes fc77569f, c91d6455, 30edcb34). Try d2048 at 512 and 1024 (9eb30c4e) if supported by the earlier tests. Ties go to the control. The 16 joint shuffle and odds tests passed.

Run `HF_HUB_OFFLINE=1 uv run --no-sync python -m logbooks.169-mochiko-context.mrcr_replication --length 262144 --per-stratum 12 --exclude /tmp/m169-eval{16,65,262}-v1.jsonl.gz /tmp/m169-repl65-v1.jsonl.gz --out /tmp/m169-repl262-v1.jsonl.gz` on the existing pinned corpus. Require a Marin prompt at least 131,072 tokens, and each tokenizer to fit the full task with answer in 262,144. Target 12 prompts per needle count and distance cell. The 11 focused MRCR checks passed. Compare the unchanged 65K parent, 262K inherited and Qwen at fixed examples. Report separately from natural text.

At d2048, averaging 3072, 3386, 3584 and 4096 improves 4K and full by .001705 and .001388 [.000657, .002118] vs 4096, while G4 changes by −.000317 [−.001002, .000346]. Check the same four on the 238.

### 2026-12-24 02:00 UTC - Separate order from amount

**Is the recipe already scaling?** The long-odds multiplier maps to almost identical long-source shares across widths. Use `mix_audit --stats STATS` with the [published sample](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fgrug%2Fmochiko%2Fharrier-d2048-sample%2F2026.12.15%2Flength-stats%2Flength_stats.json) at `s3://marin-us-east-02a/marin/grug/mochiko/harrier-d2048-sample/2026.12.15/length-stats/length_stats.json`. For a 49,152-sequence block the 4×/8×/16×/32× shares go from 43.15/55.30/66.31/75.64% at d768 to 43.15/55.32/66.34/75.69% at d2048. Counts include an estimate for the tiny unsplit cells. At 16×, exact row slots cycled through twice or more account for 16,593 / 2,823 / 4 / 0 repeated draws out of 131,072 at 2,048 updates by width. These are within-phase simulated repeats. They exclude identical content in different slots or reuse of pretraining data.

**Matched curriculum.** Restore at direct d768 128. Swap 410 short rows in the first 4,096 with long rows in the next 4,096, matching the cluster and quality cell. Reverse the direction for a second control with the same quotas by cell. Use `train` with all original 768-update arguments and `--curriculum long-first 128 256` or `--curriculum short-first 128 256`. Compare with the ordinary direct save. Each arm sees the same rows and schedule. Attention work, routing and clipping can still change by batch. Verify logged permutation digests against `mix_audit --stats STATS --sizes d768 d1024 --weights 16 --curriculum 128 256`. Expected prefixes are b744a7a4/06eb0576 and dd8bc6af/a7de5233. Prefer long-first if full improves, G4 holds or improves, and 4K and 16K costs stay ≤.0005 on 79 and 238. Check against reverse and replicate at d1024 before scaling. Train and curriculum suites passed 78 tests.

**Precommit the new-shuffle scorecard.** In `shuffle_transfer`, first predict 8× vs 16× using the mean of the three smaller-width shuffles. Where an origin exists, transfer native changes for both arms too. On d1024 use 32, then 32 → 64, 64 → 128, 128 → 256 and 256 → 384. On d1536 use 128, 128 → 256, 256 → 512 and 512 → 768. Reveal only one later endpoint per call. The main score averages the maximum of three absolute BPB errors per new shuffle over 65537 and 65538. Compare original, matched, unmatched and zero change. The existing 65536 outcomes up to 256 on d1024 and 4× at 128 on d1536 are already known. The 19 transfer and related tests passed.

**Checks.** On 159 reused documents, 62% of the 128-update change at 262K gives Δ4K/16K/64K/full = −.000049/+.000041/−.000500/−.002065. Paired G64 improves .001566 [.001044, .002117]. At direct d1536 update 1280 the blend maximum error is .000287 on 79 and .000648 on 238. The ordinary sampling forecasts are byte-identical after adding 32× support.

### 2026-12-24 02:05 UTC - Independent test for preserving short contexts

Build 96 additional 262K books. Test 62% of the inherited 128-update weight change from the d2048 65K parent on these books first, holding attention fixed. Require a fall in full BPB and an increase in G64 with paired 95% document intervals excluding zero. Require the 4K, 16K and 64K loss changes each ≤.0005 BPB on the point estimates. Measure G4, G16, G64 and the changes under the count correction separately. Compare native outcomes with Qwen3.5-2B-Base using the same text. Check the d2048 four-save 65K average against the final save on the exact shorter prompts as well. Book authorship and typical training overlap remain limitations.

Run [long_books](https://github.com/marin-community/marin-logbooks/blob/8ec4bbd1b2c94737c3c0c7d33ff5266661865949/logbooks/169-mochiko-context/long_books.py) with `uv run --no-sync python -m logbooks.169-mochiko-context.long_books --shards 22 --count 96 --history-grid --exclude /tmp/m169-{eval16,eval65,eval262,holdout16,holdout65,package16,package65,agent65,longbooks262,repbooks262,crossbooks65,crossbooks262,project65,project262}-v1.jsonl.gz --also-65k /tmp/m169-newbooks65-v1.jsonl.gz --out /tmp/m169-newbooks262-v1.jsonl.gz`. If fewer than 96, use all 23 shards at 96, then reduce to the available count. The pinned tokenizer downloads for `mrcr_replication` required dropping `HF_HUB_OFFLINE=1`. The data and tokenizer revisions are unchanged.

**Upper budget.** On 238 at 65K the four-save average vs direct d2048 4096 improves 4K by .001111 [.000601,.001618], 16K by .001146 [.000634,.001656] and full by .001107 [.000634,.001580]. G4 changes by −.000004 [−.000357,.000338]. This is a language-loss improvement with the gain preserved. Separately on the 24 books, quarter-rate 256 at 262K worsens full by .000165 and 64K by .002285. G64 .010873 falls well short of .013434. Retain the default rate and test weight blending.

**New odds prediction.** Before measuring 768, choose 16× at d1536. Predicted 8× Δ4K/full/G4 −.000012/+.000404/−.000416 on 79, −.000437/+.000037/−.000474 on 238. Run `odds_transfer --recipient d1536 --targets 128 256 512 768`. Digest `5f396333464f0c9aa102f49ec512f84edfa1ff3c904be457dc77e744ccb30969`. Through 256, measured 4× G4 losses are .001739 and .001494 on 79, .000686 and .000740 on 238.

### 2026-12-24 02:13 UTC - Combine independent changes to training and scoring

Measure the count policy and history ensemble on top of two weight changes. Preserve native scores. Compare 62% interpolation of d2048 inherited 128 at 262K with the 65K parent and separately compare the final-four mean at 65K against direct 4096. Use the same 96 books and project documents, then the additional 96 books when ready. With `interpolate` or `temporal_mean`, use the registered checkpoint arguments plus `--qk 1.48 --log-scale 16384 .20 1 --history-guard 0 --similarity-scale 16 --token-losses --batch-tokens 16384` and all 4K, 16K, 32K, full views plus 64K and 128K at 262K. Run `policy_comparison --coefficient .125` with both native and corrected controls. Check the native scores from the two implementations for agreement. Retain the 62% native test as primary on new titles. The count correction and ensemble need additional inference work. All 48 focused CPU tests passed.

### 2026-12-24 02:15 UTC - Measurement and timing records

The [launch manifest](launches.md) resolves 1,884 job attempts against 86 source snapshots and 29 panels. Entries for [23 December](notebook-2026-12-23.md) remain in chronological order in a separate file, including the initial protocols, earlier failures and controls. The new matched sampling, order and score calculations are at [8ec4bbd1](https://github.com/marin-community/marin-logbooks/commit/8ec4bbd1b2c94737c3c0c7d33ff5266661865949) and [42f82cdf](https://github.com/marin-community/marin-logbooks/commit/42f82cdf71ebe8c05823ae64da853dbbf2155b36).

At d2048, 2,362 direct updates vs 2,048 at 16K followed by 2,048 at 65K gives 1.434× by estimated model FLOPs, 1.463× by elapsed time, 1.419× by GPU hours. The worst 4K loss cost, full loss cost or G4 deficit on either panel is .000421. Cooling to 2,048 beats that direct 2,362 comparison by 1.050× elapsed, but measured against staged it incurs .000600 full loss on 238. The .0005 point criterion is not transitive. The staged comparison uses the times to each checkpoint. Training past the reference, model selection and evaluation costs are separate. The retry and unused parent suffix are charged to the corresponding branches.

### 2026-12-24 02:20 UTC - Repeat the three-point forecast later in the run

The 768-origin blend on the 238 had maximum error .000883 at 1,024 and .000648 at 1,280. Keep those forecasts for the speed and main accuracy tests. Also run `long_transfer --recipient d1536 --extended-d1024 --origin 1280` to predict update 1,536 and beyond from 768, 1,024 and 1,280. This keeps rate anchored at its previous 256, uses the latest three saves for log and inverse-root, and starts the smaller-rung increment at the matched fraction of 1,280. Compare the recalculated blend with the original plus holding at the latest save. Repeat at 2,048 to predict 2,304 and 2,560. For d2048 repeat at 4,608 to predict 4,864 and later. The stopping test still uses the first forecasts. Nine focused tests passed.

At 262K d2048 32, 4× standard increases apparent G64 by .004800 on 24 books but worsens full loss by .002315 and 64K loss by .007115. With its parameters held fixed and the original 65K attention rule at evaluation, G64 differs from the parent by just .000197. Full and 64K losses both rise by more than .008 BPB. Reject this as evidence of better use of the extra history.

### 2026-12-24 02:22 UTC - Freeze from 1,280

Using [6e8ece9f](https://github.com/marin-community/marin-logbooks/commit/6e8ece9f8868927d5d8e241446780196b5c9b17d) the unverified output has SHA-256 `fd35cb9ac215ef832e5e51fd50ccbce59d3d6ed7068ca668af4920ec6c9b17ce`. At 1,536 the moved three-point blend predicts .596183/.563080/.033103 on 79 and .570909/.531592/.039317 on 238. Three-point log alone predicts G4 .033165 and .039495. At 2,048 the blend predicts .595893/.562123/.033770 and .570705/.530840/.039865. Leave the earlier stopping test unchanged.

### 2026-12-24 02:46 UTC - Match the global scale at both endpoints

**Which decisions transferred?** At d1536 update 128 the [8× development choice](https://github.com/marin-community/marin-logbooks/commit/9a7b1cb30f) missed. Compared with 16× it cost .000995 full and lost .001371 G4 on 79. It cost .000455 and lost .000378 on 238. At 256, 8× cost .000612 full and lost .000532 G4 on 79. On 238, 8× wins on point estimates. Full changed −.000205 [−.000802,+.000386], G4 +.000005 [−.000525,+.000557]. The paired document intervals include both signs, before allowing for shuffle variation. The 4× arm at 512 lost .000583 and .001099 G4 on the same two panels.

**The fourth point.** At 1536 direct, measured .595682/.562971/.032711 on 79 and .570561/.531604/.038957 on 238. The original blend from 768 missed G4 by .000003 and .000026. Both absolute losses had errors exceeding .00038 on each panel. Maximum error on the 238 was .000458 from 768, .000359 from 1280, .000538 log from the latest three and .000289 held. The predicted stop at 1536 was the first feasible joint stop, even though 1280 passed on the 238 alone. At 1664, maximum error from 768 was .000992/.000835, from 1280 .000572/.000073. Moving the fit helps sometimes.

**New training control.** The growing direct recipe still changes the local and early global query multiplier from 1.30 to 1.48 as it jumps from 4K to 65K. Run `--direct-from-4k --attention anchored` with 16× and the same update grids as 8×. Keep 1.30 for local queries throughout, and for global queries through 4,608 keys. Reach the growing endpoint of 1.890343 at 65,536 keys with `--qk 1.3 --log-scale 4608 0.17105210486051683 1`. Begin with d768. Compare native losses and G4 and cross the attention rules at the same save. Changing the local and midrange global scales together limits attribution. Project the changes from smaller widths before scoring larger ones. The training suite passed 73 tests. The earlier full suite through 42f82cdf passed 537 with one skip.

**262K.** On the 24 books, 16× growing at 32 gives +.004915 G64, driven largely by .003929 worse loss at 64K. The full change of −.000986 has a paired interval [−.003647,+.001295]. With evaluation attention held to the 65K rule, full worsens .005383 and G64 changes by +.000651 [−.002276,+.004448]. Retain inherited scaling.

**Replication.** Built all 108 OpenAI MRCR conversations, twelve per distance × needle-count cell. No shared UID, exact answer or full prompt with the four prior MRCR panels. Repeated distractor messages are common. The prompts plus scored continuations fit both tokenizers. Use `s3://marin-us-east-02a/marin/experiments/cg169/corpus/repl262-508bd0d0.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Frepl262-508bd0d0.jsonl.gz)), SHA-256 `508bd0d040f72daa19e1898460f2f3acce8e0ed670862e45c09024cf3890484c` uncompressed, `9314d68f63a8ff4e7660c3200a4b269fa5e353f12f78560aa74b617fde549098` compressed. Run the parent, inherited update 128 and Qwen. Compare with `mrcr_effect` as at 01:49.

**New code test.** Run `uv run --no-sync python -m logbooks.169-mochiko-context.fresh_projects --cache-dir /tmp/m169-fresh-hf --count 96 --exclude /tmp/m169-{eval16,eval65,eval262,holdout16,holdout65,package16,package65,agent65,longbooks262,repbooks262,crossbooks65,crossbooks262,project65,project262,newbooks65,newbooks262}-v1.jsonl.gz --out-65k /tmp/m169-fresh65-v1.jsonl.gz --out-262k /tmp/m169-fresh262-v1.jsonl.gz --manifest /tmp/m169-fresh-v1.json` on the [pinned repository snapshot](https://huggingface.co/datasets/AmanPriyanshu/random-python-github-repositories/tree/53690024aaa0f56f81700bf504d9d5e16ec81a4d). Ignore task metadata and sample one continuation from each eligible repository, using the same targets at both lengths. Use the new-books protocol independently for these 96 repositories. The pooled result weights domains equally. Check each domain before claiming transfer. Complete ZIP archives stay local, along with the private citation manifest. Forks and pretraining overlap are possible. If fewer than 96 are available, keep all eligible projects. Ten offline synthetic tests passed.

### 2026-12-24 02:50 UTC - Freeze the transfer rule for anchored attention

Use [the two endpoint scales](https://github.com/marin-community/marin-logbooks/blob/04dc5d38814288ca75535a352453b28deef8190c/logbooks/169-mochiko-context/notebook.md#2026-12-24-0246-utc---match-the-global-scale-at-both-endpoints). In `odds_transfer --anchored`, compare the matched 16× direct runs. Evaluate smaller donors' changes between attention rules at the recipient's fraction of 4K training. The comparator uses equal update counts. Apply the development choice to both panels. As in the mix test, require at most .0005 extra 4K BPB and at most .0005 lost G4, then minimize full BPB. Keep a separate zero-change comparator. Treat failing to improve full and G4 together as insufficient evidence for raising the context gain curve. Check the contribution of the evaluation rule by scoring each d768 endpoint under both rules.

Use `--recipient d768 --verify 8 32 64 128 256` for observed effects and `--recipient d1024 --targets 8 32 64 128 256` for the first forecasts. The 8-step target lacks support at a matched fraction. The four new pilot suffixes in width order are fff6175f, 6f26ec80, 151bcea4 and ac3bae73. The earlier d1536 mix forecast through 768 is byte-identical. Eleven offline tests passed.

### 2026-12-24 03:05 UTC - Match optimizer age for 262K extension

The previous transfer compared different treatments. The d1536 donor started after the full earlier schedule at roughly 1.1% of peak learning rate. The d2048 recipient had trained for only 4,096 extension updates and was still at 4.79%. The global query scales differed as well. Use the same data construction and attention across widths and match the fraction of peak learning rate at the handoff. At the top width compare two 65K parents at the same absolute optimizer step. Earlier measurements of the staged one are known. Use those as a separate predictor.

Run `train --phase 262k --long-weight 16 --from-direct-65k --attention inherit --version 2026.12.23 --wandb-mode offline`. The 65K parent paths are in `train.DIRECT_65K`. The rows below give the direct 65K update, permanent 262K saves and planned artifact hash suffix. Use GB200 for d2048. Use default layouts on H100 otherwise. Use `measure --stage ctx262k --qk 1.48 --log-scale 16384 .20 1` throughout, including on the 65K parent.

| Width | Direct updates | Initial LR / peak | 262K saves | Suffix |
| --- | ---: | ---: | --- | --- |
| d768 | 256 | 4.743% | 1, 2, 4, 8, 16, 32, 64, 95 | f5196a23 |
| d1024 | 512 | 4.808% | 2, 4, 8, 16, 32, 64, 128, 254 | fc00ac45 |
| d1536 | 1664 | 4.789% | 4, 8, 16, 32, 64, 128, 256, 512, 754 | 18aeecf6 |
| d2048 | 4096 | 4.787% | 8, 16, 32, 64, 128 | c0005085 |

**Transfer protocol.** Start with the 24 books and the maximum absolute error over 4K, 64K, full, G4 and G64. Transplant the mean change between equal fractions of each width's nominal 262K allocation (95, 254, 754, 1833). Interpolate in log updates only inside observed donor ranges. From a recipient pilot at 8 on d1024, 16 on d1536 and 32 on d2048, predict the next doubling, two doublings and the endpoint. The main blend averages this change and a local inverse-root fit on the last three checkpoints at powers of two. Compare with holding, log, inverse root, raw steps where supported, and the individual transfer. D768 provides the first donor. Also check transfer directly from the 65K models, before any recipient pilot. For d2048 on the older staged trajectory, lock separate predictions from its 128 save before measuring 256, 512, 1024 and 1833. Compare the two parents' 128 trajectories on additional documents. Training has a shared shuffle within matched arms. Corpus uncertainty does not capture training noise. The 12 focused training tests and 25 horizon and exposure tests passed.

**65K results.** At 1792 on d1536, measured 4K/full/G4 .595052/.561822/.033230 on 79 and .570614/.531136/.039477 on 238. At that step, the 768-origin blend reaches maximum errors .001059/.000673 vs .000975/.000187 from 1280. At 768 the 4× vs 16× contrast is −.000352/+.000677/−.001029 on 79 and +.000418/+.001313/−.000895 on 238. The smaller model's 16× choice has held against 4×, while the comparison with 8× is still pending.

**Evaluation data.** Verified 96 new titles with exactly the same 4K, 16K and 32K histories at both lengths, identical continuations and identical 65K full and 262K truncated histories. IDs, full prompts and targets were distinct from all fourteen prior exclusion panels.

| Corpus | SHA-256 raw | SHA-256 compressed |
| --- | --- | --- |
| `s3://marin-us-east-02a/marin/experiments/cg169/corpus/newbooks65-82632202.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Fnewbooks65-82632202.jsonl.gz)) | `826322026ede187f189984e420d0a09cf42253c8af73b49670c66a76ac9af7dd` | `d8eea452f66513ac65cc756d0ca3e3ccd1f3ed54d2c2fa9a9e537f9f7495d03f` |
| `s3://marin-us-east-02a/marin/experiments/cg169/corpus/newbooks262-09e9d7f3.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Fnewbooks262-09e9d7f3.jsonl.gz)) | `09e9d7f3abe3c00a8896ef90c7bd07f3268e3e9b88e77ec2da82c7fe6d86926e` | `e3357deb9d1dd070bf56c1ee493f949ab267add1d66c4ddff51c1e7960adcccf` |

### 2026-12-24 03:11 UTC - Implement the four-width forecast

Use `direct_262 --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz --recipient d1024 --origin 0`. Repeat at origin 8 after measuring only through 8. For d1536 use 0 and 16, for d2048 use 0 and 32. For staged at d2048 use `--recipient staged --origin 128`. Add `--verify` with the requested endpoints only after recording the forecasts. The steps comparator uses every donor supporting the target. For the direct d2048 pilot the same-width staged changes give one additional comparator. The staged forecast uses smaller direct donors and no direct d2048 outcomes. All direct runs share inherited attention. This removes the staged donor mismatch in the original transfer, though their smaller optimizer differences and pretraining and data reuse still matter.

The 65K parent and 262K scores must specify identical attention settings on these prompts. The absolute step is insufficient to identify a parent at d2048. Check artifact names and revisions, target hashes and prompts before estimation. Error intervals resample the same books for all comparisons. Maximum absolute error is computed across the five metrics within each draw. Two synthetic transfer tests passed, covering a same-step parent mix-up, untranslated offsets, and held-out verification. The full training file passed 77 tests.

### 2026-12-24 03:26 UTC - A narrow stop at 1792 and a clean MRCR replication

**Stop.** The [early 1792 prediction](https://github.com/marin-community/marin-logbooks/blob/0798146bdeff3a5e430785fe8cbf512116b079e6/logbooks/169-mochiko-context/notebook.md#2026-12-24-0120-utc---predict-a-stop-and-distinguish-the-experiment-cost) passed both point checks against 2048 on d1536. Run `long_stop --recipient d1536 --endpoint 2048 --verify`. Differences are early minus late.

| Panel | Δ4K | Δfull | ΔG4 | Earliest passing save | Fraction of paired resamples passing at 1792 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 79 | −.000418 | +.000075 | −.000493 | 1792 | 44.7% |
| 238 | −.000094 | +.000156 | −.000250 | 1664 | 79.5% |

The gain limit of −.000500 is barely met on 79. Its paired interval is [−.001191,+.000181]. The measured training path took 12,349 s and 108.24 H100 hours to 1792, 14,037 s and 123.24 hours to 2048. Elapsed speedup is 1.137× vs 1.138× predicted and 1.143× by tokens or FLOPs. The 1,688 s difference corresponds to 15.00 H100 hours. We paid for the later training to check the forecast.

**Rolling prediction.** At 2048 we measured .595470/.561747/.033723 on 79 and .570708/.530980/.039727 on 238. The maximum errors from 768 at 2048 were .000735/.000908 and those from 1280 were .000422/.000141. Both matched the frozen outputs. Run `long_transfer --recipient d1536 --extended-d1024 --origin 2048` with the same files for the next forecast. SHA-256 `14dbbdbe19de2da2a1d47a4c09709ead7ec464f4158bababe161ce0e01dc85b9`. Before scoring 2304 and 2560, the blend predicts .594962/.561240/.033722 and .594537/.560899/.033637 on 79, .570515/.530670/.039845 and .570318/.530366/.039952 on 238. Keep the 768-origin stop test.

**OpenAI MRCR.** On the 108 new examples at 262K, inherited extension at update 128 improved teacher-forced answer PPL 1.04348 → 1.04038. The same answer conditioned on 4K regressed 4.0021 → 4.0286. Full BPB fell .012734 → .011845, Δ−.000888 [−.001321,−.000457]. The 4K loss rose .001972 [.001391,.002540]. That explains 69% of +.002860 in G4. Paired recovery change +.000602 [−.001194,+.002404]. At evidence distances ≥131,072 the full change is −.000123 [−.000672,+.000436]. Qwen3.5-2B-Base has higher G4 (.465742 vs .405060), worse full (.028671 vs .011845) and worse 4K (.494413 vs .416905). No inference about free generation follows. Use `mrcr_effect` with the repl262 results for d2048-65ih, d2048-262x16ih-u128 and q2b. The four tests passed after adding the paired 4K interval. Next check whether the frozen 62% interpolation helps protect 4K on this task.

**Independent repository test.** Found 96 eligible code targets in 140 archives. Each 65K history equals the corresponding 64K view in the 262K panel, with the same shorter prompts, UID and continuation. No shared UID, full prompt or exact target across the 16 exclusion panels per the paired generation check. No claim of pretraining disjointness.

| Corpus | SHA-256 raw | SHA-256 compressed |
| --- | --- | --- |
| `s3://marin-us-east-02a/marin/experiments/cg169/corpus/fresh65-7ebabde0.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Ffresh65-7ebabde0.jsonl.gz)) | `7ebabde074f5e2570af09c6dce996212de6e7ccd0b8b1feb24e9a434b0fe603f` | `a1d95eb8485bbd8437bb4033a9596b14893b706d71de7c2ac79dba96b171ea0d` |
| `s3://marin-us-east-02a/marin/experiments/cg169/corpus/fresh262-0fcffc4b.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Ffresh262-0fcffc4b.jsonl.gz)) | `0fcffc4b54d056332abbf236fec425e372844ae25dfecacfdf3f3ba1572d9a46` | `33f707344ece77ee4ad7d06e8e8e34de9fb583468ad3c8be08cf5f2519d082d8` |

### 2026-12-24 03:36 UTC - Predict the effect of averaging at a scaled training budget

The earlier 65K improvements from averaging the last four saves motivate a transfer test at similar fractions of training. Match endpoints first and measure the cost of a stale average separately. The four saves lag the endpoint by 53%, 38%, 19% and 7.5% on average in the first window at each successive size. The latter two widths share 256-update spacing. Temporal averaging adds checkpoint reads and FP32 addition but uses no extra training updates or model passes at inference.

For each window use [temporal_mean](https://github.com/marin-community/marin-logbooks/blob/d5daec8bfc55831af8d29ee79ff8603c83fa8434/logbooks/169-mochiko-context/temporal_mean.py), `--stage ctx65k --steps` with the absolute steps from the table, `--checkpoint` set to the last, and `--qk 1.48 --log-scale 16384 .20 1`. Use native 4K and full scores on 79 and 238. D768 is a calibration run already launched. The development d1024 mean is known. Reserve the four d1536 and d2048 means for prospective tests.

| Width | Direct updates | Absolute saves | Donor |
| --- | --- | --- | --- |
| d768 | 32, 64, 128, 256 | 11452 11484 11548 11676 | — |
| d1024 | 256, 384, 512, 768 | 30808 30936 31064 31320 | d768 256 |
| d1536 | 1280, 1536, 1792, 2048 | 92047 92303 92559 92815 | d1024 768 |
| d1536 | 1792, 2048, 2304, 2560 | 92559 92815 93071 93327 | d1024 768 |
| d2048 | 4352, 4608, 4864, 5120 | 225140 225396 225652 225908 | d1536 2048 |
| d2048 | 5376, 5632, 5888, 6144 | 226164 226420 226676 226932 | d1536 2560 |

Use `mean_transfer --recipient d1536 --target 2048` with the usual three 65K panels, repeat per row, add `--verify` to reveal the mean. The target is the score change of averaged weights relative to the final save. Start with the difference between the average of four individual scores and the last score. Add the earlier width's difference between scoring the averaged weights and averaging the scores. Compare maximum absolute error over 4K/full/G4 against each of zero, the local difference alone and transferring the entire treatment change. This conditions on scoring all four recipient saves. Report separately whether the mean at 5120 passes the .0005 three-way limit against the raw d2048 model at 6144. Seven synthetic tests passed.

One d768 u32 code evaluation at 8× on shuffle 65538 failed during client authentication. Iris and the output store showed no job or score under that ID. A new submission after renewal succeeded.

### 2026-12-24 03:39 UTC - A shared budget exponent and the first averaging transfer

**Mean.** D768 at 256 gained less from distant history after averaging the four saves. On 79 the effect was −.002268/−.000637/−.001631 and on 238 it was −.002901/−.000659/−.002241 in 4K/full/G4. Averaging the four individual scores would predict much worse full loss. For d1024 at 768, the [transfer](https://github.com/marin-community/marin-logbooks/commit/5676046b2ffaa18983d58cb014bd72c9054cb016) predicts −.003498/−.001933/−.001565 and −.002807/−.001880/−.000927. SHA-256 `095fa10bd6816782e470f683a32b525bc99f024e3138a96f28e4727c64875411`. The d1024 development result was already available. The additional 238 at this width are new for this mean.

**Can we write one law for budget?** Check a second forecast for 65K direct growing at 16×. Use $x = u / T$ where $u$ is extension updates and $T$ the 4K handoff step. For recent and full BPB use $y = a_{\rm width} + b f_p(x)$ with $f_p(x) = (1 - (x/.01)^{-p}) / p$, taking the log limit at zero. G4 is the difference. On smaller widths only, fit a shared exponent on the grid 0 through 1.5 in increments of .05 and a shared slope per loss after removing the mean at each width. Give each width equal weight in squared error across the three metrics. Keep observations at .002 ≤ x ≤ .04 with at least three per donor. Set each recipient intercept from the mean residual on the last three observations. Check using just the latest residual, fixed p of 0 and .5, and raw update counts on the same observations. Repeat fits under paired document resampling.

Use the longer d1024 and d1536 data as in `long_transfer`. Score d1536 as a replay at 768, 1280 and 2048. Freeze before scoring d2048 at 4352–6144 from 4096, then project from 4608 to 4864–6144. Keep the existing blend and stop predictions as the primary tests. Assess the new rule against holding, log extrapolation and the blend on the same target sets.

### 2026-12-24 03:46 UTC - First pooled shuffle forecasts

At d1536 768 (original shuffle), the 8× contrast favored lower full BPB on development by .000723 with interval [−.002006,+.000464] for the signed difference. On 238 the same arm cost +.000852 [+.000245,+.001474] and lost .000782 G4. All original prediction deltas match the frozen values. The 16× fixed choice matches seven of eight measured decisions on 238, compared with four of eight for transferring the development choice. Endpoints share parents and are correlated.

D768 has both treatments on three shuffles at 8 and 32 updates. At 8, all three favor 8× on both panels under the joint rule. At 32, the 238 favor 16× on all three, while the 79 favor 8× on two. On the 238 the three-shuffle mean full difference (8× minus 16×) was +.000188 at 32 with shuffle SD .000383 and conditional document SE .000180. The G4 difference was −.000523 with SD .000219 and document SE .000134. These are three data orders for each arm starting from one pretrained model.

Before the new d1024 runs, `shuffle_transfer --recipient d1024 --target 32` gives pooled predictions of −.000642/−.000370/−.000272 and −.000527/−.000181/−.000346. Both choose 8×. SHA-256 `33e2e54a8da11e3c314462a78d9c5bccda33ed3da55b74c8ee7a2f7e3fce9fb9`. The 65536 results are known. Evaluate the new 65537 and 65538 shuffles separately. The implementation of the shared exponent uses `shared_shape --recipient d1536 --origin 768` and the same three panel arguments as `long_transfer`. The six synthetic tests include a direct regression check. The preceding full test run at train53 passed 553 with one skip.

### 2026-12-24 03:49 UTC - Three prospective checks

**32× sampling at d1024.** With `odds_transfer --above --recipient d1024 --targets 8 32 64 128 256` the development and 238 decisions agree. Use 16× at 32, 64 and 128, then 32× at 256. The fractional rule lacks support at 8. At 256 forecast 32× minus 16× of −.000368/−.001110/+.000742 and +.000235/−.000224/+.000459. SHA-256 `75fa93237acf7742e7c140e1fdd4e4d3a1c886013037d5f91f6aa4b1ebe5b2a1`. Save 384 for use as a donor.

**Averaging at d1536.** At d1024 768 the four-save mean changed 4K/full/G4 by −.002059/−.000498/−.001561 and −.002035/−.000941/−.001094. The raw donor difference beat the adjusted transfer on 79. On 238 the adjusted transfer beat the raw change with maximum error .000939 vs .001148. From those results `mean_transfer --recipient d1536 --target 2048` predicts −.002380/−.002037/−.000343 and −.002950/−.002258/−.000692. SHA-256 `a9e6d84612758f0f9bc27358b2d6fbbe0aafb6c321b353de6ec0bc7834b5b424`.

**The common exponent.** [Shared shape](https://github.com/marin-community/marin-logbooks/commit/15b3db26ea15f332c3c8882b32e6980a95905c89) fitted to d768 and d1024 selects the boundary p = 0 on both panels. The 95% document intervals end at .15 and .10. A doubling thus predicts .001489 and .001233 additional G4, with raw and normalized steps indistinguishable after fitting the intercept. On a retrospective check at six d1536 saves from 1024 through 2048 using only three recipient observations through 768 to set the intercept, the mean maximum absolute error was .000426/.000321 compared with .000655/.000734 for the original blend. For gain alone on 238 the improvement was small, .000279 to .000256. This is a local trend over the specified budget range. The form and intervention were chosen after observing the d1536 errors.

From 2048 the shared curve predicts G4 .034104/.039996 at 2304 and .034330/.040183 at 2560. SHA-256 `c96b48dd6f42939a971efc3d1dcce1cf21b9a37e2003c0b4c70344d0a70fa21a`. This calculation overlapped evaluation at 2304. Use d2048 as the prospective test. Keep the published 2048-origin blend as the primary rolling forecast.

### 2026-12-24 03:54 UTC - Check recency and report d768 without a donor

At d1536 update 2304 the measured triples were .595669/.561826/.033843 and .570600/.530506/.040094. Maximum errors for the blends from 768, 1280 and 2048 were .000418/.000090/.000707 on 79 and .000991/.000055/.000249 on 238. All three predictions reproduced exactly. Choosing the most recent window costs accuracy here. The shared curve from 2048 had errors .000647 and .000148.

Across the three d768 data orders on 238, the SD of the 8× relative to 16× full-loss contrast was .000259/.000383/.000400/.000523 at 8/32/64/128. Their magnitudes exceed the uncertainty in the mean contrast from resampling documents (.000161/.000180/.000232/.000251). With three shuffles these are noisy estimates. At 128 the 8× contrast averages +.000134 full and −.000499 G4. Two shuffles favor 16×, one 8×. At 64 all three favor 16× on these documents.

Use `odds_transfer --recipient d768 --verify 8 32 64 128 256 --above` to display 32× vs 16× effects and omit `--above` for 4×/8× vs 16×. The first donor has no smaller-width forecast. Twelve focused tests passed.

### 2026-12-24 03:57 UTC - Test order and training versus inference

Across the three d768 shuffles at 256, the mean 8× sampling effect was +.000220 in full loss and −.000611 [−.000944,−.000288] G4 on the 238. All three selected 16×. In the original 32× test the early gains came with worse short loss. At 128 and 256 the larger weight improves all three point estimates on both panels. On 238 at 256, Δ4K −.000165, Δfull −.000247 [−.001049,+.000576] and ΔG4 +.000082 [−.000484,+.000662]. This is weak evidence. Check the larger widths.

Run `order_effect --recipient d768 --origin 128 --experiment order` with the standard direct panels, then repeat for d1024. Compare the ordered treatments with the exact same rows in the standard run, and with each other. For the anchored intervention use `--experiment attention` at the same endpoint, scoring both trained states with both attention rules. The interaction subtracts the change from switching scoring rules in the growing-trained model from the corresponding change in the anchored-trained model. The 12 synthetic tests passed.

### 2026-12-24 04:04 UTC - Retain the MRCR improvement with lower short loss

Use `mrcr_effect` on the 108 repl262 conversations with the same two references as at 03:26 and candidate `repl262-d2048-262x16ih-u128-all62-a`. Interpolate all weights 62% from the parent toward the 262K update at 128, preserving the inherited growing rule. The fraction came from natural text. This check is independent of the selection data.

| Checkpoint | Answer PPL 4K | Answer PPL full | 4K BPB | Full BPB | G4 | Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d2048 65K parent | 4.00209 | 1.04348 | .414933 | .012734 | .402199 | .97155 |
| d2048 262K 128 | 4.02856 | 1.04038 | .416905 | .011845 | .405060 | .97216 |
| 62% of that change | 4.00566 | 1.04026 | .415199 | .011811 | .403388 | .97290 |

Compared with the parent, 4K changes +.000266 [−.000187,+.000708], full −.000923 [−.001255,−.000608] and recovery +.001349 [+.000092,+.002640]. Compared with the full update, 4K falls .001706 [.001405,.002010]. Full changes −.000034 [−.000204,+.000132]. The improvement at ≥131,072 against the parent still includes zero. These are paired 95% conversation intervals. The narrow recovery finding comes from several comparisons.

**Averaging forecast.** At d1536 2048, the four-save mean changed 4K/full/G4 by −.001355/−.000926/−.000429 on 79 and −.001765/−.001065/−.000700 on 238. The prediction on 238 missed gain by .000008, while overstating the full improvement by .001193. G4 falls beyond the point guard. The simple d1024 change gave a smaller maximum error of .000393. Keep both forecasts for the later windows.

**Launch index.** Verified 2047 launch records across 88 snapshots and 34 panels, including failed attempts. All submitted jobs at this snapshot have a revision and monitoring record. Running jobs still require artifact checks.

### 2026-12-24 04:09 UTC - New books replicate the gain and lock the d2048 sampling choice

**The primary 262K test passes on the 96 new titles.** Compare the 62% weight change at 128 with the same 65K parent. The [prespecified test](https://github.com/marin-community/marin-logbooks/blob/331f268f0e442b3971f272a51a39dc5424fc71ba/logbooks/169-mochiko-context/notebook.md#2026-12-24-0205-utc---independent-test-for-preserving-short-contexts) uses native scoring with inherited attention on both models. Run `policy_comparison --stage ctx262k --coefficient .125 --panel NEWBOOKS262 COND-PARENT COND-ALL62 QWEN` on `newbooks262-09e9d7f3` with the 65ih, 262x16ih-u128-all62 and q2b scores. Use the native rows. Checked `--identities` and the interpolation ID beginning e370d722.

| Native metric | Parent | 62% change | Difference | 95% paired interval | Qwen3.5-2B-Base |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K | .773416 | .773562 | +.000146 | [−.000633,+.000920] | .915004 |
| 16K | .754780 | .754463 | −.000317 | [−.001090,+.000463] | .886400 |
| 64K | .741507 | .741035 | −.000472 | [−.001333,+.000353] | .865364 |
| Full | .729847 | .727639 | −.002208 | [−.003118,−.001326] | .841473 |
| G4 | .043569 | .045923 | +.002354 | [+.001406,+.003287] | .073531 |
| G64 | .011660 | .013396 | +.001736 | [+.000956,+.002501] | .023891 |

Gain beyond 64K rises 14.9%, closing 14.2% of the starting G64 gap to Qwen at the point estimates. The short limits apply to the points. The 4K upper interval extends above .0005. Absolute full loss favors Mochiko. Repository replication is still open.

**Sampling at d2048.** With the d1536 anchors through update 1024 now checked, run `odds_transfer --recipient d2048 --targets 512 1024 1850 2048`. SHA-256 `7cf1955f474efa616cbbaa83213ff793a12f786d0ae706de6ec42010da4a9433`. The measured recipient 16× controls already exist. Predict all changes for 8× and 4× against these controls. All four decisions on each panel are 16×. At 2048, 16× wins 62.8% and 99.5% of the respective donor document resamples. Keep the higher 32× comparison separate.

| Updates | 8× on 79 | 8× on 238 | 4× on 79 | 4× on 238 |
| --- | --- | --- | --- | --- |
| 512 | −.000299/+.000170/−.000469 | −.000150/+.000135/−.000285 | −.000809/+.000327/−.001136 | −.000500/+.000353/−.000853 |
| 1024 | +.000260/+.000511/−.000251 | −.000186/+.000112/−.000298 | −.000315/+.000591/−.000906 | −.000509/+.000511/−.001020 |
| 1850 | −.000215/+.000047/−.000262 | −.000287/+.000283/−.000570 | −.000435/+.000745/−.001180 | −.000328/+.000867/−.001195 |
| 2048 | −.000195/+.000087/−.000283 | −.000114/+.000471/−.000584 | −.000460/+.000775/−.001235 | −.000384/+.000884/−.001269 |

### 2026-12-24 04:18 UTC - Code replication, next attention forecast and the alternative use of tokens

**Code confirms the gain with a short-context cost.** Run the 04:09 conditional comparison with both NEWBOOKS262 and FRESH262, using all 192 examples after checking identities. Report equal source weighting. Every interval below resamples documents within source. These panels were independent of the 62% selection. Only books were the prespecified primary test.

| Native contrast, 62% minus parent | Δ4K | Δ16K | Δ64K | Δfull (95%) | ΔG64 (95%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 books | +.000146 | −.000317 | −.000472 | −.002208 [−.003118,−.001326] | +.001736 [+.000956,+.002501] |
| 96 projects | +.000735 | +.000709 | +.000426 | −.000839 [−.001350,−.000309] | +.001265 [+.000771,+.001774] |
| Both | +.000440 | +.000196 | −.000023 | −.001524 [−.002042,−.000996] | +.001501 [+.001061,+.001941] |

The aggregate meets the .0005 short-loss limit on point estimates. Code misses at 4K and 16K. Both gains have positive lower bounds. On the equal-source panel G64 goes from .012251 to .013751 toward Qwen .022921. With the count correction and history ensemble it reaches .015519, closing 30.6% of the original gap to native Qwen. Applying those same corrections to the parent alone yields .014617. The combined model costs +.000764 4K relative to the uncorrected parent and needs extra inference. Use the native comparisons to judge training. The 62% model with just the history ensemble reaches .015199 G64 and improves full from .462565 to .458647 with unchanged 4K relative to the 62% model.

**Attention crossover.** At d768 update 256 an anchored model scored with anchored attention changes 4K/full/G4 on 238 by −.000704/−.000193/−.000511 relative to growing. Changing only the scoring rule on the growing model worsens full by .011041. Training with anchored attention then scoring with growing worsens full by .009334. On 79 these costs are .012735 and .010107. Score with the matching rule. Before the d1024 scores, `odds_transfer --anchored --recipient d1024 --targets 8 32 64 128 256` picks anchored at 32, 64 and 128 on both panels, then anchored/growing respectively. Fractional transfer has no support at 8. SHA-256 `1b0fdf48a81966cf726176eef573b17144168f643c2a513c96c481cc8d38dada`. Separately at 128 the d1024 32× mixture unexpectedly won both comparisons with 16×, changing 4K/full/G4 by −.000943/−.001293/+.000351 and +.000285/−.000111/+.000396. The 256 test is still open.

**Would extra training at 65K have worked as well?** Run `opportunity_262 --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz --recipient d768 --target 95`. Repeat for d1024 at 254, d1536 at 128 and 754 and d2048 at 128. For all 24-book controls use the same inherited attention at 262K on direct 65K saves at 384, 768, 1792/2048/2304/2560 and 4352/4608 respectively. Compare the five primary metrics in paired differences. Both phases process 4,194,304 nominal tokens per update. The d1536 128 comparison is exact. Interpolate the others between adjacent saves and show the measured brackets as well. The d2048 +512 sensitivity is separate. Report the different attention work, data stream and small change in rate decay. Intervals exclude interpolation uncertainty. Ten synthetic tests passed.

### 2026-12-24 04:22 UTC - Verify the first shuffle forecast and freeze the next

At d1024 update 32 the smaller model favored 8× on both panels. On 79 all three data orders instead selected 16×. The mean 8× minus 16× contrast was +.000203/+.000463/−.000260. On 238 two new orders selected 8×, the original selected 16×. The mean was −.000213/−.000075/−.000138, so the pooled recommendation held. Across the orders, full-loss SD .000369 was about twice the document SE .000172. Predictions reproduced exactly.

Use `shuffle_transfer --recipient d1024 --origin 32 --target 64`. SHA-256 `98e19aa7ee93589d88f31c8cc069da08c35a0e36232427d537a34d1e2a1dfa65`. The pooled delta rule projects −.000672/−.000403/−.000269 and −.000392/+.000079/−.000471, selecting 8× on 79 and 16× on 238. The separate native forecasts both favor 16× on both panels. Test the two new shuffles at 64. Both d768 ordering digests matched the specified 410 swaps, beginning b744a7a4 and 06eb0576.

### 2026-12-24 04:25 UTC - A failed second stop and the d2048 forecast from 4096

**Stop at d1536.** At 2560 the 79 measured .594577/.560939/.033638. The 238 measured .569988/.530320/.039668. On those 238 the original 768 forecast for G4 missed by only .000002, yet its maximum error was .000596. The smaller context loss and full loss errors largely canceled. `long_stop --recipient d1536 --endpoint 2560 --verify` finds no earlier passing checkpoint on either panel. The predicted 2304 stop raises 4K/full by .001092/.000887 on 79 and .000612/.000186 on 238. Its G4 is higher by .000205 and .000426. Just 9.3% and 35.5% of paired draws pass. The measured 15,726 vs 17,423 s is 1.108×, as forecast, but the quality-constrained result is 1.000×. Training the last 256 steps took 15.08 H100 hours. At the 2560 endpoint the [averaging forecast](https://github.com/marin-community/marin-logbooks/blob/93b107fec4e5f2d3edaaaccf1a31696e894dcd68/logbooks/169-mochiko-context/notebook.md#2026-12-24-0336-utc---predict-the-effect-of-averaging-at-a-scaled-training-budget) is −.001994/−.002260/+.000266 on 79 and −.002436/−.002250/−.000186 on 238. SHA-256 `22e65a5702675079d0a7e1792575d49f18e413526f214432b27db546ef58fb08`.

**D2048.** With the d1536 scores through 2560, run `long_transfer --recipient d2048`, `long_stop --recipient d2048 --endpoint 6144` and `shared_shape --recipient d2048 --origin 4096` with the usual three 65K panel arguments before scoring any of the eight later d2048 checkpoints. Each cell is 4K/full/G4. The fitted exponent is again zero.

| Updates | Blend on 79 | Blend on 238 | Shared on 79 | Shared on 238 |
| --- | --- | --- | --- | --- |
| 4352 | .542142/.505891/.036251 | .517478/.478768/.038710 | .541434/.505150/.036284 | .517392/.478569/.038823 |
| 4608 | .542217/.505807/.036409 | .517445/.478642/.038803 | .541335/.504930/.036405 | .517328/.478401/.038926 |
| 5120 | .542337/.505664/.036673 | .517366/.478395/.038971 | .541154/.504526/.036627 | .517210/.478092/.039118 |
| 5632 | .542374/.505548/.036825 | .517243/.478130/.039113 | .540990/.504161/.036829 | .517103/.477812/.039291 |
| 6144 | .542187/.505341/.036846 | .517041/.477905/.039136 | .540840/.503827/.037013 | .517005/.477556/.039449 |

The original development-only blend chooses 4608. It predicts a .000466 full cost on 79 and a failure at .000737 on 238. Keep that choice. As secondary checks the earliest feasible blend on both selects 5120 and the shared model on both selects 5632. Use the prospective .0005 limits on increases in 4K and full, and on the decrease in G4, at both panels. At 17,837 seconds to 4096 plus 250 seconds to restart and 4.24 seconds per update projected, the time ratios are 1.321×, 1.194× and 1.088×. Token and analytic training FLOP ratios are 1.333×, 1.200× and 1.091×. Measure the path through both restart points including all charged training attempts. The training run itself continues through 6144.

SHA-256 fingerprints in the same order as the commands above are `656d75acf705a04120cc774a1433710cac53c64bee97b719932d871f19956c5d`, `7be3b1c6f86e556a00100c61d373f8f487b7ae874d323062116ee183bd17f4af` and `662cc4e625732469ba3af1cf9c4f080edeb422c667079c092c2cb5ef0e8b7d85`.

### 2026-12-24 04:30 UTC - Can averaging protect code after the 262K phase?

**65K result on the new samples.** At d2048 update 4096, averaging four direct saves reduced 4K/16K/full by .001246/.001296/.001122 on 192 documents. At full the interval is [−.001596,−.000665]. G4 changed by −.000124 [−.000540,+.000292]. The full improvement is .001477 [.000682,.002304] on books and .000766 [.000290,.001238] on code. At native settings, losses improve across contexts and there is little change in point gain. The lower bound on gain still exceeds the .0005 tolerance in magnitude.

**262K mean.** Use `temporal_mean --stage ctx262k --checkpoint LAST --steps S1 S2 S3 S4 --qk 1.48 --log-scale 16384 .20 1` with absolute steps. Each row lists offsets from its 65K parent. LAST is the physical checkpoint with the final step. Validate all four input manifests and routed expert order, and follow the exact training lineage through restarts. Use the 24 books with `--sources book --conditions 4k 64k full`. At d2048 also use the six-view panels with the 02:13 cutoff and controls. The staged and direct models at the same absolute step have different histories. Compare each to its own parent as well as to the same-budget alternatives. The 21 focused tests and conditional native parity passed, including a four-device CPU restore of synthetic weights across the two early segments.

| Training | Origin | Offsets |
| --- | ---: | --- |
| d768 direct | 11676 | 8,16,32,64 |
| d1024 direct | 31064 | 8,16,32,64 and 32,64,128,254 |
| d1536 direct | 92431 | 8,16,32,64 and 16,32,64,128 and 128,256,512,754 |
| d2048 direct | 224884 | 8,16,32,64 and 16,32,64,128 |
| d2048 staged | 224884 | 16,32,64,128 and 256,512,1024,1833 |

Evaluate a mean only after locking the raw predictions through its final offset. At d2048 check the 128 average against the unmodified endpoint and the 62% blend on each branch. Hold history scaling fixed. Require full improvement and G64 improvement against the parent, keeping the .0005 cost limits at 4K/16K/64K separately on books and code. Look first at 96 older books and 63 older projects. Compare on the new 192 examples, which have already been used to assess the 62% staged intervention. A repeated test on those 192 is exploratory. Also compare the raw 65K-direct and 262K-direct pair against the staged results for the same number of total updates and the same treatment at 262K. This isolates how the earlier path alters subsequent adaptation, conditional on the data order and handoff choices.

### 2026-12-24 04:32 UTC - The two panels disagree on 8× sampling

The d1024 update-64 pooled forecast got both decisions wrong. On 79, the mean 8× minus 16× effect was −.000267/+.000140/−.000408 in 4K/full/G4. Two orders prefer 16×. On 238 it was −.000371/−.000126/−.000245, with both new orders preferring 8×. The absolute full loss difference is smaller than the variation over three data orders or the conditional document uncertainty. The native forecasts agreed on 16×, correctly choosing for 79 only.

Use `shuffle_transfer --recipient d1024 --origin 64 --target 128`. Pooled delta predictions are −.000249/−.000061/−.000188 and −.000147/+.000175/−.000322, selecting 8× on 79 and 16× on 238. Comparisons using the separate native forecasts select 16× on 79 and 8× on 238. SHA-256 `5af67c6177454e2ec1acc8b4553208b9024392388e740a7a5319cf8af3efb9ed`.

### 2026-12-24 04:34 UTC - Switch at d768 and forecast d1024 before any 262K update scores

At d768 after 95 updates at 262K from direct 65K step 11676, G64 improved .007366 → .009993 on 24 books. Relative to the 65K parent, 4K/64K/full/G4/G64 changed by +.001068/−.002546/−.005173/+.006241/+.002627. From `opportunity_262 --recipient d768 --target 95` vs continuing 65K interpolated at 95/128 between 256 and 384, the differences are +.000520/−.001912/−.004445/+.004965/+.002534. Full interval [−.007807,−.001233], G64 [+.001010,+.004055]. The 4K point just misses the .0005 limit, with a wide [−.002902,+.003772] interval. Relative to the measured 384 save with 33 extra updates the differences are +.000329/−.001691/−.004193/+.004522/+.002501.

Switching cost 711 seconds (2.80 H100 hours with 16 devices), compared with an interpolated 482 seconds (1.07 H100 hours with eight devices) at 65K. The ratio on GPU hours is 2.62× against an analytic FLOP estimate of 2.60×. Excluding restart, updates 1 to 95 took 478 seconds vs about 477 at 65K, with twice as many H100s. Equal-token comparisons alone thus leave a material cost difference. Add a comparison at matched estimated training FLOPs.

**Before d1024.** Use `direct_262 --recipient d1024 --origin 0` with the original 24 books. The predictions with the fractional rule are in 4K/64K/full/G4/G64. The 65K parent is measured. The target step, recipient parent and donor d768 trajectory all have the same inherited attention. SHA-256 `791f1cd9f70389bccbb497885ad0ae0e7e04ce0f4b2ad34e0e86e7ccb4973251`.

| Additional updates | 4K | 64K | Full | G4 | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.008321 | .988216 | .978842 | .029479 | .009374 |
| 16 | 1.007266 | .987173 | .977448 | .029818 | .009725 |
| 32 | 1.008288 | .988196 | .977684 | .030604 | .010512 |
| 254 | 1.007358 | .984361 | .973310 | .034048 | .011050 |

At 65K on 238, all 714 common 4K, 16K and full raw totals of the 4096 mean reproduced exactly using the conditional scorer. Averaging plus count correction and extra histories gives G4 .040597 and full .475992. Averaging alone gives .038623 and .477842. Qwen gives .056466 and .557070.

### 2026-12-24 04:40 UTC - Match compute as well as training tokens

**Controls.** Add the direct 65K saves at d768 512 and 768 (steps 11932, 12188) and d1024 896 and 1024 (steps 31448, 31576) to the [earlier controls](https://github.com/marin-community/marin-logbooks/blob/7a7a918029b5a5fe683f878bcfc0f378bdc0cb69/logbooks/169-mochiko-context/notebook.md#2026-12-24-0418-utc---code-replication-next-attention-forecast-and-the-alternative-use-of-tokens). At the same 24 books, use `opportunity_262 --match-flops` and `--equivalent-65k-updates U` in separate calls. Each uses only the two adjacent 65K saves and the original parent. U is the additional 65K training that would have used the observed 262K GPU hours from the decision, with a second comparison excluding start-up. Include the restarted d1024 control cost if crossing 768. Do not extrapolate past the measured grid. The step fraction is an interpolation and the intervals cover only variation across documents. Twenty synthetic tests passed.

| Width | 262K trial | Matched 65K increments at equal FLOPs |
| --- | --- | --- |
| d768 | 95 | 246.7 |
| d1024 | 64, 128, 254 | 169.7, 339.4, unavailable |
| d1536 | 128, 256, 512, 754 | 327.2, 654.5, unavailable, unavailable |
| d2048 | 128 | 305.4 |

**Averaging.** At d768 after 64 updates at 262K the raw model changes 4K/64K/full/G4/G64 by +.007194/+.005273/+.002337/+.004857/+.002936 vs its 65K parent. The four-save mean gives −.002428/−.004161/−.005587/+.003159/+.001426. The gain is smaller but the full-loss improvement [−.008233,−.003022] and G64 change [+.000314,+.002581] both favor averaging over using the parent on 24 titles. Use the 04:30 windows and the same 5-metric scorecard. For other widths test transferring the difference between the mean model's score and the average of the four individual losses from the preceding width. Compare with averaging losses alone, the change from the donor and no effect. For the 64 endpoint use the previous 64, for 128 use 64 at d1024 or 128 at d1536, and for the last window use the preceding last window (64 at d768). At d2048 staged 128 use the d1536 direct donor. Freeze after measuring individual scores and before revealing each mean.

At d1536 direct 65K step 2560 the four-save mean changes 4K/full/G4 by −.001161/−.001219/+.000057 on 79 and −.001143/−.001141/−.000002 on 238. The adjusted transfer overstated the 238 improvements by .001293/.001109. The predicted gain change was −.000186.

**Order and amount.** At d768 update 256, long-first changes 4K/16K/full/G4 by −.000503/−.000294/−.000084/−.000419 and −.000212/−.000281/+.000083/−.000295 relative to ordinary order. Short-first gives −.000584/−.000221/−.000306/−.000278 and +.000090/+.000336/+.000223/−.000133. Neither meets the replication criteria. Use the already registered d1024 verification before considering a larger run. At d1024 256 the 32× vs 16× changes are +.000534/−.000733/+.001267 and −.000081/−.000161/+.000080 in 4K/full/G4. The short limit just fails on development, whereas 32× wins by a small amount on 238. The earlier 128 win did not hold on both.

### 2026-12-24 04:42 UTC - Freeze from 4608 at d2048 and the third d1024 pilot

**65K prospective holdouts.** The d2048 blend at 4352 gave maximum errors .000432/.000036 on 79/238, compared with .000496/.000233 for the common slope. Measured 4K/full/G4 were .541930/.505459/.036470 and .517514/.478802/.038712. At 4608, measured .541167/.504977/.036190 and .517283/.478795/.038487. The errors were .001049/.000316 for the blend and .000215/.000439 for the common slope. Forecasts matched the frozen values. On 238, going from 4352 to 4608 improved 4K more than full, so gain fell.

Refit from 4608 using `long_transfer --origin 4608` and `shared_shape --origin 4608` with d2048 and both panels. Keep the original stop decisions. SHA-256 values `f401d8c23bbf8b174e4c4e47a4c09fc196068652c7a749e4760c9f2e082130e1` and `6cfa1e3218042cacb3dd9d0bb83986b8891177df92188090cea583ceb252ba63`.

| Update | Blend on 79 | Blend on 238 | Shared on 79 | Shared on 238 |
| --- | --- | --- | --- | --- |
| 4864 | .540956/.504619/.036337 | .517221/.478681/.038539 | .541620/.505107/.036513 | .517332/.478519/.038813 |
| 5120 | .540707/.504308/.036399 | .517128/.478566/.038561 | .541531/.504910/.036621 | .517274/.478368/.038906 |
| 6144 | .539565/.503164/.036401 | .516654/.478123/.038531 | .541217/.504211/.037006 | .517070/.477833/.039237 |

**262K prospective holdout.** At d1024 update 8, G64 .008886 vs .009374 forecast by matching fractional progress. Worst error over all five outcomes was .000765 vs .002141 held and .001961 using equal steps. Run `direct_262 --recipient d1024 --origin 8` to combine the three first saves with the d768 changes. SHA-256 `9e18cb54246ce0e9525fd4ea7cea80a968ee3e44e0a1cec1dfdf76424f1f69a2`.

| Update | 4K | 64K | Full | G4 | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 1.008265 | .987336 | .978204 | .030061 | .009132 |
| 32 | 1.008949 | .988005 | .978445 | .030504 | .009560 |
| 254 | 1.008753 | .986333 | .976450 | .032303 | .009883 |

### 2026-12-24 04:44 UTC - Check the scoring implementations and fix the 262K averaging estimator

On 96 books and 63 projects at 262K the 62% model's native bits agree exactly across the two scoring paths on 954 document and history pairs. At 65K the four-save model agreed on all 714 common pairs. The checks join on document, history, size of continuation, target and prompt digests, corpus, checkpoint and attention configuration. On the 159 the 62% model with additional history passes gives full .469487 and G64 .018262. With the count correction too it gives .468412 and .018539. Qwen3.5-2B-Base gives .543894 and .026635.

Run `mean_262 --root scratch/scores --corpus /tmp/m169-longbooks262-v1.jsonl.gz --recipient d1024 --target 64`. Use only completed single-checkpoint scores and the preceding width's averaged checkpoint. Repeat at the registered 04:30 windows and use `--verify` after scoring and recording the forecast. The d768 mean is already known and provides calibration. Fit the correction in absolute BPB. Check the worst absolute error over all five metrics, with paired document intervals. The implementation's 22 synthetic tests cover all registered pairs and distinguish the two d2048 branches starting at the same absolute step.

### 2026-12-24 04:46 UTC - The apparent advantage of switching shrinks at equal compute

At d768 the continued 65K model has now been measured at 512 as well as 384, enclosing all three new comparisons. The 262K endpoint is the same 95-update model as at 04:34. Each row subtracts the estimated 65K control. Paired document intervals exclude training and interpolation error.

| Matched quantity | Extra 65K updates | Δ4K | Δfull (95%) | ΔG64 (95%) |
| --- | ---: | ---: | ---: | ---: |
| Tokens | 95 | +.000520 | −.004445 [−.007807,−.001233] | +.002534 [+.001010,+.004055] |
| Analytic FLOPs | 246.661 | +.002381 | −.001243 [−.005083,+.002658] | +.001261 [−.000994,+.003212] |
| GPU hours from switch | 248.370 | +.002411 | −.001200 [−.005063,+.002729] | +.001243 [−.001032,+.003210] |
| GPU hours after startup | 189.265 | +.001389 | −.002670 [−.006161,+.000720] | +.001861 [+.000168,+.003378] |

The 262K switch has no clear full-loss advantage at equal GPU hours on 24 books and raises 4K loss beyond the limit at all matched costs. Use `--equivalent-65k-updates 248.37045398773006` and `189.26533742331287` respectively with the 04:40 command. Relative to simply averaging scores of the four 262K checkpoints through 64, averaging weights improved full by another .005499. The nonlinear term may be important for the next prediction.

**Shuffle check.** At d1024 128 both panels chose 16× on average. At 238 the pooled forecast changes were −.000147/+.000175/−.000322 vs observed −.000166/+.000134/−.000299. Across the three shuffles, the SD of the full contrast was .000605. The 79 chose 16× against a prediction of 8×. Use `shuffle_transfer --recipient d1024 --origin 128 --target 256`. Predictions all choose 16× at 256. On 79, 8× minus 16× projects −.000230/+.000318/−.000548. On 238 it projects −.000216/+.000147/−.000363. SHA-256 `1c0f0932a2918e788ca21fec671c8a70439e0bd61d4993da66fadfcd66bb9f4a`.

### 2026-12-24 04:50 UTC - A four-save forecast at d1024 and another matched-compute check

**Before averaging at 262K.** From the d768 residual and the four d1024 scores at 8/16/32/64, the d1024 mean minus the 64 endpoint forecast for 4K/64K/full/G4/G64 is −.005209/−.005113/−.003984/−.001225/−.001129. Use the [04:44 command](https://github.com/marin-community/marin-logbooks/blob/2a017a4aff0a385ffbb8227336a862c09790984e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0444-utc---check-the-scoring-implementations-and-fix-the-262k-averaging-estimator). SHA-256 `759195289aace4da228fe00916131f0a1c7487933bc4d18b153ebf7e83351ca7`.

At 16, measured G64 .009343 vs .009132 predicted from 8. At 32 it was .011269 vs .009560. The maximum errors of the 8-origin blend are .000988 and .002124. Transferring matched fractional changes directly gave .000426 and .001637, while holding produced .001350 and .002762. All forecasts reproduced exactly.

At 64 vs the direct parent, G64 rises .002164 [+.000362,+.004321] and full improves .002925 [.000416,.005570]. At matched FLOPs the 64-update switch raises 4K by .004114, raises 64K by .001481, lowers full by .000595 [−.001848,+.003010] and raises G64 by .002076 [+.000408,+.003951]. About 71% of this second gain comes from worse loss with 64K available. The control interpolates 169.7 updates from the 512 and 768 saves.

At 65K, the d1024 anchored treatment met the joint limits on 238 through 128, while missing the 4K limit at 32, 64 and 128 on 79. At 128 the two panels respectively gave +.000247/−.000249/+.000496 and +.001048/−.000273/+.001321 for 4K/full/G4. Matching the standard 410 swaps at this width yielded the expected order digests dd8bc6af and a7de5233.

### 2026-12-24 04:58 UTC - Averaging replicates at d1024 but its magnitude does not transfer

**At 262K.** The [mean prediction at d1024](https://github.com/marin-community/marin-logbooks/blob/d67a63d51ee6e76e10f2781c5e398fc37d05a587/logbooks/169-mochiko-context/notebook.md#2026-12-24-0450-utc---a-four-save-forecast-at-d1024-and-another-matched-compute-check) did not generalize in magnitude. Verify with `mean_262 --recipient d1024 --target 64 --verify` and the same panel. The mean minus 64 endpoint is −.002869/−.001494/−.001063/−.001806/−.000431. The transfer's maximum error .003619 is larger than .002869 from predicting no change. Transfer overstates the improvement at 64K and full. At d768 and d1024, however, the mean relative to the original 65K parent improves full and G64 while reducing both measured short losses on 24 books. The d1024 differences are 4K −.000986, 64K −.002256, full −.003989 [−.006349,−.001874], G4 +.003003 and G64 +.001733 [+.000475,+.003121]. The controls still need matching for compute and averaging.

**At 65K.** On d1024 after 256 updates, 16× won on average on both panels as predicted, and on all three shuffles for the 238. The 8× contrast on 238 was −.000244/+.000047/−.000291. The SD across the three shuffles on full was .000597, compared with a document SE .000240. Use `shuffle_transfer --recipient d1024 --origin 256 --target 384` to project −.000473/+.000367/−.000840 on 79 and −.000369/+.000148/−.000517 on 238. The two pooled methods choose 16× each time. SHA-256 `3968fe968eaa5a4ec6f26a9cd2bdb6e56fdf37b78621c04c48e0b4ddce677f95`.

For `odds_transfer --above --recipient d1536 --targets 128 256 512 768`, 79 choose 16× then 32× for the last three. On 238 the first three choose 16× and the last 32×. At 768 the 32× minus 16× prediction is +.000084/−.000925/+.001009 and +.000088/−.000179/+.000267. SHA-256 `6ccde315be7803885837fa7238b50538f0b170b70f262cbb0e7863741c5023e0`. The d2048 8× run is in flight.

**Top-width timing.** The direct d2048 run reached 6144, with all eight new saves verified. For stops 4608, 5120 and 5632, predicted wall time ratios were 1.321×/1.194×/1.088×. The actual training times from launch through each durable checkpoint are 20,224/22,398/24,575 vs 26,744 seconds, ratios 1.322×/1.194×/1.088×. They differ by 115.91, 77.26 and 38.56 GB200 hours from 6144. These are timing measurements pending the endpoint quality test. At 4864 the observed triples are .541194/.504814/.036380 and .517097/.478396/.038701. From 4096 the worst errors are .001097/.000318 for the blend and .000139/.000324 for the common slope. From 4608 these become .000237/.000285 and .000426/.000234.

The index now has 2,205 launches, including earlier failed attempts, over 91 source snapshots and 34 panels. The strict review found no missing source, launcher, monitoring or checksum records.

### 2026-12-24 05:02 UTC - Test the 262K intervention away from the 24 books

**Why repeat.** At d1024 after 128 updates, switching to 262K relative to 339.44 more 65K updates at equal estimated FLOPs raised full by .004438 [.000334,.008582] and 64K by .007504, yet raised G64 by .003066 [.001332,.004790]. At 64 the averaged model beat the parent at each short history on the small book panel. Those 24 documents have already informed choices of trajectory and scoring rules.

**Replication.** Repeat on 96 other books and 63 code projects, using the established 262K matched prompts. Compare 64 updates, the 8/16/32/64 mean and the direct parent at d768, d1024 and d1536. The native scores at 4K, 16K, 32K, 64K, 128K and full are from `measure` and `temporal_mean` with inherited attention as at 04:30. Also score 65K continuations for cost matching at 384/512, 768, and 1792/2048 respectively. Test the selected means against both the parent and continuing at equal FLOPs. Full should fall and G64 should rise with intervals excluding zero on the equal-source combination. Require 4K, 16K and 64K point costs ≤.0005 within each domain. Compare improvement in full for code and books separately. At the larger two widths add the 128-update window when available. Keep the previously declared d2048 128 checks. Compare training window effects with an additional control that holds the 262K row order, sequence shape, data seed and optimizer fixed and inserts boundaries every 65,536 inputs if those boundaries can be verified. Its base case uses the same four saves.

**65K top-width prediction.** At d2048 5120 the observed triples are .540914/.504766/.036148 and .516725/.478215/.038510. The 4096 blend has worst errors .001423/.000641 vs .000479/.000608 for the shared slope. From 4608, .000458/.000403 vs .000617/.000549. At 5120 the predicted mean minus raw effect from `mean_transfer` is −.001197/−.001556/+.000358 and −.001311/−.001136/−.000176. SHA-256 `a5e794577165b734df660be3c009f34b35c18e532b05dd08f070f8ea923769c2`. Check the mean against raw 6144 as planned.

### 2026-12-24 05:09 UTC - Track both errors while extending the top model

At update 5376 the d2048 65K measurements for 4K/full/G4 are .541489/.504721/.036769 on 79 and .516606/.477795/.038811 on 238. At 5632 they are .541386/.504397/.036990 and .516500/.477660/.038840 respectively. On 238, the original blend foresaw .039113 G4 at 5632, but its 4K loss forecast missed by .000743. The updated blend misses by .000666 in the worst coordinate. The shared slope model from 4096 and 4608 misses by .000603 and .000667. All four checks reproduce their frozen predictions. Measure the cost of each of the three proposed stops against 6144.

For the 262K matched comparisons use `repeat_262 --root scratch/scores --panel cross --recipient d768 --target 64 --mean`. Change panel to b262 for development or fresh for the independent books and projects. Change recipient as at 05:02. Compute matched training FLOPs by bracketing the dose with actual 65K saves where available. The raw control on that trajectory is a weaker comparison for the mean, so also compare averaged 65K saves where possible before drawing conclusions. Use an unaveraged comparison for the effect of the context length switch alone. A missing bracket means the comparison remains open. The synthetic tests passed (44).

### 2026-12-24 05:13 UTC - Fixed 65K boundaries on the same training rows

**Motivation.** The comparison with continuing 65K training changes the packing, data and compute. To isolate access to longer history, intersect the ordinary packed-document segments with fixed 65,536-token blocks. Keep tokens, shifts, loss masks, data seed, inherited query scaling, optimizer and schedule. This also resets the short convolution, local attention and count used in scaling. The input right before a cut still predicts across the cut. Absolute positions stay fixed. This comparison does not hold attention FLOPs or capacity-related drops fixed.

Use the 03:05 commands with `--history chunks65k` for training, truncate the original save lists at 64 for d768/1024 and at 128 for d1536. The resolved suffixes are `9506cf60`, `82502152` and `dff1d52d`. Check disruption of long recall in 262K evaluation with unmodified histories. Evaluate the full minus cut difference in 4K, 64K, full, G4 and G64 at 64 on the 24 books. Expect less full loss and more G64 with complete histories. Compare against the gain of continuing to train with resets alone. Include the same 8/16/32/64 mean on both trajectories. At d1536 repeat with 16/32/64/128. Replicate on the 159-document panel and check both sources before choosing. Eleven tests pass, including a four-way sharding simulation with a perturbation before the cut.

**D2048 at 65K.** The 5120 mean minus raw changes are −.000719/−.001141/+.000422 on 79 and −.000770/−.000935/+.000165 on 238. The transfer prediction missed by at most .000478/.000542. Raw 5888 measured .541975/.504943/.037032 and .516548/.477857/.038691. The 4096 blend has maximum errors .000499/.000592 and the 4608 blend .002095/.000366. Use `mean_stop` with the same three panel arguments and `--through early` for comparisons against raw 6144 and `--through both` for the two averaged endpoints. It passes 13 synthetic tests.

**Operations.** A submission review could not distinguish queued jobs within a batch from the whole new request. The 104 H100 limit covers every submitted, pending and running experiment here. A new lock serializes the ledger check and submission. Check each remaining single-job request against the available slots.

### 2026-12-24 05:19 UTC - The smallest predicted saving survives at d2048

At the 6144 endpoint the measured 4K/full/G4 triples are .541353/.504859/.036495 and .516518/.477699/.038819. From 4096 the largest blend errors were .000833/.000523 and the shared shape errors were .001032/.000630. Starting later from 4608 gave blend errors .001788/.000425 and shared errors .000648/.000552. The later fit improved the prediction on the larger document panel while sometimes making the other one worse.

Run the [04:25 tests](https://github.com/marin-community/marin-logbooks/blob/841ae0def54dac76c499addeeeefd2acf1682d3f/logbooks/169-mochiko-context/notebook.md#2026-12-24-0425-utc---a-failed-second-stop-and-the-d2048-forecast-from-4096) with `--verify` and `mean_stop --through early`. Compare to the raw endpoint. Positive loss differences are costs. Higher gain helps. The plus or minus .0005 criterion is directional in each of the three coordinates. Percentages are joint success within a panel across paired document resamples, conditional on one training path.

| Stop | Time forecast | Measured | 4K/full/G4 difference on 79 | On 238 | Pass fraction 79/238 | Both pass at point |
| --- | ---: | ---: | --- | --- | --- | --- |
| 4608 primary | 1.321× | 1.322× | −.000186/+.000118/−.000304 | +.000765/+.001097/−.000332 | 50.8/3.4% | No |
| 5120 blend using both | 1.194× | 1.194× | −.000439/−.000093/−.000346 | +.000207/+.000516/−.000309 | 61.2/39.1% | No |
| 5632 shared using both | 1.088× | 1.088× | +.000033/−.000462/+.000495 | −.000018/−.000039/+.000021 | 85.8/88.3% | Yes |
| 5120 mean | 1.194× | 1.194× | −.001158/−.001234/+.000076 | −.000563/−.000419/−.000144 | 93.1/90.1% | Yes |

This is training time through a saved checkpoint. It excludes evaluation and materializing the average. All training was completed, so the savings would apply to a repeated run. The primary policy has a quality-constrained ratio of 1.000×. Neither passing alternative has 95% support. The secondary rules used both panels for selection on predicted values. Add the independent 96 books and 96 projects test with unchanged averaging windows and decision limits, then measure against the same average at 6144.

**Freeze before scoring the final average.** Run `mean_transfer --recipient d2048 --target 6144`. Transfer predicts a mean minus raw change of −.001579/−.001992/+.000413 on 79 and −.001607/−.001503/−.000104 on 238. SHA-256 `7b620bf250f15ba8b6fa9070caa6933f8ed89f2188c09e0139bf019224124e76`.

**Code and run records.** The 262K mean scorer now distinguishes the three fixed-boundary trajectories from their unmasked partners. The 27 focused tests passed. The earlier train54 suite passed 621 with one skip. A Cloudflare timeout preceded submission of `cg169-project262-d768-262x16dir-u64-a` at 05:14. No job or output existed on two checks. The launcher and failure log were archived and the single evaluation was submitted at 05:18.

### 2026-12-24 05:22 UTC - Scale the sampling test and transfer to the d1536 262K parent

**D1024 at 65K.** At 384 all three shuffles on both panels favored 16× over 8×, as predicted for the average. The 8× minus 16× change on 238 is +.000128/+.000785/−.000657 for 4K/full/G4. The SD of full across three shuffles was .000887 vs a document SE of .000264. Run `shuffle_transfer --recipient d1536 --target 128` on the same panels. The pooled model predicts that 8× wins this first target on both, −.000327/−.000030/−.000297 on 79 and −.000375/−.000083/−.000292 on 238. These predicted full-loss advantages are much smaller than the shuffle variability. SHA-256 `81d737ddd31e770a098b24809efb026c8e3fb968268278e82f9c137a1699e598`.

With the same examples, putting longer rows first in the 128 to 256 interval changed 4K/full/G4 by −.000997/−.000266/−.000731 on 79 and −.000902/−.000652/−.000251 on 238. Full on the latter has a paired 95% interval [−.001031,−.000267]. Gain fell as short loss improved faster. Anchored attention at 256 changed the same three measures by +.001129/+.000051/+.001077 and +.000375/−.000110/+.000485. The predicted choices on 79 and 238 were both reversed. Mismatching the scoring and training rules raises full loss by .006015 to .015834.

**D1024 at 262K.** The 254-update scores were 1.006643/.984698/.974065/.032578/.010634 for 4K/64K/full/G4/G64. Relative to 254 more 65K updates, 4K costs .003691 and full falls .000931 [−.004001,+.002180]. At matched fractional progress the forecast from the parent missed by at most .001469 vs .004772 for holding. From 8 the blend missed by .002385 vs .001856 using fraction alone. The temporal mean forecast for 254 from `mean_262` is −.004001/−.004155/−.003967/−.000035/−.000189. SHA-256 `1c28846d43da52fd7fc0cac7a118107cc25223e5dc64870569c8c4e07d0fc824`.

**Freeze for d1536.** Run `direct_262 --recipient d1536 --origin 0`. This parent scores worse at 262K than at 64K on the 24 books. At 16, 32, 64 and 754, fractional transfer predicts full/G64 .862214/−.001560, .861540/−.001300, .860114/−.000562, .856937/+.000246. SHA-256 `74adac3afdce3854e481b008ea05206eb5cbc3bdb73d81c3bf39f5f19e06e4c9`. Lock a second prediction after 4, 8 and 16. The fixed-boundary comparisons use `chunk_effect --recipient d768 --panel b262 --target 64 --mean` and the 05:13 protocol. Four synthetic tests passed.

### 2026-12-24 05:31 UTC - Compare averaged endpoints and isolate training history

**The 1.194× result does not survive the same averaging treatment.** With the late d2048 four-save average the changes vs the raw 6144 endpoint are −.001074/−.001217/+.000143 on 79 and −.001083/−.001167/+.000085 on 238. Transfer overestimated the largest improvement by .000775 and .000525. The raw donor baseline that carries the entire d1536 change missed by only .000087 on either panel. With `mean_stop --through both`, 5120 mean minus 6144 mean is −.000084/−.000017/−.000067 on 79 and +.000520/+.000749/−.000229 on 238. Joint pass fractions fall to 86.9% and 11.8%. Keep averaging at both budgets. On 238 we cannot claim time savings from this comparison. For validation run `fresh_stop --root scratch/scores --books /tmp/m169-newbooks65-v1.jsonl.gz --code /tmp/m169-fresh65-v1.jsonl.gz --through both --qwen`.

**Extension at equal FLOPs.** Use the [replication design](https://github.com/marin-community/marin-logbooks/blob/907ed87939a7d04046708bd7f824df0c68fdbdd3/logbooks/169-mochiko-context/notebook.md#2026-12-24-0509-utc---track-both-errors-while-extending-the-top-model) on 96 books and 63 projects. At 64 updates of 262K vs the interpolated *raw* 65K trajectory, the four-save mean has better full loss and G64 at each width. The code 16K change misses the .0005 guard at both widths.

| Width | Δfull (95%) | ΔG64 (95%) | Δ4K | Δ16K | Δ64K | Code Δ16K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d768 | −.001057 [−.001900,−.000246] | +.001243 [+.000674,+.001802] | −.000182 | +.000496 | +.000186 | +.000641 |
| d1024 | −.001843 [−.002617,−.001086] | +.001410 [+.000883,+.001971] | −.000105 | +.000470 | −.000433 | +.000624 |

At d768 the raw 262K switch raises full by .002070 even as G64 rises .001892. At d1024 it lowers full by .000706 and raises G64 .001883. Rerun the control from the same optimizer state at 65K and save at equivalent estimated FLOPs for each of the four checkpoints, then average them. The d1024 switch at 254 costs 2.111× as many H100 hours as continuing at 65K with the same tokens. It is beyond available supports at equal training cost. Using post-start time alone, switch minus continuing for 485.49 steps costs .002726 full and .005771 at 4K, despite +.002100 G64.

**D768 with fixed boundaries.** On 24 books, keeping the same examples and removing the 65K cuts on the 262K rows changes full by −.002513 [−.003969,−.001177] and G64 by +.002387 [+.001397,+.003494]. With the four-save mean, full is −.002622 [−.003766,−.001564] and G64 +.002391 [+.001612,+.003324]. The point cost at 4K is .000856 raw, .000628 averaged. This provides a clean training signal with a possible short-context cost. Check its stability at larger widths.

**Forecast at 262K.** At d1024 the 254 mean vs parent lowers full .006815 and raises G64 .001535. Transfer of the averaging effect missed by .001679 at worst vs .003072 from no change. At d1536 update 16 the 24 books give .881419/.860575/.853344/.028075/.007231. The forecast from the parent missed G64 by .008791. The parent has negative G64 and the model recovers faster than the smaller ones. Run `direct_262 --recipient d1536 --origin 16` to predict .852628/+.007714 full/G64 at 32, .851737/+.008143 at 64 and .849844/+.008650 at 754. SHA-256 `76047185b89ec0e1a724e41689b666008c8b3daa40d160b005645af873166cf9`.

The strict manifest through 05:31 maps all 2,296 launches to their commands, monitoring and inputs across 93 snapshots and 34 panels.

### 2026-12-24 05:36 UTC - Predict the value of access to longer training histories

At d768 on 159 documents, compare complete 262K training histories to cuts every 65K inputs. Run `chunk_effect --recipient d768 --target 64 --panel cross --mean` at the previous revision. Before reading the d1024 reset comparisons, copy the d768 full minus cut change across widths at 64. This is a forecast of the contrast conditional on both models seeing the same training rows. The unmasked d1024 result is known. The d1024 control jobs have been submitted. Score by maximum absolute error across 4K, 64K, full, G4 and G64 vs predicting no difference. Use both cohorts separately.

| Panel | Weights | Δ4K | Δ64K | Δfull | ΔG4 | ΔG64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 24 books | Raw | +.000856 | −.000127 | −.002513 | +.003369 | +.002387 |
| 24 books | Mean | +.000628 | −.000231 | −.002622 | +.003250 | +.002391 |
| 159 paired | Raw | +.000480 | −.000128 | −.002219 | +.002699 | +.002091 |
| 159 paired | Mean | +.000363 | +.000033 | −.001790 | +.002153 | +.001823 |

The 159-document mean G64 effect has a 95% interval of +.001495 to +.002159. Resetting during training still improves full by .002160 relative to the parent when averaged, but gives only +.000051 G64. The comparable change for complete histories is −.003950 full and +.001874 G64. Check the d1536 transfer using the arithmetic average of the two smaller widths as the main forecast before scoring its cut arm. Test a common final gain separately because d1536 recovers from a worse 65K parent.

At 65K `odds_transfer --anchored --recipient d1536 --targets 128 256 512 768` predicts anchored until 256 then growing on 79, and anchored throughout on 238. At 768 anchored minus growing is +.000601/−.000193/+.000794 and −.000180/−.000148/−.000033 respectively. SHA-256 `621414429c31c2f939efdd614e6be2b05fb26263963323dd0daa67539fadb897`.

### 2026-12-24 05:39 UTC - Give the 65K control its own average

Resume the direct 65K model from exactly the parent used in the 262K trials. Keep the original 65K optimizer schedule and data position, then save at the nearest whole count of updates to the estimated training FLOPs at 8, 16, 32 and 64 updates at 262K. At d1536 and d2048 save again for 128. Use the four saves ending at each target, with uniform weight. The primary effects are 262K mean minus 65K mean in full loss and G64 on the 159 documents, equal weights for the two sources. Require a lower full loss, a higher G64, paired intervals excluding zero and ≤.0005 extra loss at 4K, 16K and 64K within each source. Report endpoint minus endpoint and mean minus mean separately. Report the 24 books and the new 192 separately. Keep these control windows fixed.

Use `matched_continuation --size d768` etc. to print each training command. Add `--run` for execution. Score both controls at 262K with the inherited QK and log scale from 03:05. The artifact names are pinned in `matched_continuation`. The 22 focused training tests passed. Another 42 tests cover averaging and score handling.

| Width | Restored absolute step | Additional saves at 65K | Suffix |
| --- | ---: | --- | --- |
| d768 | 11676 | 21, 42, 83, 166 | 4b70e260 |
| d1024 | 31064 | 21, 42, 85, 170 | 547a8914 |
| d1536 | 92431 | 20, 41, 82, 164, 327 | 36cfc5ce |
| d2048 | 224884 | 19, 38, 76, 153, 305 | bc9ae541 |

Matching analytic FLOPs leaves differences in the realized cost of packed attention. The data stream changes when the context length changes. The reset experiment uses identical rows to address that confound.

### 2026-12-24 05:41 UTC - A better forecast for 262K gain after three observations

On d1536 the first three checkpoints (4, 8 and 16) and smaller widths predicted G64 .007714 and .008143 using the blend. At 32 and 64, the scores are .008076 and .008354. The largest errors across all five outcomes remain .002230 and .002942. Full loss at 64 was .854467, well above the .851737 projection. The parent-only gain forecast missed by .008917. Training quickly overcomes a deficit in this model, then gains much more slowly. The change is not a smooth continuation of the smaller models' trajectories.

Before measuring the 8/16/32/64 mean at d1536 run `mean_262 --recipient d1536 --target 64`. Predict 4K/64K/full/G4/G64 changes of −.004159/−.003322/−.003128/−.001031/−.000194 vs the raw endpoint. SHA-256 `39ead7d3bce27ecba60483db235389d609ebd4010da0a9b414a6cedd7e5c492c`.

On d1024 the 24-book full minus cut effect at 64 has full/G64 −.003241/+.002806 raw and −.002069/+.002125 with averaging. The d768 predictions were −.002513/+.002387 and −.002622/+.002391. The control code for the FLOP comparison is `paired_control --panel cross --recipient d768 --target 64 --mean` and later widths as above. Twenty-five synthetic tests passed.

### 2026-12-24 05:48 UTC - Replicate the stopping decision and predict the effect of training history

**A third speed check.** Use the [5120 vs 6144 protocol](https://github.com/marin-community/marin-logbooks/blob/9cc3cd5bbdbb6d32c3b4ca1bcf4994a387efff8c/logbooks/169-mochiko-context/notebook.md#2026-12-24-0531-utc---compare-averaged-endpoints-and-isolate-training-history) with `fresh_stop --through both --qwen`. These 96 books and 96 projects were held out from the stopping choice. They have already been used for earlier comparisons. Positive differences cost more loss and negative differences lose gain.

| Earlier vs 6144 | Δ4K | Δfull | ΔG4 | Pass fraction | At target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw 4608 | +.000014 | +.001024 | −.001009 | 0.7% | 1.000× |
| Raw 5120 | −.000054 | +.000480 | −.000535 | 29.7% | 1.000× |
| Raw 5632 | −.000406 | −.000065 | −.000341 | 73.4% | 1.088× |
| Mean 5120 vs raw | −.001070 | −.000380 | −.000691 | 20.8% | 1.000× |
| Mean 5120 vs mean | +.000317 | +.000686 | −.000370 | 17.0% | 1.000× |

Only 5632 passes all three panels at their point values. The gain difference has an interval [−.000851,+.000141] on the new panel, extending below the acceptable limit. There is one training path. The 6144 scores are .496613/.473316/.023297 for raw and .495226/.472250/.022976 for the mean. Qwen has .595949/.560897/.035052. The raw deficit in G4 is .011755 [.009251,.014601]. With the existing count correction and two-history inference, the raw gain is .025086. At d2048 512 in the 65K odds trial the 8× minus 16× changes are +.000416/+.000730/−.000314 and +.000233/+.000550/−.000317. The fractional forecasts got both directions of full and G4 right while predicting the wrong sign for 4K.

**Can we predict the specific value of longer training history?** Run the [05:36 boundary analysis](https://github.com/marin-community/marin-logbooks/blob/b8cd376b98d43b6ad42d3148ba36878ce624a8f4/logbooks/169-mochiko-context/notebook.md#2026-12-24-0536-utc---predict-the-value-of-access-to-longer-training-histories) for d1024. Maximum errors when copying d768 were .000728 raw and .000699 averaged on 24 books. On 159 the errors are .000463 and .000259 vs .002634 and .002098 for no effect. With averaging, d768 predicted −.001790 full and +.001823 G64, d1024 measured −.001778 [−.002165,−.001419] and +.001564 [+.001207,+.001948]. Cutting history at 65K still improves full by .001293 vs the 65K parent while adding only .000184 G64.

For d1536 at 64 take the mean of both smaller contrasts. As a sensitivity check use the d1536 change relative to its own parent minus the mean change of both smaller cut arms. This second prediction assumes that the cut models retain their parents' ability to use distant history plus a common change. Use unrounded source values.

| Full minus cut at d1536 | 4K | 64K | Full | G4 | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw on 24 | +.000595 | −.000281 | −.002877 | +.003472 | +.002596 |
| Mean on 24 | +.000555 | −.000087 | −.002345 | +.002901 | +.002258 |
| Raw on 159 | +.000452 | −.000355 | −.002214 | +.002666 | +.001859 |
| Mean on 159 | +.000341 | −.000090 | −.001784 | +.002125 | +.001693 |

**D1536 at 128.** On 24 books raw 262K training lowers full .010905 [−.020721,−.004046] vs 128 more 65K updates but raises 4K .002137. At equal analytic FLOPs the interpolated differences are −.004722 full [−.012889,+.001686], +.008700 G64 and +.005031 4K. The `mean_262` forecast is −.004649/−.003768/−.002416/−.002233/−.001352 vs the raw endpoint. SHA-256 `471357b33cf57d2350b1fa92c01bb33e473a6cd8037dd18e906a717309fbccbe`.

**Before the d2048 direct parent is extended.** Run `direct_262 --recipient d2048 --origin 0`. The primary fractional transfer at 32, 64, 128 predicts full/G64 .733661/.011900, .733687/.012104, .732855/.012596. Update the forecast only after the direct trajectory at 8, 16, 32. SHA-256 `99e6ad0245ce8e2525cd3800d82b00476bd53e405d1849a29fbb2649e1beb654`.

### 2026-12-24 05:56 UTC - Forecast real MRCR near the proposed stopping point

The natural-text decision is known. Before evaluating MRCR at 5632 and 6144, use `mrcr_budget` with the 189 real examples of the replication cohort and anchors 1024, 2048, 4096 on the same d2048 direct path. Supply the nonce and predict gold answer perplexity. Fit the inverse square root of updates, with log and carry-forward controls. The last checkpoint gives PPL 3.912227 at 4K and 1.040952 at full, gain .396891 BPB.

| Target | Model | PPL 4K | PPL full | G4 |
| ---: | --- | ---: | ---: | ---: |
| 5632 | Inverse root | 3.909598 | 1.040151 | .396921 |
| 5632 | Log | 3.910218 | 1.039870 | .397049 |
| 6144 | Inverse root | 3.909613 | 1.040036 | .396955 |
| 6144 | Log | 3.910293 | 1.039677 | .397111 |

Report paired differences between the two raw endpoints and Qwen, with separate results for examples requiring distant evidence. These answer likelihoods are conditional on supplied tokens. A secondary comparison will apply the same four-checkpoint averages as on natural text. SHA-256 in target order `0ba5cc60f6b94ae3bbb8718232299e89402bfe0da639ea9d369b09c8188553a1` and `29cd60360ed1d6703af0c4d985ae365bf6e41d8afe0ccb98da916a67cb8f8b43`.

### 2026-12-24 05:59 UTC - Intervene along the measured training difference

**D1536.** On 24 books at 128, the [forecast for averaging](https://github.com/marin-community/marin-logbooks/blob/3231c251fd1b8c83c742a9b3e52091adddda50f8/logbooks/169-mochiko-context/notebook.md#2026-12-24-0548-utc---replicate-the-stopping-decision-and-predict-the-effect-of-training-history) missed by .001189 at worst, vs .003738 assuming no effect. Mean minus parent is +.001033/+.000566/−.010541/+.011574/+.011107. At 64 the changes were +.001281/+.000860/−.009780/+.011062/+.010640. Both incur a short-context penalty and both improve full and G64. D1536 at 128 in the separate 65K experiment favors 16× over 32× on both panels. The 32× changes in 4K/full/G4 are +.000300/+.000637/−.000338 and +.000516/+.000368/+.000148.

**Before d2048 staged averaging.** Run `mean_262 --recipient staged --target 128`. Predicted changes in 4K/64K/full/G4/G64 vs the raw endpoint are −.002137/−.001918/−.000848/−.001289/−.001070. SHA-256 `5fdf2543e35dae0ae19fa1948b8f0f36be1ee87058028ce15f6f6b77c61ea52a`. Keep the controls and the short-history limits of the 04:30 entry.

**How much of the full minus cut change can we use?** At d768 compare a single model with weights equal to the cut mean plus 1.5 times the difference of the full and cut means, vs the full mean. Use `history_contrast --size d768 --stage ctx262k --steps 11684 11692 11708 11740 --strength 1.5 --qk 1.48 --log-scale 16384 .2 1` with the same data, checkpoints and caps as `chunk_effect`. Four FP32 saves on each path give one final BF16 model. Charge for both training paths. Strengths .5, 1.25 and 2 are exploratory. Use the 24 books for development and 159 documents for replication. Look for a reduction in full BPB and increased G64 with paired 95% intervals excluding zero, at most .0005 cost at 4K, 16K where measured, and 64K. Report the same contrasts vs the actual parent and compute-matched 65K mean. Test on another 192 examples and at d1024 if promising. The 21 CPU tests of weight loading, identity and averaging passed. GPU scoring is pending.

### 2026-12-24 06:05 UTC - Check both candidate parents at the same step

Use `interpolate --fraction .62 --scope all --parent-checkpoint PARENT --checkpoint CHILD` on each d2048 branch. The direct and staged 65K parents are both at step 224884. Check the direct pilot identity and the handoff before opening weights, along with the archive version and checkpoint offset. The 14 interpolation tests passed. For the separate history intervention use `contrast_effect --panel b262 --recipient d768 --target 64 --strength 1.5 --matched` and the [registered alternatives](https://github.com/marin-community/marin-logbooks/blob/4801d33444f158d913b8f75a2afc8fbe7f59977d/logbooks/169-mochiko-context/notebook.md#2026-12-24-0559-utc---intervene-along-the-measured-training-difference). All 21 analysis tests passed.

D1536 at 64 on 159 documents has mean minus parent 4K/16K/64K/full/G64 +.000234/+.000228/−.000128/−.005288/+.005160. Against the interpolated raw 65K continuation at equal analytic FLOPs the same differences are +.000737/+.000994/+.000303/−.005300/+.005603. The 4K and 16K changes fail. At d768 the matched four-save 65K control is now available on 24 books. At 64 the full 262K mean costs .001753 at 4K, saves .000832 full and adds .001221 G64 vs that control.

Every width uses 4,194,304 tokens per optimizer step, 64 rows at 65K or 16 at 262K. The ladder sets the step budget from active parameters. The inherited optimizer heuristic uses that budget and hidden width. The training comparisons keep qk 1.48 and the .20 log slope with floor 16K unless otherwise specified. The direct 65K handoffs vary with scale. Keep the fixed 64-update tests separate from the reference 262K lengths of 95, 254, 754 and 1833 updates.

### 2026-12-24 06:09 UTC - The 65K mean changes the decision at d768

On the 159-document panel the measured [four-save control](https://github.com/marin-community/marin-logbooks/blob/8c682d0c08b6e4246af3838113bdcf6a513f325b/logbooks/169-mochiko-context/notebook.md#2026-12-24-0539-utc---give-the-65k-control-its-own-average) uses .99897 times the estimated FLOPs of the 262K run. The 262K average minus the 65K average changes 4K/16K/64K/full/G64 by +.002689/+.002967/+.002414/+.000334/+.002080. Full interval [−.000407,+.001048], G64 [+.001568,+.002632]. G64 improves but full does not. On raw endpoints at the same budget the change is +.004997/+.005391/+.004366/+.002212/+.002154. Keep averaging on both arms.

**Before measuring d1024 controls.** Write A for the `paired_control` 262K mean minus matched 65K mean and B for the previous `repeat_262` 262K mean minus interpolated raw 65K. Let s be the mean absolute 262K averaging effect vs raw over 4K/16K/64K on the same panel. Predict A at a new width from its B plus s times the mean donor (A−B)/s. Compare max absolute error across the five metrics to B alone, constant A and an unscaled offset. For d1536 at 64 average both donors as soon as d1024 is measured.

| Predicted d1024 effect | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scaled | +.001188 | +.001583 | +.000570 | −.001217 | +.001787 |
| Previous B | −.000105 | +.000470 | −.000433 | −.001843 | +.001410 |
| Unscaled offset | +.002766 | +.002941 | +.001794 | −.000453 | +.002247 |

**D2048 staged 262K.** At 128 on 24 books the mean improves full .002090 [.000271,.003994] and G64 .002273 [.000541,.004479] vs its staged parent. The 4K and 64K changes are −.001099 and +.000184. The forecast of averaging relative to the raw endpoint has max error .000736 vs .002506 holding.

**Real MRCR.** The [late inverse-root forecast](https://github.com/marin-community/marin-logbooks/blob/d84a1a3973b11201d405778ea345660f9195376e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0556-utc---forecast-real-mrcr-near-the-proposed-stopping-point) expected 1.040151 then 1.040036. Measured 1.039865 then 1.041910. On all 189 answers the later save costs .000589 [.000445,.000733] full BPB. At distances 4–16K, 16–32K and 32–65K it costs .000775, .000599 and .000389. All three intervals exclude zero. At 5632 full loss is .011719 BPB vs Qwen .015401 and G4 .397465 vs .475301. Use BPB across tokenizers. The inverse-root and log models missed the direction of the change. The 6144 log G4 prediction was within .000010 because its 4K and full errors nearly cancelled.

**History contrast.** On 24 books at d768 the 1.5 strength changes full and G64 by −.000245 [−.001004,+.000466] and +.000647 [−.000244,+.001616] vs the full mean. 4K and 64K cost .000431 and .000402. The joint bootstrap pass rate is 28%. Test 1.5 and 1.25 on 159 documents. A second experiment will add the full minus cut difference to the stronger matched 65K mean instead. Count all three training paths in the cost.

### 2026-12-24 06:15 UTC - Preserve the short-context improvement of continuing at 65K

On 159 documents at d768, strength 1.5 vs the full mean changes 4K/16K/64K/full/G64 by +.000399/+.000803/+.000401/−.000400/+.000801. At 1.25 the changes are +.000157/+.000447/+.000077/−.000298/+.000376. The latter passes on aggregate in 75% of paired draws but fails on books at 16K (+.000572). Both lose substantially to the matched 65K mean at short contexts. Neither is a general improvement.

**Next test.** Use matched65 + (full − cut), with all three terms the prespecified four-save means and one final cast to BF16. Predict the effect relative to matched65 by copying the already measured full minus cut contrast. Compare against halfway from matched65 to full as a simpler control. At d768 first use 24 books at 64, then the 159 documents. Also test .5 of the full minus cut change. Carry the fixed settings to d1024. Use the .0005 short-loss limits separately by source, require full improvement and G64 increase with paired 95% intervals excluding zero. Count the three training trajectories for the main test and both for the simpler control.

Use `history_transfer` in place of `history_contrast` with `--anchor cut --strength 1`, `--anchor cut --strength .5` and `--anchor matched --strength .5`. Analyze with `contrast_effect --matched` and the same anchor and strength. Register the d2048 cut control using the direct-parent training flags and `--history chunks65k`, with saves 8, 16, 32, 64 and 128. Expected artifact suffix d6eab949. The 44 tests on these paths passed. Earlier train57 suite passed 673, skipped one.

On MRCR the averaged d2048 saves at 5120 and 6144 give full PPL 1.039526 and 1.039699, respectively. Full BPB changes by .000050 [−.000055,+.000159]. Averaging removes most of the difference between the raw endpoints.

### 2026-12-24 06:21 UTC - Separate optimizer scaling from the sampling decision

The inherited MuonH schedule changes appreciably. Reconstruct the rates from `ladder_schedule(_extension_layout(size, LCE_65K, None).rung)` in the training driver. Set schedule_extension from `lce_continuation(steps, phase)`, call `optimizer.lr_scheduler(steps)` at the absolute start. The first 65K update starts from the 4K model. At 262K the counter continues from the handoff. Training uses 4,194,304 tokens per update throughout.

| Width | 4K steps | Direct 65K handoff | First LR 65K | First LR 262K | Nominal 262K updates | FLOPs per update ratio 262K/65K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d768 | 11420 | 256 | .00079095 | .00075023 | 95 | 2.596 |
| d1024 | 30552 | 512 | .00050951 | .00048991 | 254 | 2.652 |
| d1536 | 90767 | 1664 | .00030393 | .00029113 | 754 | 2.557 |
| d2048 | 220788 | 4096 | .00020234 | .00019372 | 1833 | 2.386 |

The fixed settings on the main ladder are within-cell long-document odds (16×), QK (1.48), log slope (.2 above 16384), and the data shuffle. At d2048 update 1024, 8× minus 16× in 4K/full/G4 is −.000100/+.000874/−.000973 on 79 and +.000428/+.000703/−.000275 on 238. The fractional forecasts got full and gain directions right twice. At d1536 update 256, 32× vs 16× costs .000655 and .000697 at 4K and changes full +.000337 and +.000133 respectively. The 79-document forecast picked the wrong winner. Test d1024 on the 159 documents with contrast strength 1.25, copying the observed d768 contrast changes as the forecast against the ordinary full mean.

For the fixed 65K boundary comparison run `boundary_transfer --panel cross --recipient d1536 --target 64 --mean` and repeat with `--panel b262`. Verify the d1024 forecast as a replay of the notebook calculations. Use `--verify` only for measured cut models. For d1536 128 predict from the d1536 64 contrast with `--from-64` before scoring the longer cut. Keep the prior average-of-widths rule primary for d2048 at 64 and d1536 as donor for d2048 128. The eight synthetic tests passed. Launch index through 06:19 now covers 2369 records, 96 snapshots and 34 panels.

### 2026-12-24 06:27 UTC - Compare matched-compute forecasts to the D1024 result

At d1024 the [scaled forecast](https://github.com/marin-community/marin-logbooks/blob/323a62577e9b18e2e3a3ad84db7e9fad430c2624/logbooks/169-mochiko-context/notebook.md#2026-12-24-0609-utc---the-65k-mean-changes-the-decision-at-d768) did best on 159 documents. Measured mean 262K minus mean 65K at equal estimated training cost in 4K/16K/64K/full/G64 was +.001336/+.001693/+.000857/−.000744/+.001601. Full interval [−.001425,−.000107], G64 [+.001072,+.002187]. Both sources fail short-loss limits. On 24 books full changes −.000811 and G64 +.002512. Worst error on 159 was .000473 vs .001441 using the unadjusted control, .001556 copying the smaller model and .001430 using an unscaled correction. These predictions already use 262K at the target width. They are for the effect of averaging the control.

At d1536 on 159, before training the matched arm, the predictions are +.002033/+.002101/+.001390/−.004482/+.005872. The unadjusted control gives +.000737/+.000994/+.000303/−.005300/+.005603. SHA-256 of both forecast files in width order `6156fadb6b80a289e1e519a0fdb6a8e91b57a099d0f2ed331a0565ac68a9fc04` and `11992bbcf297b4246c0250c8359d05443cd7d57b197417331011a0637e1ad52b`.

**Training histories.** Before d1536 cut scoring, the 64 mean forecasts using the smaller control changes instead of smaller contrasts give full/G64 −.003561/+.005042 on 159 and −.007338/+.011319 on 24. Compare to the 05:48 primary forecasts −.001784/+.001693 and −.002345/+.002258. SHA-256 `01cfc7e49b32e274d70db07ffe729c0cd1befb28dac8996236c85851f864edac` and `40dbe8552b5fa64c5535c2b00e662341bb050b0fc2af45375584271a0f99975e`.

**D768 transfer on 24 books.** Adding the whole full minus cut direction to the matched 65K mean costs .000470 at 4K and changes 64K/full/G64 by −.000355/−.002172/+.001818. Full and G64 intervals exclude zero but only 52% of paired draws pass all guards. A 50% weight average of the matched and 262K means changed full −.002021 with just +.000515 G64. Check 159 and additional widths. Compare a single-trajectory schedule. Spend half the analytic FLOPs at 65K, then start the 262K phase with the same data shuffle and preserved optimizer. Predict half the 262K vs 65K difference at 64. Inspect raw endpoints separately from means of the last four saves within each phase. Include the 65K training to the delayed switch in the cost.

### 2026-12-24 06:34 UTC - Spend half the compute before extending to 262K

**Update on weight transfer.** On the d768 replication panel (159 documents), the full minus cut change predicted −.001790 full and +.001823 G64. Added to the 65K matched mean it delivered −.001972 [−.002412,−.001557] and +.001788 [+.001393,+.002201]. Changes in 4K/16K/64K are +.000518/+.000946/−.000184. It misses short limits. The per-source 16K costs are .001227 on books and .000665 on code.

**Single-path treatment.** At each width spend half of the FLOPs for 64 long updates at 65K. Continue from that checkpoint for 32 long updates at 262K with the same inherited attention, 16× odds and initial 262K stream as the 64-long trial. Handoffs from d768 to d2048 are after 83, 85, 82 and 76 additional short updates. Preserve the optimizer. Use `train --version 2026.12.23 --wandb-mode offline --phase 262k --attention inherit --long-weight 16 --from-matched-65k 32 --updates 32 --at-update 4 --at-update 8 --at-update 16 --size d768` etc. with `--run`, and `--accelerator GB200` at d2048. At 128 on the larger widths double the last five update arguments. Handoffs are after 164 and 153 additional short updates. These differ by rounding from twice the smaller switches.

Run `split_effect --panel cross --recipient d768 --target 64 --mean` etc. and repeat on b262, then add `--verify` after scoring. Compare the midpoint forecast to both endpoints by maximum absolute error at all measured histories and in G4 and G64. Require improvements in full and G64 vs the 65K control and ≤.0005 cost at 4K, 16K if measured, and 64K on each source. Use paired intervals. Raw endpoints are the cleanest schedule test. The four late saves average near 36/40/48/64 equivalents at the 64 budget. Controls average 8/16/32/64. Test the first three matched saves plus the final long endpoint as a sensitivity at aligned budgets.

Twenty focused training tests, 35 analysis tests and 50 checks covering averaging and related controls passed. The delayed pilot registry pins the six dry-run artifact names.

### 2026-12-24 06:36 UTC - Forecast a single delayed switch at d768 and d1024

Run the [split comparison](https://github.com/marin-community/marin-logbooks/blob/fddb9f565019c257d74740907cf18ffc986236e2/logbooks/169-mochiko-context/notebook.md#2026-12-24-0634-utc---spend-half-the-compute-before-extending-to-262k) on 159 and 24 before launching. The changes are relative to continuing at 65K for the full budget with matched endpoint treatment. The prediction misses at least one short-context limit everywhere.

| 159 documents | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| d768 raw | +.002498 | +.002695 | +.002183 | +.001106 | +.001077 |
| d768 average | +.001344 | +.001484 | +.001207 | +.000167 | +.001040 |
| d1024 raw | +.000726 | +.001127 | +.000485 | −.000587 | +.001073 |
| d1024 average | +.000668 | +.000846 | +.000429 | −.000372 | +.000800 |

On 24 books mean full/G64 predictions are −.000416/+.000611 and −.000405/+.001256. SHA-256 in 159, 24 order within each width

- d768 `e0b0db0b3ae0ae4e252e7b413b9f23d6b5b1aac4f80372226c572dbb6b90e439` and `3c8153aa984fdf0750fe7acd4595ab9918ae3df18e5cd8cc72118d1afec17e50`
- d1024 `91aa461aa20f83eff3e0c329fffb257e84505ca6b282ed099bd4bfdde8125e75` and `a0b2ca14052b53e10e871cd0102428d02e0ad06d7ef95f3b1832cfd88748cd9c`.

### 2026-12-24 06:43 UTC - Align the averaging budgets and measure the D1024 history change

On 159 documents the d1024 1.25 strength change vs the full 262K mean is +.000093/+.000183/+.000052/−.000318/+.000371 for 4K/16K/64K/full/G64. Its [d768 prediction](https://github.com/marin-community/marin-logbooks/blob/c2298e56cc4a8220c1b28ad5bd5d7337448fc7a0/logbooks/169-mochiko-context/notebook.md#2026-12-24-0615-utc---preserve-the-short-context-improvement-of-continuing-at-65k) was +.000157/+.000447/+.000077/−.000298/+.000376. The full interval is [−.000482,−.000156], G64 [+.000153,+.000588]. Against the matched 65K mean, 16K loss costs .001875. This treatment needs two training paths. Predict the d1536 incremental effect with the mean of both donors. For the separate three-path transfer at d1024 expect −.001778 full and +.001564 G64 on 159 at unit strength relative to matched, using the measured training history contrast. Test 0.5 and the direct halfway blend as controls.

**First d1536 cut.** On the 24 books, the averaged model trained with long history minus the boundary control changes full by −.007178 [−.012442,−.003684] and G64 by +.006784 [+.003274,+.012082]. The small-model forecast missed both by more than .0045. At 128 predict the same contrasts and compare to the local correction −.007939/+.007251 via `boundary_transfer --panel b262 --recipient d1536 --target 128 --from-64 --mean`, SHA-256 `2534a7b745e8b8f037d89163606c07250e6e21151d44571f413f61804e8f90d2`. On the separate 96 books, d2048 staged mean at 128 changes 4K/16K/64K/full/G64 by +.000013/−.000104/−.000422/−.002230/+.001808 vs the 65K parent.

**Aligned averages.** Keep the [06:36 midpoint forecasts](https://github.com/marin-community/marin-logbooks/blob/1c694101c3b3370c35d6d05744748ce543e6d91a/logbooks/169-mochiko-context/notebook.md#2026-12-24-0636-utc---forecast-a-single-delayed-switch-at-d768-and-d1024). Compare to aligned averages by replacing `--mean` with `--aligned` in `split_effect`. Use `temporal_mean.aligned_split_steps` for the scorer’s four donors. At d768 these are 11697, 11718 and 11759 from the matched 65K run, then 11791 from the split. This tests sensitivity to the window, with the same three early donors as the matched control. The code checks the donor manifests across both arms. All 54 focused CPU tests passed.

### 2026-12-24 06:54 UTC - Test how much of a gain is recovery from harmful context

**Predict from the parent.** Use `parent_recovery --panel cross --recipient d1536 --target 64 --mean --verify` and repeat with b262. Include d1024 in this retrospective analysis. For each document define useful gain as max(0, G64) and harm as max(0, −G64). Pool by target bytes per source. These are descriptive parts of the measured difference and include sampling noise. The increase in useful gain plus the reduction in harm gives the change in G64. Correct mean donor changes at equal updates by removing half the excess starting harm relative to donors. This lowers predicted full loss and increases predicted gain when the recipient starts worse. Compare full recovery, donor mean and no extension benefit. Judge maximum error over full and G64. Freeze before scoring d2048 at 64 and 128 without `--verify`. At 128 only d1536 is a donor. For d2048 expose the native rows from cg169-cond{panel}262-d2048-{model}-tok.jsonl using a local link named cg169-{panel}262-d2048-{model}-a.jsonl. Six synthetic checks passed.

**Original 24 books.** At d768, a delayed switch with aligned averaging vs matched 65K changes 4K/64K/full/G64 by +.000492/−.000095/−.000586/+.000491. Only 41% of paired draws pass. Midpoint forecast worst error .000384. Averaging only in the last phase gives +.003196/+.002260/+.000626/+.001634 and fails. Raw also fails. At d1024 the three-path transfer improves full by .002936 [.001829,.004146] and G64 by .002407 [.001225,.003638] with +.000116 at 4K. Replication on the larger panel is pending.

At 65K and d1536, 32× at 512 narrowly beats 16× on both panels. The differences at 4K/full/G4 are +.000265/−.000138/+.000404 on 79 and −.000164/−.000324/+.000160 on 238. Every interval spans zero. The respective forecasts chose 32× and 16×.

### 2026-12-24 06:56 UTC - Replicate the large D1536 training-history effect

At 64 the d1536 average trained with access across 65K boundaries beats its boundary control on 159 documents. Full loss fell .003598 [.002743,.004548] and G64 rose .003442 [.002598,.004377]. The increase was .004824 on books and .002059 on code. The [frozen average of two width effects](https://github.com/marin-community/marin-logbooks/blob/c2298e56cc4a8220c1b28ad5bd5d7337448fc7a0/logbooks/169-mochiko-context/notebook.md#2026-12-24-0627-utc---compare-matched-compute-forecasts-to-the-d1024-result) gave −.001784 and +.001693. Using the recipient's increase vs its parent minus smaller models' change under the cut scored −.003561 and +.005042. Worst errors were .001866 and .001638 across five measures. Both models miss allocation tolerance. At 128 predict the d1536 contrast from its 64 result. The second method predicts −.003795 and +.003902, SHA-256 `2f37b078ccac822d7253fb06113258042707bfeddd46f9307d11113869d28d4d`.

On 24 the [within-width forecast](https://github.com/marin-community/marin-logbooks/blob/b1770dc62a1f5ab12d56ca6c04e6adf93330751e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0643-utc---align-the-averaging-budgets-and-measure-the-d1024-history-change) had worst error .000799 at 128 vs .001336 for the correction. Measured full/G64 −.006602/+.005985. The cut model itself accounts for .005122 of the .011107 G64 increase vs parent.

At 64 the 159-document increase in G64 over the parent of .005160 comprises .003037 more positive gain and .002122 less harm. On 24 these components are .004059 and .006581. This is an accounting identity. Documents can change sign. The two panels differ in how much initial harm there is to remove.

**Timing.** Price the matched, split and full arms by the 04:58 timing convention. Add the time and booked accelerator hours to the matched halfway save and from the delayed launch through the split endpoint. Include both startups. The analytic estimates are within .24% for the two training segments vs the full path. Accelerator counts and throughput can differ, so assess both price and wall time.

### 2026-12-24 07:00 UTC - Commit to a full-budget D2048 forecast with the same handoff

At 64 and 128 run the [parent-only predictions](https://github.com/marin-community/marin-logbooks/blob/d525d88528b72a5efa5a7f43c2a342de4383aa22/logbooks/169-mochiko-context/notebook.md#2026-12-24-0654-utc---test-how-much-of-a-gain-is-recovery-from-harmful-context) for the d2048 direct branch. Compare full and G64 changes. The half-recovery correction reduced mean endpoint worst error from .000879 to .000515 on d1024 and .003349 to .002912 on d1536 on 159. These are replays. The next predictions precede the d2048 extension.

| Four-save mean vs d2048 parent | Donor full | Donor G64 | Corrected full | Corrected G64 |
| --- | ---: | ---: | ---: | ---: |
| 64, 159 documents | −.004103 | +.002927 | −.003675 | +.002499 |
| 128, 159 documents | −.005485 | +.005621 | −.004766 | +.004901 |
| 64, 24 books | −.006452 | +.004600 | −.005949 | +.004097 |
| 128, 24 books | −.010541 | +.011107 | −.007735 | +.008301 |

SHA-256 in table order

- `fa7187d48e34638e3eca8e73319986153bb881884fd5e4ceaea84bd199a675de`
- `79d5bb016dfb9304980a904e7339fccac49f1beab84d3be10287239d7cd9d7d7`
- `bea92920e5ac36f68f0f677132eb7ea421e511e30b3fe52dc9d63bb18863f52a`
- `cb947bcd1b3c992445813eaaab71d447cb2e9169eb41a51ddef64e4307ea51ed`

**Longer horizon.** After the smaller-width endpoint, run `direct_262 --recipient direct-long --origin 0` then `--origin 128` once the three early direct saves are scored. These forecasts exclude the staged arm. Verify separately at 256/512/1024/1833. Also forecast the staged trajectory. D2048 has 1,833 reference updates at this length. Starting at the same absolute step 224884, its two 65K parents differ in how much of that earlier budget they spend at 16K. Preserve both. Resume the direct pilot from 225012 with `python -m logbooks.169-mochiko-context.train --version 2026.12.23 --size d2048 --phase 262k --updates 1833 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --at-update 256 --at-update 512 --at-update 1024 --long-weight 16 --wandb-mode offline --accelerator GB200 --from-direct-65k --attention inherit --continue-after 128 --run`. The offline plans matched both segments. For `mean_262 --recipient d2048 --target 1833` use the d1536 754 donor, then score `temporal_mean --steps 225140 225396 225908 226717`. All 53 focused tests passed.

**Timing check at the 64 budget.** D768 uses 2.111/2.111/2.310 H100 task-hours for full 262K, matched 65K and split. D1024 uses 3.639/3.976/3.994. From outer launch start to the durable endpoint, including both starts for the split, the corresponding seconds are 555/995/938 and 899/1851/1546. Full 262K uses 16 GPUs, matched uses 8. Relative to matched 65K, the split takes 5.7% or 16.4% less elapsed time with 9.4% or 0.46% more accelerator time. Compare model quality before calling a speedup. Pilot startup and checkpoint overheads do not scale like the analytic update costs.

### 2026-12-24 07:03 UTC - Price the advantage of sampling at the highest width

The [8× and 4× forecasts](https://github.com/marin-community/marin-logbooks/blob/c2298e56cc4a8220c1b28ad5bd5d7337448fc7a0/logbooks/169-mochiko-context/notebook.md#2026-12-24-0409-utc---new-books-replicate-the-gain-and-lock-the-d2048-sampling-choice) predict deltas from a known d2048 16× curve. Use the frozen 2048-update endpoints to ask whether 16× can reach either reference sooner. From the 79 development documents choose the earliest measured 16× save meeting the three .0005 BPB limits on additional 4K and full loss and reduced G4. Use the same step on 238. If none passes, keep the original reference. Compare to predicting identical outcomes across samplers. Inspect the actual treatment endpoints only after the forecast. Include a retrospective oracle separately. Charge the full chosen 16× prefix even though already measured. These are repeat-training costs, excluding donor and search costs.

Predict both 2048-update jobs to take the historical 16× time of 8872 seconds and 156.853 GB200 task-hours. All have the same layout and training schedule, different mixtures and save grids. This estimate uses no timing from either new run. Compare actual timing through the durable marker.

| Candidate 16× step | Wall seconds | GB200 hours | Forecast wall ratio | Forecast hours ratio |
| --- | ---: | ---: | ---: | ---: |
| 512 | 2363 | 41.137 | 3.754 | 3.813 |
| 768 | 3440 | 60.284 | 2.579 | 2.602 |
| 1024 | 4523 | 79.537 | 1.962 | 1.972 |
| 1536 | 6696 | 118.168 | 1.325 | 1.327 |
| 1850 | 8030 | 141.884 | 1.105 | 1.106 |
| 2048 | 8872 | 156.853 | 1.000 | 1.000 |

The 07:01 launch index covers 2,398 records, 98 source snapshots and 34 panels. Each launcher has monitoring metadata and a digest.

### 2026-12-24 07:09 UTC - Validate the steering calculation and preserve the sampling decision

For the [D2048 selection](https://github.com/marin-community/marin-logbooks/blob/ca48c69619292ac2f1797b022430494fda2282b3/logbooks/169-mochiko-context/notebook.md#2026-12-24-0703-utc---price-the-advantage-of-sampling-at-the-highest-width) run `odds_savings --development-only` and freeze. Repeat without this flag once 768 and 1536 on the 238-document panel are scored with `--conditions 4k 16k full` under the 1024 naming convention. Verify the two references separately with `--verify-arm 8` and `--verify-arm 4`. The timing forecast file has SHA-256 `9fce9a57b1b48c5ffaea252a05737c04ad77730111cedfdc1f17a1673f36ff17`. The effect and timing paths passed 15 and 3 synthetic checks.

**D1024 weights.** The three-trajectory [unit transfer](https://github.com/marin-community/marin-logbooks/blob/b1770dc62a1f5ab12d56ca6c04e6adf93330751e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0643-utc---align-the-averaging-budgets-and-measure-the-d1024-history-change) predicted −.001778 full and +.001564 G64 against the matched 65K average on 159 documents. Observed −.001757 [−.002170,−.001373] and +.001543 [+.001150,+.001978]. At 4K/16K/64K the costs are +.000236/+.000637/−.000214. Books fail at 16K (+.000830), code passes (+.000444). The small error in predicting the two long-context measures requires the 262K control experiment at the target width. At d1536 predict −.003598 and +.003442 against the matched mean. At half strength use half of each measured full minus cut contrast at its own width. Keep the same short limits.

**Split at d1024 on 24 books.** Trained for equal estimated FLOPs and using aligned averages, the 4K/64K/full/G64 differences vs matched 65K are +.000115/+.000045/−.000413/+.000459. Just 47.2% of paired draws pass. Late averaging alone gives +.001946/+.000981/+.000164/+.000817. The overstatement of the 4K cost dominates the aligned midpoint forecast error (.001116).

### 2026-12-24 07:13 UTC - A four-save average clears the point limits on the 192 documents

At d2048 the staged 262K run with 16× sampling, inherited attention and the mean of updates 16/32/64/128 uses one training path. Compare with the staged 65K parent at 224884. Run `policy_comparison --stage ctx262k --coefficient .125` on newbooks262 and fresh262 as in the [62% test](https://github.com/marin-community/marin-logbooks/blob/ca48c69619292ac2f1797b022430494fda2282b3/logbooks/169-mochiko-context/notebook.md#2026-12-24-0409-utc---new-books-replicate-the-gain-and-lock-the-d2048-sampling-choice), replacing the treatment with `262x16ihmean-u128`. The native predictor uses no inference correction. The two mean identities agree, starting `5ac6201f`.

| Change, BPB | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 books | +.000013 | −.000104 | −.000422 | −.002230 | +.001808 |
| 96 projects | +.000363 | +.000446 | +.000158 | −.001205 | +.001363 |
| Equal source weight | +.000188 | +.000171 | −.000132 | −.001718 | +.001586 |

The full interval is [−.002245,−.001219] and G64 [+.001109,+.002068]. Code 16K has interval [−.000076,+.000988] vs a .0005 limit. This panel has been used to judge other recipes. Compare on 159 and quantify joint uncertainty. G64 is .012251 for the parent, .013836 for the mean and .022921 for Qwen3.5-2B-Base. The residual gap is .009084 [.007063,.011312]. At 14.9% closed, this is similar to 62% interpolation (14.1%). The new policy reduces the observed worst short cost on code from .000735 to .000446. With the extra inference policy the mean gets .015538, but it costs .000519 at 4K. Compare on the 262K real MRCR supplement using the same four saves. Use `mrcr_effect` with the 65ih parent, raw 128, 62%, the mean and q2b.

**Freeze both 65K stops.** The [sampling calculation](https://github.com/marin-community/marin-logbooks/blob/941f0e1ff475003570426697a5411a867b4c313c/logbooks/169-mochiko-context/notebook.md#2026-12-24-0709-utc---validate-the-steering-calculation-and-preserve-the-sampling-decision) selects 16× at 2048 to reach both 8× and 4× endpoints, predicting no speedup for either. The zero effect rule agrees. Against 8× the predicted 1850 step costs .001176 at 4K and .001087 at full. Against 4× the costs are .001440 and .000399. Forecast SHA-256 `32149a71e27b3d71a3652c9d729f86183a502b1db4e4963fb7ea806e130d5000`. The d1536 32× forecast chose the wrong recipe twice at 768. Full costs .000110 and .000329, 4K costs .000556 and .000913 on 79 and 238.

### 2026-12-24 07:17 UTC - Quantify the uncertainty in passing all short and long checks

Use the native 262K score files and the same panel lists as [the four-save check](https://github.com/marin-community/marin-logbooks/blob/9bc4013921e1e957bcffbf534c90c0fd02649d50/logbooks/169-mochiko-context/notebook.md#2026-12-24-0713-utc---a-four-save-average-clears-the-point-limits-on-the-192-documents). Run `joint_quality --panel BOOKS BOOK_PARENT BOOK_TREATMENT BOOK_QWEN --panel CODE CODE_PARENT CODE_TREATMENT CODE_QWEN`. Reuse the same document draws for all arms. Require lower full BPB, higher G64 and ≤.0005 increase at each of 4K, 16K and 64K within **each** source. Report also the looser check on their average. Define fraction closed as the treatment increase in G64 divided by Qwen G64 minus starting G64. Only report this ratio if every resample and the point start with a positive gap. This is conditional on the trained models. Reference and treatment are 65ih vs the 128 mean, 65ih vs 62%, then 62% vs the 128 mean. Repeat on crossbooks and project. Compare to simple paired differences from `policy_comparison`.

The 26 joint and policy tests passed. The earlier archive suite through the aligned averaging change passed 732 with one skip.

### 2026-12-24 07:20 UTC - Distinguish gap closure from passing every constraint

The [joint test](https://github.com/marin-community/marin-logbooks/blob/aed2444b852cf151b3e8fb55e9848f08af2490bb/logbooks/169-mochiko-context/notebook.md#2026-12-24-0717-utc---quantify-the-uncertainty-in-passing-all-short-and-long-checks) finds 45.6% of paired draws pass on **both** books and projects for the 128 mean at d2048. This rises to 87.15% if enforcing the limits only on the equal-weight source average. For the 62% interpolation the fractions are 9.9% and 59.1%. All draws start below Qwen G64. The mean closes 14.9% [10.2%,20.2%] of the pooled gap vs 14.1% [9.7%,19.3%] for the interpolation. Directly comparing the two, full changes −.000194 [−.000556,+.000157], G64 +.000085 [−.000296,+.000488]. There is no clear advantage in gain. The smaller observed short cost motivates checking the mean on another panel.

For each arm we use the same 4,000 paired draws over documents, conditional on this training run. Neither bootstrap fraction measures success across training seeds. The new data test uses the existing Harrier streams and changes the document pool within already assigned long slots, avoiding a new data pipeline.

### 2026-12-24 07:25 UTC - Audit effective training exposure before changing the 262K recipe

Hold the 65,536-token long/short mixture split, 16× odds, steps, LR, parent, packing length, document masking and loss fixed. Inside eligible long slots, use documents above 262,144 tokens. Eligibility requires enough rows for the entire 49,152-row shuffle block after the existing simulated epoch slice. All other cells use the existing reader. For a 64-update run (1,024 rows), local length metadata predicts 225.73, 394.90, 545.79 and 676.08 replaced rows at d768, d1024, d1536 and d2048. All widths draw about 679 long rows. The nominal recipe therefore changes a different share of the stream at every width.

Run pool_audit for all four widths first. Count loss weight with more than 64, 128, 192 and 255 Ki tokens of history in the same segment, duplicate rows, aligned span repetitions and new exact 64-token hits against the seven evaluation corpora. Require a positive increase beyond 64 Ki, no repeated rows and no added target anchors for a pilot. Inspect dilution and duplication before promoting. These checks cannot rule out near-duplicates. Use only the existing Harrier caches. The control is the same direct 65K parent followed by 64 unmodified 262K updates. Compare raw and four-snapshot means at the same step, report G64, full loss and all constrained short losses. Predict changes at larger widths from smaller widths before scoring them. Treat this as selection on source text as well as history length.

Local checks covered the existing 65K hashes, training row allocation, shuffle guard, suffixes, document boundaries and exposure denominators. The CPU audits use the identical on-cluster cache and row order as training.

### 2026-12-24 07:30 UTC - Real exposure makes the 262K intervention 5.5 times as large at the top

The [paired stream audits](https://github.com/marin-community/marin-logbooks/blob/388b95d9993c63de3689dac8c6245e59302d8573/logbooks/169-mochiko-context/notebook.md#2026-12-24-0725-utc---audit-effective-training-exposure-before-changing-the-262k-recipe) covered 1,024 training rows per arm and width, with 1,964 distinct 64-token evaluation anchors. Fractions use active same-segment loss weight. Δ64 is in percentage points.

| Width | Changed rows | >64 Ki control → pool | Δ64 | >192 Ki control → pool | Repeated rows both | Repeated sampled spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d768 | 231 | 35.69% → 37.90% | 2.21 | 8.22% → 9.34% | 9 | 1.076% → 1.389% |
| d1024 | 397 | 35.25% → 40.20% | 4.95 | 7.27% → 10.04% | 0 | .256% → .289% |
| d1536 | 558 | 35.04% → 43.81% | 8.76 | 7.25% → 12.04% | 0 | .253% → .389% |
| d2048 | 690 | 35.10% → 47.28% | 12.18 | 7.31% → 13.42% | 0 | .229% → .365% |

No candidate hit a target anchor. One code example hits in the d1024 **control**. Locate the panel before interpreting comparisons that include code. Drop d768 from this pilot because both streams contain nine repeated rows. Start with d1024. For the next two sizes, predict from the mean smaller-width effect per unit increase in the >64 Ki fraction. Also use the unscaled mean and zero. The increase is 5.51× larger at d2048 than d768, and 2.46× relative to the first eligible donor. This is an exposure calculation. A larger change in context gain remains to be tested. Reuse the ordinary 262K recipe with `--updates 64 --at-update 8 --at-update 16 --at-update 32 --long-pool-min 262144` from the direct 65K handoff. No changes to Ben's data work.

**Within-width check.** On 159 at d1536 the [64 to 128 prediction](https://github.com/marin-community/marin-logbooks/blob/c2298e56cc4a8220c1b28ad5bd5d7337448fc7a0/logbooks/169-mochiko-context/notebook.md#2026-12-24-0627-utc---compare-matched-compute-forecasts-to-the-d1024-result) for full minus cut history held up. Run `boundary_transfer --panel cross --recipient d1536 --target 128 --mean --from-64 --verify`. The mean changed full −.003438 [−.004320,−.002630] and G64 +.003228 [+.002407,+.004106]. Predicted −.003598 and +.003442. Maximum error across 4K, 64K, full, G4, G64 .000214 [.000080,.000608]. The raw error was .000431. The donor correction at 128 missed by .000675 for the mean. Compare to .001866 at 64 from the two smaller models alone.

At d1536, predict the **matched compute** difference at 128 by transferring the correction from 64 within size. Use the 06:09 scale based on the mean absolute short loss difference between raw and averaged 262K. Compare to carrying the offset or treatment effect unchanged. Freeze before evaluating the 128 matched checkpoints.

### 2026-12-24 07:34 UTC - Predict the effect of selecting longer source documents

Use `pool_effect --panel cross --recipient d1024 --mean --exposure d1024 0.049491731652519855 --verify`, then the same command with `--panel b262`. For d1536 supply `--donors d1024` and both exposures, keeping `--verify` for after scoring. Repeat with both donors for d2048. Exposure increases from the [measured streams](https://github.com/marin-community/marin-logbooks/blob/5631f05bcc43fab56e9b95efa7dc52ba015ce33e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0730-utc---real-exposure-makes-the-262k-intervention-55-times-as-large-at-the-top) are d1024 0.049491731652519855, d1536 0.08764437243283862, d2048 0.12181611886121424. The primary outcome is the mean treatment effect on 159 documents. Keep both sources separate, show joint limit tests, and check raw on the same rows. Use the six caps plus G4 and G64 on 159 and the original three caps plus G4 and G64 on 24 books. Intervals condition on the observed streams.

Repeat only the d1024 CPU audit with a digest of each matching corpus hash plus document ID for a leave-one-out check. The earlier control hit refers to one evaluation **example**, with an unknown number of matches. No raw text or identifiers in the report. The synthetic pool, audit and temporal-mean checks passed 44 tests.

### 2026-12-24 07:39 UTC - Test the extension clock on the 159 documents

For the 262K direct trajectory score raw 65dir and every durable 262x16dir save on crossbooks262 and project262. Use the six-condition native evaluation of the 05:02 panel. Keep the native rows for d2048 even when there are conditional predictions in separate fields. Preserve the direct comparison on 24 books separately.

| Width | Saves from the direct 65K handoff | Last of three early saves |
| --- | --- | --- |
| d768 | 1, 2, 4, 8, 16, 32, 64, 95 | Donor only |
| d1024 | 2, 4, 8, 16, 32, 64, 128, 254 | 16 |
| d1536 | 4, 8, 16, 32, 64, 128, 256, 512, 754 | 32 or 128 |
| d2048 | 8, 16, 32, 64, 128, 256, 512, 1024, 1833 | 32 or 128 |

Use only smaller donors. Predict from the 65K parent alone by transferring mean change at equal fraction of the 262K budget. Compare to equal accumulated learning rate, nearest width at equal fraction and no change. Then transfer the increment after three consecutive geometric saves ending at the step in the table. The primary three-point forecast averages the fraction forecast and a local linear fit in inverse square root of step. No extrapolation of donor curves. Equal integrated MuonH LR has three, two, one and zero donors at d2048 256/512/1024/1833. For d2048 the primary tests begin at 64. Smaller widths count as replays because some results are known.

Report error in G64 and worst error across 4K/16K/64K/full/G64. For a shorter run vs 1833 require short and full loss increases and G64 reduction each ≤.0005 BPB. Require both sources to pass, also show the equal-weight aggregate separately. Charge all saves used to select a stop. Report measured costs from launch through durable endpoint including both starts at d2048 after 128. Recheck the chosen stop on the separate 192 documents.

### 2026-12-24 07:48 UTC - The gain repeats, the source-specific short limit does not

Use [the paired test](https://github.com/marin-community/marin-logbooks/blob/fc27f0a2ee6ea3853b63ea768810de1dd81c4c17/logbooks/169-mochiko-context/notebook.md#2026-12-24-0717-utc---quantify-the-uncertainty-in-passing-all-short-and-long-checks) at d2048 on 96 books and 63 projects. For the mean of 16/32/64/128 vs 65ih, full falls .002081 [.001469,.002742], G64 rises .001559 [.001018,.002111] from .015305 to .016865 vs Qwen .026635. Fraction of gap closed 13.76% [8.56%,21.40%]. Compare 14.86% on 192. Mochiko still scores lower absolute full BPB (.472140 vs .543894). The 16K cost is .000627 on books and −.000007 on code. 30.9% of paired draws pass the limits on both sources, 77.0% on their equal-weight mean. The 62% interpolation instead passes both at the point and on 73.5% of draws on 159 but failed on code on 192. No consistent winner.

**Matched training at d1536.** At 64 the matched mean comparison on 159 changes 4K/16K/64K/full/G64 +.001566/+.001838/+.001240/−.003376/+.004616. The [scaled forecast](https://github.com/marin-community/marin-logbooks/blob/c3556fcd5ff0c7af199d607524eda57cb25645ad/logbooks/169-mochiko-context/notebook.md#2026-12-24-0627-utc---compare-matched-compute-forecasts-to-the-d1024-result) has maximum error .001256 vs .001924 unadjusted, .003171 copying donors and .001501 for a constant adjustment. All predicted excessive short cost. At 128, transferring the scaled 64 correction within size gives +.001470/+.001794/+.001480/−.002868/+.004347. SHA-256 `70deec58e5d6f99e7db49038638b91edef8375dbbe08fd587245d9882c9db5f9`. The 64 split forecast averages full and matched against matched, giving +.000783/+.000919/+.000620/−.001688/+.002308, or +.001108/+.001121/−.003249/+.004370 omitting 16K on the 24 books. The d768 aligned split missed the 16K limit on 159 (+.000651).

**Overlap.** The audit rerun reproduced all counts exactly. The d1024 control matched a target span in project262, one of 63 examples. Add `--exclude-overlap 4effe6e318e38e99a0b887fa3b4e2bc4778ab41f23f64038cb39e5c03259d2a1` for sensitivity checks in `pool_effect` and `horizon_262` across every width after matching complete panels. The digest is SHA-256 of the concatenated corpus digest and example ID. Keep the complete panel as primary. The archived command for the [clock test](https://github.com/marin-community/marin-logbooks/blob/c3556fcd5ff0c7af199d607524eda57cb25645ad/logbooks/169-mochiko-context/notebook.md#2026-12-24-0739-utc---test-the-extension-clock-on-the-159-documents) is `horizon_262 --root scratch/scores --corpus-dir /tmp --recipient d2048 --origin 0` and similarly 32 or 128. Use `--verify` with the targets only after locking each origin. Seventeen synthetic tests passed. A token acquisition timeout prevented the d1024 crossbooks 128 launcher reaching Iris. Checked both 128 and 254 for absence in the scheduler and store, retained the local failed client log, then submitted both once.

### 2026-12-24 07:50 UTC - D2048 sampling saves time on only one panel in hindsight

At 2,048 updates in the direct 65K phase the 8× arm has lower 4K loss. At full length neither panel resolves a difference. The [frozen 16× choice](https://github.com/marin-community/marin-logbooks/blob/c1b6dd6be984370c29809334f893bb6d35a8b997/logbooks/169-mochiko-context/notebook.md#2026-12-24-0713-utc---a-four-save-average-clears-the-point-limits-on-the-192-documents) cost the same number of tokens. Against the 8× endpoint it failed on 79 and passed on 238. No shorter 16× checkpoint passes both. Training duration and quality transfer very differently.

| 8× minus 16×, BPB | Predicted 4K | Actual 4K | Predicted full | Actual full | Predicted G4 | Actual G4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 79 | −.000195 | −.001340 | +.000087 | −.000073 | −.000283 | −.001267 |
| 238 | −.000114 | −.000366 | +.000471 | +.000086 | −.000584 | −.000452 |

The larger 16× gain on 79 comes from worse 4K performance. The 8× full minus 16× interval on 238 is [−.000484,+.000663]. Reproduce with `odds_savings --verify-arm 8`. The 16× step-1536 speed ratio would be 1.325× predicted vs 1.319× measured (111.6 vs 147.2 minutes). The measured pass fractions are 0.1% on 79 and 88.3% on 238. At 1850 the ratios are 1.105× and 1.100× with 0% and 56.1% passing. The same-length ratio is .996× with 5.6% and 67.5% passing. Re-evaluate 16× at 1536/1850/2048 vs 8× and 4× endpoints on the remaining 192 panel, using the same native conditions as on the 238. Only 2048 was chosen prospectively. For 32× at d2048 the fractional forecast chooses 16× at 512 on both panels and 32× on 79, 16× on 238 at 1024. SHA-256 `7b07577f36e8040fe2e0446546b1e52e472050776de00aba19fa194d8518de59`.

**Cost of a delayed switch.** At d1024, the aligned half split on 159 documents costs +.000593 at 4K, so the 16.4% elapsed saving on the matched control fails the held-out quality test. Full changes −.000203 and G64 +.000537. Maximum midpoint error .000456. At d768 half the full minus cut change added to the matched mean improves G64 .001218 and full .001287 on average vs matched. It passes 86.8% of draws on the equal-source summary. Check each source before promotion.

Use `stop_262 --origin 128` on the [direct 262K test](https://github.com/marin-community/marin-logbooks/blob/c3556fcd5ff0c7af199d607524eda57cb25645ad/logbooks/169-mochiko-context/notebook.md#2026-12-24-0739-utc---test-the-extension-clock-on-the-159-documents), with `--origin 32` for sensitivity. Only after freezing add `--verify` and then `--verify --fresh` for the selected stops on 192. Both books and code must pass separately on the primary test. Include `--exclude-overlap` for the cross-panel sensitivity. The 11 synthetic checks passed.

### 2026-12-24 07:56 UTC - Real MRCR confirms the benefit of averaging on the staged path

Run `mrcr_effect --corpus /tmp/m169-repl262-v1.jsonl.gz --reference` with `cg169-repl262-{label}-a.jsonl` in order d2048-65ih, d2048-262x16ih-u128, q2b, d2048-262x16ih-u128-all62, d2048-262x16ihmean-u128. This uses 108 real OpenAI MRCR conversations, teacher forcing the answer body with the nonce supplied. All arms see the same 207,847 target bytes. Each PPL is per token under that model's tokenizer. Use BPB across tokenizers.

| 262K | 4K PPL | Full PPL | Full BPB | Δ full BPB vs parent |
| --- | ---: | ---: | ---: | ---: |
| Staged D2048 65K parent | 4.00209 | 1.04348 | .012734 | 0 |
| 128 raw | 4.02856 | 1.04038 | .011845 | −.000888 |
| 62% interpolation | 4.00566 | 1.04026 | .011811 | −.000923 |
| Mean of four | 3.99998 | 1.03947 | .011583 | −.001150 |
| Qwen3.5-2B-Base | 5.07737 | 1.09880 | .028671 | +.015938 |

The 95% paired interval for the mean vs parent on full is [−.001455,−.000850]. This is conditional answer likelihood, separate from exact generation. Qwen has higher BPB under both caps here, but also a bigger gap. A gain alone can reward a weak short view. Keep absolute losses alongside the gap.

**Transfer at half strength.** On 159 the d1024 average of the matched 65K path plus half the full minus cut change shifts 4K/16K/64K/full/G64 by +.000116/+.000231/−.000261/−.001107/+.000846. Book and code separately meet the point limits, including 16K (+.000282 and +.000179). Full interval [−.001360,−.000869], gain [+.000582,+.001129]. At d768 the same setting fails on books at 16K (+.000707). At d1536 test the registered 1 and .5 strengths. This comparison uses three training paths.

Run `odds_replication --reference 8` and later 4 with the native 4K/16K/full loss rows on 192 documents. Report the original three limits and a fourth requiring the same 16K limit. The implementation passed 13 synthetic tests.

**Direct replay.** With the early d1024 saves 4/8/16 on 159, the blended fourth-point forecast missed G64 by −.000316 and had worst error .000894 at step 32. At the 254 endpoint, predicted full/G64 .593496/.018625 vs .593599/.018961. Maximum error .000831 vs .001317 holding. Dropping the project with the anchor hit gives .000841 vs .001374. The d1536 equal-fraction projection from its parent only is .529558/.013796 at 754, SHA-256 `79e91fbb4c73ef7a4fec95a97661e1137021788a4e36bc35cf07b5578ac7b48e`. The launch index through 07:57 UTC accounts for 2,523 jobs, 101 snapshots and 34 panels.

### 2026-12-24 08:08 UTC - Can the weight change preserve 65K gains on different documents?

The three-path treatment uses the matched 65K mean plus half the difference of 262K means with and without access across 65K boundaries. At d1536 the half-strength forecast against the 65K mean was −.001799 on full and +.001721 on G64. Observed −.002826 [−.003490,−.002219] and +.002840 [+.002266,+.003477] on 159. On books the 4K/16K/64K costs were −.000005/+.000345/−.000089. On code they were +.000168/+.000356/+.000118. At full strength the 16K cost was +.000826 on books and +.000680 on code. Against the full 262K mean, half strength trades .001776 of G64 and .000550 of full loss for a .001488 reduction in 16K loss.

Repeat half strength at d1536 on the other 192 documents, using `contrast_effect --matched --anchor cut --strength .5 --target 64 --panel fresh --recipient d1536`. Against the matched 65K mean require full and G64 intervals excluding zero in the favorable direction on the equal-source mean and check the 4K/16K/64K limits separately on books and code. Charge all three paths. For a single path compare reversing the order of the half split. Start at 262K, then resume at 65K on the same 65K stream that the forward split used first. Preserve optimizer count and native schedules. Quantify rate differences due to reordering. Predict the measured forward contrast and compare to no effect and midpoint. Keep aligned and late means separate.

**D1024 data.** At fixed long odds, filtering for longer documents improves neither raw nor mean full loss on 159. The 64 mean costs .000287 and increases G64 .000057. Removing the one overlapping code example gives +.000271 and +.000068. On 24 books the changes are +.000676 and +.000562. For d1536 the exposure-scaled 159 prediction is +.000509 full and +.000100 G64, SHA-256 `da33d71fb16d4cbadb76fb50d18e3c6ba3be7d82844c0fdf55d7a91e0f1cf51e`. On 24 it is +.001197 and +.000995.

**D2048 65K sampling on 192.** At 2048 the 16× minus 8× changes are −.000104/−.000337/−.000664/+.000560 on 4K/16K/full/G4. Full and G4 intervals exclude zero. At 1536 the equal-source summary passes the three original limits, but 16K costs .000526 and code misses even 4K (+.000643). At 1850 it fails the original rule. There is no consistent saving.

**Long trajectory.** Forecast the effect of averaging the last four saves of each direct 262K run on 159. At d768 use 16/32/64/95. For d1024, d1536 and d2048 use the full-budget windows in `mean_262`. Predict the average of raw losses minus final raw loss plus the nearest smaller donor's weight-mean residual. The d1536 754 raw G64 on 24 books reached .011303 vs predicted .000246 from the parent only and .008650 with 4, 8, 16. The transfer prediction for averaging at 754 costs .003206 full and loses .002125 G64 (SHA-256 `23bbc370488478057cd412c429640255686e38cceaf8fc0ea97a0efcfeecb07d`). The direct-long D2048 endpoint forecast from the parent alone is .728314 full and .014363 G64. The staged prediction from 32/64/128 is .730920 and .013802. Forecast digests `52cb5fdaaa03ad889452548a0cdf19d607e013093643a2769f2bd1d345115e07` and `2d72ee3840b787afd9f54f18e8280acf4e6ab3c442e8e4725cf9a6d2a5182c7e`.

### 2026-12-24 08:12 UTC - Forecast the 128 split at d1536 before training

With the matched 65K control on 159, at 128 the direct 262K mean changes 4K/16K/64K/full/G64 by +.001868/+.002452/+.001795/−.003296/+.005091. The scaled within-size forecast had max error .000744. Repeating the exact 64 effect would have done better (.000613). Without local calibration the error was .001409. All three methods overstep the 16K limit.

For the next single-path check, continue the matched 65K save at 164 updates for 64 more at 262K. The midpoint forecast vs the matched 65K mean on 159 is +.000934/+.001226/+.000898/−.001648/+.002546. The raw forecast vs raw is +.001244/+.001440/+.001017/−.001944/+.002961. On 24 books predict +.001043/+.000872/−.003350/+.004222 for the mean, omitting 16K. SHA-256 for `split_effect --recipient d1536 --target 128 --aligned` is `e5a38df4bb48fb641de136fa9a9d86a405f4e22fc8bda015b2a3f39aca2bf0dc` on cross and `bd94d139c8a1f4c6ab436300b06198663a7bf4bbbbd5304f322b5b483a322bc6` on b262. The delayed averages have the same predictions, with hashes `da020c0e5c56ce8a42fe698b393e51e874ac52a5bd4b99d1d273ebbb236558c0` and `12cc7ddd5e9520f618f9353caba06e88467f59f78e39f42b6a5b92f21611115a`.

The d1536 direct 159-document trajectory is a replay at 32 and 128. Inputs are restricted to earlier checkpoints, but intermediate outcomes were available. Forecasts `74a65e6c1bb7fbe6470334d5a1cef9aaf898ba9e21afce3a78ab0c4b0b6f045d` and `942dd7cedfd43db9abd530f7bf2ded775dd62990a4f73f0dd57100d0b177428c`. Use d2048 as the prospective test.

### 2026-12-24 08:15 UTC - Does it matter which sequence length comes last?

Reverse the first 64-unit pilot by continuing from the direct 262K checkpoint at 32, with the 65K mixture offset translated to match the draws of the forward run. The two orders have equal tokens, optimizer updates and analytic FLOPs. Their native schedules have slightly different decay lengths. The cumulative LR differences for d768/1024/1536/2048 are −.01214%, −.00447%, −.00149% and −.00060%. The last 65K leg takes 83/85/82/76 updates. Use the commands in `train` with `--from-direct-262k 32` and four checkpoint offsets from `split_plan.reverse_offsets`. The standard 262K evaluation uses the same attention settings for both.

Before either reverse launch, run `split_effect --root scratch/scores --panel cross --recipient d768 --target 64 --reverse --aligned`, similarly for d1024, and separately with `--mean` and panel b262. The aligned forecast copies the measured forward effect on 4K/16K/64K/full/G64 vs matched 65K. For d768 that is +.000447/+.000651/+.000320/−.000486/+.000806. For d1024 it is +.000593/+.000390/+.000333/−.000203/+.000537. Digests `b731856d2eca48ba977ad9f3841cecb2dc50f494d318cf0216334ea7c34dad06` and `7d162d9b6af82d362364e1ef8022b8738c70c7d4ca90bfb2e3a3a0129d71e2bd`. Use paired differences, then repeat the forecast at d1536. Late averages mix order with the choice of which leg to average.

`mean_horizon --recipient d768` gives the donor-free endpoint estimate on 159 (+.000768 full, −.000287 G64 vs last), digest `ebc76747f5932d8f1d0f0532e61701b71fbdd571343932208f16037bbad69b8c`. The average is already running. Add `--verify` for outcomes and repeat with the excluded project. Transfer the observed residual to d1024, then d1536, then d2048 before evaluation at each width. This tests predictability of averaging conditional on four raw saves, separate from predicting their trajectory. Focused checks passed for training (17), order and averaging (68), and this forecast (29).

### 2026-12-24 08:18 UTC - How much of the endpoint prediction comes from the smaller model?

The d768 arithmetic mean of raw losses minus last predicted a full loss increase of .000768. Averaging weights reduced full loss by .002511. G64 dropped .000497 as the 64K loss fell .003009. Versus its 65K parent the averaged model improves both full and G64 by .004897 and .002084, passing all improvement checks on both sources in 99.4% of paired draws.

Use [the frozen rule](https://github.com/marin-community/marin-logbooks/blob/6463bc8a3bf9269913cc80398ae792f1b8818858/logbooks/169-mochiko-context/mean_horizon.py) at d1024. Estimate the change from averaging the last four checkpoints against the final raw save, conditional on those raw scores. On 159 the projection is −.003397/−.003384/−.003344/−.002667/−.000677 for 4K/16K/64K/full/G64. SHA-256 `684e9e22d1663f5fa3d214497993e96f492a363e32985c19fa0c0fbea3ad1a76`. Without the matching project the forecast is −.002656 full and −.000711 G64. Keep both the zero and entire donor change baselines.

### 2026-12-24 08:22 UTC - Forecast the D2048 direct trajectory on 159 documents

Run [horizon_262](https://github.com/marin-community/marin-logbooks/blob/2100edf07bb9643c53511cf15413a77a7e00f0b3/logbooks/169-mochiko-context/horizon_262.py) at d2048 with origin 0 and no verification. SHA-256 `0ecd5fc05ad302372bc953b848ed1238f8fa118fa240683a1a322c875873bf21` or `ee4ae929bbcab9ee694e56a65bd1accd289ed12a46076c2f2d554423ca70551f` without the project. At 64/128/256/512/1024/1833 the equal-fraction projections for G64 are .018329/.018669/.019102/.019429/.019723/.020015 and full .471506/.471328/.471048/.470196/.470339/.469391. Also test an explicit linear extrapolation of the three donor changes against log hidden width at each matched fraction. Retain a forecast of absolute level using no recipient input and the fixed-step projections where supported. Never extrapolate donor time.

On d1536 at 754 the initial [fraction forecast](https://github.com/marin-community/marin-logbooks/blob/c734ac6b0efb18818f6242930c0a7d1546221432/logbooks/169-mochiko-context/notebook.md#2026-12-24-0756-utc---real-mrcr-confirms-the-benefit-of-averaging-on-the-staged-path) from just the parent undershot G64 by .004509. The 32/64/128 replay did better. Errors for full and G64 are +.001338 [+.000120,+.002570] and −.000319 [−.001031,+.000353]. The donor increment alone has a smaller worst error (.001002 vs .001338). The full-horizon miss is material for stopping. The tolerance is .0005 per quantity.

| d1536 on 159 | G64 predicted | Measured | Worst error over five measures | Holding |
| --- | ---: | ---: | ---: | ---: |
| 8/16/32 → 64 | .016020 | .016749 | .000728 | .000764 |
| 32/64/128 → 256 | .017577 | .017763 | .000258 | .000796 |
| 32/64/128 → 754 | .017987 | .018305 | .001338 | .002172 |

On the separate 24 books, averaging at 754 increased full by .003261 (forecast +.003206) and reduced G64 by .000535 (forecast −.002125). The full change has interval [−.001638,+.009925]. The worst error was .001645. The extra 754 checkpoint does not guarantee a benefit from averaging.

### 2026-12-24 08:24 UTC - Keep the fourth-width test separate from the fourth checkpoint

Use `uv run --no-sync python -m logbooks.169-mochiko-context.fourth_width` and repeat with `--absolute-only`. The first has access to d2048's 65K parent. The second predicts the absolute level with no d2048 input. Repeat both with the 07:48 overlap exclusion. The primary fit at 64 through 1833 projects the change on log hidden width from the three smaller models at matched fractions of the nominal budget. The equal-step fit has all three donors only through 64. Report donor support and keep all primary widths. The 11 synthetic tests passed.

**D1536 change of order on 24.** The aligned 65K then 262K split at 64 changes 4K/64K/full/G64 by +.000971/+.000841/−.002216/+.003057 vs continuing at 65K for matched compute. The aligned prediction missed by at most .001313. The late mean also misses the 4K limit (+.003600) while gaining .008310. Use those measurements to predict the reverse order. SHA-256 `ebdc4899c98562d6c170f9e3bdd5198308939b17d87d83c857e153f99933229a` aligned and `0e34b05c744ccdb70c9d21152a83c82406797b6469aeb7d483becf427ea699f5` late.

### 2026-12-24 08:33 UTC - Scale learning by parameter group and test a real fourth width

**Single run learning-rate test.** The 262K batch has 16 sequences, versus 64 in a 65K batch with equal tokens. Test halving optimizer rates as a heuristic for the change in sequence count. Sequences within a batch are not independent evidence for that heuristic. The second variant keeps the original rate for global Q, K, V and output projections. The administrative router bias update continues as in the baseline.

Start at d1024 with `train --version 2026.12.23 --size d1024 --phase 262k --updates 64 --at-update 8 --at-update 16 --at-update 32 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --lr-multiplier .5 --run`, then add `--global-attention-lr-multiplier 2`. The registered endpoints end in ad5ba633 and c5c0bdba. At d1536 they end in fd0acccd and 60957ee1. At d2048 on GB200, c7b45b78 and d18e8062. Measure four-save means, check raw separately, compare to unmodified 262K and to matched 65K. Use 159, 24 books as diagnostic, 192 as follow-up. Project the change vs unmodified from smaller widths scaled by the ratio of the average absolute short effect of averaging on the unmodified 262K run. Keep copying the unscaled change and zero change as controls. Require lower full loss, higher G64 and short costs ≤.0005 on books and code separately.

**D2048 forecasts locked.** [Fourth width](https://github.com/marin-community/marin-logbooks/blob/88b7d8e39f2c65c8412ecee185998af99b7409e8/logbooks/169-mochiko-context/fourth_width.py) forecast hashes are `8153945033ff188d56978b3c7f67b48887afdd86bece4e000beb316c3d31e079` with the 65K parent and `4018a9a34443aa93013f9e171fdcbe2e5376ec18528f6b66d75e14bc5fc5eec3` for the no-parent control. Each donor contributes weight −.5481, .2275 and 1.3206 respectively to the regression prediction. The last model dominates and has unusually high initial harm. These are widely separated hypotheses.

| D2048 | Full at 64 | G64 at 64 | Full at 1833 | G64 at 1833 |
| --- | ---: | ---: | ---: | ---: |
| Hold parent | .473216 | .015782 | .473216 | .015782 |
| Mean change | .471506 | .018329 | .469391 | .020015 |
| Nearest change | .469551 | .020616 | .466390 | .023021 |
| Log width, change | .468427 | .021740 | .464994 | .024583 |
| Log width, absolute | .462905 | .015089 | .459472 | .017932 |

The most optimistic change at 1833 includes a .002154 cost at 4K, .001404 at 16K and .000579 at 64K. Qwen's G64 on 159 was .026635. Even a large predicted increase does not imply that short prompts retain their quality.

**Timing.** At d1536 budget 64, the direct 262K, matched 65K and forward split paths took 1098.79/1279.62/1390.07 seconds and 9.21/10.89/11.38 allocated H100-hours. At d768 the reverse order used 1.082 times the forward elapsed and 1.118 times its allocation. On 24 books the aligned reverse minus matched changed full −.001497 and G64 +.000788 with no short cost. Repeat on 159.

**Replication of the weight transfer.** On 192 at d1536 the [half-strength rule](https://github.com/marin-community/marin-logbooks/blob/9168e04941559ce3db826154c1748273aa596cb3/logbooks/169-mochiko-context/notebook.md#2026-12-24-0808-utc---can-the-weight-change-preserve-65k-gains-on-different-documents) improves G64 over the matched 65K mean by .002243 [.001780,.002704] and reduces full .002492 [.002040,.002944]. Books cost .000083/.000237/−.000247 and code .000115/.000250/−.000251 at 4K/16K/64K. All pass. Against the full 262K mean the full change is −.000033 [−.000544,+.000477]. 16K improves .000981 but G64 drops .000727. This is a single inference path and three training paths. Charge the full cost.

**Averaging.** At d1024 the forecast of weight minus raw loss on 159 had maximum error .000577 vs .000684 for copying d768 and .003148 for averaging raw losses. The observed full change was −.002402 and G64 −.000416. At d1536 predict −.002849/−.002632/−.002352/−.001943/−.000409. SHA-256 `3782eba5dc6b23a0c3a7eb3c0ff86e3fac7f6355ca91058bb9ad9fc70f20c531`. The 49 tests for identifying mean windows and the donor forecast passed with zero scoped type errors.

### 2026-12-24 08:41 UTC - The order result changes between 24 books and 159 documents

On d768 the aligned reverse order looked better on 24 books. On 159 the result against the matched control is +.001688/+.002030/+.001318/−.000294/+.001611 on 4K/16K/64K/full/G64. The aligned forward order had smaller short costs, including +.000651 at 16K. The late average in reverse costs .001022 at 16K and .000060 full. Even after matching training rows, averaging in the last phase changes the comparison. The aligned forward forecast for the reverse had maximum error .001450 across all measured losses and gains, versus .000805 from the midpoint.

For d1536 on 159, the forward aligned switch at 64 costs .000422/.000754/.000479, reduces full by .001104 and raises G64 by .001583. The later average reduces full .003136 but costs .001508 at 16K. Freeze the d1536 reverse forecasts from these values before starting the reverse run. SHA-256 `ba8237882344851c4ab6ac1c653f01459d1bf447fd16105c5a3158f7ed0c07f4` and `56ea4e75fda2dfc16c24f009e537885eaf181891a125ad8a6947693d46be4f3b`.

**Timing and testing.** At d1024 the two orders use the same updates. Wall from first task start through final publication, counting both startups, is 1546.34 seconds forward and 1590.42 reverse. Against matched 65K this would save 16.45% and 14.07% of elapsed time. Allocation increases .46% and 10.00% respectively. Separate the costs of occupying more GPUs and reaching a validated quality level sooner. For d1536 at 128 the forward order takes 1.011× the matched elapsed time and .972× its allocation.

Run `rate_effect --recipient d1024 --panel cross --verify` on the [08:33 pilots](https://github.com/marin-community/marin-logbooks/blob/7bf7bc303eb97b0673b6b338ee554abd75d4e5e6/logbooks/169-mochiko-context/notebook.md#2026-12-24-0833-utc---scale-learning-by-parameter-group-and-test-a-real-fourth-width), then `--recipient d1536` without verification before measuring changed rates. Also run on b262. Scoped tests passed, 11 for the rate effect and 3 directly in the fourth-width module. Use 3 when counting tests in the fourth-width file itself, correcting the earlier count of 11. The full logbook suite before these additions passed 782 with one skip. The launch index through 08:41 covers 2,605 attempts, 103 snapshots and 34 panels with no missing references.

### 2026-12-24 08:46 UTC - Test the three-run change on real answer perplexity

Score all 108 conversations in [the 262K OpenAI MRCR replication](https://github.com/marin-community/marin-logbooks/blob/6ae637cc51aec69e55e6c6e7b5b618080c81fdd5/logbooks/169-mochiko-context/notebook.md#2026-12-24-0756-utc---real-mrcr-confirms-the-benefit-of-averaging-on-the-staged-path) on d1536. Keep all five prompt conditions and the answer body after the supplied nonce. As in the last replication, this is gold answer likelihood. First measure the averaged 65K model matched to 64 updates of 262K as reference. The others are the direct 65K parent, 262K cut mean, ordinary full mean, half-strength transfer and Qwen3.5-2B-Base. Use the same native scoring flags and checkpoints as for the 159 documents. Run `mrcr_effect --corpus /tmp/m169-repl262-v1.jsonl.gz --reference` with these score files in order. Assess full BPB and per-token PPL separately, verify the same 207,847 target bytes and report paired full differences. Then test transfer of the within-model full BPB differences to d2048 using d1536 as a forecast.

**Longer source documents.** On d1536 at 64 updates the mean change on 159 is −.000182/−.000082/+.000089/−.000431/+.000520 at 4K/16K/64K/full/G64 vs the ordinary 262K mean. The interval on full is [−.000905,+.000021] and on gain [+.000123,+.000911]. Excluding the matching project, full/G64 change by −.000449/+.000530. The forecast was +.000509/+.000100. The sign of the full effect changed between widths, so repeat on 192 with the same d1536 saves before trusting it. Keep the d2048 projection of +.000054 full and +.000431 G64 from both donors on 159, SHA-256 `7c6bded5312f1e6464c73975ced35c2de10bb7821919a3cc66969a47fe69fced`. At 24 books the predicted effect is −.000305/+.000862. Treat this data change as an incremental effect at the same compute. A separate comparison is still needed against using the budget at 65K.

### 2026-12-24 08:55 UTC - Separate better use of long history from distraction

At 262K exchange distant text between documents of the same source, holding recent 64K text, continuation and total token length fixed within each model. Keep the existing stable pairs and final rotation of three. Build a separate exchange for each tokenizer using `prefix_swap build --corpus /tmp/m169-crossbooks262-v1.jsonl.gz --sources book --recent 64k --tokenizer marin --out /tmp/m169-crossbooks262-s64-marin.jsonl.gz`, then repeat for qwen and for project262 with code. Compare d2048's 65K parent with Qwen3.5-2B-Base. Within d1536, compare half-strength transfer with the matched 65K mean and the full 262K mean with the cut mean. Repeat on d2048 as checkpoints arrive.

Score just the swapped prompt, then run `exchange_gap --recent 64k` with both domains. Use `--native-pair` within a width. Report the changed benefit (swapped minus full) and distractor cost (swapped minus 64K) separately. Their difference is G64. Examine how much each contributes to the gain difference. The swap can change topic or leave additional shared text at a token boundary. Report how many pairs meet a stricter ≤4096-byte limit on that additional shared text and resample exchange blocks. The 33 exchange tests passed and scoped Pyrefly reported zero errors.

**Empirical averaging check.** On 159 documents at d1536 update 754 the four-save average minus the final save gives −.002040/−.001819/−.001354/−.001121/−.000232 at 4K/16K/64K/full/G64. The smaller-width prediction overestimated every loss reduction. Maximum error .000999 beats zero change (.002040) and averaging losses (.001464), but exceeds the .0005 decision scale. The change vs parent is −.000429/−.000406/−.000941/−.007948/+.007007 with 89% of paired draws passing both domains. This comparison measures improvement over the starting model. Continuing 65K at the same FLOPs is a different control.

**Reverse order at d1024.** On 159 the aligned average gives +.000819/+.001150/+.000510/−.000755/+.001265 vs the matched 65K average. The late mean costs .000907 at 16K and changes full by −.000043. Both miss the limit on short loss. The simple midpoint forecast again beat copying the forward order on the two means.

### 2026-12-24 08:57 UTC - Fit the slope per doubling separately from the short losses

The existing three small models end at similar raw G64 despite different parents. Evaluate a constrained law. For each smaller width, regress raw G64 on log2 updates using every save from 8 through its final checkpoint. Average the slopes with equal weight by width. At the recipient take the arithmetic mean of its three equally spaced log-time observations. Hold 4K, 16K and 64K losses at that mean, extend G64 with the common slope from the middle save and derive full loss by subtraction. This preserves the identity even on bootstrap draws.

Use `uv run --no-sync python -m logbooks.169-mochiko-context.doubling_262 --recipient d2048 --origin 32` before scoring 64. Repeat at 128 before 256. Add `--verify 64 128` at the first check and confirm identical forecasts. Repeat both omitting the one project. Predeclare the maximum absolute error over all five measures, gain error alone and the same comparisons vs holding the last save. Other controls are holding the mean, extending every slope, fitting a local line, the matched fraction change and the existing blend. This rule was motivated by inspecting the d768–1536 curves, so d1024 and d1536 are retrospective checks. D2048 on the direct path has yet to run. Seven synthetic tests passed.

### 2026-12-24 09:07 UTC - A single D1536 trajectory passes on 159 at 128

The [aligned switch](https://github.com/marin-community/marin-logbooks/blob/33ce2c88707e67d5315b8ea317f3b123fb075299/logbooks/169-mochiko-context/notebook.md#2026-12-24-0812-utc---forecast-the-128-split-at-d1536-before-training) took 164 updates at 65K, then 64 at 262K. Average steps 92472/92513/92595/92659. Compare to the corresponding average from 327 updates at 65K. The FLOP ratio is 1.00191, measured elapsed 1.01070 and allocated GPU-hours .97245. The split required two launches. There is no elapsed speedup.

| Effect vs 65K mean | 4K | 16K | 64K | Full | G64 | Joint pass fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Midpoint forecast | +.000934 | +.001226 | +.000898 | −.001648 | +.002546 | 0% |
| Measured books | +.000247 | +.000427 | +.000149 | −.002423 | +.002572 | 60.9% |
| Measured code | +.000208 | +.000390 | +.000102 | −.001379 | +.001481 | 76.3% |
| Equal weights | +.000228 | +.000408 | +.000125 | −.001901 | +.002027 | 76.0% |

The equal-source full interval is [−.002411,−.001455], and G64 [+.001584,+.002481]. That last pass fraction applies to the average only. The 262K-only mean does better on full by .001395 but costs .002043 more at 16K than this split. Averaging only after the switch gains .004945 over the 65K control and costs .001604 at 16K. Repeat on 192 using `split_effect --recipient d1536 --target 128 --panel fresh --aligned`. Check the same point limits for each source.

**Learning rate.** At d1024 all three 64-update means improve over their starting checkpoint. Against the stronger compute-matched 65K mean the regular rate changes 16K/full/G64 by +.001693/−.000744/+.001601. Half rate gives +.001370/−.000598/+.001427. Halving except for global attention gives +.001367/−.000564/+.001294. Neither meets the short limit. The d1536 projections vs regular training on 159 predict full/G64 +.000110/−.000166 and +.000148/−.000274 respectively, SHA-256 `5cfb791ebf6f86373aa1c018b8629e9472110a620b3b635302a73fcf268a3bc0`. On 24 the digest is `5cb034c2f3f9fad23603fd179be0600ec73930d1b4c8a20cc940e8a238b679aa`.

**Slope check.** D768 and d1024 each gain about .00030 per doubling from update 8. At d1024 the d768 slope predicts final G64 from 4/8/16 to within .000205. D1536 G64 at 754 was .018305. The prediction from 8/16/32 is .017545 and the one from 32/64/128 is .017694. Worst errors across five measures are .001490 and .001721, compared with .003224 and .002172 holding the latest point. The earlier blend at 128 had smaller errors. Retain both for the d2048 test.

**Exchange inputs.** [Generation protocol](https://github.com/marin-community/marin-logbooks/blob/cd759a1aea1b76115cfa428dab9cc5159b6e88b2/logbooks/169-mochiko-context/notebook.md#2026-12-24-0855-utc---separate-better-use-of-long-history-from-distraction). Each file passed a read-back check. Token counts differ by tokenizer on this common text. Beyond the protected suffix, Qwen retained up to 24 extra tokens on books and 80 on code. Marin retained up to 8,634 and 48,431. Run a separate pairing based on native distance for sensitivity.

| Panel | Tokenizer | Object | JSONL SHA-256 | Gzip SHA-256 |
| --- | --- | --- | --- | --- |
| 63 code | marin | `s3://marin-us-east-02a/marin/experiments/cg169/corpus/project262s64m-6df44d33.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Fproject262s64m-6df44d33.jsonl.gz)) | `6df44d337116b37d6ced94907d0d91305e7fcce852df4e4196a19e3be258e1a2` | `e81a7657a3218b76caae5eee0354f2de85b957ba267ad8dbb08f8352fd08e18d` |
| 63 code | qwen | `s3://marin-us-east-02a/marin/experiments/cg169/corpus/project262s64q-57dda138.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Fproject262s64q-57dda138.jsonl.gz)) | `57dda138c4415d2e62f36f84393bb77aba068c73d0b5928e877d3f49e204b9bc` | `677350c1245a34721ca06451b7bafcb9e208a0710d99c4cfa321a60780218bcb` |
| 96 books | marin | `s3://marin-us-east-02a/marin/experiments/cg169/corpus/crossbooks262s64m-4545c333.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Fcrossbooks262s64m-4545c333.jsonl.gz)) | `4545c3334d508f27596c3ebfa548abd455f9a748a5c85efc040e0b612675f95d` | `f4a03801510b83a40f602acde959ee5b52bbdbbb67e46b04c3d83acdd63e0059` |
| 96 books | qwen | `s3://marin-us-east-02a/marin/experiments/cg169/corpus/crossbooks262s64q-cb57ca7d.jsonl.gz` ([Filer](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fexperiments%2Fcg169%2Fcorpus%2Fcrossbooks262s64q-cb57ca7d.jsonl.gz)) | `cb57ca7dff5fd4051b84ddd4fddba7aeddccd041a6b67be221a09fc6eafb67b0` | `a4489de09194ccbe9c342bff343715fb35a26b931611e5bb2f5bf17227722c01` |

### 2026-12-24 09:12 UTC - Price the staged extension and replicate the data change

On staged d2048 the 262K path took 1,952.34 s to the durable 128 marker across launches, 2,006.84 s through wrapper teardown. Allocation was 31.64 GB200-hours to that marker. No worker retries. Forecast cost using 64 to 128 marginal rates of 11.421875 s and .203056 allocated hours per update plus the last leg intercept, 192.852 s and 2.18507 hours to restart. Price 4K to 65K separately at 15,341.224 s and 260.238 allocated hours. Exclude gaps between launches. Input SHA-256 `ea53c03ce8bd26432ca9eeb0045fc121de814f1994645cb0abad157b570a5c93`.

| Staged stop | Projected 262K seconds | Allocated GB200-hours | Predicted elapsed ratio | Ratio from 4K |
| --- | ---: | ---: | ---: | ---: |
| 256 | 3,662 | 60.17 | 5.919× | 1.948× |
| 512 | 6,586 | 112.15 | 3.291× | 1.688× |
| 1024 | 12,434 | 216.12 | 1.743× | 1.333× |
| 1833 | 21,674 | 380.39 | 1× | 1× |

Quality equivalence is untested. Use a new rate and intercept from the direct pilot through 128 for that separate route.

**Data replication.** On 192 the d1536 mean using longer training documents changes full by +.000069 [−.000359,+.000539] and G64 by +.000182 [−.000164,+.000515]. Code costs .000553 at 4K and .000525 at 64K. The raw changes are −.000842 [−.001504,−.000185] and +.000224 [−.000228,+.000676]. The 159-document mean result does not replicate.

**Length matching.** Repeat the exchange using `--write-pairing /tmp/m169-crossbooks262-pairs64.json` on Marin and `--pairing` with that path on Qwen. Repeat on project262. Pair adjacent token distances on the native tokenizer within each domain, with ties broken by the same seeded document hash. Rotate three at the tightest eligible triple in the odd domain. No target losses enter the pairing. Use the same pairing paths in panel order for analysis. All 36 focused tests passed and scoped Pyrefly was clean.

### 2026-12-24 09:16 UTC - Scale the delayed switch with the model budget

**Decision.** Replace 64 equivalent updates across widths with the same fraction as the [successful d1536 switch](https://github.com/marin-community/marin-logbooks/blob/feb8313bd67494fa3037de9a906a8ee537351a2d/logbooks/169-mochiko-context/notebook.md#2026-12-24-0907-utc---a-single-d1536-trajectory-passes-on-159-at-128). Take 128/754 of each reference 262K schedule, rounded to the nearest even count, giving 16/44/128/312. Compare a 65K continuation at each width with a single path switching to 262K at half of that compute. Round the number of 65K updates at cumulative fractions 1/8, 1/4, 1/2 and 1 to the nearest whole update by the existing analytic FLOP model. The last quarter of each weight average comes from the final save. The other three saves are common to the switch and its control. Keep the direct parents, optimizer, data choices, attention and equal number of tokens per update. This changes the amount spent on each arm. It tests how a recipe behaves at comparable relative budgets, without attributing any quality benefit to a compute saving.

Use d2048 on 159 as the main prospective test. D1536 determined the rule. Treat the smaller widths as calibration. For the change vs matched 65K, predict each cap using the average change over smaller widths with these scaled budgets. Compare copying d1536, extrapolating linearly on log width, averaging the fixed 64-update effects and predicting no change. Compare errors jointly across 4K, 16K, 64K, full and G64. Keep paired document draws for both forecast and measurement. Compare the realized effects of the two policies against their respective controls, then price them separately. Repeat the d2048 comparison on 192. Also check whether the aligned switch at d1536 128 helps MRCR against its matched mean and its ordinary full mean.

**Real MRCR at d1536.** On the [108 conversations](https://github.com/marin-community/marin-logbooks/blob/7fb22e263a042f141c7217c8d34157cef0f562a2/logbooks/169-mochiko-context/notebook.md#2026-12-24-0846-utc---test-the-three-run-change-on-real-answer-perplexity) all six models score 207,847 answer bytes. The predicted d2048 full BPB changes vs matched 65K are the measured d1536 values below.

| Model | Full answer PPL | Full BPB | Change vs matched |
| --- | ---: | ---: | ---: |
| Matched 65K | 1.11769 | .033291 | 0 |
| Direct parent | 1.12081 | .034123 | +.000832 |
| Cut 262K | 1.10979 | .031169 | −.002122 |
| Full 262K | 1.08516 | .024454 | −.008837 |
| Half transfer | 1.09476 | .027087 | −.006204 |
| Qwen3.5-2B-Base | 1.09880 | .028671 | Reference only |

The paired change in full vs cut training is −.006715 [−.008395,−.005130]. This measures the effect of the full training history including any boundary changes in the local layers. Use BPB for cross-tokenizer comparisons. These scores condition on the nonce and teacher force the answer. They do not measure generated exact match.

The launch index through 09:14 covers 2,659 attempts, 105 snapshots and 38 panels with no missing IDs, digests or monitors.

### 2026-12-24 09:25 UTC - The gain repeats but the short limit fails

The [d1536 switch at 128](https://github.com/marin-community/marin-logbooks/blob/e5b53e59b4c9316ebfa0d8b82c4e9bf718b12cc5/logbooks/169-mochiko-context/notebook.md#2026-12-24-0907-utc---a-single-d1536-trajectory-passes-on-159-at-128) gives full −.001353 [−.001745,−.000970] and G64 +.001774 [+.001398,+.002146] relative to the 65K control on 192. Books cost +.000512/+.000601/+.000614 at 4K/16K/64K, code +.000576/+.000555/+.000228. Both miss at least one point limit. The midpoint projection based on both controls missed by at most .000252 on the source average. That projection has already used the same-width pure-arm measurements.

Run `uv run python -m logbooks.169-mochiko-context.fractional_split --size d768` and repeat at each width for full commands, ordered mean windows and the compute ratios below. The [proportional experiment](https://github.com/marin-community/marin-logbooks/blob/e5b53e59b4c9316ebfa0d8b82c4e9bf718b12cc5/logbooks/169-mochiko-context/notebook.md#2026-12-24-0916-utc---scale-the-delayed-switch-with-the-model-budget) reuses both d1536 checkpoints. The smaller controls are underway. Run `switch_transfer --recipient d2048` and repeat with overlap exclusion. Append `--verify scaled fixed` only after the measurements and `--fresh --verify scaled` for the other 192 texts, holding the point forecast constant on that replication.

| Width | Equivalent updates | First 65K saves | Stay or switch endpoint | FLOP ratio | Artifact suffixes |
| --- | ---: | --- | --- | ---: | --- |
| D768 | 16 | 11681, 11686, 11697 | 11718 or 11705 | .99456 | 618769e6, bab1a6fd |
| D1024 | 44 | 31079, 31093, 31122 | 31181 or 31144 | .99438 | 222c09e1, eb6cdc81 |
| D1536 | 128 | 92472, 92513, 92595 | 92758 or 92659 | 1.00191 | 36cfc5ce, 7a60cf02 |
| D2048 | 312 | 224977, 225070, 225256 | 225629 or 225412 | .99900 | f865cc0c, 9774219a |

Eight route tests, three paired transfer tests and 54 focused regression tests passed. A changed manifest for any common save invalidates the comparison.

### 2026-12-24 09:29 UTC - Most of the D1536 gain comes from less distraction

For the [159-document exchange](https://github.com/marin-community/marin-logbooks/blob/d293858f16f90cf3a70b681e51f3ffef9415aced/logbooks/169-mochiko-context/notebook.md#2026-12-24-0855-utc---separate-better-use-of-long-history-from-distraction) decompose the change in G64 into the change in benefit from true text and the reduction in distractor cost. Positive favors the first model in every column. Weight books and code equally. Resample matched donor blocks within source.

| Contrast | Extra benefit | Lower distractor cost | Gain difference |
| --- | ---: | ---: | ---: |
| D1536 full minus cut | +.000252 [−.000465,+.001012] | +.003189 [+.002338,+.004101] | +.003442 |
| D1536 transfer minus matched | −.000234 [−.000788,+.000348] | +.003074 [+.002509,+.003672] | +.002840 |
| Qwen3.5 2B minus D2048 direct parent | +.007546 [+.003881,+.011624] | +.003307 [+.001568,+.004897] | +.010853 |

On the 42 examples where both tokenizers retain ≤4096 bytes of extra common suffix, the last row changes to +.003725/+.006496/+.010221. The comparison also changes the documents. The D1536 full vs cut gain of .004195 there still includes .004878 less distractor cost. Full loss itself is better for D2048 at .473216 vs .543894 for Qwen over the entire 159. The gap in gain cannot be read as a gap in absolute likelihood.

On [length-matched pairs](https://github.com/marin-community/marin-logbooks/blob/cfa694feab435938efe708fc6cbacac3ca271e74/logbooks/169-mochiko-context/notebook.md#2026-12-24-0912-utc---price-the-staged-extension-and-replicate-the-data-change), the maximum residual from Marin drops to 956 tokens on books but remains 29,194 on code. To avoid persisting another set of texts, reproduce this secondary comparison inside the evaluator. Verify agreement with independent CPU generation by checking the canonical plan fingerprint and both uncompressed JSONL hashes.

| Domain | Plan | Marin | Qwen |
| --- | --- | --- | --- |
| project262 | `8e7760d79a5418884f9b759eec4a504371a55c5f1fec97287fb3e9bef1bb5afe` | `23b33301870dfc76205ecfde396f71b85244b4ce06408108289b97c25b404495` | `3fdc5e4ccbbb2e5d3d16c4606b788ed977b6e1de310f8530381ab18d26db0977` |
| crossbooks262 | `90e3628073ed84ef967df6e5b556c9d1b546ae8fbd6b74c7d4f732e6edcf6d82` | `1e9febc8599bf5ff7c7accf58c47de67a8ade4f89b06dc9e8ab19356540774ba` | `4d626eb52cfde81b3329ce6a806bff675ca5f56e36af82d2dac4462d878cb96a` |

### 2026-12-24 09:40 UTC - First scaled calibration and a lower endpoint weight

On the [proportional schedule](https://github.com/marin-community/marin-logbooks/blob/70d62bc6a61969ec242a7d7c9e63df361efb21d1/logbooks/169-mochiko-context/notebook.md#2026-12-24-0925-utc---the-gain-repeats-but-the-short-limit-fails), the d768 switch effect vs continuing at 65K is smaller at 16 than at 64. Use the first row to predict d1024 at 44, SHA-256 `8fa09f820633287d0879650da3ec1c7088a4f50702c45263be123abd53f56b13` or `28c39edf35c211f1fc8286e0785a3532604dcd5dcc64d44ec66fa125e29aad7a` after the project exclusion. Neither policy meets the 16K limit on average. Each comparison holds training compute approximately equal within the row. The two rows use different amounts of training.

| D768 vs its control | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scaled | +.000399 | +.000570 | +.000126 | −.000291 | +.000417 |
| Fixed | +.000447 | +.000651 | +.000320 | −.000486 | +.000806 |

**Endpoint weight.** At d1536 on 192 the uniform switch exceeds the short limit by .000114. Transfer half the final save's weight to the last common save on both the continuation and the switch. Keep the first two weights fixed. Forecast half the uniform effect relative to the equally reweighted control at every history. Compare copying the uniform effect and predicting zero. Also check against the original uniform control in case the lighter control loses quality. Require the two domains individually to improve full and G64 with ≤.0005 cost at each short length. The rule was chosen using the uniform results. Test d1024 at 64, d1536 at 128, and d2048 at 64 and 312. Replicate on 192 at d1536 and d2048 where the ordinary models are available. These are ordinary single-pass models with no extra training. The weighted scorer passed 12 tests including a four-device comparison to a separate FP64 reference.

**Exchange sensitivity.** Use the original 262K objects with `--conditions swapped --length-matched-swap` on the existing book and code models. Perform the swap in memory using the same Marin pairing for both tokenizers. Save only the usual score rows. Compare against the [independent fingerprints](https://github.com/marin-community/marin-logbooks/blob/70d62bc6a61969ec242a7d7c9e63df361efb21d1/logbooks/169-mochiko-context/notebook.md#2026-12-24-0929-utc---most-of-the-d1536-gain-comes-from-less-distraction). On synthetic inputs the exchanged hashes and scores matched the serialized path on both tokenizers. All 122 offline tests passed.

### 2026-12-24 09:45 UTC - Test the linear response to checkpoint averaging

Run `switch_weight_effect --size d1536 --policy scaled` for 159 or add `--panel fresh` for 192. Use `--size d1024 --policy fixed` for the smaller calibration. The forecasts are conditional on the two uniform means. Joint fractions resample the same documents for both controls in both domains. They omit uncertainty in the linear assumption itself. They measure how much margin there is if the assumption holds.

| Half the final weight | 4K | 16K | 64K | Full | G64 | Joint | Forecast SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| D1024 on 159 | +.000297 | +.000195 | +.000167 | −.000102 | +.000268 | .525 | `43ad8eeb00324d9f4ede2f08e1a1e707bc926ebafbb0fe4c9634176eee2ece39` |
| D1536 on 159 | +.000114 | +.000204 | +.000063 | −.000951 | +.001013 | .995 | `4da68f06a9eec5fd033bc9302d02aebe7e77129a5ced1d0cb4a1a9008d17bf79` |
| D1536 on 192 | +.000272 | +.000289 | +.000210 | −.000676 | +.000887 | .873 | `1ec59a2574aad62cc03b72ffccb4ddc8eb9b65cf2f0481225c7ce719e9a5bcc6` |

Add `--verify` to check each arm against both controls after scoring. All 18 focused tests passed.

**D2048 at 65K.** The 4× long-document odds at 1,850 updates changed full/G4 vs 16× by −.000196/−.000055 on 79 and +.000410/−.000746 on 238. The normalized prediction of +.000745/−.001180 on the first set missed both measures by more than .0009. The second forecast of +.000867/−.001195 was within .0005. Use both sets to judge any early-stop claim. The score verification preserved every forecast at all four stops.

### 2026-12-24 09:48 UTC - Real MRCR separates the two uses of the 128 budget

[Same 108 conversations and 207,847 answer bytes](https://github.com/marin-community/marin-logbooks/blob/e5b53e59b4c9316ebfa0d8b82c4e9bf718b12cc5/logbooks/169-mochiko-context/notebook.md#2026-12-24-0916-utc---scale-the-delayed-switch-with-the-model-budget). Score gold answer perplexity after supplying the nonce. Compare d1536 four-save means. The 128 budget is measured in 262K equivalents. Against the matched 65K control, the aligned switch retains about 39% of the direct full-loss reduction. On natural text it preserved more short-context quality than training only at 262K.

| Route | Full answer PPL | Full BPB | Change vs matched 128 | Change vs Qwen in BPB |
| --- | ---: | ---: | ---: | ---: |
| Matched 65K at 128 | 1.11607 | .032857 | 0 | +.004186 |
| Switch at 128 | 1.10424 | .029669 | −.003188 [−.003850,−.002553] | +.000998 [−.005842,+.005995] |
| Direct 262K at 128 | 1.08633 | .024776 | −.008081 [−.009623,−.006613] | −.003895 [−.010877,+.001030] |
| Direct 262K at 64 | 1.08516 | .024454 | −.008404 [−.010044,−.006822] | −.004218 [−.011150,+.000681] |

The direct mean at 128 worsened by .000322 [.000076,.000571] against 64. Both its averaging window and endpoint moved. This small reversal comes from a single training trajectory. D2048 prediction for the switch and direct path vs matched at 128 uses the two d1536 changes above. Keep answer BPB as the comparison across tokenizers. A smaller full BPB can coexist with a smaller G4. The d1536 minus Qwen G4 differences range from −.024382 for the switch to −.018996 for direct at 64.

The launch index through 09:47 covers 2,689 attempts, 108 source snapshots and 38 input panels. All snapshots, digests and monitoring entries resolved.

### 2026-12-24 09:59 UTC - Freeze the proportional switch forecast for D2048

Run [switch_transfer](https://github.com/marin-community/marin-logbooks/blob/e18af8dcff6bf5b92142c289ba82c90bf998a8e8/logbooks/169-mochiko-context/switch_transfer.py) on the 159 documents. For the [D1024 calibration](https://github.com/marin-community/marin-logbooks/blob/e18af8dcff6bf5b92142c289ba82c90bf998a8e8/logbooks/169-mochiko-context/notebook.md#2026-12-24-0940-utc---first-scaled-calibration-and-a-lower-endpoint-weight), D768 predicted full/G64 −.000291/+.000417 and D1024 measured −.000177/+.000392 at 44. The worst absolute error over five metrics is .000114, compared with .000414 using the 64-update result and .000514 with no effect. But a replay transferring the two smaller models to D1536 misses by .001667. The D1536 measurement determined which fraction to use. Check D2048 before claiming this rule scales.

| D2048 at 312, change vs matched 65K | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean scaled, primary | +.000318 | +.000498 | +.000155 | −.000790 | +.000945 |
| Nearest scaled | +.000228 | +.000408 | +.000125 | −.001901 | +.002027 |
| Log width | +.000156 | +.000344 | +.000145 | −.002391 | +.002537 |
| Mean fixed at 64 | +.000487 | +.000598 | +.000378 | −.000598 | +.000975 |

The primary 16K forecast costs .000619 on books so it fails the per-source limit. The forecast digest is `c2e3a54b81ded07de984cda2d81bd439009f76083da32c8bb4cd68ebf6c92fb8`, or `6312f35a9ac1f3ab505126730bbcdcfc575857724d785df93d456a9811033230` with the exclusion.

| Width | 65K seconds | Split seconds | Split / 65K FLOPs | Elapsed ratio | GPU-hours ratio | Elapsed ratio from 4K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D768 | 368.20 | 458.01 | .9946 | 1.2439 | 1.5981 | 1.0489 |
| D1024 | 1308.12 | 1097.27 | .9944 | .8388 | 1.0316 | .9681 |
| D1536 | 2363.62 | 2388.90 | 1.0019 | 1.0107 | .9724 | 1.0018 |

Include both starts through durable saves, excluding the idle gap. At D1024 the 262K leg uses 16 H100s vs 8 for 65K. The 1.19× shorter elapsed budget costs slightly more allocated work and fails the quality test. The D2048 forecast will use the 153→305 rate for 65K and 64→128 rate for 262K with separate startup intercepts.

**65K odds at D2048.** The frozen choice of 2,048 updates at 16× vs 2,048 at 4× passed all three aggregate point checks. Resample fractions were .604/.923/.975 on 79/238/192. The elapsed ratio was .992× vs 1× predicted. At 1,536 the ratio of 1.314× vs 1.325× predicted passes 238 and 192 but fails 79. At 1,850 it passes only 238. On 192 at 2,048 the 16× arm improves full by .001245 [.000516,.002009] and G4 by .001054 [.000500,.001639] vs 4×. On 79 G4 falls .000175 vs the predicted increase of .001235.

### 2026-12-24 10:05 UTC - Measure what scales in a delayed switch

The length-matched check reproduced both independently built swap digests in each domain. On 159, full vs cut at D1536 improves G64 by .003442 [.002578,.004358]. Less distraction accounts for .002942 [.002209,.003702]. The estimated increase in true benefit is .000500 [−.000259,+.001348]. Transfer vs matched improves G64 by .002840 with .002796 from less distraction. Qwen vs D2048 at the parent has .006893 [.003329,.010785] more benefit and .003960 [.002166,.005458] less distraction. The 4,096-byte sensitivity now keeps 152 of 159 documents and gives .006750 and .003851. These decompositions are specific to the distractor policy.

**Decision.** Repeat the [proportional delayed switch](https://github.com/marin-community/marin-logbooks/blob/828d468e37ea5ecc1ec770e37e5b188957cfaa46/logbooks/169-mochiko-context/notebook.md#2026-12-24-0959-utc---freeze-the-proportional-switch-forecast-for-d2048) with boundaries every 65,536 positions on the final training segment. Reuse the common handoff. Keep the original data, sequence count, labels, optimizer, duration, alignment of the four saves, and unmodified scoring. This changes attention, convolution and history scaling at each reset. Split the full change vs continuing at 65K into full minus cut and cut minus continuation. Estimate how much of the first contrast comes from less distraction.

Use `fractional_split --size d768 --cut` at each size to print the commands. The registered suffixes are `chunks65k-eaa9a373`, `chunks65k-931a850c`, `chunks65k-4a5d4981`, `chunks65k-gb200-d350c12e` at 8/22/64/156 updates after the handoff. All 17 focused and 54 regression tests passed, including a toy next-token gradient check.

Before opening a recipient cut, predict the full-minus-cut G64 change from its handoff distractor cost, swapped minus 64K BPB. Fit one line through the origin within each domain on narrower models. Average domains equally. Compare the mean effect from the same donors and zero. Use D768 and D1024 to predict D1536, then include D1536 to predict D2048. Predict zero change in the benefit of true text. Treat less than half of a positive gain explained by lower distraction or a gain error over .0005 as a miss. Resample intact exchange blocks. Repeat at D1536 on 192. Include a sensitivity dropping the entire exchange block of the overlapping project.

### 2026-12-24 10:09 UTC - First D2048 direct 262K measurements on the 24 titles

On [24 books](https://github.com/marin-community/marin-logbooks/blob/1167fdb05e6ae1c4014f963c363400f91877a5d5/logbooks/169-mochiko-context/direct_262.py) the parent-based projection at 32 predicted full .733661 and G64 .011900. Measured .737012 and .009075. The staged increment from the same width was closer at .737142 and .009804. In the raw observation, G64 improves by .000816 despite full worsening .000858 vs the identical handoff and 64K loss worsening .001673. This is a caution for predicting just the gap.

Use the 8/16/32 blend to predict 64 and 128 as below. SHA-256 `6ae8460b41b2b0bbe40e6c5e7c2bbe22ce2b202df48713eaa8d50e373965693f`. Fit the 159-document panel separately before comparing any 64 score on those documents.

| Update | 4K | 64K | Full | G4 | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | .769087 | .745921 | .736792 | .032295 | .009129 |
| 128 | .769137 | .745579 | .736367 | .032770 | .009213 |

**Averaging at D1024.** The [half-endpoint projection](https://github.com/marin-community/marin-logbooks/blob/7a3f41d4dceb3f28ba9cba7643c37e5966d32a0a/logbooks/169-mochiko-context/notebook.md#2026-12-24-0945-utc---test-the-linear-response-to-checkpoint-averaging) has maximum error .000089 vs .000315 for holding the effect and .000386 for zero. Yet the new switch fails. The full change vs the reweighted control is −.000045 with G64 +.000221. Against the stronger unmodified control the full loss *rises* .000149. The model with less weight on the last save performs worse at full length by .000352 relative to the uniform switch. The corresponding result after excluding the overlapping project is +.000356.

### 2026-12-24 10:12 UTC - Can we find returns to the same passage before the continuation?

In the [length-matched exchange](https://github.com/marin-community/marin-logbooks/blob/1167fdb05e6ae1c4014f963c363400f91877a5d5/logbooks/169-mochiko-context/notebook.md#2026-12-24-1005-utc---measure-what-scales-in-a-delayed-switch), Qwen gets more benefit from the true prefix than D2048. Test a natural training signal for revisiting that prefix. Use the unmodified 16× 262K direct rows, first 64 updates. Search only the current document. In the 512 tokens ending 16 positions before a 128-predictor block, find starts of distinct distant four-token matches. Require two starts separated by at least 16 tokens mapping to the same old 2,048-token region, with no recent occurrence within 65,536. Match these blocks to dispersed cues in the same document and position band. Assign weights 1.5/0.5 in preference order and randomly assign the same weights within matched pairs as a placebo. The cues use prior text. Selecting a partner is retrospective. Conserve active loss mass.

**CPU gate.** Run `return_audit --size d1024 --corpus` with the seven P2 panels in the launch index and repeat at D1536. Report redistributed dose, total and by-domain evidence for new distant match starts relative to the placebo, and exact target overlaps. Train only if the policy enriches the next block in new starts and same-passage starts. Measure ordinary full loss and G64, short costs ≤.0005 per source and the true benefit and distractor cost separately. A useful improvement should reduce full BPB by .0005 or more vs the plain mean, improve G64 and increase true benefit without worsening swapped loss. Use the unchanged direct control and the paired placebo. Check the D1024 overlap both ways. If eligible, fit D1536 effects from the smaller width per unit of moved mass.

All 27 synthetic CPU checks passed with no scoped type errors. The preflight writes aggregates and hashes only.

### 2026-12-24 10:15 UTC - Commit to the first three points at D2048 on 159

For G64 the measured direct 262K values at 8/16/32 were .016726/.016932/.016646. Full was .474111/.473335/.474105. At 32 the [original projection](https://github.com/marin-community/marin-logbooks/blob/ac36f85db8dac59255d941097f72dd1333787043/logbooks/169-mochiko-context/notebook.md#2026-12-24-0822-utc---forecast-the-d2048-direct-trajectory-on-159-documents) predicted .017938/.471768 for G64/full. Worst five-metric errors were .002337 for averaging the donor changes at matched fractions, .005818 for log-width regression on those changes, .013873 for absolute log width and .002544 for holding the parent. All miss. Project 64 and later using the three direct scores. Neither rule projects Qwen's .026635.

| Stop | Blend full | Blend G64 | Slope full | Slope G64 |
| --- | ---: | ---: | ---: | ---: |
| 64 | .473811 | .016883 | .473190 | .017428 |
| 128 | .473712 | .017048 | .472860 | .017758 |
| 256 | .473566 | .017260 | .472529 | .018088 |
| 512 | .473135 | .017421 | .472199 | .018419 |
| 1024 | .473203 | .017566 | .471869 | .018749 |
| 1833 | .472727 | .017711 | .471592 | .019026 |

The stopping rule selects 1833 on the blend. The selected end appears in 86.1% of paired draws. SHA-256 `85459592ae283eb0435c062f2ddcd34a5ac775e358893442cedb11d49cdbc9ed` for the blend file, `31a9fecf17da311f4286b870f0235a8557c9ed94e1c66f6f9b47eb0e998c41f4` for the slope and `2a2c9a2811afbf2a357d043beb03a71e3bdb316e41ea300c37e7f5ee9b88639f` for stopping. The exclusion also chooses 1833.

**Endpoint weight.** At D1536 the effect of reweighting both arms is much easier to predict. On 159/192 the maximum errors of the half-effect forecast are .000088/.000085. Both reweighted comparisons meet the point limits. Relative to the original uniform 65K control, the 192 gains are +.001071 with full −.000622, but the 4K and 16K costs of .000522 and .000507 miss even in the aggregate. Relative to the uniform switch itself, reweighting worsens full by .001056/.000731. Keep the operational and reweighted comparisons separate.

Use `switch_history --recipient d1536` after the two smaller cut controls finish. The 22 paired projection, transfer and exchange checks passed.

### 2026-12-24 10:17 UTC - The first 262K doubling misses on the 24 titles

D2048 G64 at 64 was .008024 and full .737219. The [8/16/32 forecast](https://github.com/marin-community/marin-logbooks/blob/ac36f85db8dac59255d941097f72dd1333787043/logbooks/169-mochiko-context/notebook.md#2026-12-24-1009-utc---first-d2048-direct-262k-measurements-on-the-24-titles) gave .009129 G64. The maximum error across metrics dropped from .004443 for the initial fraction transfer to .001477 with three points. Holding update 32 did a little better at .001313. The 95% paired G64 change vs parent spans [−.002165,+.001676]. Against a 65K continuation interpolated to matched FLOPs the G64 change was +.000115 and full +.000350.

For the uniform mean of steps 8/16/32/64 on these titles, forecast mean minus raw −.001551/−.000365/−.002418/+.000867/+.002054 at 4K/64K/full/G4/G64. SHA-256 `b438e49f3831dc4a09755e702b49d90bd232b1efb37cb639ca8aa7f80c074a5a`. Keep the [parent-only forecast](https://github.com/marin-community/marin-logbooks/blob/2f43957f07a1f744653e2df2c0277cc54da3927e/logbooks/169-mochiko-context/notebook.md#2026-12-24-0700-utc---commit-to-a-full-budget-d2048-forecast-with-the-same-handoff) for both panels. The reverse D1536 path used 1.0142× elapsed time and 1.0046× allocated H100-hours relative to the forward path.

### 2026-12-24 10:25 UTC - Test a denser cue and forecast the long direct run

The [passage return preflight](https://github.com/marin-community/marin-logbooks/blob/259a0917b209cf602801d9f65b182252e395ff06/logbooks/169-mochiko-context/notebook.md#2026-12-24-1012-utc---can-we-find-returns-to-the-same-passage-before-the-continuation) fails. Do not train this version. At D1024 both policies would increase weight on part of the overlapping project. D1536 had no overlaps. Fingerprints are `31ded1edb0de4228507e12c49d4e39efe7075c8fa366a4ff8b92f2fcba3d2bbb` and `e9362a1e71789828ce8e539dd5f084cf1c0c7ce8e1a5cd15c7e36b52322c6e3a`.

| Width | Pairs | Weight moved | New starts / placebo | Change in same-passage starts per boosted block |
| --- | ---: | ---: | ---: | ---: |
| D1024 | 60,742 | 1.45% | .9934 | −.00718 |
| D1536 | 59,039 | 1.41% | .9816 | −.01087 |

Try `return_audit --match density` with the same panels and schedule. Compare opposite eighths by cue density at matched active loss, document, position band and spacing. Require higher next-block new-start count and more phrases with a fifth token unseen after that phrase earlier in the document. Check continuing copies separately. Report both domains and overlaps before training. All 29 focused CPU tests passed. The complete suite through the switch-weight forecast passed 874 with one skip.

**D2048 on 24 books.** At 128, measured G64 .010463, change vs matched-FLOP 65K +.002498 and 4K cost .002902. The three-point blend missed G64 by .001250. Predict four-save mean minus raw changes of −.003329/−.002331/−.001986/−.001343/−.000346 for 4K/64K/full/G4/G64 (SHA-256 `ec0db6f1002173c3325d7feb8a3600a9b52dd05cbe24343f4d26c04ba150588e`). Predictions from 32/64/128 for raw at 256, 512, 1024, 1833 give G64 .010875/.010845/.011229/.011419 and full .735537/.735179/.736635/.732975 (SHA-256 `966a89634bad023c653e61cc77948602f239cfdc3532738880d6aac9a0ed179f`).

**Time.** Direct 262K through 128 consumed 1,629.39 s to durable publication and 28.081 allocated GB200-hours. The 65K parent from 4K took 17,836.99 s and 314.11 hours. Use 11.296875 s and .200833 allocated hours per update with 183.392 s and 2.3743 hours to restart. Same accounting as staged. Forecast SHA-256 `778c50fc453239cafbcaa40cdaa62844ee86965eca224efd8558b305fc4b6d87`. Quality equivalence is unproven.

| Direct stop | Seconds | Allocated GB200-hours | Elapsed ratio to 1833 | Ratio from 4K |
| --- | ---: | ---: | ---: | ---: |
| 256 | 3,308 | 56.51 | 6.385× | 1.843× |
| 512 | 6,200 | 107.92 | 3.407× | 1.621× |
| 1024 | 11,984 | 210.75 | 1.763× | 1.306× |
| 1833 | 21,123 | 373.22 | 1× | 1× |

### 2026-12-24 10:35 UTC - The fourth checkpoint and fourth width answer different questions

The [three-point forecast](https://github.com/marin-community/marin-logbooks/blob/794b6886cad7f8adde2684574bfaf70e0d4568fc/logbooks/169-mochiko-context/notebook.md#2026-12-24-1015-utc---commit-to-the-first-three-points-at-d2048) on 159 gets G64 at 64 within .000237 vs .001210 using the three smaller widths and the parent. Full loss still misses by .001029. Measured G64 improves .001337 vs parent but full only improves .000434, so two thirds of the increase is worse 64K loss.

| D2048 prediction at 64 | G64 | Full | Worst error |
| --- | ---: | ---: | ---: |
| Absolute linear on log width | .015089 | .462905 | .012514 |
| Change linear on log width | .021740 | .468427 | .004621 |
| Average change | .018329 | .471506 | .001276 |
| Hold 32 | .016646 | .474105 | .001323 |
| 8/16/32, blend | .016883 | .473811 | .001222 |
| 8/16/32, common G64 slope | .017428 | .473190 | .000716 |
| Measured | .017119 | .472782 | — |

At 128 G64 is .018018 and full .472817. The same blend misses G64 by .000970, worse than the average change from parent (.000651). Using the common slope for each loss yields maximum error .000260, vs .000677 applying it to G64 alone.

**Cost.** At D2048 64 forecast cut equal to direct, 906.392 s and 15.22766 GB200-hours. For the three-run half-strength transfer add both and the measured 65K continuation. From 4K add the shared parent once. Use the D1536 ratio of cut to full as a sensitivity.

**Long prediction using 32/64/128.** On 159 the blend at 256/512/1024/1833 gives G64 .018366/.018668/.018913/.019118 and full .472369/.471803/.471776/.471241. The separate G64 slope yields .017921/.018252/.018582/.018859. The blend favors running all 1833, with 98.45% of bootstrap draws agreeing. No speedup forecast. File SHA-256 `874c654b4892074ed4ba5db59eb8f6df86195e00fb277dcef5e99efbb58cca3d`, `d97c713327d2575f1ac7f8f6f04fa0e15e8cc47c6f835adc993e2adf7aa2148f` and `c9a4958eeba9b6b1b1f0fcadce8e4f6f9d82e10089c8d5c98d8ab8161d31fd7b`.

**History after the switch.** D1024 gain vs cut is .000482 vs .000317 projected, comprising .000518 less distraction and −.000036 true benefit. Predict +.000545 for D1536 (+.000649 books, +.000441 code) vs +.000401 for copying donors. SHA-256 `f3b0791051a52a0be1b78881e3977d19f3a2ff9d7764ec9b18d9469e6866d2e8`. Removing the overlapping block gives +.000535. At D1536 and 64, reversing the order with aligned saves improves full .003340 and G64 .004300 vs matched while losing .001232 at 16K. Mean of only the second leg improves full .000056 and G64 .000986 for .000929 of 16K cost. Neither passes.

The [density pilot](https://github.com/marin-community/marin-logbooks/blob/794b6886cad7f8adde2684574bfaf70e0d4568fc/logbooks/169-mochiko-context/notebook.md#2026-12-24-1025-utc---test-a-denser-cue-and-forecast-the-long-direct-run) enriches new starts by 1.410× at D1024 and 1.442× at D1536. Novel continuations increase 1.371× and 1.398×, continuing copies 1.372× and 1.460×. Novel ratios exceed 1.33 on every training source group. Dose is 1.73%/1.71%. The D1024 placebo boosts the known project, so exclude it in the primary analysis. D1536 is clean. Compare both to unchanged training. Use native full history and a uniform four-save mean. Predict D1536 from D1024 scaled by excess new starts per supervised token and compare raw copying and zero.

### 2026-12-24 10:41 UTC - Freeze the first D2048 cut prediction and the training weight intervention

At D2048 on 159, the four-save direct 262K average through 64 improves full by .001471 relative to the handoff and G64 by .001671. Code costs .000504 at 64K, just outside the limit. The parent-harm-adjusted forecast underestimated the full loss by .001776. The 24-book full change at 128 is −.002388 [−.004236,−.000704] vs parent and −.001770 vs raw.

| At 64, full training minus cut | Full predicted | G64 predicted | SHA-256 of predictions |
| --- | ---: | ---: | --- |
| 159 raw | −.002413 | +.002117 | `d4ab2a19c6ae24b89872e653c694e200eb46c50daa1d5aef18e051c2f8a29fd7` |
| 159 mean | −.002389 | +.002276 | same |
| 24 mean | −.003956 | +.003767 | `59ae86a416161ee94aec897f112e0c5a5d5daf111c5d10d4fc8e5db8feb000ce` |

The matched control took 834.209 s and 13.92370 GB200-hours. Predict 2,646.993 s and 44.37901 hours across three paths if serial, 3.17× and 3.19× the matched control. Transferring the D1536 ratio would instead predict the cut at 559.038 s and 8.9110 hours and three paths at 2,299.639 s and 38.0624 hours.

**Density.** Use `train --version 2026.12.23 --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --updates 64 --at-update 8 --at-update 16 --at-update 32 --wandb-mode offline --return-density return --run`, then placebo. D1024 hashes 5f46bf26 / 4b8d1cd8, D1536 e863a0c6 / 0139fead. Audits `1a34fe03e21d1907347f580a0dfedb5fed7240b78854c9de1a6a1db83444d460` and `51e15b2259d9a620129196c6c5a5d26b113eb6663d648518224bea23d261a3a4`. Forecast factor 1.017522 is close to copying the effect. Use `density_effect --recipient d1024 --panel cross --exclude-overlap --verify`. For D1536 omit verification first. Require mean full improvement of .0005, positive G64 and every short cost at most .0005 vs both unchanged and placebo for both domains. Replicate on 192 if promising. The 80 loader and recipe checks plus six forecast tests passed. Synthetic trainer batches reproduced the preflight weight hashes and unchanged text and masks.

### 2026-12-24 10:46 UTC - Check absolute loss at the 128 checkpoint

On D2048 direct, the mean at 128 improves full by .001839 [.001297,.002429] and G64 by .001804 [.001272,.002352] vs the 65K parent on 159. G64 reaches .017586, closing 16.6% of the parent gap to Qwen. The measured 16K cost of .000519 average, .000730 on code, misses the point limit. The raw endpoint gains .002236 while only improving full .000399. Evaluate both relative to continuing at 65K.

Freeze full minus cut on 159 at 128. Predicted changes in full/G64 are −.003242/+.002787 for raw and −.003438/+.003228 for the mean. SHA-256 `0bc8051f33e6611b8e5a61407043c3a42ce4f8538b8e312f4881fbb70f08a7cf`. For a split at 64 on 24 predict the aligned mean vs 65K continuation to improve full .000325 and G64 .001348 with 64K cost .001023. The uncut mean improves full .000649 and G64 .002696, with 64K cost .002046.

**Donor exchange runtime.** On the first pair in fresh code, 2,838 consecutive candidate cuts fail the original whitespace check. Check the last byte-level token and both prefixes before any re-encode. The same clean cut at 112794 leaves 39,208 and 46,163 extra tokens above the minimum recent context. Retain this pair but flag sensitivity to the large bridge. Exact group digest `7cd8fdd352b31df8477cc061561a6ee48620e9172acc5b25c553a5b2c51977db`. All 33 scoped and 240 synthetic comparisons passed.

### 2026-12-24 10:53 UTC - Lock the matched-compute projection at 128

At 64 and D2048 on 159 the mean of 262K saves beats the mean at 65K on full by .000915 [.000263,.001581] and on G64 by .001855. Short costs at 4K/16K/64K are .000965/.001298/.000940. Books bear the largest penalties. For the 64 split, predict half of each effect from a midpoint and include the raw, continued and full controls. Aligned SHA-256 `7d2fce5c943e27972fc26e0010ee3e8d65e8296175fee5953a35cada212b521b`. At 128 predict the 262K mean minus matched by keeping the observed 65K mean vs parent effect from 64. This gives +.000993/+.001359/+.000704/−.001283/+.001987. Compare holding the treatment effect and zero. SHA-256 `e4fab9a65a7e91b5e8a972f90d745177f1818bbd3782d5ebd729eafaf2e208ce`.

**Time.** At 312 equivalents use the measured D2048 marginal costs across 153 to 305 updates at 65K and 64 to 128 at 262K. Predict 3315.16 s and 58.02943 GB200-hours matched, 3697.70 s and 63.94416 hours split. The FLOP ratio .9990 does not imply equal time. Wall ratio 1.11539, from 4K 1.01809. SHA-256 `a6e4ac2f100693ba78a0c1ce3c6c21be6fd1fbde6f6524d1cac57c9394645348`.

**Follow-up on 192.** Evaluate the D2048 direct parent, the four-save averages at 64 and 128 and the corresponding 65K means. Use the original attention, caps and labels. Include the fixed conditional correction and causal two-view blend for parent and the direct 262K means. At 128 on 159 vs native parent the larger inference policy lowered full .005459 and increased G64 .003233 [.002513,.003954]. Under equal inference the training advantage falls to .001219 [.000731,.001740] on full and .001171 [.000716,.001650] on G64. Native single-path and augmented inference results remain separate. Measure cost on the 262K inputs before assessing the extra pass.

The local exchange digest is `d18e74873b0927b28938e72e89ead187b615d04e708642e51adc86defcc632b4` on fresh code and `e1ada32ce793282abd5289248341ad73678ab3978c1791c13bab3a54d6e078f8` on new books, both from the original, slower implementation.

### 2026-12-24 10:56 UTC - Price the second view on long inputs

Use the D2048 direct 262K checkpoint 225012, with the same structure and scoring settings as the four-save mean. Benchmark the raw save to keep weight averaging outside the timed path. Repeat `conditional_timing --size d2048 --stage ctx262k --qk 1.48 --log-scale 16384 .20 1 --conditions 4k full --per-source 16 --batch-tokens 16384 --history-guard 0 --similarity-scale 16 --arm blend_0125 --repeats 6` once on the 96 books and once on 63 projects. Take 16 eligible documents in hash order per source. Require full 262144 × 512 buckets, matching targets and four H100s. Compare full, two native views and two views with all six conditional corrections computed. Average no times across devices. Report median wall time and paired ratios across six balanced orders, with loading and compilation separate. This measures teacher-forced scoring throughput. Generation has different costs. Six synthetic timing tests passed, including a mixed grid retaining the entire 262K prefix.

### 2026-12-24 11:03 UTC - The extra 64 updates do little on MRCR and still help books

Compare the same 207,847 answer bytes from 108 real OpenAI MRCR conversations. Use teacher forcing with demonstrations and nonce supplied. Use within-tokenizer perplexity, and BPB across tokenizers. `mrcr_effect` reference Qwen, SHA-256 `4a06b9c9f6d37326cd3ece1e5b357d1d5ec7bcb5bd4f34663681f8e0b867ca93`. The two Mochiko trajectories use four-save means except for the parent.

| D2048 or comparison | Full answer PPL | Full BPB | G4 | Recovery |
| --- | ---: | ---: | ---: | ---: |
| 65K parent | 1.04679 | .013682 | .401652 | .96996 |
| Matched 65K at 64 | 1.04648 | .013594 | .401664 | .96903 |
| 262K at 64 | 1.04085 | .011978 | .402986 | .97132 |
| 262K at 128 | 1.04084 | .011976 | .403322 | .97156 |
| Qwen3.5 2B Base | 1.09880 | .028671 | .465742 | .94059 |

The full difference at 64 vs matched is −.001616 [−.001956,−.001268] BPB and vs Qwen −.016693 [−.023613,−.011945]. Most of the advantage over Qwen already appears in the parent. Going from 64 to 128 changes full by −.000002 [−.000154,+.000146]. Qwen gets more benefit relative to 4K, starting much worse. These are likelihoods of the supplied answer, with no decoding.

At 64 instead of 128, training on the 262K leg consumes 906.392 vs 1629.392 seconds, 1.798× by elapsed time, 1.844× by allocation and 1.039× elapsed from 4K. Treat this stop as retrospective. On 159 the 64 average vs 128 costs .000368 full [+.000031,+.000714] with G64 −.000132. On books alone full costs .000889 [+.000318,+.001459] and G64 drops .000551. This is not a reliable saving across sources. Test the same 64 vs 128 decision on 192 without adjusting the weights or the limit.

**Cost of combining weights.** On D2048 the cut at 64 took 498.709 s and 7.73970 GB200-hours, 55.0% and 50.8% of the primary forecast. Against the three-path prediction of 2646.993 s and 44.379 hours, the sum is 2239.31 s and 36.891 hours. This is 2.68× the time and 2.65× the allocation of the matched control. From 4K the shared-parent totals are 20,076.295 s and 351.001 hours for three vs 18,671.194 and 328.034 for matched. The D1536 ratio sensitivity predicted 2299.639 s and 38.062 hours. The nominal FLOP estimate treats 262K batches alike. The very different measured cost shows the importance of accounting for segment boundaries.

### 2026-12-24 11:06 UTC - Estimate matched 65K using a shorter control

[Holding the 65K continuation effect at 64](https://github.com/marin-community/marin-logbooks/blob/a4d9ac291905ff45a4e39e6e760c05e444862e2b/logbooks/169-mochiko-context/notebook.md#2026-12-24-1053-utc---lock-the-matched-compute-projection-at-128) misses by at most .000275 in aggregate and .000488 across sources. Holding the treatment effect misses by .000296 and .000680 respectively. This predicts the control given a new treatment score. The future treatment is harder to predict.

| Mean vs matched 65K at 128 | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D2048 prediction | +.000993 | +.001359 | +.000704 | −.001283 | +.001987 |
| Measured | +.001261 | +.001578 | +.000980 | −.001033 | +.002013 |
| Split forecast | +.000631 | +.000789 | +.000490 | −.000517 | +.001006 |

Aligned forecast `b2ccab399f467d0ccf94e6880bf34e7216250440affac0ac3bf794752329c830`. On 24 predict −.000789 full and +.001792 G64.

**History after the switch.** D1536 measured +.001426 [.001132,.001728] G64 vs cut against +.000545 forecast. Less distraction contributes .001080 [.000824,.001338], more true benefit .000346 [.000078,.000620]. The cut itself beats continuing at 65K by .000600 G64.

**24 books.** At 64 the D2048 mean beats the cut by .001865 full and .001953 G64. The worst forecast error is .002107. At 128 project the same effects. SHA-256 `993238fff74b6eeae10d9d000726bb29923c91eefee4cf96b4625b58198521ef`. For the three-path transfer on all panels start with half of the full-minus-cut difference at 64 as the expected change vs the matched 65K mean.

**Next test.** At 64 updates keep the exact 262K rows and optimizer. Allow full history on every second or fourth global update. Reset every 65K on the others. Estimate wall time and GPU-hours as the corresponding weighted average of all-full and all-cut costs. This predicts incremental wall speedups of 1.24×/1.40× at D1536 and 1.29×/1.51× at D2048. Predict linear recovery of the quality difference from cut to full and test for saturation. Require ≤.0005 cost against full on all shorter losses, full loss and G64 for both sources before claiming a speedup. Measure differences vs 65K separately.

### 2026-12-24 11:16 UTC - Does one full context batch in two suffice?

D2048 at 64 on 159 measured −.001181 full and +.001087 G64 for the four-save mean vs the same data with 65K boundaries. By domain, G64 rises .001567 on books and .000607 on code. Transferring the average effect from three smaller widths [predicted](https://github.com/marin-community/marin-logbooks/blob/a2f0bbe988c0ea130c046a0300e6bd2c48d055c0/logbooks/169-mochiko-context/notebook.md#2026-12-24-1041-utc---freeze-the-first-d2048-cut-prediction-and-the-training-weight-intervention) −.002389 and +.002276. Holding the effect at 64 for 128 gives SHA-256 `ad44e9769d8955010e33f55bb0a6c1db87f855796ecbe9fd6293e65d5e92bbbe`. At 64 with a separate 65K leg then 262K, nominal cost is .998 of direct 262K but the two legs sum to 1064.671 vs 906.392 seconds and 16.8852 vs 15.2277 GB200-hours. These are marginal costs from the same parent.

**Interleave.** Keep all rows and all optimizer updates. For 64 updates at 262K use `--full-history-period 2` or `4` with `--from-direct-65k --attention inherit --long-weight 16 --at-update 8 --at-update 16 --at-update 32`. On updates divisible by the period keep the document mask. Bound every document to its 65K segment otherwise. All four saves follow full batches by design. Compare their mean and retain the raw endpoint as a sensitivity. Restart tests included a shuffled multi-source loader. This tests the schedule including its final batch, without claiming the same result for arbitrary phase shifts.

Use `periodic_effect --recipient d768 --period 2 --panel cross`, then add `--verify` and the two measured GPU-hour totals. Repeat for 4 and ascending widths with and without the project overlap. Keep the .0005 limit per source on losses at 4K, 16K, 64K and full and on deterioration in G64 relative to standard training. Check gains vs cut and matched separately. For each period forecast the fraction of the full-minus-cut effect retained as 1/period, plus a common slope on smaller widths' G64 with ridge .0005² toward that fraction. Refit it on each document resample. For D768 the primary rule predicts that neither schedule will pass.

| Period at D768 | Full cost | G64 change | Time | GPU-hours | SHA-256 of predictions |
| --- | ---: | ---: | ---: | ---: | --- |
| 2 | +.000895 | −.000912 | 459.25 s | 1.730 | `5063d13ad3d34c7c1ead5007f8edcbb757c296645d4c6defa740404e0b6c31c5` |
| 4 | +.001342 | −.001367 | 411.48 s | 1.540 | `ef2a80fa4f737e194f5e59f38b1fcc2d0633aaf5fb7b8552d1036cd152d5f0fe` |

The prior for time uses the full and cut runs weighted by share of updates, SHA-256 `b0032a8ad35c6f690dcb6ef5d206ee6b30e776eb8069b2578f34f5ebbb921862`. At D2048 incremental wall gains of 1.290× or 1.509× imply 1.011× or 1.017× elapsed from 4K. Report measured speedups separately from whether quality passes.

**Other locked predictions.** At D1536 all three data orders at 128 on 65K prefer odds 16 over 8 for the pooled decision on each panel. The pooled cross-width predictor picked 8 on both. At 256 it picks 8 for development and 16 for fresh, SHA-256 `5da34eb8f48574354d0e96226573f111fb5e18686561a977a35c3aa9ae1e245c`. At the proportional switch budget on the separate 192 predict +.000602 G64 from access after switching, SHA-256 `695a751f7d0af6d845fc429ec249833677cb92adce61eb2a4192184e938fbe22`. On real MRCR at D2048 and 128, the full answer BPB advantage of the 262K mean over the 65K mean at matched compute is .001613 [.001260,.001974].

### 2026-12-24 11:27 UTC - Test saturation on the remaining direct doublings

Before starting the long D2048 run, set one challenger to the [donor slope per doubling](https://github.com/marin-community/marin-logbooks/blob/b728d590df15d29a75bcd9193c46daacc68bf376/logbooks/169-mochiko-context/notebook.md#2026-12-24-1035-utc---the-fourth-checkpoint-and-fourth-width-answer-different-questions). Run `saturation_262 --recipient d2048 --origin 128` and repeat with the overlapping project excluded. Let S be the mean terminal G64 of the three smaller widths and forecast S + A / √updates. Fit A to reproduce the average of 32, 64 and 128. Keep the signed coefficient even if it implies declining gain. Preserve the difference between books and code over those three saves. Use the three-save means at shorter caps and derive full from 64K minus G64. This assumes a common terminal level. The matched analysis above cautions against relying on it.

Measure absolute G64 error and, separately, full BPB error and the worst error over five metrics. Average targets 256, 512, 1024, 1833 equally. Use paired document resampling, conditional on the training runs. Compare to holding 128, continuing the donor slope in G64 or continuing all donor slopes. The narrower-width checks are retrospective. Keep every earlier frozen prediction.

**First result on the separate 192.** At D2048 the average at 64 improves full by .001141 [.000629,.001651] and G64 by .000952 [.000463,.001468] relative to its 65K parent. G64 improves .001407 on 96 books and .000497 on 96 projects. No short loss rises more than .000101 on either source. The same model on 159 improved full by .001471 and G64 by .001671 but lost .000504 at 64K on code, just over the .0005 point limit. Use the same 192 at 128 and against the continuing 65K controls.

### 2026-12-24 11:29 UTC - Two predictions of the D2048 plateau

[Saturation](https://github.com/marin-community/marin-logbooks/blob/743a07920372fb1cf48f3b82af5d871fdba73ea4/logbooks/169-mochiko-context/saturation_262.py) with inputs through 128, SHA-256 `933a44b745d2bbf3b90d3eab5f2d24150420231a68e0e6d6bb8300c02827ad7c`. Without one project `7d6b2ca0b8e24e0c961cd59d96633fae88fa8f173ad23b54b09aedec126bb4c6`. Both models use the mean 64K loss over the same three saves. The experiment distinguishes a shared empirical asymptote from a constant gain per doubling. Both could be wrong.

| Updates | Saturating G64 | Constant slope G64 | Saturating full | Constant slope full |
| --- | ---: | ---: | ---: | ---: |
| 256 | .018082 | .017921 | .472414 | .472575 |
| 512 | .018305 | .018252 | .472191 | .472244 |
| 1024 | .018462 | .018582 | .472034 | .471914 |
| 1833 | .018558 | .018859 | .471938 | .471637 |

From 128 the G64 MAEs on D1024 are .000146 vs .000023, on D1536 .000165 vs .000557. At D1536 saturation improves books and hurts code. The paired difference in pooled absolute error is −.000392 [−.000809,+.001367]. Keep both.

**Direct at 128 on 192.** The mean improves full .001695 [.001131,.002269] and G64 .001458 [.000898,.002012] from the parent, closing about 15% of the .009861 initial gap to Qwen. Stopping at 64 saves time but loses .000554 [.000239,.000866] on full and .000505 [.000185,.000827] on G64. The .000865 full cost on books replicates the .000889 on 159. Adding the two-view inference and conditional correction at 128 reaches .016064 G64 against .022921 for Qwen. With the same extra inference at the parent, training contributes +.000883 [.000449,.001325].

**Three training paths at 64.** Add half of the D2048 full-minus-cut weight difference to the 65K matched mean. On 159 the result beats matched by .000932 full [.000631,.001253] and .000763 G64 [.000424,.001119]. It passes the short limits on both domains and has a small gain on code (+.000135 [−.000229,+.000514]). It costs 2.68× as much marginal elapsed time as matched. Check on 192.

### 2026-12-24 11:35 UTC - Can we train the model to recover a specific distant mention?

**Reason.** The [exchange experiment](https://github.com/marin-community/marin-logbooks/blob/52d0a582bd61c04f015dbb1c6c289bc10d55a94d/logbooks/169-mochiko-context/notebook.md#2026-12-24-1005-utc---measure-what-scales-in-a-delayed-switch) suggests that better use of correct evidence is the larger part of the gap to Qwen. A lot of our current training improvement comes from being less distracted. Change where the informative text occurs while keeping the prediction target and its local history fixed.

First run `displacement_audit --size d1024 --corpus` on the seven 262K evaluation panels, then D1536. Use the first 1,024 rows of the direct stream. Work within a single training document. A word-start token must appear exactly twice with different predecessors and a shared uncommon cue in their 96-token prefixes. Rotate three 128-token passages in opposite directions. This puts the first mention either 8–32 Ki tokens or 80–160 Ki tokens before the second mention. Preserve the previous 4,096 tokens of the target. Zero the six artificial jumps. Move 63 units of loss onto the predictor of the second mention with at most 1% of supervised weight redistributed per document. Compare arms with the same tokens, attention policy and local changes to the loss weights. Selection uses only training text. The word-piece rule favors ASCII. Altering chronology might hurt more than retrieval helps.

Require 2,048 distinct queries across 128 document fragments, including 128 across 32 each in code and other Harrier clusters. Repeated rows, repeated queries, surviving nearby copies or touching or creating an evaluation anchor fail the check. Exclude any unchanged overlapping project in evaluation. Keep text inside the reader and emit aggregate counts and digests only. Seven local tests passed. If support and validity hold, test 64 updates at D1024 against both near and unchanged training. Predict at least .0005 extra benefit of the correct prefix vs near, with no increase in swapped BPB. Require .0005 lower full loss, positive G64 change and at most .0005 higher short losses per evaluation source. Check separate documents and the next width before adopting.

**Direct D2048.** At 128, 16.6% [11.0,24.7] of the Qwen G64 gap closes on 159 and 14.8% [9.3,20.8] on 192. Paired document draws passing both domains vs the parent are 12.1% and 70.8%. At 64 these were 19.0% and 87.0%. The 128 split takes 1,751.366 s and 29.081 GB200-hours vs 1,629.392 s and 28.081 for direct and 1,471.209 s and 25.248 for the matched 65K control. The separate two-stage split uses 1.0024× matched FLOPs.

The regression suite through periodic training passed 925 tests with one skip. D2048 direct training continues from update 128 to 1,833.

### 2026-12-24 11:42 UTC - How much of a width difference survives reshuffling?

At 64 updates, the full-history vs 65K-cut gain at D1536 is roughly twice the effect predicted from the two smaller widths. D2048 achieves only 48% of its prediction. The four widths use different parents and some training data differs too. Measure reproducibility at each width with the *same* checkpoint initialization and two additional data shuffles, 262145 and 262146. This isolates extension variability conditional on one pretrained model and one 65K run per width.

Pair full and cut on identical rows within each seed and width. Use the same long sampling weight, learning rates and 64-update direct 262K schedule, mean over 8/16/32/64 as primary and raw endpoint as a sensitivity. Use `seed_effect --recipient d1536 --panel cross`, with and without `--exclude-overlap`. Predict the two-new-seed mean effect using the same width's first measurement, the mean of the other three widths' first measurements, and their midpoint. Add `--verify` when that width completes and `--paired-widths` when all complete. Compare G64 and full loss and retain the shorter losses. In particular, check the sign of the D1536 excess over its three peers for each new seed. Three paired runs give only two degrees of freedom for the estimated standard deviation. Use paired document intervals conditional on these runs. This tests reproducibility given an original measurement at every width.

**D2048 split at 64.** Give the 65K leg the first half of the FLOPs. Average the same three early saves with the terminal 262K save. On 159 the G64 change vs continued 65K is .000270 (.000573 on books and −.000032 on code), against .000927 predicted. Full improves just .000180 vs .000457 predicted. Raw gains .001052 but costs .000783 full. Halving the final weight predicts +.000135 G64 and −.000090 full. Forecast SHA-256 `98f2fcd552f02532d9ef12aeb73ebcca28a92c4704c1ada07f9d2d56898eea60`.

**Distant mentions.** The initial preflight failed the minimum 2,048 queries at both D1024 (1,937 in 552 fragments) and D1536 (1,875 in 547 fragments). Only .0455% and .0440% of total loss weight would move. There were no duplicate queries, nearby surviving copies in the far arm or changes to the evaluation anchors. Skip that recipe. Test the entire band visible at 64K but outside 4K as the near condition. Keep the minimum support and every validity check unchanged.

### 2026-12-24 11:46 UTC - Does long training improve the use of true evidence on 192?

The [D1536 handoff forecast](https://github.com/marin-community/marin-logbooks/blob/9befa861661b1da0e9f9ff52cf0a59cb571ba19e/logbooks/169-mochiko-context/notebook.md#2026-12-24-1116-utc---does-one-full-context-batch-in-two-suffice) predicts +.000602 G64 on these documents, with no change in the benefit of true history. Verification exactly reproduced the forecast. Measured G64 increases .001037 [.000795,.001269] vs resetting every 65K during the second leg. The increase in true benefit is −.000148 [−.000391,+.000082] and the reduction in distraction is .001186 [.000931,.001437]. Here true benefit compares full with unrelated prior text at the same token length. We cannot conclude that access improved retrieval from this panel. The decomposition depends on the distractor distribution.

**New preflight.** Run `displacement_audit --size d1024 --near-window recent64 --corpus` with the seven 262K panels and repeat at D1536. The entire near passage must fall within the 65,536-token history but outside the 4,096-token history. Use gaps of 4,224 to 65,440 tokens. Keep the far window, cue, dose, acceptance thresholds and all target constraints fixed. The original synthetic fingerprint reproduced. All eleven transformation tests passed.

**Repeat forecasts.** For full vs cut at 64, primary own-width G64 in ascending widths is .001823, .001564, .003442, .001087. The midpoint with the other widths' mean gives .001927, .001841, .002466, .001682. Compare how much of the D1536 excess over .001491 persists. The D1536 predictions have SHA-256 `870e2c9c1ae8036bc8bfe7093ceab067f8122c7909754759e09be959aa7336fa`. At D2048 `bbcf9067b68ff632cc585fbe266d31a5faa31aefad598975457b38edbc23a123`. The 110 training and averaging regression tests and ten forecast tests passed.

### 2026-12-24 11:49 UTC - Check actual exposure on the three paired shuffles

Run `repeat_audit --size d1024 --corpus` with the seven 262K panels and repeat at D768, D1536 and D2048. Read the full and fixed-boundary training data independently at the original and two new seeds without changing the inputs. Require identical tokens, loss weights and source ordering for each pair, and verify the 65K boundaries. Each pair has 1,024 rows of 262,144 tokens. Measure the share of supervised weight with history beyond 64K, 128K and 192K, training source mix, shared and repeated rows, and exact 64-token evaluation overlaps. Keep pre-existing overlaps in the descriptive replication and remove affected documents for a sensitivity before interpreting them. Exact anchors cannot detect all near duplicates. Sixteen CPU tests passed.

At D2048 and 64 the 65K-first split mean over the second leg changes full/G64 by −.000556/+.001444 vs continued 65K on 159. Its worst aggregate short increase is .001189 at 16K. Averaging at aligned budgets instead gives −.000180/+.000270 and worst aggregate short cost .000313. On the 24 books at 128 the aligned version improves full .001068 and G64 .002406 for .001338 extra 64K loss. The stronger result on a small set is not enough to pick a training path.

### 2026-12-24 11:52 UTC - Define a stricter exchange subset and choose the next preflight

A swap can require a long common suffix beyond the nominal 64K cutoff. One pair on the separate projects panel adds 159,837 UTF-8 bytes. Test sensitivity with `switch_history --recipient d1536 --max-bridge-bytes 4096 --fresh --verify` and repeat without `--fresh`. Use only complete pairs under the cap in both directions for calibration and estimation. Report counts. Preserve ordinary contrasts on their original documents. This is a retrospective sensitivity using the same cutoff as the earlier exchange analysis.

**Moving a mention.** D1536 passes the wider-window audit with 2,762 distinct queries across 615 fragments. The far arm puts these earlier mentions entirely beyond 65K and the near arm within 65K but outside 4K. An estimated .0648% of total supervised mass moves. D1024 has 2,873 queries but two selected query neighborhoods intersect the known evaluation anchor. Neither the overlap itself nor the weights on those anchor tokens change. The [predeclared rule](https://github.com/marin-community/marin-logbooks/blob/cb20c9a34cccc2e1d501efb7c68a47ae0c3c7491/logbooks/169-mochiko-context/notebook.md#2026-12-24-1135-utc---can-we-train-the-model-to-recover-a-specific-distant-mention) rejects this arm. Do not train it.

Try D768 at the original data seed and D1024 at 262145 only, the first planned repeat for which a matching unchanged run is also planned. Keep D1536 and D2048 at the original shuffle. Require the same CPU checks independently for each. Do not pick individual training examples using the evaluation set. Proceed at widths which pass. Record the change of shuffle when assessing any transfer.

### 2026-12-24 12:02 UTC - Exposure by width and two measured interleaving clocks

The twelve full and fixed-cut training streams passed the paired token, weight and boundary checks. Each pair of shuffles shared at most two unique rows out of 1,024. D768 had 7–15 duplicate rows per shuffle, D1024 had 0–4, the two larger widths had none. Only D1024 at 262144 and 262146 hit a known evaluation project. Keep the original descriptive comparison and drop the project in the sensitivity.

| Width | Weight beyond 64K | Beyond 128K | Beyond 192K |
| --- | ---: | ---: | ---: |
| 768 | 35.7–37.1% | 18.3–19.3% | 8.2–8.4% |
| 1024 | 34.1–35.7% | 17.1–18.7% | 7.3–8.1% |
| 1536 | 34.6–35.0% | 17.2–17.8% | 7.3–7.7% |
| 2048 | 34.6–35.1% | 17.3–17.7% | 7.3–7.7% |

The large D1536 effect is hard to explain by history exposure alone. For the separate mention treatment use `train --move-mention far` or `near` on the 64-update direct recipe after preflight, adding `--data-seed 262145` at D1024. Use `displacement_effect --panel cross --recipient d1024 --exclude-overlap --swapped`. Compare both controls for the four-save mean and require the [earlier thresholds](https://github.com/marin-community/marin-logbooks/blob/cb20c9a34cccc2e1d501efb7c68a47ae0c3c7491/logbooks/169-mochiko-context/notebook.md#2026-12-24-1135-utc---can-we-train-the-model-to-recover-a-specific-distant-mention). Recheck using just the exchange pairs with 4,096 or fewer additional shared bytes in each direction. The paired block analysis and ordinary document analysis have separate uncertainty estimates.

**Time through update 64.** D768 full training took 554.788 s. Every second update took 420.349 s vs 459.248 predicted (1.320× vs 1.208×). Every fourth took 389.205 s vs 411.478 predicted (1.425× vs 1.348×). Including training from 4K the speeds are 1.071× and 1.089×. Wait for held-out loss before claiming any saving at matched quality. Direct D2048 at 256 took 3,319.101 s vs 3,308.326 predicted, using 56.365 vs 56.509 GB200-hours.

**Three D2048 paths.** At 128 the 262K mean vs training at 262K with 65K boundaries improves full by .002061 and G64 by .001538 on 159. The forecast carrying 64 forward predicts .001181 and .001087. On 108 real MRCR targets, full answer loss improves .000579 [.000437,.000724] for the aligned split vs continued 65K at matched FLOPs. Direct 262K improves .001613 [.001260,.001974] there.

**D1536 evidence exchange.** After the 4,096-byte cap, 152 documents remain on development and 186 on replication. Longer training histories increase the benefit of true vs unrelated history by .000329 [.000054,.000611] and −.000171 [−.000417,.000076]. Reduced distraction accounts for .001097 and .001205. The small benefit on development fails to repeat.

### 2026-12-24 12:11 UTC - Speedup on D768 costs too much on books

Both interleaving schedules fail at D768. Full history every second batch saves 24.2% of elapsed 262K training time. Books lose .000702 on full and .000803 on G64. Code loses .000417 and .000485. About 1% of joint document resamples pass all checks against full history. Every fourth batch loses .000986 on full and .001020 on G64 in aggregate, with no passing draws. Half of updates retain 64.7% of the full-minus-cut gain. One in four retains 44.1%.

**D1024 before scoring.** Transfer from D768 predicts .000646 full cost and .000568 G64 loss for every other batch, .001018 and .000896 for every fourth. The primary proportional rule predicts .000889 and .000782, .001333 and .001173. Expect 1.217× and 1.365× marginal elapsed speedups, neither within the loss limits. SHA-256 `7bdd80b767fd925b8c9e4287a08ad84f4d284829645d635f16f6c1305281d9bd` and `8897743bf99abd373b713a5dbdea3bc0c84256a3e648fb5a671e6451841f689b`.

**Mention treatment.** D768 and D1024 have 9 and 1 repeated rows with 45 and 5 duplicate queries. Skip both widths. D2048 passed on 2,796 distinct queries in 612 fragments at .0656% of total weight moved. Start at D1536. All 187 training and averaging tests and 31 comparison tests pass.

**D1536 shuffles at 256 in the 65K phase.** All three development comparisons prefer 16×. The separate panel prefers 8× twice. The 8× minus 16× full difference averages +.000635 and −.000071 vs −.000116 and +.000087 forecast. Both decisions missed. At 512 predict +.000287 and +.000131 (16× twice). SHA-256 `6ac056718af79c45c1d68e306fa08a04cfa3c1893f324848c5a320af29f57903`.

**D2048 through 256.** On 24 books G64 is .011395 vs .013795 forecast from the parent, .011662 from 128 using budget fractions, .010875 from 128 using the blend. On the 159 at 128, the aligned split vs matched changes full/G64 by −.000478/+.000598 with .000332 maximum aggregate short cost. The late mean improves full .001009 and G64 .001790 but costs .001428 at 16K.

**Inference clock.** On 16 books, median seconds over six warmed passes on four H100s were 41.745 for native, 42.013 for 4K and full, 45.856 adding conditional correction. On 16 code projects they were 41.728, 41.995, 45.620. The paired conditional/native ratios are 1.098× and 1.093×. This is teacher-forced scoring cost at 262K.

### 2026-12-24 12:15 UTC - Try cutting only one batch in four

Use `train --version 2026.12.23 --wandb-mode offline --size d768 --phase 262k --from-direct-65k --long-weight 16 --attention inherit --updates 64 --at-update 8 --at-update 16 --at-update 32 --cut-history-period 4 --run`. Cut the first batch out of four, preserving full history for the next three. This changes exposure and the phase of the update cycle together. Start on 159 and apply the same per-source criteria as for the [less frequent schedules](https://github.com/marin-community/marin-logbooks/blob/2a6d264841ddaa347926753a37a970f3656d7067/logbooks/169-mochiko-context/notebook.md#2026-12-24-1211-utc---speedup-on-d768-costs-too-much-on-books).

Predict using a quarter of the cut minus full effect. Compare a square-root response and interpolation halfway from the observed every-other-batch schedule to full. At larger widths also transfer from smaller widths with the same training change. Use `periodic_effect --panel cross --recipient d768 --cut-period 4` first without then with `--verify`. Forecast elapsed and allocated time using 3/4 of the full cost plus 1/4 of cut. The 58 focused training tests and eight analysis tests passed.

**D1536 at 512, 65K.** On 79 documents the three-shuffle mean full loss for 8× minus 16× is +.001046 vs +.000287 predicted. On the other 238 it is −.000005 vs +.000131. The rule picks 16× for both while 8× wins narrowly on the second. At 768 predict +.000443 and +.000106. SHA-256 `7c22f01adf77fb76e0daa87bfe2d0d8daf995a1f019e21e0f136e54eedc501e3`.

### 2026-12-24 12:23 UTC - A three-point log fit lands at 256, with a caveat on quality

D2048 direct raw, 96 books and 63 projects. Among the rules frozen before scoring, the recipient log fit through 128 and the fraction transfer from parent have worst error under .0005. Excluding the project makes the latter .000504. The nearest and shared slopes do worse. The top model's actual G64 already exceeds the earlier saturation forecast for 1833 (.018558). The saturation model is still subject to checkpoint noise.

| Forecast for 256 | Full loss | G64 | Worst error on five metrics |
| --- | ---: | ---: | ---: |
| Absolute log width | .461992 | .016651 | .012322 |
| Log width, parent change | .467514 | .023303 | .004623 |
| Mean change, matched fraction | .471048 | .019102 | .000495 |
| Blend from 8/16/32 | .473566 | .017260 | .002023 |
| Blend from 32/64/128 | .472369 | .018366 | .000827 |
| Shared slope on G64 from 32/64/128 | .472575 | .017921 | .001032 |
| Saturation from 32/64/128 | .472414 | .018082 | .000871 |
| Local log from 32/64/128 | .471947 | .018634 | .000404 |
| Measured | .471543 | .018680 | |

This is a comparison of multiple precomputed forecasts. Use the local log as the next prospective three-save test from 64/128/256 to 512, then from 128/256/512 to 1024 and 256/512/1024 to 1833. Preserve the earlier horizons and compare all alternatives. Use `doubling_262 --recipient d2048 --origin 256` and `horizon_262` with the same arguments, checking the overlap sensitivity. The extended window tests pass (26 tests).

**Absolute quality.** Measured G64 closes 26.7% [19.2,37.3] of the Qwen gap. Full BPB improves .001673 and 64K gets .001224 worse vs parent. Books close 39.5% and code 13.7%. Code full improves .000572 with an interval spanning zero. No resample clears every loss limit in both sources.

**Forecast the four-save mean.** For each metric add the mean minus raw effect at 128 to the raw 256 score. The mean uses updates 32, 64, 128 and 256. The [current scorer](https://github.com/marin-community/marin-logbooks/blob/9370619f0b7f92287a040f70ef55fb04d90b1090/logbooks/169-mochiko-context/temporal_mean.py) reads the first three from the pilot. On 159 predict .470102 full and .018247 G64, with worst short increase .000482 at 16K on books. SHA-256 `745e384238a39189fbcb88e21cc052e7f506772f1e044c4e9ce29844f2e064e2`. Also compare holding the 128 mean. The previous-step forecast needs the new raw loss. Do the same as the later raw scores come in, keeping 1833's separate prospective forecasts.

**D768 three full batches in four.** Primary forecast loses .000447 full, .000456 G64 and fails on books. The midpoint projects .000280 and .000322, passing on both. SHA-256 `2bec3f7ec90d24203414ce501fd015def8697365fd1e8a044b0ab675651839e8`. The elapsed forecast ratios are 1.094×, 1.098×, 1.106×, 1.127× in ascending width order.

### 2026-12-24 12:25 UTC - Predictions for the next three saves

D2048 direct, 159 documents. Fit through 64, 128, 256. The primary test of a new rolling log fit is the next observed doubling at 512. The later targets test extrapolation by more than one doubling. The endpoint forecast would still fall short of Qwen's .026635 G64. The blend averages the local inverse root with changes transferred at equal budget fractions.

| Step | Log full | Log G64 | Blend full | Blend G64 | Shared slope full | Shared slope G64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | .471142 | .019499 | .471095 | .019068 | .471721 | .018599 |
| 1024 | .470522 | .020279 | .471048 | .019377 | .471390 | .018930 |
| 1833 | .470001 | .020935 | .470500 | .019621 | .471113 | .019207 |

SHA-256 `40b53b37638b7dfcb09c1c13e003993d1377f3c993cd83f80bbdc8ec24694eed` and `652744340c3bf04648469b5b03d49bf85a775deba38f8f5307906df666efe562`. The retroactive 16/32/64 fit is a diagnostic.

**24 books.** Use `mean_262 --recipient d2048 --target 256` before measuring the mean, then add `--verify`. Hold each branch's update 128 change at 256, 512 and 1024 and compare to a zero change. The same procedure applies to `--recipient staged`. The resolver already chooses the correct physical checkpoints for each cross-run window. All 96 tests passed.

**65K at D1536.** The 768-step data-odds forecast picked 16× correctly on both panels in the three-run means. The full BPB advantage is .000073 on 79, .000379 on 238, against .000443 and .000106 predicted. The respective standard deviations across shuffles are .000717 and .000445. One of three orders on each panel prefers 8×. Near ties persist even after a long extension.

### 2026-12-24 12:30 UTC - Move a passage across the 64K boundary

Run `tile_audit --size d1536 --corpus` with the same seven panels as the [paired stream audit](https://github.com/marin-community/marin-logbooks/blob/ae2655e106eb617e4e8eab930300030fb8a52b26/logbooks/169-mochiko-context/notebook.md#2026-12-24-1202-utc---exposure-by-width-and-two-measured-interleaving-clocks). Repeat at D2048. Use the unchanged 64 batches with seed 262144. This is a training-data intervention designed to teach use of natural evidence substantially farther away. In each qualifying row take the last 128 Ki tokens of a long document. Keep its 24 Ki passage P, 4 Ki bridge Z and 36 Ki continuation Q. Rotate the first 64 Ki D among unrelated training cells in the same batch. Compare P D Z Q against D P Z Q. Q has identical location, targets, previous 4 Ki tokens and weights. P always lies beyond 64 Ki from the predictor in the first arm and within 64 Ki in the second. Mask every possible splice in both orders. The new document boundaries cost some longer histories.

Require Q to account for at least 5% of the overall supervised weight. Require no duplicate queries, duplicate rows or evaluation anchors, identical arm weights and token inventories and more isolated distant four-token returns including ones with a new follower. Require such novel returns linked to P in both code and other clusters. No evaluation text enters training. If both arms are viable, compare with the untouched stream and check swapped-history benefit separately. The effect could just be learning to ignore unrelated text. The 23 focused CPU tests passed.

**D1024 timing and quality.** Every second batch saves time by 1.345× vs 1.217× forecast, every fourth by 1.443× vs 1.365×. Including the shared parent the measured ratios are 1.039× and 1.047×. The half schedule loses .000756 full [.000536,.000979] and .000759 G64 on 159 vs always full. The quarter schedule loses .001109 and .001020. Neither qualifies.

**D1536 predictions.** On 159 predict full cost / G64 lost of .001799/.001721 (1/2) or .002699/.002581 (1/4). The learned fractions give .001486/.001422 and .002177/.002082. SHA-256 `2099bf8e80364bd2876c42355c98eb5594bbe317b023b110d7f8a3e1ac61bcd6` and `69f4e42505ace120382898016c1f4829f305bb0d7a8114cec7e46178837de5bd`.

### 2026-12-24 12:33 UTC - How often does the fourth point work?

On the paired 159, run `rolling_262 --through 256`. For each width starting at D1024 and each possible three-save prefix predict the next checkpoint, using all smaller widths as donors. D768 has no smaller donor. Report errors for exact doublings separately from shorter terminal intervals. Weight windows equally within each training trajectory, then trajectories equally. Check both absolute G64 and full errors, mean of the maximum absolute error over the five outputs and how often that maximum is ≤.0005 BPB. Resample documents jointly across windows, conditional on these runs. This retrospective comparison complements the [frozen 512 prediction](https://github.com/marin-community/marin-logbooks/blob/b8906b68c3b0b89450fee2683d5e5f2703bcb991/logbooks/169-mochiko-context/notebook.md#2026-12-24-1225-utc---predictions-for-the-next-three-saves). Repeat with the overlap project excluded and report the newly revealed target separately.

**Induction.** The history swap suggests that improved use of the correct prefix is much harder to obtain than reduced distraction. Test an extra read on the global attention layers of the frozen D768 direct checkpoint at 64. For each candidate value at j, match the current contextual key before convolution to the key at j−1 and read V at j. This tests whether a similar earlier context predicts what follows. Compare j−2 on the same allowed slots and the unmodified checkpoint. Exclude the first two value slots in each document. The original layer keeps full weight through 65,536 visible keys. Above that, the new read gets a share of ⅛ times log base four of visible keys divided by 65,536, reaching ⅛ at 262,144. Use an extra read per logical KV group, with no learned parameters. Measure any saving or cost separately.

Run `measure --stage ctx262k --size d768 --qk 1.48 --log-scale 16384 .2 1 --batch-tokens 16384 --induction-lag 1` with both ordinary and length-matched exchanged histories on the 96 books and 63 projects. Repeat for lag 2 and use the corresponding native control. Require .0005 lower full BPB and positive G64 change relative to both controls on each source, at most .0005 higher short BPB, .0005 extra benefit of the true prefix, and no higher loss on swapped history. Inspect the sensitivity to extra shared text beyond 4,096 bytes. This is an inference intervention. Keep it separate from all native training curves. The 31 inference tests and three rolling forecast tests pass.

### 2026-12-24 12:43 UTC - A faster schedule passes at D768

Three full batches in four yield **1.214× elapsed** vs 1.094× predicted and 1.202× by allocated GPU-hours for 64 updates at 262K on D768. Relative to always full on 159, averaging the four checkpoints costs .000222 full BPB and .000264 G64. The [proportional forecast](https://github.com/marin-community/marin-logbooks/blob/2b4ecf4bd6be051c6a5db7767ec0b1645b46dfbd/logbooks/169-mochiko-context/notebook.md#2026-12-24-1223-utc---a-three-point-log-fit-lands-at-256-with-a-caveat-on-quality) expected .000447 and .000456. Both sources pass all limits together in 88.6% of paired document resamples conditional on this training run. Repeat at D1024. The frozen proportional forecast predicts .000444 and .000391 costs there. SHA-256 `f885cff39a96366d71c5b565a9b549541ac69330a5bdb722e6dfaa923da5d19f`. The D1024 elapsed ratio is 1.220× vs 1.098×, or 1.027× including the common 65K run.

**Rolling forecasts.** Across 14 retrospective three-save windows with equal weight per width, the G64 mean absolute errors on 159 were .000246 for changes at matched budget fraction after the current measurement, .000322 for local log, .000469 for holding the last value, and .001710 for matched fraction from the parent. The first rule's paired differences vs hold and log are −.000223 [−.000276,−.000015] and −.000075 [−.000225,+.000040]. Only 32.2% of weighted windows meet all five .0005 limits vs 22.2% for log. Dropping the overlap yields .000241 for matched fraction. This is a pilot-based forecast, with no independent trajectory replicates in those intervals.

**D2048.** On 159 the four-save mean through 256 measured .471061 full and .018119 G64 vs .470102 and .018247 predicted. Against the 65K parent, full improves .002155 [.001506,.002818] and 64K worsens .000181. This closes 21.5% [15.0,30.9] of the Qwen gap, with .000753 cost at 16K on code. At 64, adding half the full-minus-cut change to the matched 65K mean improves full .000905 [.000649,.001176] and G64 .000768 [.000496,.001067] on 192. The result on 159 was .000932 and .000763. Three training runs cost 2.68× as much elapsed time as the matched control if run in sequence. Reweighting both sides of the 64 split changes full/G64 by −.000095/+.000088 vs −.000090/+.000135 expected. The ordinary matched model still wins on full and gain.

**Passages.** Both preflights passed. At D1536 and D2048 respectively, the continuation covers 6.798% and 6.866% of supervised weight with 68,133 and 70,710 additional novel distant returns in far vs near. Both have fewer than the unmodified stream. The modified arms lose all histories over 128 Ki and keep about 25% of weight beyond 64 Ki vs 35% originally. Compare far vs near to isolate the effect of the pertinent earlier text, and far vs unmodified to test usefulness. Run the [64-update pilot](https://github.com/marin-community/marin-logbooks/blob/73581b2734bbab365dc212651e1b541a5ce6e4f3/logbooks/169-mochiko-context/notebook.md#2026-12-24-1230-utc---move-a-passage-across-the-64k-boundary) with `--tile far` and `--tile near` at D1536. Use `displacement_effect --panel cross --recipient d1536 --treatment tile --swapped` with the same thresholds as the mention treatment. Also run the sensitivity without the overlapping project. The 31 focused training and averaging tests and nine comparison tests passed.

### 2026-12-24 12:51 UTC - Scale the attention learning rate with model size

**Hypothesis.** At a fixed 64 updates, the total scheduled MuonH rate falls by 3.85× from D768 to D2048. Try a larger relative update to global attention as width increases. The sum of rates is a heuristic for movement. Different widths need not change predictions by the same amount for the same sum. Keep the original optimizer and rates everywhere else. This is a speed and quality test at a common token budget. Over the entire 262K phase the larger widths have a larger total rate.

Take A as the sum through step 64 from `horizon_262._rates`. Multiply only global Q/K/V and output projection rates by the square root of A at D768 divided by A at this width, rounded to three decimals. Compare to a fixed 1.5× and the ordinary 1×. Use the direct 65K handoff, 16× sampling, inherited attention, original shuffle and batch, averaging 8/16/32/64. Report the raw checkpoint separately.

| Width | Native A | Scaled multiplier | Scaled A |
| --- | ---: | ---: | ---: |
| 768 | .047694 | 1.000 | .047694 |
| 1024 | .031277 | 1.235 | .038627 |
| 1536 | .018617 | 1.601 | .029806 |
| 2048 | .012394 | 1.962 | .024317 |

At D2048 this would approach the cumulative global rate of 128 ordinary updates (.024779). Require a fall of .0005 in full BPB, higher G64 and no more than .0005 higher short losses vs ordinary on each source, plus lower full and higher G64 vs fixed 1.5× for evidence that scaling helped. Use 159 then check without the overlapping project. Forecast each change at the next width as log multiplier times the mean change per log multiplier over both arms and smaller widths. Compare with copying arm effects and zero change. D1024 has no donors. The tests are prospective for the treatment. The panels and control scores have already informed the design. Use D1536 results to decide whether D2048 is worth the expense.

**Other tests.** At D1024, extra loss on blocks with many distant returns vs matched placebo changed full by +.000004 and G64 by +.000136 after excluding the overlap. The gain came from .000140 worse 64K. Transfer predicts +.000004 full and +.000138 G64 at D1536, SHA-256 `7981ca2b8899b2f9228843dd53cfd8a7aad8a4a2debe303928e9b249eb095dfc`. Deprioritize this comparison.

At D768, the extra lag-one read improves full .000273 on 159. Lag two improves .000356. Both improve code and worsen books. Benefit from the correct prefix falls by .000422 [.000144,.000708] for lag one as the unrelated-prefix loss improves even more. Neither passes. Six synthetic analysis tests passed.

D2048 reached 512 direct updates in 6,198.101 s and 107.548 GB200-hours vs 6,200.326 s and 107.923 predicted. At D1536 full context every second or fourth batch took 880.355 s or 796.994 s. The incremental speedups were 1.248× and 1.379× vs predictions of 1.237× and 1.403×.

### 2026-12-24 12:54 UTC - Three full batches in four passes a second width

D1024 runs 1.220× faster by elapsed time and 1.214× by allocated GPU-hours at 64 updates. The time saving from 4K is 2.6%. The learned retention from D768 predicted .000271 full BPB cost and .000238 G64 loss. We measured .000274 and .000203. The worst of 4K, 16K, 64K, full and gain costs on either source was .000339. All limits held in 86.5% of paired document draws, 84.6% excluding the overlap. The raw endpoint also passes by point estimates. D768 and D1024 both warrant independent document checks. For each, predict on 192 with `periodic_effect --panel fresh --cut-period 4 --recipient d768` and then `--verify`, with no change to thresholds.

**Rate trials.** Use `train --version 2026.12.23 --wandb-mode offline --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --updates 64 --at-update 8 --at-update 16 --at-update 32 --global-attention-lr-multiplier 1.235 --run`, then 1.5. Apply the [table](https://github.com/marin-community/marin-logbooks/blob/7c234fbf3ebca91bdf05982b345d9ae3483c79f1/logbooks/169-mochiko-context/notebook.md#2026-12-24-1251-utc---scale-the-attention-learning-rate-with-model-size) for later widths. Use `global_rate_effect --panel cross --recipient d1024` with and without `--exclude-overlap`. Add `--verify` after scoring, then forecast the next width. All six plans matched, 30 training and averaging tests and four analysis tests passed.

### 2026-12-24 13:04 UTC - A second prediction and forecasts for the weight means

D2048 direct at 512, raw on 159. [At 256](https://github.com/marin-community/marin-logbooks/blob/b8906b68c3b0b89450fee2683d5e5f2703bcb991/logbooks/169-mochiko-context/notebook.md#2026-12-24-1225-utc---predictions-for-the-next-three-saves) the log fit looked good. Now it misses the 64K loss by +.000555. Forecast minus measured G64 is +.000590 [−.000165,+.001303]. Holding the gain misses by −.000230. The blend wins this window. With the overlap excluded the maximum errors are .000638 for log, .000135 blend and .000503 fraction.

| Method | Full | G64 | Max error |
| --- | ---: | ---: | ---: |
| Last value | .471543 | .018680 | .000366 |
| Three-point log | .471142 | .019499 | .000643 |
| Matched budget fraction from 256 | .470691 | .019006 | .000486 |
| Shared slope | .471721 | .018599 | .000544 |
| Blend | .471095 | .019068 | .000159 |
| Observed | .471177 | .018910 | |

The raw checkpoint closes 28.8% [20.3,41.1] of the initial G64 gap to Qwen. The 64K loss increase accounts for .001088 of .003128 gained. Code full improves only .000539 [−.000479,+.001503]. At 1024 the next log forecast is .470205/.019427, blend .470942/.019216. At 1833 the same fit yields .469516/.019802 and .470318/.019444. Predictions SHA-256 `07468e0084e4ce7c399a3b5dd63cb07b1e73ca70986764fa6d76d9da2905fb45`.

**Four-save means.** On 192 the 256 mean closes 18.6% [12.9,25.5]. It costs .000670 on code at 16K. On 159 the forecast carrying the effect of averaging at 256 onto raw 512 is .470694/.018349. Also fit each loss directly using ordinary least squares against log steps on mean saves at 64, 128 and 256, then roll forward. Compare to inverse root and holding steady. Keep the two panels separate. The 159 mean evaluation at 512 is already running. The 192 counterpart has yet to launch. Freeze predictions here before opening either outcome.

| At 512 | 4K | 16K | 64K | Full | G64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 159 | .516524 | .506137 | .489095 | .470710 | .018385 |
| 192 | .497757 | .486626 | .474632 | .459271 | .015361 |

**Real MRCR.** The direct weight mean on the balanced 108 at 128 has full answer BPB .011976, PPL 1.04084 and 4K BPB .415298. Hold all three for 256. Then fit log steps using 64, 128, 256 and test 512. Compare models in BPB on identical answers. The Qwen levels are .028671, 1.09880 and .494413. Its larger gain on MRCR coexists with worse loss in both conditions.

### 2026-12-24 13:10 UTC - Does recent context advantage persist on training data?

The density test improved G64 by worsening the shorter loss. Instead of counting repeated strings, ask the training model where it has just benefited from long history. Before training a treatment, run `train --version 2026.12.23 --wandb-mode offline --phase 262k --from-direct-65k --attention inherit --long-weight 16 --size d1024 --data-seed 262147 --updates 8 --evidence-loss audit --run`. This separate audit shuffle uses the ordinary training gradient. Each batch is measured before it updates the model. Use a second forward pass with extra cuts spaced 65,536 tokens apart with phase from the first 64 tokens in the row. Keep actual document boundaries. The cut branch is detached.

Among supervised same-document predictors with over 98,304 visible keys and at least 49,152 after cuts, score g as the clipped [0,1] sum of the previous 64 supervised cut-minus-full losses, each clipped to ±1 nat, divided by four. Missing labels contribute zero. Compare the same gate delayed by 2,048 tokens and the opposite sign of the current gate. Check the difference in *subsequent* loss, weighted by each gate's mass. Proceed only with positive mass for both gates and higher aggregate advantage for current than delayed. Inspect by step, inspect actual loss mass moved and look for routing or numerical pathologies. Eight batches assess feasibility and do not establish transfer.

For the treatment, multiply the full cross entropy by (1 + 2g) / 1.04. Fix the denominator at a prior 2% gate share to keep future labels out of earlier weights. Record any drift in total mass. Compare current and delayed at the same tokens with the unchanged seed 262145 control for 64 steps. Require .0005 lower full BPB, higher G64 and at most .0005 worse short losses against both controls on both sources, plus .0005 extra true-prefix benefit vs delayed and no worse exchanged loss. Confirm with the overlap excluded. Include all additional forward and projection costs.

**Checks.** Three focused tests compare gradients to CPU references, test sharded boundaries and vary a suffix. The toy model audit reproduces the state, loss and router updates. D1024 CP8 and D1536 and D2048 CP4 CPU shape traces passed, as did 46 training and averaging checks. GPU memory and time remain unmeasured. The separate `mean_doubling --origin 256 --panel cross` analysis and its fresh counterpart reproduce all [ten forecasts](https://github.com/marin-community/marin-logbooks/blob/dcece640534f8ca41975afdb3db2c42a626f3b4c/logbooks/169-mochiko-context/notebook.md#2026-12-24-1304-utc---a-second-prediction-and-forecasts-for-the-weight-means) to the displayed precision.

**Interleaving.** At D1536, half of batches full lost .000415 full BPB and .000236 G64 on 159 vs .001799/.001721 predicted by proportional exposure. Books lost .000585, just outside the limit. A quarter full lost .000760 and .000666. For three quarters at D1536, proportional predicts .000900/.000860, fitted fraction .000515/.000493 and the midpoint .000207/.000118. SHA-256 `4ca88b77563083d63ca34d02f2465a5097cf937e427640bf432e616d89d4ef06`. At D2048 the fitted rule selects half of batches full over a quarter. Predicted loss on books is .000356 vs .000639. SHA-256 `75e9a12b7c1fa6092eede8b7c73378ea82b9038f2758f06a0bc3c7937029f360` and `e8c1d217a1e7f84b4f942961321e189a91c1bdd05f291877b1a81d20a4bdf582`. This forecast needs both ordinary and cut measurements at the target width. Keep their pilot costs separate.

### 2026-12-24 13:17 UTC - An independent speed check is close to the boundary

The three-in-four D768 run on 192 has .000470 full loss cost and .000417 G64 cost vs .000531 and .000449 predicted. The midpoint with every-other-batch training predicted .000459 and .000375. Both sources pass by point estimates. Books lose .000498 G64, leaving about .000002 margin. Only 22.8% of paired document draws clear every check, down from 88.6% on 159 for the same model. Do not rely on the observed 1.214× elapsed saving without checking uncertainty. Repeat at D1024.

On 108 real OpenAI MRCR targets the D2048 direct mean at 256 scores 1.040712 answer PPL, .011939 full BPB vs .011976 at 128. The change −.000036 [−.000155,+.000075] is consistent with no improvement. The level on 4K is .415275 BPB. For 512 fit y against log steps using the last three means, giving mean(y) + y[256] − y[64]. Expect .011926 full, .415489 on 4K, .403563 gain and 1.040665 full answer perplexity. Pool answer losses by bytes first and use the fixed Marin byte/token ratio to recover perplexity. SHA-256 `304d24a823ed984f43dac8ed26dbbbc5b3d3f92b5e236cec976a78759d1b2bd0`. Compare with holding 256. This series is easiest to predict where the curve barely moves.

### 2026-12-24 13:34 UTC - Three weight means predict the fourth more closely

D2048 direct 262K. Using the [earlier prediction](https://github.com/marin-community/marin-logbooks/blob/dcece640534f8ca41975afdb3db2c42a626f3b4c/logbooks/169-mochiko-context/notebook.md#2026-12-24-1304-utc---a-second-prediction-and-forecasts-for-the-weight-means), fit log steps on the four-save weight means ending at 64, 128 and 256. At 512, the worst absolute error across 4K, 16K, 64K, full and G64 is .000496 on 159 vs .000847 for holding. It is .000512 after excluding one project. On 192 it is .000329 vs .000366 for holding. Inverse root gets .000269 on 192.

| Documents | Full forecast | Measured | G64 forecast | Measured | Full improvement vs 65K | G64 gap to Qwen closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 159 | .470710 | .470214 | .018385 | .018585 | .003002 [.002299,.003745] | 25.8% [18.5,36.3] |
| 192 | .459271 | .459396 | .015361 | .015033 | .002165 [.001513,.002826] | 20.0% [14.0,27.3] |

The 64K loss improves by .000199 and .000192 respectively. On code the 16K loss rises .000560 and .000851. All quality conditions together hold in 13.3% and 7.0% of paired document draws. At 1024 the next log fits predict full/G64 .469721/.019095 and .459182/.015331. SHA-256 `a89e725a1670625ba7888b64ee8fcb75d5fb916fc977c6d0a3948cba8d113f9b` and `1a4d89ae35333e354ade02d8193965efcb3305724fec360ff9c1293fb460112e`.

**Transfer across parents.** Test whether the change in the direct run predicts the change from the staged handoff. Use `recipe_262 --panel cross --origin 128 --target 256 --mean`. Also run 512 and both targets on fresh. Repeat on cross without the overlapping project, and on raw cross without `--mean`. Only `--verify` reads the staged target. Full transfer adds the observed change in the direct run to the staged starting point. Compare with carrying half or none of the initial difference, holding the latest staged value and, when available, extrapolating staged saves alone. This requires direct scores at the target. Ten synthetic tests passed.

| Staged mean | 256 full | 256 G64 | 512 full | 512 G64 |
| --- | ---: | ---: | ---: | ---: |
| 159 | .471824 | .017398 | .470978 | .017864 |
| 192 | .460678 | .014217 | .460378 | .014352 |

SHA-256 for 159, 256 and 512 in order, `dfaa92c1d880aaebe7f187348282af77e3f8e90427c324f0d4143f800d816ad2` and `e669d05770691e3bd6b784beb11b7de73546390631008b68334164fca06c8e3e`.

**Moving mentions.** At D1536 placing an earlier mention outside 64K vs placing it within changes full by −.000040 and G64 by +.000065. Relative to the untouched stream these are −.000109 and +.000215. Benefit from the correct prefix changes −.000065 [−.000272,+.000129] vs near. Dropping the overlap gives −.000035 [−.000238,+.000159]. Deprioritize this recipe.

**Evidence audit.** The first D1024 GPU test failed before the first update. An unplaced zero auxiliary loss let donation reuse device router buffers for same-shaped pinned optimizer output. Specifying replicated placement restores correct memory kinds in a minimal eight-device CPU reproduction. Retry the unchanged plan with this fix. No training checkpoint was written by the failed job.

### 2026-12-24 13:41 UTC - Better likelihood on the balanced MRCR panel

At 512, D2048 direct with weight averaging scores 1.039619 answer perplexity on 108 real MRCR conversations vs [1.040665 predicted](https://github.com/marin-community/marin-logbooks/blob/64e23c634e2e4f2f46e656fa5c730ade0c086be2/logbooks/169-mochiko-context/notebook.md#2026-12-24-1317-utc---an-independent-speed-check-is-close-to-the-boundary) and 1.040712 for holding. Its full answer loss falls .000314 [.000187,.000441] BPB from 256. The 2/4/8 needle changes are −.000094, −.000452 and −.000413. The same targets with 4K history average .415420 BPB. At 1024 expect full .011496, 4K .415453, gain .403957, perplexity 1.039171. SHA-256 `51ac768568e270a1ccc303973dc5c0d986aadab3a544d3ed179313219ab4e9ec`.

**Global attention.** At D1024 using 1.235× on the global projections shifts full −.000040 [−.000186,+.000105] and G64 +.000090 [−.000104,+.000280] on 159 vs ordinary. The 1.5× arm shifts them −.000117 and +.000100. The latter helps books and hurts code on both metrics. Neither reaches the threshold. The D1536 forecast for 1.601× is −.000113/+.000158 and for 1.5× −.000097/+.000136. SHA-256 `e615946b03b0bf4b941a686e99a741270b2854b9f9b5f1c9628c4ad50bd384e6`.

**Interleaving.** At D1024 on 192 documents the proportional rule predicts a .000435 full loss cost and .000303 G64 lost for three full batches in four. The fitted fraction gives .000407/.000283. The midpoint of full and half gives .000374/.000243 and is the only one that predicts a point pass on books. SHA-256 `9f24e157ec81a5b896e5c54f136175ffa51576ba542e9302751f9383c4ed2f12`.

**Evidence test.** Use `evidence_effect --recipient d1024 --panel cross --swapped` and repeat with `--exclude-overlap`. The two comparison arms must use the same shuffle as the treatment. Measure the matched displacement of G64 and full against the original and the delayed control. Use both whole exchange blocks and those with at most 4096 additional shared bytes. The CPU placement and training checks passed, as did 15 analysis and displacement regression tests.

### 2026-12-24 13:45 UTC - Can the handoff protect short histories?

**Audit passed.** With the [placement fix](https://github.com/marin-community/marin-logbooks/blob/928d329bec87baeaaea122132fbad16badcca82d/logbooks/169-mochiko-context/evidence_loss.py) and separate D1024 training shuffle, subsequent advantage averaged .21176 nats weighted by the current gate, .12455 delayed, .03798 over all eligible labels and −.00317 for the negative gate. Current beat delayed on all eight updates. The weights would move 1.94% and 1.95% of CE mass with .981 of the original total. No expert drops in the cut pass. Proceed under the [original rule](https://github.com/marin-community/marin-logbooks/blob/64e23c634e2e4f2f46e656fa5c730ade0c086be2/logbooks/169-mochiko-context/notebook.md#2026-12-24-1310-utc---does-recent-context-advantage-persist-on-training-data), 64 updates on shuffle 262145. This checks predictability in training data. Held-out gains and extra cost remain open.

**Handoff test.** At the 95, 254, 754 and 1833 budgets shrink the FP32 four-save mean one quarter toward the direct 65K parent. Also try keeping the entire global Q/K/V/O change with all other parameters shrunk as before. Correct router biases first. At D2048 also test 512 and 1024. Both variants require one native forward. On each source require .0005 better full BPB, higher G64 and at most .0005 worse short losses vs parent, plus at most .0005 cost on both full and G64 vs mean.

Use `handoff_effect --panel cross --recipient d768 --target 95` and repeat at each width. Forecast a quarter of the change from mean back to parent. For preserved projections predict the same short changes but unchanged G64, hence full changes as much as 64K. Compare with zero change. Score using `handoff_mean --stage ctx262k --size d768 --parent-checkpoint "$PARENT" --checkpoint "$LAST" --steps 11692 11708 11740 11771 --scope all --qk 1.48 --log-scale 16384 .2 1 --corpus "$PANEL" --out "$OUT"`, then `--scope preserve-global`. Apply registered temporal windows at larger widths. Verify with `--verify` and repeat without the overlapping project. Replicate D2048 on 192. Twelve model and eight analysis tests passed.

**Staged predictions.** On 159 from raw saves through 128, expect .471569 full and .018380 G64 at 256, .471203/.018610 at 512 using measured direct changes. Fitting log steps on staged alone gives .471483/.018637 and .470447/.019488. SHA-256 `b8cc39bb1c37d53554f4fbaa071887e456ffaed48aa4b4d6285088f9a9182c44` and `7203eefd8f982e055ffd220ef1d17d1740ac29f28bb27f6492f926a84070f37e`.

### 2026-12-24 13:57 UTC - A faster schedule and a remaining retrieval gap

**Three full batches in four.** On 159 at D1536, the 64-update weight mean costs .000130 full [−.000044,+.000306] and loses .000051 G64 [−.000151,+.000257]. Both sources stay within all limits in 99.25% of paired document resamples. The midpoint predicted .000207/.000118. The proportional estimate of .000900/.000860 was too pessimistic. The time ratio is 1.134× vs 1.106× forecast, 1.135× in allocated GPU-hours, and 1.010× elapsed with the common 65K parent. All three H100 widths qualify here. On 192 at D1024 full costs .000328 and G64 drops .000187. Books cost .000482 and 53.0% of resamples clear all limits. The result is close to the boundary on the second panel.

**Beyond 64 updates.** Repeat at D768, D1024 and D1536 through 95, 254 and 754 updates, and test D2048 at 256. Start afresh at the same direct 65K checkpoint with the original schedule and long sampling weight. Reset at the first update and every fourth thereafter. This gives 71/190/565/192 full batches. Use the [original rate command](https://github.com/marin-community/marin-logbooks/blob/fe1f2e6cde2b6b2fe140a44c1ce946d5737804be/logbooks/169-mochiko-context/notebook.md#2026-12-24-1254-utc---three-full-batches-in-four-passes-a-second-width), replacing the global multiplier option with `--cut-history-period 4`, setting `--updates` to each endpoint and `--at-update` once for each earlier save in `chunk_boundary.long_cut_saves`. D2048 alone uses `--accelerator GB200`.

Forecast with `long_interleave --panel cross --recipient d768` and analogously for other widths, with and without `--exclude-overlap`. Carry the 64-step difference from full to the endpoint. Compare to half the difference, zero and the change from full to 75% as many updates on the measured raw trajectory. Require no more than .0005 loss cost or gain lost on either source. Add `--verify` after evaluation. Forecast elapsed and allocated cost by multiplying same-width full costs by the measured 64-step three-in-four to full cost ratio. This assumes time scales alike despite startup, checkpoints and different job boundaries. Test that assumption against the permanent save time. Sixty-seven training and averaging tests plus six forecast tests passed.

**Where the gain comes from.** At D2048 step 512 on 159, full BPB drops .003002 vs the 65K handoff. After replacing the older text with a length-matched unrelated prefix it drops .002911. Improvement in the benefit of the true text is .000091 [−.000602,+.000767] and the cost of the distractor falls .002711 [.002152,.003292]. Thus about 97% of the .002803 G64 increase comes from the latter at the point estimate. Retaining only the 152 short-bridge observations gives .000056 and .002719. Qwen's .008051 G64 advantage divides into .006802 [.003498,.010593] more benefit and .001249 [−.000494,.002632] less distraction. Neither mechanism by itself determines absolute loss. Repeat on 192. As before, inference swaps the older text in memory. No second set of prompts needs to be uploaded.

### 2026-12-24 14:01 UTC - Longer three-in-four forecasts

Carry the 64-step difference over to the same width's full budget on 159. These are estimates of the counterfactual schedule given the measured full-history path. All three point forecasts pass. A local model where all that matters is the number of full batches predicts three failures. The disagreement is material for budget selection.

| Width | Updates | Full forecast | G64 forecast | At 75% progress, full / G64 | Predicted vs original seconds | Predicted GPU hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D768 | 95 | .670874 | .018497 | .671790 / .018719 | 585.70 / 710.79 | 2.334 |
| D1024 | 254 | .591471 | .018342 | .591592 / .018332 | 2231.63 / 2723.51 | 9.680 |
| D1536 | 754 | .524066 | .018022 | .524484 / .017898 | 9170.68 / 10398.79 | 80.937 |

Predictions from [long_interleave](https://github.com/marin-community/marin-logbooks/blob/51f7b0512a0eeae755257ecd0a4a81aa281117e2/logbooks/169-mochiko-context/long_interleave.py). SHA-256 in width order `5af1acfc02b98d7997bbcbff0440ddfc653fcf534d1a076dfc226fba0f7a4eea`, `3a072963fc6ace56e61356301a2c120485b29a295ce5c7230912ddb26f0ca0ff` and `a06ab1e6878eed20c903bf98d5764e35cee51a379289f680e1b3fe8b4d765cb5`. Compare elapsed and allocated clocks separately. The short full runs saved more early checkpoints than the short interleaving pilots. The longer comparison matches those saves.

**Handoff forecasts.** At D2048 512, moving a quarter of the way to the parent predicts .000751 full cost and .000701 G64 loss on 159, .000541/.000493 on 192. Keeping global projections at their learned values predicts .000050 and .000048 full costs with no G64 loss. Both predictions miss at least one per-source limit. SHA-256 `577413ebff2177ca7265b2b2af85eb9cc5c1b4c220cd6e41cbfd280876ccda70` and `3cffe33d82757fa0ad536fb516fbc32adf777cf1e906712c675870069ca816f3`. On 159 the predicted full costs for keeping the learned projections at D768, D1024 and D1536 are .000703, .000551 and .000235 respectively.

### 2026-12-24 14:09 UTC - The new documents confirm a drop in distraction

At 512 on 192, D2048 gains .001973 [.001386,.002577] over the 65K handoff. Replacing the distant prefix with unrelated text now costs .002649 [.002021,.003278] less. The benefit of true over unrelated text **falls** .000676 [.000089,.001288]. On 186 retaining only short bridges this fall is .000659 [.000064,.001277]. Books drive it, −.001446 [−.002581,−.000353], vs code +.000093 [−.000343,+.000517]. On 159 the changes in true benefit were +.000252 on books and −.000069 on code. Both panels show a large and similar fall in distraction. A consistent loss of true benefit across panels is less clear.

**Extrapolation.** Test the decomposition by width at the 65K parent, direct 64-step mean and full-budget mean. Compare on 159 with `--conditions swapped --length-matched-swap`, the same pairing as before. Include the 4,096-byte bridge check. Hold benefit fixed from 64 to the endpoint and predict the fractional fall in distraction from smaller widths. Within each source use the sum of smaller-width drops divided by the sum of their 64-step costs, clipped to [0,1] or zero for a non-positive denominator. Recompute on paired resamples. Compare holding both fixed and transferring smaller-width mean changes in BPB directly. The regular gain levels for the smaller endpoints are known. New measurements concern the attribution and transfer.

**Attribution.** For D2048 and Qwen retain target losses using `--token-losses` on the same exchanges. Reconcile contributions at shared byte boundaries across tokenizers. Compare segments with 16-byte strings found only at a distance, ones with a recent match and the remainder, under both the original span definition and a cue restricted to the preceding bytes. The split by observed responses describes the losses and is unavailable when making a prediction. Check the second panel and require the contributions to reproduce each model's aggregate.

### 2026-12-24 14:12 UTC - A second Qwen comparison and a cost for evidence weighting

On 192, after 512 direct updates Qwen beats the four-save mean by .007888 [.005817,.010197] G64. Its benefit from true vs unrelated text is .006138 [.003888,.008501] larger. Unrelated text costs it .001750 [.000786,.002687] less. On 186 with short bridges the numbers are .007654, .005883 and .001771. D2048 still has .078581 lower full loss and .086469 lower 64K loss. Run `swap_attribution --panel cross --target 512 --sensitivity` and repeat on fresh to test where the gap comes from. Six synthetic tests passed.

**Evidence.** Both D1024 trials ran all 64 updates. The current gate selected subsequent losses with .2435 nats of context advantage, vs .1618 for the delayed and .0379 for all eligible predictors. This ordering held on each batch in both runs. Neither cut view lost expert assignments. Supervised and eligible masses matched. The two reweightings redistributed approximately 1.73% and 1.76% of training weight. Each kept about 97.9% of the original total. They took 924.59 and 924.34 seconds, 3.856 and 3.846 H100-hours, against 789.75 seconds and 3.313 H100-hours for identical-shuffle ordinary training. Both cost about 17% more elapsed. Wait for the paired evaluation to test transfer.

**Weight shrinkage.** At D768 through 95, moving a quarter of the way to the parent actually improved 16K and full by .000671 and .000216, losing .000164 G64. Preserving the complete global change instead improved 16K and full by .000543 and .000334, losing .000183 G64. Both pass. At D1024 through 254 the 16K improvements of .000524 and .000473 came with .000309 and .000134 full costs, and .000819 and .000666 G64 losses. Both fail. A forecast that linearly mixes loss levels misses the short improvement at both widths.

### 2026-12-24 14:15 UTC - Full D768 clock and transfer checks

The 95-update run with three full histories in four took 590.429 seconds vs 585.695 forecast and 710.788 for all-full. It used 2.365 H100-hours vs 2.334 expected and 2.805 for all-full. Elapsed and allocated speedups are therefore 1.204× and 1.186×. Including the shared direct 65K run gives 1.059× and 1.080×. Both paths used the same save grid. Credit the saving only if the longer quality test passes.

Use `exchange_scaling --panel cross --recipient d768 --verify` for the first descriptive measurement in the [width test](https://github.com/marin-community/marin-logbooks/blob/dfb4d1a09d36a875246c89bf27067b7df17cdebf/logbooks/169-mochiko-context/notebook.md#2026-12-24-1409-utc---the-new-documents-confirm-a-drop-in-distraction). Fit d1024, d1536 and d2048 without `--verify` before opening each endpoint decomposition. Repeat with `--exclude-overlap` to drop the entire exchange block containing the audited project. The transfer estimates condition on the same 65K parents and initial 64 steps. They include no uncertainty from different training runs. Four synthetic tests passed.

### 2026-12-24 14:25 UTC - The saving survives the longer D768 run

The [forecast at 95 updates](https://github.com/marin-community/marin-logbooks/blob/cc7dadd2ca1faf5f7cd9c2486f008ea1369a0151/logbooks/169-mochiko-context/notebook.md#2026-12-24-1401-utc---longer-three-in-four-forecasts) from an earlier 64-update pilot had full .670874 and G64 .018497. We measured .670930 and .018564 on 159. Three full batches in four cost .000278 [.000069,.000489] full and .000197 [−.000049,.000439] gain compared with always full. Books cost .000412 and code .000144 full. The point values pass on both sources, as do 67.8% of paired draws. The 1.204× measured elapsed speedup vs 1.214× predicted and 1.059× overall come with some risk of quality loss. Test 192 independently. At D2048 the direct 1,024-update checkpoint took 11,972.10 s and 210.196 GB200-hours vs 11,984.33 and 210.749 predicted.

**Evidence weighting fails.** The measured effect on 159 at D1024 relative to ordinary is −.000004 full and +.000081 G64. Against delayed it is +.000046 full and −.000141 G64. A true benefit change of +.000095 [−.000091,.000279] comes with more distraction, +.000236 [.000070,.000407]. At 17% extra cost there is no case for scaling this weighting up unchanged. In the separate D768 direct trajectory at 95, .002164 less distraction and −.000080 change in benefit account for the .002084 G64 improvement over its 65K handoff.

**Weights.** At D1536 through 754, moving a quarter of the way to the parent improves 16K by .000541, at costs of .000195 full and .000658 G64. Leaving global projection weights at their learned values gives .000521, .000009 and .000515, a narrow failure. Across D768, D1024 and D1536 keeping the global change improves full over the plain mixture by .000119, .000175 and .000186, respectively. Try extrapolating that change to 1.5× with the remaining parameters at 0.75×. Predict levels by adding twice the improvement from .75 to 1 to the 1× result. Compare against the same thresholds with identical controls. Check for curvature before any general claim.

### 2026-12-24 14:28 UTC - Extrapolate the global attention change

Run the [weight comparison](https://github.com/marin-community/marin-logbooks/blob/af1c055dc4709e222d768326b955756900a91ef1/logbooks/169-mochiko-context/notebook.md#2026-12-24-1412-utc---a-second-qwen-comparison-and-a-cost-for-evidence-weighting) at each width where both original treatments are known. Use `handoff_effect --boost --recipient d768 --panel cross --target 95` to freeze the prediction, `handoff_mean --scope boost-global` with the same flags and endpoints as the earlier trials, then verify with `--boost --verify`. This extrapolates in weights without changing architecture or inference cost. Compare the measured response on the 4K, 16K, 64K and full views as well as gain. Thirteen scorer tests including sharded CPU restoration and nine forecast checks passed.

**Global rate.** At D1536 after 64 steps the width-scaled 1.601× global learning rate changes full BPB by −.000104 and G64 by +.000185 vs ordinary, close to −.000113 and +.000158 predicted. The fixed 1.5× changes them by +.000049 and +.000063. Neither achieves the required .0005 improvement. On the same 159, the D2048 prediction is −.000098 and +.000206 scaled vs −.000059 and +.000124 fixed. SHA-256 `0cb7ca93fceb614f967abf28e829fd9b0dce1132839996c504c7318b376b14d4`.

**Exchange forecast.** At D1024 from the D768 decomposition and D1024 64-step pilot, predict .023135 true benefit, .005112 distractor cost and .018023 G64 through 254. SHA-256 `5ebb04353db59da6149a6a07ffe7ff251bdd93e670cc7afcc1e61bd4b0fefb56`. The regular gain is available already. Hold out the exchange outcome.

### 2026-12-24 14:34 UTC - Learn a change in prediction from an older passage

On 159, after 512 direct updates, the 6.07% of target bytes whose preceding 16-byte cue occurs only outside 64K account for .002042 [.000770,.003526] of Qwen's .006802 true-prefix advantage. The 26.50% with a recent match contribute .001711 and the remaining 67.43% contribute .003050. Retrospective spans put .002652 [.001061,.004614] in the 9.04% with a distant-only match. Even a perfect fix for this gap on matching phrases would leave much of the overall deficit.

**Test.** Weighting ordinary CE more on high-benefit tokens failed. Try changing the predicted distribution. Use the preceding 2 Ki bridge to retrieve a 4 Ki passage outside 64K by distinct matched four-grams. Compare an adjacent passage from the same document and distance band. Both views contain the same bridge and causal continuation. Take up to eight windows of 2 Ki labels per row starting at 96 Ki, spaced by 20 Ki. Clip the difference of detached log probabilities over the vocabulary to ±1 nat. Add half the difference to native logits and train the native branch toward the resulting detached distribution with twice the KL divergence on active labels, normalized by all supervised mass. Randomize orientation by window as a placebo. Keep ordinary CE and inference unchanged.

On eight D1024 updates with shuffle 262147 require ≥2% active mass, ≥.003 nats better active-label loss under the proposed tilt, improvement on ≥6 batches, better than random orientation, and no dropped expert assignments. Inspect non-copy labels. Only then run 64 updates with shuffle 262145 plus the placebo. Use the same per-source criteria and costs as the preceding evidence test. No production data changes in #162.

**Transfer.** D1024 true benefit and distractor cost at 254 measured .023532 and .004987, giving .018545 G64 vs .018023 expected. At D1536 through 754 predict .021773, .005272 and .016501. SHA-256 `e15b23dd2c5733317389de1e74e59d5e00b36c3d17ed993cfb82a13fcde85519`. At D768, D1024, D1536 the 1.5× global projection forecasts cost −.000572, −.000216, −.000364 full and lose .000221, .000359, .000229 G64. These predictions use [two measured mixtures](https://github.com/marin-community/marin-logbooks/blob/35d9e83e3bc20c810e943b64353a97dae40e00c9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1428-utc---extrapolate-the-global-attention-change).

### 2026-12-24 14:43 UTC - Predicting 1,024 from 128, 256 and 512

For the raw D2048 on 159, the [three-point log projection](https://github.com/marin-community/marin-logbooks/blob/64e23c634e2e4f2f46e656fa5c730ade0c086be2/logbooks/169-mochiko-context/notebook.md#2026-12-24-1304-utc---a-second-prediction-and-forecasts-for-the-weight-means) gets G64 within .000042 and full within .000297. Holding misses them by .000475 and .001269. Log still misses the worst of the five by .000635. The blend misses by .001035. Compared to the 65K parent, 33.2% [23.6,46.9] of the G64 gap to Qwen closes. Full falls .003309 and 64K rises .000295. Short loss rises .001057 at 4K and .001307 at 16K. At 1,833 the updated blend predicts full .469350 and G64 .019582. Predict staged raw full .469934, G64 .019086 at 1,024 by transferring the direct change from 128.

On the 108 real MRCR conversations, the weight mean scores answer perplexity 1.039027 vs 1.039171 forecast. Full BPB improves .000170 [.000083,.000254] from 512 to .011455. The 4K condition also improves, by .000407. G4 thus falls despite improved full likelihood. Predict 1.038237 full perplexity and .011227 BPB at 1,833. SHA-256 `66b7a72ed671974134b34962d129563bdc05ad294182d720c37a7e0b729a3fe0`.

**Teacher implementation.** Run `train --version 2026.12.23 --size d1024 --phase 262k --updates 8 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --data-seed 262147 --teacher-loss audit --run`. Selection ranks distinct matching four-grams with a minimum of one. The control is a neighboring passage. Check all eight updates, including non-copy labels, with the [registered criteria](https://github.com/marin-community/marin-logbooks/blob/ffcf72d25f0e0bf185397ecf097e15a8318a5aa8/logbooks/169-mochiko-context/notebook.md#2026-12-24-1434-utc---learn-a-change-in-prediction-from-an-older-passage). No source indicator is available in this training hook.

The audit leaves a CP8 CPU optimizer step unchanged. The paired gradient tests agree with an FP64 reference at CP1, 4 and 8. Four synthetic checks include future-token invariance and exact passage membership. The 97 analysis and temporal averaging checks pass. GPU cost and learning value are unverified. If accepted, use `--teacher-loss aligned` and `randomized` at seed 262145 with `--at-update 8 --at-update 16 --at-update 32 --updates 64`. Compare via `evidence_effect --objective teacher --panel cross --recipient d1024 --swapped`, additionally excluding the overlap. The reported exchange difference is treatment minus placebo in both experiments.

### 2026-12-24 14:47 UTC - A narrow miss on the second panel and a late benefit test

**Faster schedule.** At 95 updates the D768 mean with three full batches in four on 192 loses .000461 [.000252,.000674] G64 and costs .000393 [.000235,.000564] full relative to ordinary training. The point losses on books (.000526 G64) and code (.000508 full) narrowly miss the limits. Only 19.9% of paired draws qualify. The [1.204× measured speed](https://github.com/marin-community/marin-logbooks/blob/2377048a9f55d1cb2c9784acf3cc7523ef78dbcd/logbooks/169-mochiko-context/notebook.md#2026-12-24-1425-utc---the-saving-survives-the-longer-d768-run) is therefore conditional on tolerance and panel. The D1024 clock through 254 gives 1.134× vs 1.220× predicted, 1.127× by allocated hours and 1.042× elapsed with the parent. At D1536 through 64, 192 passes both sources together in 91.1% of draws. Mean full and G64 costs were .000229 and .000095.

**Late exchange.** At D1536 from 64 to 754 on 159, G64 rises .001847 [.001231,.002457]. Benefit rises .000969 [.000366,.001584] and distractor cost falls .000879 [.000501,.001265]. Across the whole phase, reduced distraction explains .005515 out of .007007. The late gain in benefit suggests the smaller pilots understate this effect. The forecast of G64 at D2048 using the fraction of recovered cost and holding benefit fixed at 64 is .017972 through 1,833. This is already below .018585 observed at 512.

Run `late_exchange --panel cross --origin 512 --target 1024` and repeat for 1,833. Include `--exclude-overlap` and the separate fresh panel. Predict benefit and distractor cost from the average of D1024 and D1536 changes per doubling after 64. Compare with D2048's own rate since 64 and holding both fixed. Checkpoint identity is checked per save across the D2048 restart at 128. Only `--verify` reads the target. Eight synthetic tests passed. At 512 on 192 the 6.15% with a distant-only cue account for .001429 [.000619,.002509] of Qwen's true benefit advantage. The token-level exchange rerun differs from the aggregate exchange by about .000002 in the net benefit contrast.

**Global extrapolation.** At 1.5× the parent-to-mean change to the four global projections, D768, D1024 and D1536 respectively change full by −.000519, +.000057 and −.000215 and G64 by +.000026, −.000499 and −.000165 vs the uniform mean. The middle width misses an individual source limit. At D2048 through 512 the linear projection is −.000303 full and −.000029 G64 on 159, with both sources passing on the point forecasts and 41.6% of paired draws.

### 2026-12-24 15:06 UTC - A second doubling for the direct weight mean

At D2048 the [log forecasts from 128, 256 and 512](https://github.com/marin-community/marin-logbooks/blob/5b499d1d5ac34003dcfca12d071e03ad5694762e/logbooks/169-mochiko-context/notebook.md#2026-12-24-1334-utc---three-weight-means-predict-the-fourth-more-closely) through 1,024 give the following. The measurements are of the four-save weight mean. Qwen refers to Qwen3.5-2B-Base.

| Panel | Full forecast | Full actual | G64 forecast | G64 actual | Worst of five, log / hold | Qwen G64 gap closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 159 | .469721 | .469615 | .019095 | .018838 | .000670 / .000599 | 28.2% [20.2,39.6] |
| 192 | .459182 | .458869 | .015331 | .015400 | .000314 / .000527 | 23.7% [17.4,31.3] |

G64 error on 159 is slightly worse than holding (.000257 vs .000253). It wins on 192 (.000069 vs .000367). Relative to the direct 65K parent, changes at 4K, 16K, 64K, full and G64 in millionths of BPB are −97, +28, −545, −3601, +3056 and +382, +345, −351, −2692, +2341. On 159 both sources pass the point limits and 61% of paired draws pass. On 192 code has 4K and 16K costs of .000932 and .000873. Only 4.8% of draws pass. The two panels share checkpoints, so they do not represent two training seeds.

Through 1,833 the log estimates are .468967/.019175 and .458559/.015573. SHA-256 `585368489c335dce5f34b2a9fdd9da29ef14ad691ab9b7558937104c6e3653f4` and `4cfa946a68c55063c11789caacc14e32e242f7b640d7ae37bc4c1543309438ef`. Transferring the direct update from 128 to 1,024 predicts staged means .470379/.018117 and .459851/.014720. On 159 predict true benefit .023704 at 1,024 and .023902 at 1,833 from 512 using the smaller widths. Distractor cost forecasts are .004680 and .004509. The ordinary gains are known through 1,024. The exchange result is held out.

**Speed.** At D1024 through 254 the three-in-four run gives .591644/.018078 vs [predicted .591471/.018342](https://github.com/marin-community/marin-logbooks/blob/cc7dadd2ca1faf5f7cd9c2486f008ea1369a0151/logbooks/169-mochiko-context/notebook.md#2026-12-24-1401-utc---longer-three-in-four-forecasts). Average full rises .000446 [.000230,.000682] and G64 falls .000468 [.000202,.000728]. Books lose .000599 G64 and both sources pass in only 20.8% of draws. The 1.134× elapsed ratio would overstate the quality-matched speedup.

**Teacher stopped after the audit.** Active mass is 2.844% with no expert drops. Despite a .010709 nat teacher advantage, the proposed tilt harms likelihood on all eight batches. Gains in nats are −.002313 aligned, −.002472 randomized and −.002306 reversed. Aligned gains on non-copy labels are −.003138. This fails the [preflight](https://github.com/marin-community/marin-logbooks/blob/ffcf72d25f0e0bf185397ecf097e15a8318a5aa8/logbooks/169-mochiko-context/notebook.md#2026-12-24-1434-utc---learn-a-change-in-prediction-from-an-older-passage). Skip the two training runs.

### 2026-12-24 15:10 UTC - Adjust the cut schedule to the measured loss budget

The 64-step pilot understated the costs of three full batches in four in two longer trials. Use the worst observed cost separately at each width for the next test. On the full-budget four-save means with a cut every fourth update, find the largest positive loss increase at any cap or full history, or decrease of G64, relative to ordinary training. Take the maximum over books and code separately on 159 and 192. Use both panels without exclusion. Call this c. Choose one cut every k updates, k = ceil(4c/.00035), clipped to [5,10]. Keep k for the project exclusion check as well.

The first update is cut in each arm. Forecast costs and clock savings by the ratio ceil(T/k)/ceil(T/4) at total budget T. Compare with square root and zero quality cost. Verify the new measured schedule on both panels with the usual .0005 per-source thresholds. This tests a new schedule on documents already used for selection. Costs exclude the pilot used to choose the schedule. Training shuffles stay fixed. The [3-in-4 reference](https://github.com/marin-community/marin-logbooks/blob/44bae93127bed9bd4e2ea6a13957a32b6136c8e7/logbooks/169-mochiko-context/notebook.md#2026-12-24-1506-utc---a-second-doubling-for-the-direct-weight-mean) and full paths remain frozen.

**How much of the gap reflects different baseline loss?** Use `relative_gain --panel cross --target 512`, also 1,024 and 1,833, with and without project exclusion and then fresh without exclusion. At 64K let S = short loss and R = G64/S. Decompose Qwen's G64 advantage symmetrically as the difference in S times average R, plus difference in R times average S. Apply the identity to each paired draw. This is descriptive and does not change the gain target. Four synthetic tests passed against the joint quality analysis.

**Distraction.** From 512 to 1,024 on 159 the mean gained .000253 G64. True benefit changed −.000043 [−.000356,+.000275] and distraction fell .000296 [.000007,.000569]. Total benefit change from the 65K parent is +.000048 [−.000683,+.000785]. The .023425 benefit and .004587 distractor cost at 1,024 are both below the width forecast. At 1,833 from 1,024 the new forecast is .023623 and .004416. SHA-256 `966038faa7e76579d6c423fd38ec9f25b65e3a45f004b4a06c3dab80f3e65954`.

### 2026-12-24 15:17 UTC - Qwen saves more of its short loss on both panels

At 1,024 updates for the D2048 four-save mean, use the [paired decomposition](https://github.com/marin-community/marin-logbooks/blob/709dd9c9faa8e3fd5a5bd6edcc664b3474e3a4e9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1510-utc---adjust-the-cut-schedule-to-the-measured-loss-budget). On 159, Mochiko has lower full loss by .074279 BPB and lower short loss by .082077. On 192 these advantages are .079108 and .086629. Short here means 64K. Each number weights books and code equally.

| Documents | Parent R | Mean R | Qwen R | Qwen G64 advantage | Short loss term | Fraction term |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 159 | 3.23% | 3.86% | 4.67% | .007798 | .003499 | .004299 [.001598,.007668] |
| 192 | 2.75% | 3.25% | 4.09% | .007521 | .003176 | .004344 [.002701,.006037] |

The larger baseline loss accounts for 42–45% of the absolute gap. A separate, length-matched swap gives Qwen .006845 [.003573,.010592] and .006092 [.003891,.008410] more benefit from the true prefix. The 6% of bytes that follow a 16-byte cue found exclusively outside 64K account for .002113 and .001416 of those advantages. On 192 from 512 to 1,024 the benefit change was +.000046 [−.000293,+.000396] and distraction fell .000322 [−.000091,+.000718]. From the parent, the changes are −.000630 and .002971. Predict .020263 benefit and .004623 cost at 1,833 from 1,024. The two decompositions address different questions and cannot be added.

**Schedule.** Through 254 at D1024 on 192, three full batches in four give .580496/.016312 vs .580492/.016269 forecast. Cost is .000331 full and .000144 G64. Both sources pass in 61% of draws. D768 and D1024 each pass on one panel only. For the registered next experiment run `risk_interleave --recipient d768 --exclude-overlap --wall FULL THREE --gpu-hours FULL THREE` with the measured clocks and replace the size for each width. For the chosen k use the [longer periodic recipe](https://github.com/marin-community/marin-logbooks/blob/51f7b0512a0eeae755257ecd0a4a81aa281117e2/logbooks/169-mochiko-context/notebook.md#2026-12-24-1357-utc---a-faster-schedule-and-a-remaining-retrieval-gap) with `--cut-history-period k` and the same saves. Verify the prediction on the last four-save mean. Eighty pilot and checkpoint tests, five forecast tests and 24 distinct CPU dry plans pass.

**Weights.** At 512, the 1.5× global change and .75× elsewhere vs the mean costs .000013 full and .000334 G64 on 159. On 192, full improves .000206 and gain increases .000105. The joint limits against both the 65K parent and this same-step mean pass by point estimate on each panel. Only 35.9% and 55.7% of paired draws pass. Check 1,024 and the final endpoint.

**Rounding.** Computed before rounding input levels, the log-vs-hold errors for G64 through 1,024 are .000258 vs .000253 on 159 and .000069 vs .000368 on 192.

### 2026-12-24 15:19 UTC - Six full batches in seven

The [registered rule](https://github.com/marin-community/marin-logbooks/blob/75fe066bf46c8b32d8df74d87e5d500c298187da/logbooks/169-mochiko-context/risk_interleave.py) chooses k = 7 independently at both widths. The 64th update has cut history in both selected runs and enters both means. The first training update and every seventh thereafter are cut. Compare against always full with the original saves and seed.

| Width | Cuts | Forecast full / G64 on 159 | Forecast full / G64 on 192 | Elapsed vs full | GPU hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| D768 | 14/95 | .670814 / .018647 | .666370 / .016282 | 640.58 s, 1.110× | 2.548 |
| D1024 | 37/254 | .591456 / .018275 | .580356 / .016373 | 2,537.27 s, 1.073× | 10.985 |

All four predictions pass the .0005 source limits. Source-paired pass fractions for the linear predictions are .996/.971 at D768 and .865/.988 at D1024. They condition on the chosen period and ignore uncertainty in the response to a different period. SHA-256 in order `519349eb0f7d80fdb383cf4ef7c3b203e37e2d4bdf0436607b7923d77912dde9` and `3f5ef4c32976f81ebdcb05996e89e68fc4d35067ad03bb2aee0fd08ea740e1cf`.

### 2026-12-24 15:27 UTC - Test transfer between averages and change what one layer can see

**Prediction.** Compare one method across widths and applications of weight averaging. Use each sliding mean of four consecutive permanent saves. At origin u, use the three means ending at u/4, u/2 and u and all completed smaller widths. For each target, add to the latest mean the average donor change over the same fraction of the budget, interpolating in log steps. Compare against the local log line, inverse square root and holding. For a relative forecast also transfer the change in G64/64K loss and scale each short-loss change by the ratio of starting 64K losses. Derive full loss by subtraction. Check against each source and their equal average on 159, 192 and after one project exclusion. The D2048 endpoint at 1,833 is still unseen. Treat comparisons on earlier endpoints as retrospective.

Score the missing D768 means ending at 8/16/32, D1024 at 16/32/128 and D1536 at 32/256/512 on the four sources. Use `temporal_mean` with `--steps` equal to each four-step window in `horizon_262.GRID` plus the direct parent step, `--qk 1.48 --log-scale 16384 .2 1 --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full`. Preserve the same panels and target bytes as the [earlier comparison](https://github.com/marin-community/marin-logbooks/blob/75fe066bf46c8b32d8df74d87e5d500c298187da/logbooks/169-mochiko-context/notebook.md#2026-12-24-1517-utc---qwen-saves-more-of-its-short-loss-on-both-panels).

**Readable history.** Earlier auxiliary objectives rewarded predictions where the model already used long context. Try giving one global layer access only to older keys on long examples. Put L = 65,536 and n = visible token count in the current document, including the query. Set m = n − clip(n − L, 0, L). At the eighth layer of twelve at D1024, one arm gets the first m keys, the control the last m. At n ≥ 2L the first arm thus lacks the most recent L. Keep all local layers, all other global layers, query scaling and self projection unchanged. Restore ordinary attention for all evaluations. The CP shift carries both keys and values. A position near a document boundary cannot read a past document.

First compare eight updates per arm on data seed 262147. Require finite training, positive affected mass, matching visible counts before training either full pilot, and no sign of instability. Then compare 64 updates against near and ordinary, using seed 262145 and four-save means plus raw endpoints. Apply the existing `evidence_effect` criteria. Require lower full by .0005, higher G64 and short increases at most .0005 on each source vs both controls. Require .0005 extra true benefit without higher unrelated-prefix loss vs near. Report sensitivity to removing the overlapping project and retaining short bridges. Check real MRCR using all 108 conversations, full likelihood and dependence on removal of the requested turns. A mechanism win requires better full likelihood as well as stronger dependence. Scale only if justified by the results.

### 2026-12-24 15:32 UTC - Forecasting sliding weight means

Use `mean_ladder --panel cross --recipient d2048 --origin 1024` to forecast the endpoint using the final three available means through 1,024 and all smaller widths. Repeat from origins 256 and 512, on the exclusion and fresh panel as in the [protocol](https://github.com/marin-community/marin-logbooks/blob/dba89fab56dfebc5ce3553eb4ba8e1e6ec572457/logbooks/169-mochiko-context/notebook.md#2026-12-24-1527-utc---test-transfer-between-averages-and-change-what-one-layer-can-see). The D1024 origins are 64 and 128. At D1536 use 128, 256 and 512. D768 at 32 and 64 is a local-only check. Only `--verify` followed by explicit target updates opens later recipient observations. Seven synthetic tests passed, including pairing full and mean restart locations. These are predictions of averaging weights, which can differ from averaging losses even at the same checkpoints.

### 2026-12-24 15:36 UTC - Register the two attention views and native evaluation

Run `train --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --history-view far --updates 8 --data-seed 262147 --version 2026.12.23 --wandb-mode offline --run`. Repeat with `--history-view near`. Check the [preflight criteria](https://github.com/marin-community/marin-logbooks/blob/dba89fab56dfebc5ce3553eb4ba8e1e6ec572457/logbooks/169-mochiko-context/notebook.md#2026-12-24-1527-utc---test-transfer-between-averages-and-change-what-one-layer-can-see) per step. Compare CE sampled every 64th predictor at short and late positions. For the paired pilot substitute seed 262145 and `--updates 64 --at-update 8 --at-update 16 --at-update 32`. At larger widths the ordinary seed is 262144. Keep parent, optimizer, long odds and batch order fixed.

Use `evidence_effect --objective history --recipient d1024 --panel cross --swapped` and repeat with the project excluded. On the balanced 108 real MRCR conversations score all five conditions with `temporal_mean --token-losses` for reference, far and near. Use `history_mrcr --recipient d1024 --corpus PANEL --reference CONTROL --near NEAR --far FAR`. Check full answer perplexity, changes in BPB of the whole answer and bits per token on the first 16 tokens after the nonce. Primary distance is at least 65,536 tokens. Removal deletes every turn matching the request and also changes length. Pair 10,000 draws within the nine generator cells. Keep the fixed-length unrelated-prefix comparisons on prose and code separate.

CPU checks passed for packed-document membership, gradients under four- and eight-way context parallelism, two optimizer steps with host offload, the ordinary inference path, and all registered score identities. All eight comparison tests and 16 focused MRCR tests passed. GPU execution is pending.

**Cost update.** D768 through 95 at k = 7 took 612.402 s and 2.453 H100-hours vs 640.579 s and 2.548 predicted. This gives 1.161× elapsed and 1.143× by allocated time, or 1.047× elapsed from the common 4K checkpoint. Qualification awaits both panels.

### 2026-12-24 15:49 UTC - A two-panel pass with global projections at 1,024

Apply [the global extrapolation](https://github.com/marin-community/marin-logbooks/blob/35d9e83e3bc20c810e943b64353a97dae40e00c9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1428-utc---extrapolate-the-global-attention-change) to the D2048 weight mean at 1,024. Retain 75% of the change since the direct 65K parent except on four projections of the global layers, where the displacement is 150%. This loads one model at scoring time.

| Panel | Δ full vs mean | Δ G64 vs mean | Δ full vs parent | Δ G64 vs parent | All limits pass in paired draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| 159 | −.000163 | −.000160 | −.003764 | +.002896 | 62.0% |
| 192 | −.000322 | −.000081 | −.003014 | +.002260 | 42.3% |

The full and gain forecasts vs mean were −.000152/−.000226 and −.000294/−.000310. Both point measurements qualify. Code 16K on 192 costs .000476 [−.000097,+.001067] vs parent. The ordinary weight mean costs .000873 there. Both estimates span the limit. Check `relative_gain --boost`, repeat the length-matched exchange for boosted vs mean, parent and Qwen, and test MRCR before recommending. Use `handoff_mean --scope boost-global` at 1,024 and 1,833. For exchange include `--conditions swapped --length-matched-swap`. For 108 real MRCR conversations use all five conditions. Check `mrcr_effect` vs the corresponding mean. All 46 handoff and exchange checks and 25 relative-gain checks passed.

**Speed.** At 95, D768 with six full batches in seven gives .670816/.018505 vs .670814/.018647 predicted on 159, passing 77.5% of draws. On 192 the forecast .666370/.016282 vs measured .666613/.016032 misses most on code. Full loss on code rises .000594. Books and code lose .000536 and .000503 G64. Just 4.9% of draws qualify. The 1.161× elapsed speedup fails the two-panel criterion. Fewer cuts did not reliably reduce loss. Update 64 was cut in this schedule and enters the mean.

**Variation.** At D1024 the [paired shuffles](https://github.com/marin-community/marin-logbooks/blob/75fe066bf46c8b32d8df74d87e5d500c298187da/logbooks/169-mochiko-context/seed_effect.py) produce full-history minus cut G64 of .001564, .001273, .001326. The last two average .001299. The original own-width guess is closer than .002117 from the other widths or .001841 from shrinkage. The two new pairs save .001678 [.001356,.002022] full BPB on average. Hold the observations of other widths fixed until paired repeats exist.

**First mean replay.** At D768, use the averages ending at 16, 32 and 64 to predict 95. The log forecast misses gain by .000023 and .000228 vs .000209 and .000370 for holding. The worst of five is .000308 and .000228 vs .000947 and .000609. From 8, 16 and 32, log misses gain at 64 by .000549 on 159, worse than .000098 for holding.

### 2026-12-24 15:59 UTC - Separate progress, optimizer scale and recipe selection

**D1024 preflight.** On the first [eight paired updates](https://github.com/marin-community/marin-logbooks/blob/b5bfa4db384dfabe2aa7121468b307e1fba7580d/logbooks/169-mochiko-context/notebook.md#2026-12-24-1536-utc---register-the-two-attention-views-and-native-evaluation) both views cover 37.030% of supervised positions, including 17.486% with at least 131,072 visible keys, and retain 73.640% of all attention pairs in the selected layer. Far/near short CE 1.66284/1.66112 and late CE 1.27889/1.20447 are finite. All eight steps match on supervised, active, long and sampled mass and removed pairs. The same integer lower bound precedes the branch in both arms. The FP32 reductions of the original and retained counts differ across views by zero to two units in the last place, with exactly the same shift in both totals on every step. The precision of the logs therefore limits this check. Proceed to the 64-update test, adding exact integer diagnostics before launch. Reconstruct each count as 262144 times its high component plus the low component. Seven tests passed including a full-size packed 16×262,144 batch with CP4 and CP8.

**Costs.** Through 15:35 UTC the 3,255 submitted roots used 2,607.64 H100 hours, including 2,119.24 in training, and 1,925.44 GB200 hours in training. Count allocated task time clipped at the cutoff, including retries and unfinished work. Peak concurrency so far was 104 H100 and 80 GB200 at separate peaks. These costs include exploratory runs and evaluation and should be distinguished from the cost of a single recipe.

### 2026-12-24 16:02 UTC - Select the 262K recipe at comparable training progress

The [ladder](https://github.com/marin-community/marin-logbooks/blob/a025c9661eb1e451d67d538f7ab1d09d775f1f39/logbooks/169-mochiko-context/notebook.md#2026-12-24-0621-utc---separate-optimizer-scaling-from-the-sampling-decision) scales extension duration, the optimizer schedule and the handoff. It holds attention scaling and long-document sampling fixed. The same 64-step pilot spans 67.4%, 25.2%, 8.5% and 3.5% of the reference budgets. To test recipe choice compare at 128/1833 of each width's budget, rounding to the nearest step. The first point reflects seven updates and is particularly sensitive to the shuffle and startup cost.

| Width | 262K reference steps | Test steps | Fraction | Four saves for the weight mean |
| --- | ---: | ---: | ---: | --- |
| D768 | 95 | 7 | 7.37% | 1, 2, 4, 7 |
| D1024 | 254 | 18 | 7.09% | 2, 4, 9, 18 |
| D1536 | 754 | 53 | 7.03% | 7, 13, 26, 53 |
| D2048 | 1833 | 128 | 6.98% | 16, 32, 64, 128 |

For each row use `train --version 2026.12.23 --size d768 --phase 262k --updates 7 --at-update 1 --at-update 2 --at-update 4 --long-weight 16 --wandb-mode offline --from-direct-65k --attention inherit --run`, adjusting the size, updates and offsets per row. Add `--accelerator GB200` only at D2048. Keep the published direct 65K parent, seed, tokens per update, schedule and evaluation. Compare 8× and 32× instead of 16× long odds, plus the 16× recipe with either 1.5 or 2 for `--global-attention-lr-multiplier`. All 19 new CPU plans have distinct endpoints and 121 tests passed for averaging and checkpoint selection. D2048 uses the existing ordinary run. Changing odds also changes the documents seen. Score means with `temporal_mean` using the corresponding absolute steps, and raw separately with `measure`. Use `--stage ctx262k --qk 1.48 --log-scale 16384 .2 1 --batch-tokens 16384 --conditions 4k 16k 32k 64k 128k full`.

**Prediction before selection.** For each new width, average the within-width differences vs ordinary on all smaller widths separately by source on 159. Choose a recipe using these predictions alone. Minimize equal-source full BPB subject to no full or G64 regression and short increases at most .0005 at each cap on each source. Break ties for ordinary. Also predict the best challenger by smallest worst constraint violation then lowest mean full loss. Compare copying the nearest width, predicting zero change, and fitting a line in log width with at least two donors. Compare predictions to outcomes at D1024, D1536 and D2048. A strong win needs .0005 less full loss, positive G64 change and all short limits on both sources. Freeze choices for 192. Check overlap sensitivity separately. Score the best observed configuration after measurement only as a retrospective upper bound. Keep the cost of selection separate from the cost of using the chosen recipe. These short experiments address early progress, leaving the whole-budget optimum open.

### 2026-12-24 16:08 UTC - A test for the highest attention positions

**Recipe selection.** Run `progress_transfer --recipient d1024`, then add `--verify odds8 odds32 global15 global20` after freezing the smaller-width predictions. Use `--exclude-overlap` on 159 and `--panel fresh` without exclusion for a check of the same choice on 192. Use the same commands at D1536 and D2048 and verification alone at D768. Run raw separately with `--raw`. Follow the [matched fraction design](https://github.com/marin-community/marin-logbooks/blob/367fa7f156c03afdec8f472c7ed1a846a5c8d70d/logbooks/169-mochiko-context/notebook.md#2026-12-24-1602-utc---select-the-262k-recipe-at-comparable-training-progress). Eight CPU tests across both transfer analyses passed.

**Attention.** Increasing the scale of global queries above 65,536 visible keys can sharpen retrieval but would also amplify attention to distractors. The earlier 24-book test chose the inherited .20 slope from 0, .10, .20 and .30 at the D2048 staged handoff. Repeat the selection after 128 updates on that path. Score using the same `measure --size d2048 --stage ctx262k --qk 1.48 --log-scale 16384 .2 1` and last checkpoint, adding `--tail-slope B` for each alternative. Check 4K and 64K invariance. The 72-book check uses the choice made at the parent.

For the direct full-budget weight means at the four widths, test a narrower grid .16, .20, .24 starting above 65,536. The curve is continuous there. Prefer lower full loss with no loss increase on either source on 159. Forecast the change at each slope as the average change for all smaller widths at their respective endpoints. A quadratic through the three forecast points gives an optional continuous optimum. Restrict the primary comparison to these three slopes, with ties for the inherited .20. Freeze that decision before measuring the next width, then apply it unchanged to 192. Check short limits and exact invariance separately.

**Evidence.** At D768 the two new paired shuffles give .001750 and .001793 G64 from full instead of cut history. The average .001772 is closer to the original .001823 than the other widths' .002031. On D2048 the boosted 1,024 mean reduces distraction by .002976 [.002367,.003589] vs its parent on 159. True benefit changes −.000080 [−.000785,+.000615]. The Qwen true-benefit gap is .006974 [.003685,.010750]. The D1024 six-in-seven path took 2,496.53 s and 10.7983 H100 hours, an elapsed ratio of 1.091× vs 1.073× predicted, 1.088× in allocated work, and 1.029× elapsed from 4K. Quality is pending.

### 2026-12-24 16:13 UTC - Direct mean forecasts before the 1,833 result

Use the [sliding four-save means](https://github.com/marin-community/marin-logbooks/blob/a48cbfa488f54773ef9432e0c40b269cd05cacdb/logbooks/169-mochiko-context/notebook.md#2026-12-24-1532-utc---forecasting-sliding-weight-means) through origin u. The local log fit sees three D2048 means ending at u/4, u/2 and u. The primary prediction adds the average change seen on smaller widths at equal fractions of their budgets to the latest D2048 observation. Relative transfers short-loss ratios and the fraction saved by older text.

| Documents | Origin | Fraction full / G64 | Relative full / G64 | Local log full / G64 |
| --- | ---: | ---: | ---: | ---: |
| 159 | 256 | .468485 / .019242 | .469028 / .019030 | .470080 / .018997 |
| 159 | 512 | .468427 / .019245 | .468784 / .019133 | .469233 / .019515 |
| 159 | 1,024 | .468608 / .019173 | .468810 / .019110 | .468967 / .019175 |
| 192 | 256 | .457442 / .015926 | .457960 / .015686 | .458605 / .016176 |
| 192 | 512 | .457845 / .015709 | .458198 / .015550 | .458985 / .015548 |
| 192 | 1,024 | .458094 / .015696 | .458264 / .015621 | .458559 / .015573 |

The primary check from 1,024 has SHA-256 `99176cc605ed72d9ae93aa86e7b499cec72383a2ab2f222b80de32ffeb8acd01` and `a45d577c2cadffebf29da998be2e2512562973eba75b16854aaab6072926816b`. Excluding the overlapping project gives .469075 / .019340. From 512 to 1,024, a retrospective test, maximum errors across all five at equal fractions were .000181 and .000328 vs .000599 and .000527 holding and .000670 and .000314 using log. From 256 to 512, equal fractions give .000255 and .000594 vs .000847 and .000366 holding. Include all available one-step checks, weighting origins equally per width then widths equally. Only the new D2048 endpoint is prospective.

**Boost and retrieval.** On 192 at 1,024 the boosted global projections improve ordinary full BPB .003014 vs the direct 65K parent. Against the swapped prefix, the true benefit change is −.000819 [−.001425,−.000198] and the cost of distraction falls .003079 [.002465,.003678]. G64 increases .002260 [.001651,.002901]. Qwen benefits .006281 [.003985,.008650] more from the true prefix. Compared to the uniform mean, the boost improves full .000322 [.000077,.000577] and changes true benefit −.000188 [−.000450,+.000101]. This is evidence for better prediction overall and less distraction, with no evidence of better use of the correct text.

### 2026-12-24 16:18 UTC - Real MRCR changes the recommendation

For the 1,024-update D2048 four-save mean, the [global extrapolation](https://github.com/marin-community/marin-logbooks/blob/5e4ccad141203dca3d567eab1ea0de16af67de30/logbooks/169-mochiko-context/notebook.md#2026-12-24-1549-utc---a-two-panel-pass-with-global-projections-at-1024) passes the natural-text point limits. It hurts teacher-forced answer likelihood on 108 real OpenAI MRCR conversations. Full-answer perplexity changes from 1.039027 to 1.039666. Full BPB increases .000184 [.000088,.000283] and gain relative to 4K decreases .000673 [.000404,.000936]. For 2, 4 and 8 needles the increases in loss are .000098, .000211 and .000248. The 36 requests at least 131,072 tokens from the requested turn account for the main failure. Their perplexity goes from 1.035899 to 1.037844 and BPB rises .000561 [.000382,.000766]. Keep the ordinary mean as the reference for retrieval. The short-loss limit for code still needs attention. These are paired intervals conditional on a single training path.

**Direct slope test.** Use `temporal_mean` with `--tail-slope .16` or `.24` on the [four terminal windows](https://github.com/marin-community/marin-logbooks/blob/fe2e9ca13da6ec8b665ecd6e402ed1247dea4b25/logbooks/169-mochiko-context/notebook.md#2026-12-24-1608-utc---a-test-for-the-highest-attention-positions). Keep the ordinary score files at .20. Use `mean_tail --recipient d1024 --panel cross`, then `--verify`. Check `--exclude-overlap` separately and apply the decision without exclusion to `--panel fresh --verify`. D768 verification requires no prediction. Compare with nearest-width transfer and zero. Demand exact total and first-token losses per document through 64K. Per-token losses are unavailable on some ordinary checkpoints. 139 focused CPU tests passed, including 12 new cases.

**Seven rolling checks through 1,024.** Average one-step G64 absolute errors at each of D1024, D1536 and D2048, then average widths. Fraction, log and hold errors in millionths of BPB are 140/151/393 on 159 and 192/232/295 on 192. Maximum absolute errors across 4K, 16K, 64K, full and gain average 335/438/781 and 481/398/558. Transfer helps average gain on both and is less reliable for full loss on the second. Check with paired resamples and compare raw on these same windows.

### 2026-12-24 16:20 UTC - A two-panel D1024 speedup and a repeat test

On the [six-in-seven test](https://github.com/marin-community/marin-logbooks/blob/f28b92e0f7dfc8d6c0c596fd66f2cfe3b529d449/logbooks/169-mochiko-context/notebook.md#2026-12-24-1519-utc---six-full-batches-in-seven) at D1024 over all 254 updates, elapsed training speeds up 1.091× vs 1.073× forecast. Allocated hours give 1.088× vs 1.070× forecast. Including the common parent gives 1.029× elapsed. On 159 full/G64 measures .591402/.018405 vs .591456/.018275 predicted. On 192 the figures are .580320/.016387 vs .580356/.016373. Full costs .000204 [−.000008,+.000411] and .000156 [−.000012,+.000330]. G64 declines .000140 and .000070. All five limits pass separately on books and code at point estimates and in 92.3% and 98.6% of paired document draws. Project exclusion gives 91.7%.

**Replication.** The duration matches but the two panels informed the choice of period. Compare identical full and periodic runs with seeds 262145 and 262146 at D1024. Keep all settings, the 254-update horizon and checkpoints. At each seed, predict six-in-seven minus full with the original difference including at short caps. Price the change from launch through permanent checkpoint with 1.091× and 1.088× as forecasts. Require the .0005 limits to pass by source at both new seeds and on both panels. D768 had missed a panel under this schedule. Do not extrapolate savings to other widths.

**Averaging.** Verify `rolling_means --panel cross --through 1024`, with and without project exclusion, and fresh without exclusion. Add `--through 1833` in place of 1024 once the endpoint is measured. Compare the same checkpoints for raw vs mean on 159, pair all document draws and give each width with smaller donors the same weight. Three synthetic tests passed, including an enforced upper bound on D2048 reads.

**Attention.** At D2048, 128 updates after the staged parent, on 24 titles the full losses for slopes 0, .10, .20 and .30 are .738934, .734380, .733900 and .736062. The .20 winner repeats. All 48 shorter losses and first-token losses are unchanged under each treatment. On 72 other books at that slope the 128K loss moves from .747347 to .748618 and full loss from .747412 to .745730. Only the second panel includes a separate 128K cap.

### 2026-12-24 16:25 UTC - Exact counts and training repeat setup

D1024 history views completed 64 updates with identical native and retained pair counts reconstructed in integers at each step. Both affected 35.652% of supervised labels, with 18.685% at or beyond twice the boundary, retaining 72.223% of attention pairs in the selected global layer. Far/near short training CE was 1.54035/1.53817 and late training CE .94568/.90534. Time to save was 794.4 s and 813.0 s, costing 3.312 and 3.309 H100 hours. Use the [registered ordinary inference comparisons](https://github.com/marin-community/marin-logbooks/blob/b5bfa4db384dfabe2aa7121468b307e1fba7580d/logbooks/169-mochiko-context/notebook.md#2026-12-24-1536-utc---register-the-two-attention-views-and-native-evaluation) before making any selection.

Run the [periodic repeat](https://github.com/marin-community/marin-logbooks/blob/89dbb0fed684b1aa8c34c44233ac7c33b7d6ea03/logbooks/169-mochiko-context/notebook.md#2026-12-24-1620-utc---a-two-panel-d1024-speedup-and-a-repeat-test) with `train --version 2026.12.23 --wandb-mode offline --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --updates 254 --at-update 2 --at-update 4 --at-update 8 --at-update 16 --at-update 32 --at-update 64 --at-update 128 --data-seed 262145 --run` and add `--cut-history-period 7` for the second arm. Repeat both with 262146. Score `temporal_mean --steps 31096 31128 31192 31318` with the same six caps and both panels. All 97 focused tests passed. Synthetic rows give distinct orderings between seeds and the same within each pair.

### 2026-12-24 16:33 UTC - Replication forecasts and a D768 numerical discrepancy

Use `repeat_interleave --exclude-overlap`, then add `--verify 262145` and finally `--verify 262145 262146`. Report the individual seeds, their equally weighted average and the simultaneous pass decision. The forecast reproduces every original estimated difference and interval (`b002bfab604558e6b09de6122e026c87bf98a86a28e6d7e87a02226ed5e64d1a`). Sixteen focused tests passed.

For the D768 direct four-save mean at 95 on 159 documents, changing the slope above 65,536 from .20 to .16 saves .000325 [.000084,.000566] full BPB. Books save .000190 and code .000460. The .24 slope costs .000576 [.000324,.000820]. Protected losses are identical. Select .16 for D1024. Forecast the same gains (`260eb06de27514cae206c7560f8aa8eb71b14c8c804cd3c75c840fdd91d5b7ad`).

On 192 all .16 checks pass. At .24 two of 96 code documents show a 4K difference. The absolute maximum is .302104 bits over the suffix, .003367 on its first token, and the net code shift is −.00000202 BPB. The prompt and target lengths, batch setting and checkpoint agree. All 16K, 32K and 64K losses match exactly. The [strict numerical check](https://github.com/marin-community/marin-logbooks/blob/d3f35e56696dab5459e1a70fd27e844938369037/logbooks/169-mochiko-context/mean_tail.py) caught this. Keep this failure. Replicate the .24 code run with identical options and check both results. Use this second pass separately. The first .16 books and code gains were .000187 and .000413.

### 2026-12-24 16:38 UTC - D768 favors the standard recipe at matched progress

At seven updates (7.37%) the [five-arm comparison](https://github.com/marin-community/marin-logbooks/blob/367fa7f156c03afdec8f472c7ed1a846a5c8d70d/logbooks/169-mochiko-context/notebook.md#2026-12-24-1602-utc---select-the-262k-recipe-at-comparable-training-progress) keeps 16× long sampling and the inherited global rate on both panels. Each alternative misses a source constraint. Changes are millionths of a bit per byte from the standard mean. Lower full and higher G64 are better.

| D768 arm | Full / G64 on 159 | Full / G64 on 192 | H100 hours |
| --- | ---: | ---: | ---: |
| Standard | 0 / 0 | 0 / 0 | .630 |
| 8× long | +3 / −428 | +19 / −238 | .557 |
| 32× long | +293 / +244 | +380 / +153 | .629 |
| 1.5× global rate | −29 / +83 | −67 / +50 | .777 |
| 2× global rate | −43 / +43 | −112 / −10 | .706 |

Counting training for all five requires 3.30 H100 hours. The result at D768 could be dominated by the first few batches. Use column two for the locked D1024 forecasts. Select standard in 87.3% of paired draws and nominate 2× global rate as closest challenger (55.9% of draws). Project exclusion does not change either choice. Raw uses standard and 1.5×. Forecast SHA-256 for mean `2251e46f37c7b7641e6b68539952d7d5b5beba8effa75f7b6acea153c2073b18` and raw `b46efb657941ed0cec549ffbdcd1589db183558a0608e66e00d97ff9a66871ee`.

### 2026-12-24 16:41 UTC - Fourth-width test for the four-save mean

The [previous fourth-width forecast](https://github.com/marin-community/marin-logbooks/blob/bd4d8a397493461b47ab1b53a2bc8ec37235eb16/logbooks/169-mochiko-context/notebook.md#2026-12-24-0824-utc---keep-the-fourth-width-test-separate-from-the-fourth-checkpoint) scored raw saves. For the terminal weight mean at 1,833, predict the D2048 change from its direct 65K parent as the arithmetic mean of changes from the 65K parents at D768, D1024 and D1536 to their respective 95, 254 and 754 weight means. Compare a line in log width on these changes, copying D1536, scaling by 64K loss, and holding the parent. Compare to the three-point forecasts made within D2048. Test on 159, 192 and removing the one overlapping project on 159, reporting errors in G64 and full and the largest across these and 4K, 16K, 64K. The terminal recipient mean is unseen. Earlier raw and averaged results informed the selection of models.

**Tail repeat.** Of the 576 code rows at D768 in the second run with slope .24, only two differ from the first, both at 4K and only on total and first-token bits. They now match native exactly. On 192 the .16 slope saves .000300 [.000123,.000480] full BPB and .24 costs .000688 [.000484,.000892]. For MRCR at D2048, evaluate .16 and .24 against .20 on the terminal weight mean. Freeze the natural-text choice from smaller widths. Test teacher-forced full-answer likelihood on 108 conversations overall and the subset at least 131,072 tokens away. Require improvement in both for an MRCR win. Report gain vs 4K separately.

### 2026-12-24 16:44 UTC - A full-budget D2048 prediction from the three smaller widths

Use `mean_width --panel cross --recipient d2048`. Add `--exclude-overlap` separately and use `--panel fresh` after measuring the remaining 65K parents on the 192 documents. Add `--verify` only to open the terminal recipient mean. Repeat at D1024 and D1536 as replays. Five synthetic tests pass. The [prior](https://github.com/marin-community/marin-logbooks/blob/8aaaaa654e1436271b75b42d3c4547ce4ad5748e/logbooks/169-mochiko-context/notebook.md#2026-12-24-1641-utc---fourth-width-test-for-the-four-save-mean) uses no D2048 extension measurements in the fit. SHA-256 `feed592af97cdbd1f7f704a6fc47eb2c6223b7e2bbdc526f6df005fe37ac5696`.

| Method on 159 | Full BPB | G64 |
| --- | ---: | ---: |
| Hold parent | .473216 | .015782 |
| Average change | .467379 | .019633 |
| Nearest change | .465269 | .022789 |
| Line in log width | .464343 | .024454 |
| Relative change | .468468 | .019011 |

Excluding the project, the primary prediction is .467817 / .019817. Both sources are forecast to pass the short limits on all 4,000 paired draws. This is a substantive forecast given the 16K regression on code at 1,024.

**History views.** At D1024 forcing access to the far keys in one global layer costs .001899 [.001242,.002569] full BPB and loses .000532 G64 compared with the near view. Cost vs ordinary is .002365. The paired exchange gives −.000197 [−.000723,+.000321] additional benefit from the true prefix and +.000335 cost of distraction. Exclusion gives .001886 higher full loss vs near. Stop this treatment at D1024.

### 2026-12-24 16:48 UTC - How much can 7% of the extension tell us?

The [parent-only transfer](https://github.com/marin-community/marin-logbooks/blob/0f1619b7d308ccd2f3cab603cf1e14a075fb2144/logbooks/169-mochiko-context/notebook.md#2026-12-24-1644-utc---a-full-budget-d2048-prediction-from-the-three-smaller-widths) misses G64 by .000380 at D1024 but .004733 at D1536 on 159. G64 at the respective 65K parents is .016082 / .011066 and at the final direct means .018545 / .018073. The change is especially large at D1536.

Use ordinary four-save means at 7, 18, 53 and 128 updates as anchors. Add the average change from this point to the terminal mean at each smaller width to the recipient anchor, with the same comparisons as the earlier parent-only forecast. At D2048 repeat with its staged mean at 128, keeping all three direct donors. A win needs smaller absolute gain and worst-of-five errors than holding the anchor. D1024 and D1536 are replays. D2048 has two unseen terminal means. Compare with the 65K transfer on direct and with using the measured direct endpoint for staged.

**Stopping.** At 256, 512 and 1,024 choose the earliest projected direct four-save mean within .0005 BPB of the projected endpoint on 159. Use the [frozen matched fractions](https://github.com/marin-community/marin-logbooks/blob/abd16650a934b5046bb9191e38da17fab53a3020/logbooks/169-mochiko-context/notebook.md#2026-12-24-1613-utc---direct-mean-forecasts-before-the-1833-result) and compare log, relative, inverse root and hold. Guard increases in 4K, 16K, 64K and full loss and drops in G64 separately on both sources. Verify those same choices on 192. Price each choice from launch to permanent save using predicted and actual GB200 costs. Potential savings exclude testing and search.

**MRCR.** On 72 requests with distance ≥65,536 the far training view costs .004219 [.003657,.004806] BPB vs near and .009992 [.008988,.011058] vs normal history. Benefit of retaining the requested turn drops .003318 vs near. The first 16 tokens cost .055609 more bits per token vs near. The far treatment fails both natural-text and MRCR tests.

### 2026-12-24 16:51 UTC - D1024 confirms the attention slope change

At D1024 on 159, the .16 tail saves .000230 [.000047,.000424] full BPB vs .000325 forecast. G64 improves by exactly this amount, with identical aggregate and first-token losses through 64K. Books save .000279 and code .000181. On 192 the equivalent gain is .000401 [.000207,.000593]. The .24 alternative costs .000475 and .000402. For D1536 select .16 and predict .000277 saved on both panels. SHA-256 `02943d0c88d6b23357a5d8e5bfe372c729946a6893798859ea99a9dc8f742be1`.

For [the early transfer](https://github.com/marin-community/marin-logbooks/blob/146114d03a33a3b41828de25fa501c27f1995f94/logbooks/169-mochiko-context/notebook.md#2026-12-24-1648-utc---how-much-can-7-of-the-extension-tell-us) use `mean_width --panel cross --recipient d2048 --anchor progress`, then repeat with `--anchor staged`. Apply the same controls for overlap and fresh documents. At smaller widths the anchors come from separate pilot launches with the ordinary recipe and the same seed. The original parent-only JSON is unchanged in synthetic tests. For stopping run `mean_stopping --origin 256`, also 512 and 1024. Repeat with `--exclude-overlap` throughout. Use `--verify --fresh` for the chosen stops. Fourteen synthetic tests passed, including checks for no future reads and locked choices on new documents.

### 2026-12-24 16:55 UTC - The direct mean stopping rule uses the whole budget

The primary [stopping rule](https://github.com/marin-community/marin-logbooks/blob/888fb79d5f77e3b1de43ad373dfc3c38fb47410b/logbooks/169-mochiko-context/notebook.md#2026-12-24-1651-utc---d1024-confirms-the-attention-slope-change) at each of 256, 512, 1,024 selects 1,833, as do log and relative. All 4,000 document draws for the primary choose 1,833, including after removing the overlapping project. These rules project no savings. At 1,024 matched progress projects .001463 remaining full improvement on books and .000551 on code. Inverse root chooses 512, 1,024 and 1,833 in order. A successful stop at 512 or 1,024 would speed up the 262K stage by 3.407× or 1.763× in predicted elapsed time. Hold always takes the origin.

On 192 at D2048 predict .456245 / .016132 full / G64 directly from the 65K parent plus the three smaller-width changes at the end of training. Relative predicts .457340 / .015564. SHA-256 `18db2909a10c23093813dc28a564e87024c32094c7c4bc1bbcf2125db3c00f00`. D1536 parent-only G64 error on 192 was .003264. D1024 G64 errors at 159 / 192 improve from .000380 / .000542 to .000320 / .000185 using the 7% anchor. At D1024 the largest of five errors falls from .001401 / .000831 to .000445 / .000302. These smaller-width results are retrospective.

### 2026-12-24 16:59 UTC - The D1024 choice changes across panels

The [matched-progress selection](https://github.com/marin-community/marin-logbooks/blob/bd4d8a397493461b47ab1b53a2bc8ec37235eb16/logbooks/169-mochiko-context/notebook.md#2026-12-24-1638-utc---d768-favors-the-standard-recipe-at-matched-progress) picked ordinary. On D1024 through 18 steps this is the feasible minimum on 159, including after project exclusion. On 192 the best point estimate is 8× long odds. Relative to ordinary its changes in full and G64 are −.000262 [−.000618,+.000084] and +.000258 [−.000057,+.000591]. The same arm loses .000094 G64 on 159. None of the four alternatives meets the stronger .0005 improvement on both sources. For the nominated 2× global rate the forecast was −.000043 / +.000043. Measured +.000087 / −.000169 on 159 and −.000090 / +.000213 on 192. The differences between recipes are hard to predict at this scale. Training all five took 6.456 H100 hours. Ordinary was 1.246.

For D1536 keep ordinary, with 1.5× global rate as the challenger. Its forecast vs ordinary is −.000022 full / +.000019 G64. The bootstrap selects ordinary in 83.3% of draws. On raw the prediction instead favors 2×. SHA-256 for mean `aa3f3aedddf13da5469b0df21de6c88c4b7965847ff9baeb0dbda66fd9f441e8` and raw `0c539386d9b9e41ff926fe7a1ecd1e236b51b818477fa3df0c180dfad5ed08d3`.

**D2048 time.** The direct 262K leg completed 1,833. Measured 21,075.1 s / 372.028 allocated GB200 hours vs 21,123.5 s / 373.223 forecast. Sum across the two launches through their saves. A stop at 512 has measured clock ratios of 3.400× elapsed and 3.459× allocated, or 1.619× elapsed from 4K. At 1,024 these are 1.760×, 1.770× and 1.305×. Both stops still need comparison with final quality. The continuation from the staged handoff has started.

### 2026-12-24 17:15 UTC - Does the 262K extension help predict tool calls?

Use the existing [Agentic BPB](https://github.com/marin-community/marin-logbooks/issues/169) development panel in place. Of 16,386 argument spans, 1,173 have at least 65,536 tokens of common history for both tokenizers. They cover 849,557 target bytes, 43 sessions and 20 repositories. Their 65K behavior was examined previously. Losses under the larger cap are unseen in this test. The 98,304+ cut has just 497 spans from five repositories. Treat it as a sensitivity check. Do not claim independent replication from that cut.

Score the same argument bytes under caps of 65,536 and 262,144, retaining the original half-window stride and testing the smaller cap for agreement with the earlier scores. A window can contain less history than its cap. Tokenizer boundaries differ. Report BPB under each cap, their difference, and the change vs each recipe's own parent. This is a separate measure from G64 on books and code. Use the byte-weighted statistic, paired repository bootstrap, equal-repository sensitivity and leave out the largest repository. A gain win also needs better larger-cap loss with a smaller-cap penalty of at most .0005. Compare with Qwen3.5-2B-Base.

**Forecast.** Score D2048 direct and staged 65K parents, the direct four-save means at 128, 256 and 512, and staged 128. Predict the direct results at 1,024 and 1,833 with a line in log steps through the latest three direct means. Compare holding the last and transferring the measured code-only BPB change on 159 from the last origin to the target. Transfer both caps outright and scaled by the ratio of tool to code losses at the smaller cap at the origin. Refit for 1,833 after seeing 1,024. For staged at 1,833 compare transferring the direct tool change from 128 with copying its endpoint and holding staged 128. Report absolute gain error and worst of the two losses and gain. These forecasts condition on any known natural-text observations used. No tool outcomes at the forecast target enter the fit.

**Last checkpoint.** On 159 at 1,833 D2048 direct raw achieves .469764 full / .019883 G64. This closes 37.8% of the gap to Qwen in gain. On 192 this is .459217 / .016435 and 34.2%. Relative to the direct parent, 4K / 16K losses increase .001462 / .001623 and .001891 / .001816. The raw matched-fraction stop at both origins uses all 1,833 updates. The 512-step inverse-root stop from 128 fails on both panels. Transferring the direct raw trajectory with the measured staged offset at 128 predicts .469790 / .019583 for staged, SHA-256 `b9752f2e51498a132148dca05f1b3482cb8ea9ad9362f902be2f36c9fc138903`.

### 2026-12-24 17:20 UTC - Three smaller raw endpoints and the fourth

Using the [registered width test](https://github.com/marin-community/marin-logbooks/blob/bd4d8a397493461b47ab1b53a2bc8ec37235eb16/logbooks/169-mochiko-context/notebook.md#2026-12-24-0824-utc---keep-the-fourth-width-test-separate-from-the-fourth-checkpoint), predict the D2048 raw endpoint from changes on D768, D1024 and D1536 at their full budgets, plus the D2048 parent. Verify using 159. The log-width extrapolation gives .464994 / .024583 full / G64 vs .469764 / .019883 measured. The simple mean of changes gives .469391 / .020015. Its largest absolute error over 4K, 16K, 64K, full and G64 is .000374 [.000239,.001737]. Copying D1536 gives .003374 and holding D2048's parent .004101. Removing one project, the mean gives .469845 / .020216 vs .470259 / .020093. The transfer of the mean works at the last point. On the 159 panel the same rule with 128 as anchor has .001116 maximum error. Neither result makes a fit to width reliable.

**Tail slope.** At D1536 on the four-save mean, the .16 choice from the smaller widths increases full BPB .000121 [−.000088,+.000333] on 159 vs a .000277 improvement predicted. On 192 it saves .000015 [−.000161,+.000191]. For D2048 keep .16 and predict .000145 improvement on 159. Bootstrap selects .16 in 86.9% of draws. SHA-256 `947c61ea44aa7aeef08f51f5946b86f3fcc5cace2cb92871ac43db5cc78f132a`.

**Tool calls.** Use `agent_long --corpus PANEL --out OUTPUT --batch-tokens 32768`. Add `--size d2048 --stage ctx262k --qk 1.48 --log-scale 16384 .20 1 --checkpoint LAST` and the corresponding four absolute steps via `--steps` for each mean. Use `--size 2B --stage qwen` for Qwen. Run the suffix perturbation check at 65,536. Score every call in each retained session and report only the [registered cohort](https://github.com/marin-community/marin-logbooks/blob/0437881215ed141291ccecd1dcb29abbbcdde411/logbooks/169-mochiko-context/notebook.md#2026-12-24-1715-utc---does-the-262k-extension-help-predict-tool-calls). For native models project the longer view onto the vocabulary in blocks of 1,024 targets. All 20 focused CPU tests passed.

### 2026-12-24 17:22 UTC - Test transfer on real MRCR perplexity

Use the [same 108 conversations](https://github.com/marin-community/marin-logbooks/blob/6ae637cc51aec69e55e6c6e7b5b618080c81fdd5/logbooks/169-mochiko-context/notebook.md) to test a prediction from the smaller widths. Score the entire correct answer under teacher forcing. The recent condition keeps a 4K suffix of the prompt. Use full BPB, recent BPB, their difference and full-answer perplexity. The primary target is full-answer perplexity. Include the 36 examples with the requested turn at least 131,072 tokens away as a sensitivity check.

Apply the same two transfers as on books and code. Predict the D2048 final four-save mean by adding the average change at three smaller widths to its own 65K parent or its early 262K mean. Use 7, 18, 53 and 128 steps as early anchors, 95, 254, 754 and 1,833 as endpoints. Compare holding the anchor, copying the nearest change, scaling the change with the anchor's full loss, and fitting the changes to log width. Convert predicted full BPB to perplexity using the actual fixed numbers of answer tokens and bytes. Pair the conversations in each resample.

Use `measure` at the parent and `temporal_mean` on the same checkpoints and settings as the natural-text test. Compare with the existing prediction from three D2048 means ending at 256, 512 and 1,024. The direct final raw checkpoint is a separate measurement. Repeat the early transfer for the staged D2048 mean. Earlier D2048 MRCR measurements informed these checks. Neither final weight mean has been scored.

### 2026-12-24 17:25 UTC - Freeze the tool-history analysis

With the [existing 65K baselines and the new long scores](https://github.com/marin-community/marin-logbooks/blob/95810ce8db8293638f6e1ea26351de4b3e846073/logbooks/169-mochiko-context/notebook.md#2026-12-24-1720-utc---three-smaller-raw-endpoints-and-the-fourth), run `agent_extension PARENT MEAN128 MEAN256 MEAN512 --qwen QWEN --prior-parent OLD_PARENT --prior-qwen OLD_QWEN` for direct and use the staged parent and its means separately. Test numerical agreement on every common call at 65K. Use argument bytes, no tool results or continuation tokens outside the arguments.

Run `tool_forecast --branch direct --origin 512 --target 1024`, then repeat for 512 to 1,833 and 1,024 to 1,833. For staged use `--branch staged --origin 128 --target 1833`. Add `--verify` to score a frozen prediction. Use 4,000 paired repository draws, conditional on the fixed changes in natural code. The far tail and repository sensitivities refer to the observed outcomes. The combined 25 focused CPU tests pass.

### 2026-12-24 17:29 UTC - The tool-call comparison depends on the denominator

Under the [registered argument-byte weighting](https://github.com/marin-community/marin-logbooks/blob/561a3c7782c7e87ba6f250c923788b944e807286/logbooks/169-mochiko-context/notebook.md#2026-12-24-1725-utc---freeze-the-tool-history-analysis), D2048 before direct 262K training has .106983 BPB at 65K and .099066 with available history. Qwen has .117422 and .102301. D2048 predicts these arguments better under both conditions, with a smaller gain .007917 vs .015120. The difference in gain is −.007204 [−.008484,−.001239]. The 65K loss is identical to prior scores on each of the 3,329 calls in the 43 sessions for both models.

On the 1,173 eligible calls, weighting each repository equally gives .011533 vs .010497 gain. Excluding the largest repository leaves 536 calls and .011821 vs .016144. For the 497 calls with at least 98,304 tokens of common history the gain is .008962 vs .018020, with just five repositories. Differences by weighting matter even before testing the extension.

**MRCR width.** Use `mrcr_width --corpus PANEL --recipient d2048 --anchor parent`, then `progress` and `staged`. Add `--verify` only for the final observation. Repeat the first two at D1024 and D1536 as diagnostics. All 19 focused CPU tests passed. This checks the paired manifest and counts, including 4K and full answer losses, with the registered physical sources of each four-save mean.

### 2026-12-24 17:31 UTC - D2048 endpoint predictions from 7% of the budget

Add mean changes from the three smaller widths as in the [7% transfer](https://github.com/marin-community/marin-logbooks/blob/146114d03a33a3b41828de25fa501c27f1995f94/logbooks/169-mochiko-context/notebook.md#2026-12-24-1648-utc---how-much-can-7-of-the-extension-tell-us). The model to forecast is the four-save mean ending at 1,833. Use no later D2048 observations in this fit. The raw terminal measurement is known.

| Documents | Handoff | Full BPB at 128 | G64 at 128 | Forecast full | Forecast G64 |
| --- | --- | ---: | ---: | ---: | ---: |
| 159 | Direct | .471377 | .017586 | .468411 | .018890 |
| 159 | Staged | .472140 | .016865 | .469175 | .018169 |
| 192 | Direct | .459866 | .014517 | .456978 | .015777 |
| 192 | Staged | .460848 | .013836 | .457960 | .015096 |

SHA-256 in row order begins `1e308e62dd6ce3cc`, `32b45f253f1f1eb3`, `d141f62745cfed6a` and `71ebfc9345b7fd57`. Direct on 159 after overlap exclusion predicts .468863 / .019072.

**D1536 training speed.** Three full batches in four over 754 updates give 1.127× elapsed vs 1.134× forecast. The 1.057× ratio including the 65K parent assumes quality holds. On 159 full/G64 is .524463/.017640 vs .524066/.018022 predicted. The .000527 cost in aggregate full BPB fails the .0005 test, with just 8.8% of paired resamples passing all per-source checks. On 192 full/G64 is .512369/.015126. The point estimates pass there with 66.6% of draws. The same schedule misses on one panel at every width measured so far.

Apply the [cost rule](https://github.com/marin-community/marin-logbooks/blob/709dd9c9faa8e3fd5a5bd6edcc664b3474e3a4e9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1510-utc---adjust-the-cut-schedule-to-the-measured-loss-budget). Cut one batch in nine at D1536, 84 of 754. Predict 9,878 s / 87.244 H100 hours, 1.053× by both clocks. Forecast .524170/.017880 on 159 and .512188/.015281 on 192. Predicted joint pass rates are 96.4% and 100% on resampled documents, conditional on one shuffle and the assumed proportional scaling. SHA-256 `2ca48dbf96ea28205609c715695b384b2f7226eb6d7801e4a2ddff9f4fa4ba31`.

### 2026-12-24 17:41 UTC - Does a verbatim passage teach the model to read farther back?

A [65K prefix exchange](https://github.com/marin-community/marin-logbooks/blob/709dd9c9faa8e3fd5a5bd6edcc664b3474e3a4e9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1510-utc---adjust-the-cut-schedule-to-the-measured-loss-budget) found little extra benefit from the correct distant prefix after ordinary training. The [mention treatment](https://github.com/marin-community/marin-logbooks/blob/cb20c9a34cccc2e1d501efb7c68a47ae0c3c7491/logbooks/169-mochiko-context/notebook.md#2026-12-24-1135-utc---can-we-train-the-model-to-recover-a-specific-distant-mention) touched few training labels. Test a stronger signal while holding the local evidence and total loss weight fixed.

Within a single document, copy a 128-token passage to an earlier slot 80–160 Ki tokens back or 8–32 Ki back. Fill the other slot with a matched distractor from the same document. The source is on a 12 Ki grid after 100 Ki, phased using the first 128 tokens. Both arms mask the 256 inserted labels and the two exits. Move this mass to the 128 intact original labels. Their last 4,096 tokens stay intact. The arms see the same multiset of tokens. The treatment teaches exact continuation and can hurt ordinary prediction if the learner overuses repetition. The unchanged stream is a second control.

**Preflight.** Run `replay_audit --size d1024 --corpus` on the seven 262K panels, then repeat at the other widths. Audit the exact 1,024 training rows used in each pair. Use seed 262145 at D768 and D1024 and 262144 at D1536 and D2048. Verify the original stream digest against the [shuffle audit](https://github.com/marin-community/marin-logbooks/blob/5e4ccad141203dca3d567eab1ea0de16af67de30/logbooks/169-mochiko-context/notebook.md). Require 0.5–2% of loss on boosted originals, at least 90% clean distinct spans, and ≥128 clean spans across ≥32 fragments each in code and non-code. Deduplicate for support. Reject new or touched evaluation anchors and increases in repeated rows. Do not select individual training examples using the evaluation set. Emit only counts and digests.

**Comparison.** Use `train --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --updates 64 --at-update 8 --at-update 16 --at-update 32 --data-seed 262145 --replay-span far --version 2026.12.23 --wandb-mode offline --run` and repeat with near. Only train at widths passing preflight. Use GB200 only at D2048, conditional on smaller-width results. Run `displacement_effect --treatment replayspan --panel cross --recipient d1024 --swapped`, then exclude the overlapping project. The primary test is the four-save mean. Require at least .0005 higher true benefit and no higher swapped BPB vs near, at least .0005 lower full loss with better gain and ≤.0005 short penalties vs both controls by source. Replicate on 192 and evaluate real MRCR if successful. Eight distinct CPU plans, 270 training and scoring checks, and a further run of 18 audit, transform and comparison checks passed.

**Retrieval.** On the 108 MRCR conversations D2048 direct raw ends at 1.036573 answer perplexity, down from 1.046789. The same-byte BPB improves .002934 [.002497,.003405]. Qwen uses a different tokenizer. D2048's full loss is .010747 vs Qwen .028671. Its gain over 4K is .407567 vs .465742. On D1024, replaying the MRCR forecast using D768 alone predicts 1.153612 from the parent or 1.144809 from 7%, vs 1.099129 actual. The change in full BPB has opposite signs at the two smaller widths.

### 2026-12-24 17:53 UTC - The averaged endpoint is predictable from 1,024

On D2048 direct use the final four-save mean at 1,833. The [1,024 origin predictions](https://github.com/marin-community/marin-logbooks/blob/abd16650a934b5046bb9191e38da17fab53a3020/logbooks/169-mochiko-context/notebook.md#2026-12-24-1613-utc---direct-mean-forecasts-before-the-1833-result) were frozen before this checkpoint. Both panels use this same training run. Full / G64 in BPB.

| Documents | From parent | From 7% | From 1,024 | Measured |
| --- | --- | --- | --- | --- |
| 159 | .467379 / .019633 | .468411 / .018890 | .468608 / .019173 | .468618 / .019340 |
| 192 | .456245 / .016132 | .456978 / .015777 | .458094 / .015696 | .458193 / .015805 |

The maximum of five absolute errors on the two panels is .000288 / .000208 from 1,024, .000537 / .000441 extrapolating three points in log updates, .000997 / .000676 holding 1,024. The 7% transfer hits G64 within .000450 / .000028 and misses the worst-of-five limit on both panels. The 65K method predicts gain well at D2048 but missed badly at D1536. These use the smaller widths for the change on the same evaluation documents. Excluding the overlapping project yields .469092 / .019547 vs .468863 / .019072 from 7%.

The mean closes 32.8% [23.5%,46.0%] and 27.8% [21.0%,36.3%] of the 65K parent's G64 gap to Qwen. Full loss improves .004598 and .003368. Short limits pass on both sources of 159. Code at 4K on 192 costs .000514, missing our threshold of .0005. Passing draws are 88.7% and 39.3%, conditional on the training seed. These are marginal intervals over documents.

**Real MRCR before scoring the final means.** Averaging the three smaller-width changes in full answer BPB and converting to perplexity predicts 1.048162 from the direct parent or 1.051723 from 7%. For staged the latter gives 1.050346. Forecast hashes start `be9947e3ba2951d3`, `3d00e356e6310551`, `075e719556977abd`. The unconstrained log-width fit from the parent yields a physically impossible .981849. Count this as a failure. The [rolling forecast](https://github.com/marin-community/marin-logbooks/blob/44bae93127bed9bd4e2ea6a13957a32b6136c8e7/logbooks/169-mochiko-context/notebook.md#2026-12-24-1506-utc---a-second-doubling-for-the-direct-weight-mean) using only D2048 through 1,024 predicts 1.038237. Holding gives 1.039027.

**Verbatim audit.** The [initial placement](https://github.com/marin-community/marin-logbooks/blob/e2b5c66a6a9cf42252b09ec33dce737bf7180a8b/logbooks/169-mochiko-context/notebook.md#2026-12-24-1741-utc---does-a-verbatim-passage-teach-the-model-to-read-farther-back) failed the 90% clean-span gate at all four widths. The rates were 88.42%, 88.22%, 89.29% and 89.13%. No training. Keep every threshold and the same interval draws and slot reservations. Now discard events with the first 32 tokens of the passage already present in the same document before it starts. This filter uses only training tokens. Repeat the audit at all four widths. The updated recipe hash is `de4ccf9164858fe9290be9e6c51d69eca03eb24e51c5834e7370b7fdda8657b8`. Checked all eight old identities against their original CPU plans before changing the fingerprints. All 29 focused CPU tests passed.

### 2026-12-24 17:58 UTC - Forecast tool calls from the first three means

On the [1,173 tool calls](https://github.com/marin-community/marin-logbooks/blob/561a3c7782c7e87ba6f250c923788b944e807286/logbooks/169-mochiko-context/notebook.md#2026-12-24-1725-utc---freeze-the-tool-history-analysis) the direct gain over the smaller cap goes .007917 at the parent, .008134 at 128, .008117 at 256 and .008187 at 512. The final change from the parent is +.000270 [.000001,.000351] while larger-cap BPB improves .000616 [.000372,.000783]. Intervals resample repositories on this fixed run.

Apply the registered log-step fit. The forecast at 1,024 is .106724 smaller / .098525 larger / .008198 gain. At 1,833 it is .106790 / .098569 / .008220. Transferring code predicts .008748 gain at 1,833 or .008437 scaled. Holding gives .008187. SHA-256 of the forecasts begins `142f2c83f166880c` and `48ad1d4250c064f7`.

### 2026-12-24 18:01 UTC - The direct 1.76× stop misses quality

The [matched-progress rule](https://github.com/marin-community/marin-logbooks/blob/8fcbd22e351fb69abeba72c53b162e4b17197b8b/logbooks/169-mochiko-context/notebook.md#2026-12-24-1655-utc---the-direct-mean-stopping-rule-uses-the-whole-budget) forecast the full 1,833 steps. That was the earliest acceptable D2048 four-save mean among the tested stops from 256. These are ratios of elapsed training time to the save, counting both launches. The penalties are the worst loss or gain regression across caps and sources relative to the final mean. Each must be at most .0005. The last column includes training from 4K to 65K.

| Stop | Forecast ratio | Measured | 159 penalty | 192 penalty | Measured from 4K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 | 6.385× | 6.350× | .003512 | .002402 | 1.839× |
| 512 | 3.407× | 3.400× | .002256 | .001974 | 1.619× |
| 1,024 | 1.763× | 1.760× | .001155 | .000865 | 1.305× |
| 1,833 | 1× | 1× | 0 | 0 | 1× |

At 1,024, 0 of 4,000 draws pass on 159 and 3.15% pass on 192. Comparing a model with itself in this stopping test does not ensure that its short losses match the 65K parent.

**Extrapolation.** Average absolute next-point errors across the eight matched windows, weighting D1024, D1536 and D2048 equally. The rows give millionths of a bit per byte for full / G64 / worst of five. Only the last D2048 target was still unseen at registration.

| Method | 159 | 192 |
| --- | ---: | ---: |
| Hold | 811 / 409 / 811 | 565 / 312 / 583 |
| Three-point log | 316 / 144 / 433 | 318 / 236 / 411 |
| Matched progress | 212 / 154 / 343 | 357 / 191 / 453 |
| Relative transfer | 200 / 189 / 332 | 254 / 212 / 390 |

For the terminal mean alone the three-point log gain error beats matched progress on 159 by .000002. Matched progress wins on 192 and on both five-measure comparisons.

**Endpoint weight blends.** On 159 / 192 at 1,833, moving one quarter back to the 65K parent predicts costs of .001150 / .000842 full BPB and .000889 / .000686 lost gain. Preserving global projections predicts .000260 / .000155 cost and unchanged gain. The latter passes in 53.8% / 54.5% of draws. SHA-256 begins `adbc07a3965160eb` and `13f74b47a8953f97`.

**Synthetic preflight.** After removing passages with familiar openings all four audits pass. D768, D1024, D1536 and D2048 have .586%, .577%, .558% and .559% of mass on the boosted originals. Distinct clean code spans are 1,619, 1,592, 1,598 and 1,566. Start with the [paired D1024 test](https://github.com/marin-community/marin-logbooks/blob/e2b5c66a6a9cf42252b09ec33dce737bf7180a8b/logbooks/169-mochiko-context/notebook.md#2026-12-24-1741-utc---does-a-verbatim-passage-teach-the-model-to-read-farther-back).

### 2026-12-24 18:08 UTC - How much more does the correct prefix help?

[Exchange](https://github.com/marin-community/marin-logbooks/blob/709dd9c9faa8e3fd5a5bd6edcc664b3474e3a4e9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1510-utc---adjust-the-cut-schedule-to-the-measured-loss-budget) the distant history for a length-matched distractor and keep the recent 65K. True benefit is the loss difference between swapped and correct prefixes. The distraction cost is the loss difference between swapped and recent-only. Gain is their difference. The D2048 direct terminal mean improves gain over its 65K parent primarily by reducing distraction.

| Documents | Change in true benefit [95%] | Reduction in distraction [95%] | Extra benefit for Qwen [95%] |
| --- | ---: | ---: | ---: |
| 159 | +.000360 [−.000534,+.001267] | .003198 [.002561,.003832] | .006533 [.003324,.010221] |
| 192 | −.000575 [−.001347,+.000232] | .003321 [.002713,.003952] | .006037 [.003749,.008385] |

A 4,096-byte limit on boundary compensation retains 152 / 186 documents and changes the estimates of extra benefit for Qwen to .006396 / .005773. Different tokenizers imply different boundaries. On the same target bytes, full BPB is lower by .075277 / .079784 for D2048.

**Staged 262K.** Predicting the 256 mean by applying the direct change from 128 gives .471824 full / .017398 G64 vs .471630 / .017360 measured on 159. On 192 the result is .460431 / .014276. Using 256 as the new origin predicts .469187 / .018581 and .458927 / .015183 at 1,833. Forecast hashes start `a3dbf2351a145326` and `085898cff304c5c8`. On MRCR the staged mean reaches 1.039267 at 256. The extra .000060 improvement in answer BPB over 128 has interval [−.000053,+.000175].

**Cap comparison.** The earlier tool-call run on the staged parent used the old 5,632 floor and .113 slope. The paired validator rejected it. Rescore that exact parent with the original `agent_score --size d2048 --stage ctx65k --qk 1.48 --log-scale 16384 .20 1 --conditions 4k 16k 65k --batch-tokens 32768`. Hold position scaling fixed on both sides of the implementation check. Preserve the old result separately.

### 2026-12-24 18:10 UTC - Repeating the D1024 speedup

The first independent shuffle (262145) with [one cut every seven updates](https://github.com/marin-community/marin-logbooks/blob/be0a2248df7b87e5d6835898735786ba65488277/logbooks/169-mochiko-context/notebook.md) passes the short, full and gain limits on both panels. Full training through 254 took 2,689.199 s and 11.699 H100 hours. The cut schedule took 2,535.451 s and 11.025 H100 hours, a 1.061× elapsed ratio vs 1.091× forecast. These ratios compare just the 262K leg. They do not charge the search that chose the schedule.

| Documents | Forecast full / gain change | Measured | Both sources pass in paired draws |
| --- | ---: | ---: | ---: |
| 159 | +.000204 / −.000140 | +.000248 / −.000172 | 70.2% |
| 192 | +.000156 / −.000070 | +.000205 / −.000008 | 96.1% |

**Tool predictions.** At D2048 step 1,024, gain on argument bytes is .008293 vs .008198 predicted from the first three means. Full BPB is .098114 vs .098525 predicted. Maximum error over three metrics is .000411 vs .000336 for holding and .000239 for code transfer. The measured change in gain from the parent is +.000376 [.000070,.000541]. Both losses improve.

Refitting on 256, 512 and 1,024 predicts .106381 / .098020 / .008361 smaller cap, larger cap and gain at 1,833. Transferring code gains outright predicts .008891, scaled .008559. Hold .008293. SHA-256 `cdacc51ede8c2b115a1f620fa51f8e6d82b14242b57149e3b3ab63ed10ca84a7`.

### 2026-12-24 18:26 UTC - The fourth point on two other prediction tasks

**Real OpenAI MRCR.** Across [108 conversations](https://github.com/marin-community/marin-logbooks/blob/dae73242da200d5a8ea4e2ae0e5928cdee305a5a/logbooks/169-mochiko-context/notebook.md#2026-12-24-1753-utc---the-averaged-endpoint-is-predictable-from-1024), the D2048 direct terminal mean reaches 1.037025 answer perplexity. The average change over the smaller widths gives 1.048162 from the parent or 1.051723 from the 7% point. Holding the D2048 observations gives 1.046789 and 1.040837. Width transfer is worse than holding on both. Extrapolating three D2048 means beats holding the most recent value three times.

| Updates in fit | Target | Log forecast | Hold | Measured |
| --- | ---: | ---: | ---: | ---: |
| 64, 128, 256 | 512 | 1.040665 | 1.040712 | 1.039619 |
| 128, 256, 512 | 1,024 | 1.039171 | 1.039619 | 1.039027 |
| 256, 512, 1,024 | 1,833 | 1.038237 | 1.039027 | 1.037025 |

Compared with the parent, full BPB improves .002804 [.002361,.003277]. Full BPB is .010878 against .028671 for Qwen. MRCR gain over 4K is .404008 against .465742. Compare BPB across tokenizers.

**Attention slope.** At D2048, .16 relative to the inherited .20 saves .000027 [−.000165,+.000228] full BPB on 159, much less than the .000145 forecast. On 192 it costs .000030 [−.000147,+.000200]. On real MRCR it hurts overall (.000125 BPB), helping at ≥131K distance (.000088). The .24 slope has the opposite signs at −.000083 and +.000090 BPB. Neither alternative meets the retrieval rule. Use the original .20.

**Tool-call arguments.** With 1,173 calls, the D2048 direct terminal mean has .106018 BPB under the smaller cap and .097753 under the larger. Gain is .008265 vs .008361 predicted from 1,024 and .008220 from 512. Holding 1,024 gives the smallest gain error at .000028. Full loss improves .001313 [.001143,.001797] vs the direct parent. Gain increases .000348 [.000079,.000565]. This closes just 4.8% of the byte-weighted gap in tool-call gain. Weighting the 20 repositories equally gives gain .011293 vs .010497 for Qwen. Dropping the largest gives .012213 vs .016144. The results depend on weighting.

The [repeated 65K condition](https://github.com/marin-community/marin-logbooks/blob/c3580a4d0bb6860e44aa77143fa835edd82a6c37/logbooks/169-mochiko-context/notebook.md#2026-12-24-1808-utc---how-much-more-does-the-correct-prefix-help) agrees on all 3,329 calls in the selected sessions after matching the attention parameters. For staged 1,833, transferring the direct change after 128 predicts .106185 / .098248 / .007937. Copying predicts .008265 and holding .007807. SHA-256 `6cd0deae1b43b1bddbcdd0aa32aec1bfcb9bb0ee9a93863fec5edae49c75f3c7`. The staged clock through 512 is 6,557 s / 111.784 GB200 hours vs 6,586 / 112.153 predicted.

### 2026-12-24 18:31 UTC - Supervise a global head at a distant continuation

D2048 has a [true-prefix deficit](https://github.com/marin-community/marin-logbooks/blob/c3580a4d0bb6860e44aa77143fa835edd82a6c37/logbooks/169-mochiko-context/notebook.md#2026-12-24-1808-utc---how-much-more-does-the-correct-prefix-help) relative to Qwen of .006533 / .006037 BPB at the end of training. Predictors with a distant-only cue account for .002135 / .001450. Test a direct attention objective on the existing rows. No evaluation text is used for training.

**Eligibility.** At a supervised predictor i, the last four tokens have exactly one earlier occurrence within the current document, ending at j. Require j+2 ≤ i−65,536. Select up to 128 positions per row by seeded priority (169), with original weights and no upweighting for sampling. Eligibility uses the visible prefix, the supervision mask and document bounds. Sampling among all eligible predictors is retrospective. The target key is j+1. Use 31 distinct stratified negatives from the same region of up to 16,384 tokens. Keep them clear of the occurrence and leave every key shiftable by one inside the same distant prefix.

**Audit.** Use `train --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --version 2026.12.23 --wandb-mode offline --cue-loss audit --data-seed 262147 --updates 8 --run`. The audit multiplies the new loss by zero. Require finite statistics, no expert drops, at least 2,048 sampled cues in ≥32 rows, and the weighted token-match rate at j+1 to exceed both j+2 and the first sampled negative by ≥10 percentage points in aggregate and to beat each on at least six of eight batches. Check whether the selected head already retrieves the continuation. Skip this training test if its top-1 accuracy among 32 candidates is ≥90%.

**Treatment.** Use the first query head of each logical global KV group after the native key convolution, normalization and query scaling. Supervise layer 8 of 12 at D1024, 12 of 16 at D1536 and 16 of 22 at D2048. That gives one supervised head at the two smaller widths and two at D2048. Compute sampled-key cross entropy in nats, mean over groups, weighted sum over positions, times two divided by all batch tokens. Add to ordinary LM loss without changing attention visibility. Shift all 32 indices by one in the control. Preserve all other settings of the ordinary model, including optimizer, labels, shuffle and inference structure.

If the audit passes, run `--cue-loss aligned` or `shifted` with `--data-seed 262145 --updates 64 --at-update 8 --at-update 16 --at-update 32` at D1024. Compare the four-save mean to shifted and ordinary using `evidence_effect --objective cue --recipient d1024 --panel cross --swapped`. Predict more benefit from the correct prefix. Require ≥.0005 higher true benefit and no higher swapped BPB vs shifted in the equal-source average. Also require ≥.0005 lower full BPB, higher G64 and short losses no more than .0005 worse at each cap against both controls, separately on each source. Check overlap exclusion and report raw as secondary. If successful, repeat on 192, check real MRCR and use seed 262144 at larger widths, GB200 only at D2048.

**Engineering checks.** Reproduced the seven distinct identifiers with CPU-only plans. Verified the exact earlier matches against a chronological reference, and sampled logits and gradients against dense enumeration with one, four and eight context shards. Two end-to-end CPU tests verified the audit's zero change to ordinary CE and query gradients, nonzero gradients in the selected block for both treatments, exact loss when no cue is available, and two optimizer updates with eight shards and pinned host state. JAX's optional leak checker flagged the rematerialization cache on both the unmodified model and the hook. The end-to-end checks ran with the ordinary JAX settings. The 140 analysis and temporal-mean tests and scoped lint and Pyrefly checks passed.

### 2026-12-24 18:44 UTC - Repair short losses at the end of D2048

The [prediction](https://github.com/marin-community/marin-logbooks/blob/be0a2248df7b87e5d6835898735786ba65488277/logbooks/169-mochiko-context/notebook.md#2026-12-24-1801-utc---the-direct-176-stop-misses-quality) that holding global projections fixed while shrinking the other changes by a quarter preserves G64 was wrong. At 1,833 it costs .000593 / .000282 in G64 vs the unmodified mean on 159 / 192. Full BPB changes by +.000128 / −.000274. The joint point limits pass only on 192.

Now retain 150% of the global changes and 75% elsewhere, as at [1,024](https://github.com/marin-community/marin-logbooks/blob/5e4ccad141203dca3d567eab1ea0de16af67de30/logbooks/169-mochiko-context/notebook.md#2026-12-24-1549-utc---a-two-panel-pass-with-global-projections-at-1024). Predict changes −.000143 / −.000453 full / G64 on 159 and −.000756 / +.000184 on 192, with all limits passing in 10.4% / 55.5% of draws. Forecast hashes start `a4caca7b0a0e3fca` and `4a3114824877f6cf`. Check MRCR and the benefit of the correct prefix separately.

**Synthetic passages.** The far copy improves correct-prefix benefit by .000102 [−.000101,+.000309] vs the near copy on D1024. This falls well short of .0005. It saves .000053 full BPB and increases G64 by .000004. Relative to the original, the changes are −.000049 full and +.000126 G64. No paired resamples meet the combined requirements. Excluding the overlapping project gives .000084 extra benefit. Training took 794.2 s far and 794.4 s near. Stop this treatment.

**Staged D2048.** At 512, raw on 159 gives .471637 / .018529 vs .471727 / .018470 predicted from 256. Transferring the remaining direct change from 512 predicts .470225 / .019502 at 1,833. Hash starts `d2d41f525c22f26d`.

### 2026-12-24 18:46 UTC - Audit the whole batch sequence

The [cue audit](https://github.com/marin-community/marin-logbooks/blob/604a6debfbf5054b9164447163476d262aa93a39/logbooks/169-mochiko-context/notebook.md#2026-12-24-1831-utc---supervise-a-global-head-at-a-distant-continuation) has 188,583 eligible predictors and 11,558 sampled cues on 94 rows. Of those sampled, 58.80% match the next token vs .57% shifted and 1.32% random. The selected head scores 80.28% top 1. The stored summary has zero drops on the last batch and lacks the first seven. Repeat the zero-loss audit unchanged except for emitting the maximum per-layer overflow on every step and recording the effective audit coefficient of zero in the serialized objective. Require zero on all eight batches. The six training identities are unchanged. The new audit fingerprint ends in `d5a10468`. Five CPU checks including gradients and multi-device training passed.

### 2026-12-24 18:47 UTC - Do two 128K chunks work better than four 65K chunks?

Keep every fourth batch cut, including the first. Use two 131,072-token chunks on those batches at all widths. For an intact row of length N, four chunks remove 3N²/8 causal pairs and two remove N²/4. Packing can reduce both. Predict the change in each metric and the savings in elapsed time and GPU hours at 2/3 of the measured change from always full to four chunks. Alternatives use 1/3 for the boundary count, 1 for cutting just as often, 0 for no effect, and G128/G64 under ordinary training for the relative value of the lost prefix. Use the same mean windows, penalties by source and two panels as [the period experiment](https://github.com/marin-community/marin-logbooks/blob/709dd9c9faa8e3fd5a5bd6edcc664b3474e3a4e9/logbooks/169-mochiko-context/notebook.md#2026-12-24-1510-utc---adjust-the-cut-schedule-to-the-measured-loss-budget).

Use `train --version 2026.12.23 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --wandb-mode offline --size d1024 --cut-history-period 4 --cut-history-width 131072` and the same update and save options as the corresponding four-chunk run. The long runs at D768, D1024 and D1536 end at 95, 254 and 754. Use 256 as the pilot at D2048 with `--accelerator GB200`. Run `half_cut --recipient d1024 --panel cross` before measurement, repeat with `--exclude-overlap` and separately with `--panel fresh`. Add `--verify` afterward. These are comparisons on fixed rows and seeds. No change to inference.

**Prospective terminal choice.** For the D2048 1,833-update run, consider four chunks at periods 5 through 10 and two chunks at period 4. For the first family, take the average effect of four chunks at period 4 across the three smaller endpoints and D2048 at 256. Multiply by ceil(1833/k)/459. For two chunks use the corresponding observed average effect without rescaling. Predict the change relative to the measured D2048 ordinary mean. Compare the smaller widths alone, D2048 alone and zero. Use the four observations for selection and both primary panels with no exclusion. Retain candidates with worst point cost over all losses and G64 by source at most .0004 and at least 70% of joint paired draws meeting .0005. Prefer the largest fraction of removed pairs, breaking ties on smallest worst cost then longer period. If none pass, the highest joint pass fraction defines an exploratory comparison. Compare elapsed time and allocated GPU hours separately. Account for the restart in the ordinary reference. The savings exclude search.

The terminal runs start at the direct 65K handoff and own all saves. Cut batches in the final window are 1,833 at periods 4 and 8, 256 at period 5, and 512 at period 7. The other three schedules have no cut batch in this window. All 11 CPU plans have distinct identities. All 209 training and boundary checks and 144 mean and forecast checks passed. Scoped lint and Pyrefly passed.

### 2026-12-24 18:52 UTC - Forecast the D2048 recipe at 7% of the budget

At D1536 through update 53 the D768 and D1024 forecast kept the standard recipe. This choice wins on both panels and after dropping the overlapping project. None of the alternatives meets the source-level requirements. Predicting the size of the change remains difficult. The 1.5× global rate was expected to help gain slightly. It hurts on 159 by .000227 [.000040,.000410]. Training all five consumed 40.44 H100 hours including 8.82 for standard.

Changes in full BPB / G64 are in millionths. Negative full loss and positive gain favor the alternative.

| Arm | Forecast D1536 | Actual 159 | Actual 192 | Forecast D2048 |
| --- | ---: | ---: | ---: | ---: |
| 8× long | −105 / −261 | +148 / −196 | +240 / −92 | −21 / −239 |
| 32× long | +197 / +84 | +2 / +65 | +209 / −501 | +132 / +78 |
| 1.5× global rate | −22 / +19 | +106 / −227 | −71 / −30 | +21 / −63 |
| 2× global rate | +22 / −63 | −32 / +5 | −44 / +20 | +4 / −40 |

**D2048 through 128.** The primary transfer keeps 16× odds and the inherited attention learning rate in 93.8% of draws. Nominate the 1.5× rate as the closest challenger. This choice is unstable. 38.6% nominate 1.5× and 44.0% nominate 2×. Dropping the project changes the choice to 2×. The raw check at D1536 favored 2× in advance and lost .000154 G64. Its D2048 selection is standard with 2× as challenger. SHA-256 starts `71223cce71a81d37` for the mean, `f75db1f8974c0cdd` excluding the project, `ce6c7f3d80412fa8` for raw.

**Two chunks every fourth update.** The [two-thirds rule](https://github.com/marin-community/marin-logbooks/blob/779d2aa4906115149c98e2af06a9c26b6e2278a4/logbooks/169-mochiko-context/notebook.md#2026-12-24-1847-utc---do-two-128k-chunks-work-better-than-four-65k-chunks) predicts these elapsed times, ratios to full, and terminal means. All point predictions pass. The document fractions condition on the training seed and the scaling rule.

| Width | Seconds | Speed | H100 hours | Forecast full / G64 on 159 | On 192 | Paired pass fractions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D768 | 630.55 | 1.127× | 2.512 | .670837 / .018630 | .666403 / .016244 | .973 / .897 |
| D1024 | 2508.74 | 1.086× | 10.868 | .591495 / .018233 | .580385 / .016360 | .716 / .949 |
| D1536 | 9617.74 | 1.081× | 84.927 | .524287 / .017784 | .512260 / .015219 | .513 / .972 |

**MRCR.** On the staged D2048 mean at 512, full-answer perplexity reached 1.038349 vs 1.039267 at 256. A log trend through 128, 256 and 512 predicts 1.037905 at 1,024. Hash starts `b1bc04a746545ca6`.

**Audit record.** One CPU submission reused the previous audit artifact due to an outdated source revision. Exclude this duplicate. The next launch specifies the revision with per-step routing diagnostics.

### 2026-12-24 19:07 UTC - The global blend protects code at the endpoint

Use 150% of the global QKVO displacement and 75% elsewhere in the direct terminal weight mean. [The forecast](https://github.com/marin-community/marin-logbooks/blob/c7e111d75f3c40b542cc4f0c896a45441ec332fa/logbooks/169-mochiko-context/notebook.md#2026-12-24-1844-utc---repair-short-losses-at-the-end-of-d2048) expected −.000143 / −.000453 full / G64 vs the ordinary mean on 159, and −.000756 / +.000184 on 192. Measured −.000011 / −.000211 and −.000452 / +.000073. Unlike the projection, both panels pass the point limits relative to the 65K parent. Passing fractions for the blend are 82.6% and 78.9% of paired document draws.

| Documents | Full BPB | G64 | Δ full vs parent [95%] | Δ G64 vs parent [95%] | Fraction of G64 gap closed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 159 | .468606 | .019129 | −.004610 [−.005532,−.003762] | +.003347 [.002586,.004135] | 30.8% |
| 192 | .457741 | .015878 | −.003819 [−.004539,−.003121] | +.002819 [.002173,.003475] | 28.6% |

On 192 the 4K loss increase for code falls from .000514 with the ordinary mean to .000125 with this blend. At 16K it costs .000262. These are reused panels. A similar natural-text result at 1,024 failed on real MRCR. Check retrieval separately.

**Cue audit correction.** Both intermediate coordinator launches were dry plans without `--run`. The first pointed at the previous artifact, without reading it as a training result. Neither allocated training GPUs. A separate run on the updated source recorded zero drops and zero auxiliary loss on all eight batches. Matches were 6,796 vs 66 shifted and 153 random in 11,558 predictions with positive mass. Sampled attention top-1 accuracy was 80.30%, below the 90% ceiling. Proceed with the registered D1024 pair.

**Terminal decision.** Implement the [cut schedule rule](https://github.com/marin-community/marin-logbooks/blob/779d2aa4906115149c98e2af06a9c26b6e2278a4/logbooks/169-mochiko-context/notebook.md#2026-12-24-1847-utc---do-two-128k-chunks-work-better-than-four-65k-chunks) with `terminal_cut --include-half --exclude-overlap`, later adding `--verify K` for the selected period. The joint pass probability is the product of panel pass fractions conditional on training, assuming independent document draws across panels. Within a panel the same document resample is used for every checkpoint and every width. Four synthetic tests, lint and Pyrefly passed.

### 2026-12-24 19:10 UTC - Increase the gradient from distant attention

Weighting the [supervised continuation cues](https://github.com/marin-community/marin-logbooks/blob/604a6debfbf5054b9164447163476d262aa93a39/logbooks/169-mochiko-context/notebook.md#2026-12-24-1831-utc---supervise-a-global-head-at-a-distant-continuation) targets a subset of positions. A separate test uses every token with more than 65,536 visible keys in its document. It preserves the native loss and forward pass. It changes how gradients flow through the global attention layers.

Let F be the attention output after XSA and before gating. R uses the same scaled Q, K and V with attention restricted to the most recent 65,536 keys. For upstream gradient G and n visible keys, set w = clip(n/65536 − 1, 0, 1). H is the increment in (1+w)G relative to G after rounding to working precision. The late control adds J(F)ᵀH to the native QKV gradient. The differential arm adds J(F)ᵀH − J(R)ᵀH. The subtraction cancels shared sensitivity. This is a modified update, without a claim that it descends a scalar objective. Both interventions vanish within the first 65,536 keys. The differential update costs an extra restricted attention forward and backward.

**Preflight and comparison.** Use `train --version 2026.12.23 --size d1024 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --wandb-mode offline --delta-gradient audit --data-seed 262147 --updates 8 --run`. The audit keeps native gradients while computing both candidate pullbacks for measurement. Require all five norms finite and positive, no expert drops and a ratio of differential to late norms in [.01,3] using sums of squares over steps. Audit has an extra full pullback so price each actual treatment separately. If successful use `--delta-gradient differential` and `late` with seed 262145, 64 updates and intermediate saves 8, 16 and 32. Compare the four-save means with `evidence_effect --objective delta --recipient d1024 --panel cross --swapped` using the same full, short, G64 and correct-prefix requirements as the cue experiment. Verify project exclusion and the 4,096-byte bridge sensitivity. Advance to 192, MRCR and larger widths only on success.

All seven plans match. Four worker checks include the dense attention gradient, context parallelism over eight devices, audit parity and pinned optimizer state across two updates. The short-history BF16 checks agree exactly. Separately compiled FP32 short gradients differ by up to 3.73e−9 in a diagnostic. The mixed-row FP32 attention test agrees bitwise in one executable. The 190 training and averaging checks, 16 analysis checks, scoped lint and Pyrefly passed.

**Clock for the five recipes.** D2048 direct through 128 measured 1629.392 s and 28.081 GB200 hours. Predict the same for each alternative since the width, shapes and distribution across 64 devices stay fixed. It saves once less before 128. As a second estimate multiply those costs by the mean of the three within-width ratios on H100. This gives 1481.9 s for 8×, 1619.2 s for 32×, 1657.8 s for the 1.5× rate and 1671.4 s for 2×. With only 7 updates at D768, startup and queue differences can dominate. Also keep the nearest-width and median ratio estimates. Forecast hash starts `0dde7600902fc6ef`.

### 2026-12-24 19:15 UTC - Check the endpoint on a longer continuation in the same documents

Does the [short-context repair](https://github.com/marin-community/marin-logbooks/blob/ef48b659dbce4cdc7d802b5d3ffede7f94fedd26/logbooks/169-mochiko-context/notebook.md#2026-12-24-1907-utc---the-global-blend-protects-code-at-the-endpoint) generalize beyond the one continuation per evaluation document? Score the final 4,096 UTF-8 bytes of the common history, capped at half the bytes of the smallest prompt. Round the start forward to a Unicode boundary. Delete those same bytes from all six histories. The old target is omitted entirely. This yields an earlier, longer target for documents already evaluated. It cannot establish generalization to new documents. The cap includes prompt and target. The amount visible to the first predictor falls more at 4K than at full context in relative terms.

**Design.** Use `--adjacent-target --conditions 4k 16k 64k full` on each original panel. Score the direct D2048 65K parent, direct four-save mean at 1,833, global blend at 1,833 and Qwen3.5-2B-Base. Keep the original tokenizer revisions, attention profiles and checkpoint identities. Require that every target and prompt round trips, that the two tokenizers use identical text and that all caps fit. Derive the texts locally in each worker and save only scores and metadata.

Before scoring run `adjacent_effect --panel cross`, with and without `--exclude-overlap`, plus `--panel fresh`. Copy the changes on the original targets within each source. Compare to zero. After measurement use `--verify` to test those predictions and separately rescale them by the new-to-old ratio of the parent full loss. Pair by document. The primary questions are whether the blend meets the source guardrails on both panels and how much of the Qwen G64 gap closes. Keep conditioning on the existing training runs. The 44 measurement and five paired analysis tests passed on synthetic data, along with scoped lint and Pyrefly.

**First clock.** Two 128K chunks every fourth update at D768 took 662.24 s and 2.596 H100 hours. The elapsed speedup was 1.073× vs 1.127× forecast before checking quality, or 1.023× from 4K.

### 2026-12-24 19:28 UTC - How fast is a different handoff at the same quality?

Use the direct D2048 65K handoff and direct D2048 terminal four-save mean at 1,833 as common references. Require the same .0005 short-loss budget, at least .0005 lower full BPB and positive G64 improvement vs parent on each source. At the same time require every loss and G64 to be within .0005 of the endpoint or better, separately on books and code. Both conditions must hold on the same document draw. Compare the first passing checkpoint among 512, 1,024 and 1,833 on each panel. Report both the 262K leg and elapsed time from 4K. Only count training, excluding evaluation and search.

Run `endpoint_budget --panel cross --origin 512` before evaluating the later staged means. Also run with `--exclude-overlap` and on `--panel fresh`. Carry forward each paired document's staged minus direct difference at 512, adding it to each later direct score. This assumes the direct model is already trained and compares the cost of a future run using either recipe. The direct and boosted comparisons are retrospective. Verify staged at 1,024, then update the origin to 1,024 for a second projection at 1,833. Five synthetic checks passed.

Using the [early clocks](https://github.com/marin-community/marin-logbooks/blob/be0a2248df7b87e5d6835898735786ba65488277/logbooks/169-mochiko-context/notebook.md#2026-12-24-1801-utc---the-direct-176-stop-misses-quality), forecast 12,433.69 s for the staged 262K leg through 1,024, 1.695× faster than direct through 1,833. Including the shorter handoff gives 1.401×. At 1,833 predict 21,673.98 s, 0.972× on the leg or 1.051× from 4K. The measured direct endpoint including the handoff costs 38,912 s. The price comparison hash starts `9737c7eefe5b9682`.

**Real MRCR.** The [global blend](https://github.com/marin-community/marin-logbooks/blob/ef48b659dbce4cdc7d802b5d3ffede7f94fedd26/logbooks/169-mochiko-context/notebook.md#2026-12-24-1907-utc---the-global-blend-protects-code-at-the-endpoint) at 1,833 gives 1.038071 full-answer perplexity vs 1.037025 ordinary. Answer BPB increases by .000301 [.000194,.000414], with higher costs on each of the two-, four- and eight-needle groups. On the 36 examples at distance ≥131,072 the loss increases by .000621 [.000430,.000836]. The improvement on short code comes with a measurable cost on distant retrieval.

**Gradient audit.** Eight batches passed the [preflight](https://github.com/marin-community/marin-logbooks/blob/4d96f8826f/logbooks/169-mochiko-context/notebook.md#2026-12-24-1910-utc---increase-the-gradient-from-distant-attention) with no expert drops or auxiliary loss. The norm ratio of differential to late was .497 over the eight batches, ranging from .422 to .606 individually. Both 64-update treatments are running.

**Second speed repeat.** For D1024 seed 262146, full took 2,678.972 s and 11.660 H100 hours. One cut in seven took 2,555.708 s and 11.063 hours. Elapsed ratio 1.048×, allocated ratio 1.054×. Quality verification is pending.

### 2026-12-24 19:39 UTC - Do the two handoffs converge?

[Transferring the entire 512 offset](https://github.com/marin-community/marin-logbooks/blob/205720444004808ef5090b0851af077e42f6ae15/logbooks/169-mochiko-context/notebook.md#2026-12-24-1928-utc---how-fast-is-a-different-handoff-at-the-same-quality) predicts no passing staged stop. At 1,833 the worst per-source cost vs terminal direct would be .001477 on 159, .001235 on 192. Only .6% / 1.9% of paired draws meet all requirements. Direct passes on 159 at 1,833. The boost passes on both at 1,833. Neither passes earlier on both. Hashes start `24213a21ea9cafd1`, `348e8914b0fb4a3d` excluding overlap, `9d11cf6a7a667eac` on 192.

A new challenger fits one contraction factor ρ in [0,1]. At 128, 256 and 512 define D as the vector of staged minus direct losses at 4K, 16K, 64K and full, separately for book and code. Minimize the sum of squared errors predicting D at the next doubling as ρ D. Predict staged as direct at the target plus the latest D times ρ to the number of doublings between the two geometric mean save steps. G64 follows by subtraction. Fit anew on each paired draw and each panel. This tests convergence across recipes, conditional on knowing the direct trajectory. Overlapping weight means can cause apparent persistence.

Run `contraction --panel cross --origin 512 --target 1024` and at 1,833, with overlap exclusion as sensitivity and separately on fresh. Then use `--verify`, repeat at origin 1,024. Compare maximum absolute error across five pooled measures including G64 with carrying D unchanged. Report fixed inverse-root decay, half offset, direct and holding the last staged value. Keep the existing forecasts. The 17 tests including time-decaying synthetic differences, scoped lint and Pyrefly passed.

**Two chunks.** The earlier forecast at D768 predicted .670837 / .018630 on 159, observed .670822 / .018625. On 192 it predicted .666403 / .016244, observed .666384 / .016300. Paired pass rates of 97.1% and 91.7% accompany the 1.073× elapsed ratio at this width.

**Endpoint mechanism.** On 159 the D2048 global blend reduces the benefit of the true distant prefix by .000402 [.000075,.000722] compared with ordinary averaging. Changing the target to the earlier continuation passed the CPU checks for both tokenizers across all 351 documents. All 351 target hashes are unique and disjoint from the original target hashes.

**Attention cues.** Both treatments saw 79,865 targets across 664 rows with no expert drops in 64 steps. Their respective sampled retrieval accuracies against their own labels were 82.82% and 77.64%. The true position had 61.89% next-token agreement, shifted .75% and the first random negative 1.47%. Training took 813.31 s and 818.46 s. Transfer to ordinary text is the test.

### 2026-12-24 19:44 UTC - The D1024 speedup repeats with smaller savings

Both fresh shuffles passed the [registered test](https://github.com/marin-community/marin-logbooks/blob/590b78ff758a441a5026f76845489afd75a317ce/logbooks/169-mochiko-context/notebook.md#2026-12-24-1620-utc---a-two-panel-d1024-speedup-and-a-repeat-test) on both panels with a 65K cut every seventh update. Across seeds 262145 and 262146 the elapsed ratio is 1.054×, vs 1.091× predicted, and 1.018× including the fixed 65K parent time for each run. The ratio uses sums of paired durations through the last save. Training full took 5,368.171 s vs 5,091.159 s. This excludes search and evaluation.

| New shuffle | 159 full / G64 change | 192 full / G64 change | Pass fractions on 159 / 192 | 262K speedup |
| --- | ---: | ---: | ---: | ---: |
| Forecast | +.000204 / −.000140 | +.000156 / −.000070 | .923 / .986 on original | 1.091× |
| 262145 | +.000248 / −.000172 | +.000205 / −.000008 | .702 / .961 | 1.061× |
| 262146 | +.000190 / −.000216 | +.000140 / −.000201 | .916 / .910 | 1.048× |

The alternative loses a little on both metrics at both repeats. Paired pass fractions on each panel resample documents from the same training shuffle. Three shuffles at a single width give little evidence about speed or quality at other widths.

**Do different quantities scale with different exposure?** Test whether short losses depend on all updates while G64 depends on training pairs separated by at least 65,536 tokens. For a cut one batch in k, the effective number of full updates through u is u − (1−r) ceil(u/k). On an intact row r is zero when cut into four 65K chunks, approximately 2/9 for two 128K chunks and one for full training. Packing may change r. Use the mean log2 of cumulative exposure across the four saves in each weight mean.

Fit ordinary donor slopes from 7% of the 262K budget to the end. For 4K, 16K and 64K divide each change by initial 64K BPB, then by the change in log2 updates. For G64 use absolute BPB per doubling of distant exposure. Average slopes over strictly smaller widths. Fit on books and code separately from 159 after excluding the overlapping project. Apply on the separate 192 from each recipient's ordinary 7% anchor, or its staged anchor for staged. Derive full BPB by subtracting G64. Compare the endpoint with holding the anchor and with transferring the absolute change at the same budget fraction. Compare recipe effects against zero independently.

Use `exposure_clock --recipient d2048` and `--pilot` (256) before `--verify direct`, adding `staged`, `cut4`, `half4` or `cutK` as measured. Repeat at D1024 and D1536 on the terminal horizon. Forecast success requires full and G64 within .0005 and better than holding. An alternative must also beat zero on maximum effect error across these two quantities. The pilot shares three ordinary saves with the anchor. The terminal windows are disjoint. Direct and previously measured cut arms are retrospective. Six tests, scoped lint and Pyrefly passed. In checking independent resampling, the point prediction error was zero on a synthetic comparison while the interval included sampling variance as expected from independent book draws.

**Convergence forecast.** Estimated [retention per doubling](https://github.com/marin-community/marin-logbooks/blob/590b78ff758a441a5026f76845489afd75a317ce/logbooks/169-mochiko-context/notebook.md#2026-12-24-1939-utc---do-the-two-handoffs-converge) is .797 [.645,.992] and .825 [.581,.982]. At 1,024 forecast .469930 / .018409 and .459395 / .015133. At 1,833 forecast .468871 / .018995 and .458630 / .015583. SHA-256 starts `d333dc972187b5ee`, `22620fe38cd50654`, `f6010980e7386fd3` and `662ed43770058c90`. Controls match earlier forecasts exactly within each source. Averaging before vs after arithmetic gives up to 1.12e−16 difference on pooled estimates.

### 2026-12-24 19:48 UTC - Estimate context gain from the first 7% on a different panel

The [distant-pair model](https://github.com/marin-community/marin-logbooks/blob/94845002bc10e428104a8b6664f1aac563a2897e/logbooks/169-mochiko-context/notebook.md#2026-12-24-1944-utc---the-d1024-speedup-repeats-with-smaller-savings) trained on smaller ordinary runs on 158 and calibrated once on the 192 recipient documents. These direct endpoints have already been seen. Check future staged and cut effects separately. Full BPB is too optimistic at the larger widths.

| Ordinary | Full forecast | Measured | G64 forecast | Measured | Joint forecast check on pooled metrics |
| --- | ---: | ---: | ---: | ---: | --- |
| D1024 at 254 | .580280 | .580164 | .016183 | .016456 | Pass |
| D1536 at 754 | .511336 | .512043 | .015599 | .015405 | Fail |
| D2048 at 1,833 | .457339 | .458193 | .015811 | .015805 | Fail |
| D2048 at 256 | .459227 | .459696 | .014844 | .014897 | Fail |

At the D2048 terminal mean the .000006 gain error masks an overprediction of improvement at both lengths. The 64K loss forecast is .473150 vs .473998 actual. At 256, holding 128 wins on full. At D1536 the four-chunk cut every fourth update costs .000326 full and .000280 G64 on 192. Predicting .000124 for both captures the direction and misses the magnitude.

**Locked outcomes.** On 192 predict .511388 / .015547 for D1536 period 9. For D2048 staged predict .458320 / .015130 at 1,833. For period 4 at 256 predict .459363 / .014708 with four chunks and .459329 / .014742 with two. At 1,833 the predicted cost of switching to two chunks every fourth update is .000102 on both metrics, vs .000073 for four chunks every seventh. Forecast hashes start `4b9d2d33f5f48e1d`, `a6682b05077297dd`, `161a5ec3858f7012` and `e33de8b34ef8ef4d` in table order.

**Two mechanism tests.** Try to improve the [deficit in benefit from a correct distant prefix](https://github.com/marin-community/marin-logbooks/blob/590b78ff758a441a5026f76845489afd75a317ce/logbooks/169-mochiko-context/notebook.md#2026-12-24-1939-utc---do-the-two-handoffs-converge) on D1024.

1. In frozen global attention, let p be the distant share of attention probability beyond 65,536 keys. Compute p₂ after doubling the logits, which gives the share of squared native probabilities. With F the full output and R the recent one, add ±0.5 clip((p₂−p)/max(p,1/16),0,1) (F−R). This preserves the native relative weights inside each region. The risk is that irrelevant matches also sharpen. Estimated cost on a 262K row is 2.69× the global attention pairs at inference. Use `sharp_mass --sharp-mass audit` with the direct D1024 terminal mean arguments on a project subset. Require both GPU normalizers to match their analytic values and exact native losses at zero strength. Then use `intensify` and `suppress` on the 159 documents and exchanged-prefix controls. Preserve the 4K, 16K and 64K outputs, require ≥.0005 full improvement and higher G64 per source vs native, and ≥.0005 more benefit with no greater swapped loss overall. Check the 4,096-byte bridge subset. Replicate on 192 and check MRCR before scaling up. Six CPU checks include multi-device dense reference, causality and zero-strength parity.
2. Ask whether prefix changes can resolve distant names or identifiers beyond exact continuation. Pair complete word tokens by spelling class, case, boundary type and equal prefix frequency 2–8. Exchange only the first 65,536 tokens' occurrences. Look for first returns of either word after a further 65,536-token gap. Exclude four-token continuations in either view. The prefix exchange is independent of the suffix. Require ≥2,048 distinct decisions in ≥32 fragments with code and non-code support and no affected evaluation anchor. Run `binding --size d1024 --updates 8 --corpus` with the seven 262K panels used for replay, then 64. Check the original stream digest against the fixed shuffle. Use seed 262147 for eight and 262145 for 64. This only measures available training signal. Eight synthetic tests passed. Both proposals passed scoped lint and Pyrefly.

Iris access expired during an evaluation submission. Keep all outstanding requests in the capacity count until checked. No new measurements from that submission.

### 2026-12-24 19:59 UTC - Does using fewer full rows beat stopping earlier?

The [D1024 speedup](https://github.com/marin-community/marin-logbooks/blob/94845002bc10e428104a8b6664f1aac563a2897e/logbooks/169-mochiko-context/notebook.md#2026-12-24-1944-utc---the-d1024-speedup-repeats-with-smaller-savings) passes with a .0005 loss allowance. Compute a second comparison with no allowance on full BPB or G64. Use the time spent by each schedule to estimate how far ordinary training could have gone. Interpolate linearly in updates between the last two measured ordinary training times, including startup and permanent saves. Interpolate each ordinary loss in log updates, then repeat in linear updates. Draw documents jointly for the two ordinary checkpoints and the cut. Also compare using allocated GPU hours. An estimated match does not establish measured speed at identical quality.

Run `equal_time --recipient d1024 --panel cross --arm cut7 --costs 1522.512 2723.512 2496.533`, then fresh, and cross excluding the overlapping project. Invert the same curves to estimate when ordinary first meets the cut's full BPB and G64 with ≤.0005 penalty on shorter losses. Report unbracketed results as limits or unresolved. An ordinary time divided by cut time below one favors stopping ordinary earlier. Check each width with four chunks every fourth batch, the selected sparser cut, and two chunks every fourth batch. No cost extrapolation. Repeat the individual comparisons as the measurements arrive.

**Prospective shorter controls.** On D768 the two-chunk run cost 662.236 s between the ordinary reference costs at 64 and 95 of 554.788 and 710.788 s, equivalent to 85.35 steps. D1024 with period seven maps to 230.19 steps. Run ordinary at 85 and 230 to check interpolation. Place saves at corresponding geometric positions between the two windows, rounding to integer updates. Use `train --version 2026.12.23 --phase 262k --from-direct-65k --attention inherit --long-weight 16 --wandb-mode offline` with the same seeds, launch sizes and optimizer schedules. D768 saves 1, 2, 3, 7, 13, 26, 53, 85. D1024 saves 2, 4, 7, 14, 29, 58, 116, 230. Check the last four averaged, the actual cost, and the error on the five levels. Apply the same procedure at D1536 for period nine once the time is known.

**Short drift.** The [earlier forecast](https://github.com/marin-community/marin-logbooks/blob/70d7ef31661d4b361f1312f889dd511e059c3d57/logbooks/169-mochiko-context/notebook.md#2026-12-24-1948-utc---estimate-context-gain-from-the-first-7-on-a-different-panel) overstates how much short losses improve at larger widths. Multiply each donor's relative short slopes by √(donor budget / recipient budget). Keep G64 per doubling unchanged. The budget is the ordinary 262K allowance in updates, proportional to active parameter count up to rounding and schedule constraints. This is a heuristic chosen after seeing the ordinary results. Compare constant, full inverse and zero as controls. Use `exposure_clock --recipient d2048 --short-drift inverse-root` with the same verification rules. Check on future staged and cut observations. For a different continuation within the same 192 documents, run `--adjacent-target` using the adjacent ordinary four-save mean through 128 for calibration before reading either endpoint. Fit donors on the older original targets only. Twenty-three tests passed, including validation of the shifted targets and the limits on interpolating an earlier stop. Lint and type checks passed.

### 2026-12-24 20:13 UTC - Time saved at equal tokens shrinks when quality is matched

Use the [earlier stopping comparison](https://github.com/marin-community/marin-logbooks/blob/d626cee5159dc7d003ad6a63d639575c12f40dbf/logbooks/169-mochiko-context/notebook.md#2026-12-24-1959-utc---does-using-fewer-full-rows-beat-stopping-earlier) on the original shuffle. Ratios divide ordinary elapsed time by the split run's time for the 262K phase alone. The first two numeric columns are at equal tokens. The last two estimate how early ordinary could match both full loss and G64 with ≤.0005 excess on all shorter losses. These estimates pool book and code with equal weight. Values below one favor stopping ordinary earlier.

| Width, chunks, period | Forecast | Timed | Match 159 | Match 192 |
| --- | ---: | ---: | ---: | ---: |
| D768, 4, 4 | 1.214 | 1.204 | 1.115 | 1.021 |
| D768, 4, 7 | 1.110 | 1.161 | 1.109 | .955 |
| D768, 2, 4 | 1.127 | 1.073 | 1.024 | .968 |
| D1024, 4, 4 | 1.220 | 1.134 | .845 | .731 |
| D1024, 4, 7 | 1.073 | 1.091 | .951 | .883 |
| D1536, 4, 4 | 1.134 | 1.127 | .902 | .966 |

For D1024 period seven the split run has .000075 [−.000123,.000273] higher full BPB and .000079 [−.000146,.000298] less G64 than ordinary interpolated at step 230.19 on 159. On 192 the differences are .000092 [−.000071,.000260] higher and .000079 [−.000108,.000273] less. Only 37 / 4,000 draws on 159 and 73 / 4,000 on 192 favor splitting under the stricter test applied separately to both sources. Neither margin is individually resolved.

Using log interpolation for quality the ordinary point matches occur at 217.37 and 199.64 updates. On 159 only 3,507 draws have a crossing in the interval, on 192 only 3,125. In particular, the latter has 189 left, 206 right and 480 unresolved draws, so neither tail of a conservative 95% range is bounded. Linear interpolation gives .982× and .922×. Using allocated GPU hours with log interpolation gives .944× and .875×. Dropping the overlapping project gives .948× elapsed. A savings claim depends on allowing the small quality loss.

**Direct check.** Add `--verify-shorter` with the elapsed costs from the plan to evaluate ordinary at 85 and 230. Check the registered four-save means and record original and rounded errors. Preserve the fractional forecasts separately. Forecast elapsed ratios at those stops are .99733× and .99929×. SHA-256 starts `b2cc39bc9fb7a3aa`, `23afcdabbe0a9f92`, `f176dc990cc932b8`, `b87eae2ad0470798`, ordered by width then panel. All 157 CPU tests, scoped lint and Pyrefly passed. These controls have not launched. Iris access is still unavailable.

**Transferring from 7%.** On 192, errors for predicted minus measured ordinary endpoint in millionths of BPB follow. Each fit estimates slopes on the 158 smaller-model documents and uses an early mean at the recipient width. The inverse-root change to short-loss slopes helps D1536 and D2048 at the cost of D1024. These endpoints were seen before choosing the heuristic. The very small D2048 point error on G64 has a paired 95% range of [−589,+611] conditional on these training runs.

| Width | Full, shared | Full, inverse root | Gain, both | Worst of five, inverse root |
| --- | ---: | ---: | ---: | ---: |
| D1024 | +116 | +857 | −273 | 857 |
| D1536 | −707 | +240 | +194 | 433 |
| D2048 | −854 | −68 | +6 | 593 |

**Locked comparisons.** The inverse-root projection for D1024 two chunks every fourth update is .581101 / .016103 (full / G64). At D1536 it gives .512376 / .015506 for this split, .512335 / .015547 for four chunks every ninth. At D2048 it gives .459107 / .015130 for staged, .458227 / .015709 for two chunks every fourth, .458198 / .015738 for four chunks every seventh. SHA-256 starts `9f193e126b52da9b`, `4b404c40558ff29f`, `a4c5b5889fbd03b2` in width order.
