---
title: "Can Blood express a Levanter training step through XLA?"
source_repository: "marin-community/marin"
task_issue: "https://github.com/marin-community/marin-logbooks/issues/230"
related_issues: ["https://github.com/marin-community/marin-logbooks/issues/4", "https://github.com/marin-community/marin-logbooks/issues/226"]
research_branch: "codex/230-levanter-blood"
marin_base_revision: "a9e370a0e9b5387d62db5ef94c296e5eff354b26"
archive_template_revision: "4f8574c98722d200a1926171062d1d652da28cbd"
status: "CPU feasibility complete. Accelerator comparison proposed."
---

# Can Blood express a Levanter training step through XLA?

## Question and decision criteria

The [fork](https://github.com/hammer/blax) starts from [blax at c8d9ddf](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/README.md). Test whether Blood can generate a real program for XLA from a traced graph, including reverse-mode derivatives. Compare with Levanter’s native array layers. Measure the cost of changing the frontend separately from kernel, hardware and model changes.

Start on a single CPU with synthetic data. Use a non-square projection to catch transposition errors and compare normalization, projection, loss, all input gradients, and several parameter updates. Use FP32 first. Test BF16 conversion points explicitly and treat any discrepancy as evidence about the missing semantics. Require a masked update to preserve the state when skipped. A pass supports another bounded trial. A production move would require sharding, reproducible checkpoint continuation, and an economic advantage over native JAX.

## Baseline

On 2026-12-30 the [upstream graph](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/graph.blood#L20-L79) represents operations, inputs and shapes. [Its derivatives](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/grad.blood#L3-L33) are graphs too. The [Metal backend](https://github.com/esshka/blax/blob/c8d9ddfa204c2976f7675646046e027259aded3e/README.md#limits) uses FP32, the CPU interpreter FP64. Neither is the numerical control. Use [RmsNorm](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/layers/rms_norm.py#L36-L44) and [Linear](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/layers/linear.py#L44-L54) from the Marin base above, with [Native Llama defaults](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/llama_native.py#L119-L165).

On Linux x86-64 (AMD EPYC 9554P VM), [Blood 0.0.24](https://github.com/anomalyco/blood/releases/tag/v0.0.24), Clang 18.1.3, `blood pkg fetch` and `blood check` succeeded on unchanged upstream. `blood test` passed 44 tests. The remaining 29 could not link the Apple libraries, including the vDSP conversion routines. Report those separately on the fork. No accelerator jobs.

## Entries

### 2026-12-30 21:32 UTC · Choose an interface

[Levanter already emits StableHLO for inspection](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/trainer.py#L1013-L1019). Emit [StableHLO](https://openxla.org/stablehlo/spec) from Blood and give that module directly to the same XLA runtime through jaxlib. That tests a new graph producer while keeping the compiler fixed. A direct [PJRT C API](https://openxla.org/xla/pjrt) client and device-specific implementations can wait until this comparison reveals a reason to maintain them.

### 2026-12-30 21:36 UTC · Freeze the comparison

Use the [Blood emitter and examples](https://github.com/hammer/blax/tree/cbe432cbca573dce39adb0a0f293f9c9dc7846b8/hlo) built from `cbe432cbca573dce39adb0a0f293f9c9dc7846b8`. All nine emitted modules compiled with the CPU client. The [projection example](https://github.com/hammer/blax/blob/cbe432cbca573dce39adb0a0f293f9c9dc7846b8/hlo/README.md) returned a loss of 1.0 for unit inputs, identity rows and zero targets. The workspace ran 46 tests successfully including both new checks. As before, Linux could not link 28 Metal tests and one GPU Pixel test. The two new checks verify unsupported lookup and incompatible state shapes.

Compare 32 deterministic seeds per precision using `compare.py`. The FP32 norm has learned scale, epsilon 1e-5, four rows and width eight. Rows include zero and near-zero values. The projection has three outputs. Test either all FP32, or BF16 operands *and result* on forward and backward matrix products with FP32 elsewhere. Test the same strict elementwise rule on both paths, absolute error ≤ 1e-5 + 1e-5 × |reference|. Report mismatches by field and by seed. For the loop check both parameter arrays and summed loss at lengths 1, 8 and 32. Carry only those three values. Test inactive steps using NaN data. Seed 0 skips every step and seed 1 executes every step. The remaining masks skip one position out of three.

Also replay the [frozen Snowball output head](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/vendor/skyrl/skyrl-train/tests/fixtures/grug_training_oracle) using the final hidden states, output weights and five next-token labels, with the sixth row ignored. Compare all logits, mean negative log likelihood and the gradient of the output matrix. This control predates the fork. It does not run the decoder.

Time 101 alternating pairs of synchronized 32-step calls after ten warmups per module, with the same jaxlib client and arrays on the CPU. Use the JAX-lowered module as the second program. Report compilation separately. No cost estimate for a production language switch can be inferred from this small workload.

### 2026-12-30 21:37 UTC · Single-device comparison

[Source at 762fcf0](https://github.com/marin-community/marin-logbooks/blob/762fcf054a155ee83bc342345e3eb52cf4f0f4ed/logbooks/230-levanter-blood/compare.py) and [stress test at 62796e6](https://github.com/marin-community/marin-logbooks/blob/62796e6accbd8e20f6a8b814c54c605b22e05e6a/logbooks/230-levanter-blood/stress.py). Blood generated the forward, reverse and training programs. Python loaded the text through `device.client.compile_and_load`. The reference used the actual Levanter layers with JAX autodiff. Both paths used the same CPU XLA implementation. The old FP64 interpreter and the Metal code were outside this comparison.

The [Snowball fixture](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/vendor/skyrl/skyrl-train/tests/fixtures/grug_training_oracle/README.md) comes from Marin commit `61958678`. Its [producer](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/tests/cluster/vllm/grug_training_oracle.py#L184-L198) saves the final activations and 16-way logits at six positions. Both programs gave loss 2.780095100402832. Maximum absolute errors were 3.73 × 10⁻⁹ over 96 logits and 1.49 × 10⁻⁸ over the 128 entries of the output-weight gradient.

All 32 initial seeds passed. The wider test includes those seeds and uses 0–4,095 in total. The table gives the largest absolute error over all seeds with the default CPU settings.

| Dot inputs and output | Norm | Projection | Loss | Scale gradient | Matrix gradient | Input gradient | Target gradient |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 7.15e-7 | 3.58e-7 | 4.77e-7 | 1.49e-7 | 4.77e-7 | 2.29e-5 | 8.94e-8 |
| BF16 | 7.15e-7 | 0 | 0 | 1.19e-7 | 0 | 1.53e-5 | 0 |

All entries met the combined absolute and relative tolerance, including the input gradients whose largest absolute differences exceeded 1e-5. The maximum per-seed relative L2 error on those input gradients was below 2.35e-7. The same 4,096 seeds passed again with `--xla_allow_excess_precision=false`. Each number counts input cases on this fixed shape, with no claim about the distribution of production activations.

**A deliberately misplaced cast.** On the first 128 seeds, making the input BF16 before RMS normalization changed the projected values beyond tolerance in 128 cases. In this test, keeping the input FP32 and casting at the projection matched in all 128. This controls for a specific choice in the test. A configuration that calls for BF16 hidden states needs its own comparison.

**State and control flow.** In the initial 32-seed set, the state at 1, 8 and 32 iterations matched the JAX control exactly, including all-skip and mixed masks. The written [fold](https://github.com/hammer/blax/blob/c352f24632b12601f9c2cda9c24fef19f743d087/stablehlo.blood#L188-L232) contains one `stablehlo.while` and a mask-dependent `stablehlo.if`. NaNs in disabled rows never appeared in the returned state. This proves the resulting state, without assuming how much work the compiled branch skipped. On 128 seeds per dtype, four calls of eight active updates with an in-memory NumPy round trip between calls returned the same arrays as 32 uninterrupted updates. This only covers two parameter arrays and summed loss. There is no optimizer momentum, random state, sharded restore or storage failure in this check.

### 2026-12-30 21:42 UTC · When two valid references disagree

[Initial two-replica comparison](https://github.com/marin-community/marin-logbooks/blob/a59dbef9fe1fcc7d0286bade7ffe03923f4adb1a/logbooks/230-levanter-blood/replicas.py) and [Blood code](https://github.com/hammer/blax/tree/7d92802e6f2a421f6d71b1a71047b1fc4f6fca5a). XLA compiled a real all-reduce across two logical devices in one CPU process. Each holds up to four active rows. The input pairs contained 0+0, 0+4, 1+3, 3+1, 2+2 or 4+4 active rows. The programs checked that both replicas returned identical arrays and compared each result with two JAX controls.

* **Local means.** Differentiate each local mean, multiply by its active count, sum and divide by the total count. This follows the arithmetic for ordinary gradients in [Levanter’s weighted microbatches](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/grad_accum.py#L18-L51). The test implements that arithmetic across replicas. It does not call the Trainer. Empty batches return zeros.
* **Full batch.** Concatenate the same rows and differentiate the masked mean once. This uses identical parameters, labels and active examples.

The original Blood implementation agreed with the first control on all 192 combinations per precision. Against the full batch, FP32 passed all cases. BF16 missed the projection-gradient tolerance on 64 of 192 with default CPU settings. With excess precision disabled, the count rose to 128 of 192. Every loss still passed. The discrepancy can occur inside JAX itself. It does not establish a Levanter bug.

### 2026-12-30 21:43 UTC · Separate two rounding decisions

[Diagnostic source](https://github.com/marin-community/marin-logbooks/blob/a4fe699d21b644c2b7aa0a7813db61ca27827d3a/logbooks/230-levanter-blood/rounding.py) first checked that an explicit formula reproduced the original weighted JAX gradient in the 192 cases with excess precision disabled. It then changed one decision at a time. The target was the BF16 full-batch projection gradient. The wide variants keep FP32 partials and round the sum once.

| Scale derivatives with | Round partials locally | Round after summation |
|---|---:|---:|
| Local counts, then weight | 128 misses | 64 misses |
| Global count before backward | 128 misses | **0 misses** |

Local normalization changes the values entering BF16 arithmetic. Weighting afterwards cannot always recover those bits. Rounding the matrix derivative before summing also changes what the next replica adds. This diagnosis motivated the two [Blood variants](https://github.com/hammer/blax/blob/c352f24632b12601f9c2cda9c24fef19f743d087/stablehlo.blood#L285-L330).

### 2026-12-30 21:46 UTC · Cross-check the compiler setting

The [first implementation](https://github.com/hammer/blax/tree/200a8b5d2b04fbf3195556ff55432fec3250d961) computed the global denominator before scaling the derivative, kept the nominated terminal dot’s partial results in FP32, then rounded once after the all-reduce. With excess precision disabled, it matched the full-batch reference on 768 additional cases (seeds 32–159). With default CPU settings, it missed 640. The [second version](https://github.com/hammer/blax/blob/c352f24632b12601f9c2cda9c24fef19f743d087/hlo/main.blood#L100-L117) lets the caller retain that final FP32 value too.

#### Precision results

The [final test](https://github.com/marin-community/marin-logbooks/blob/a4fe699d21b644c2b7aa0a7813db61ca27827d3a/logbooks/230-levanter-blood/replicas.py) crossed both policies with both compiler settings on **new seeds 160–287**. Each cell below counts projection-weight gradients outside tolerance against one whole JAX batch over the same 128 seeds × 6 patterns. Of 768 cases, 640 had at least one active row.

| CPU XLA setting | Weight local gradients | Global count, round final sum to BF16 | Global count, keep FP32 sum |
|---|---:|---:|---:|
| Default | 256 | 640 | **0** |
| Excess precision disabled | 512 | **0** | 640 |

For the matching policies the maximum absolute projection-weight gradient errors were 1.19e-7 and 0 respectively. Both had zero discrepancies outside tolerance in counts, loss and scale gradients. The original policy still passed against the local-means control. The two off-diagonal runs deliberately returned failure. Both policies were tested on the same seeds. This is a CPU result for one shape and one projection. It does not identify a specific compiler pass or establish the appropriate policy on either accelerator.

The alternative requires a count reduction before the loss derivative and may reduce overlap with other work. Its benefit is matching a chosen numerical reference. We have no evidence it improves final loss or that production should change rounding.

### 2026-12-30 21:46 UTC · Where time went

#### Timings

Use [the Blood frontend timer](https://github.com/hammer/blax/blob/7d92802e6f2a421f6d71b1a71047b1fc4f6fca5a/hlo/main.blood#L134-L146) and [the JAX comparison](https://github.com/marin-community/marin-logbooks/blob/a4fe699d21b644c2b7aa0a7813db61ca27827d3a/logbooks/230-levanter-blood/frontend.py). For each of three fresh processes, discard five of 35 measurements and take the median of the rest. The table reports those three medians in milliseconds. Both sides construct textual StableHLO for 32 masked BF16 training steps. Only the JAX path does general Levanter tracing, mesh and transformation work. Blood has fixed shapes and a hand-written lowering for the loop.

| Work timed | Process 1 | Process 2 | Process 3 |
|---|---:|---:|---:|
| Blood rebuild, compiled release executable | 0.062 | 0.084 | 0.062 |
| JAX new function after clearing caches | 31.60 | 34.11 | 29.93 |
| JAX new function, normal cache behavior | 18.46 | 20.77 | 20.64 |
| JAX repeated lowering and printing, same function | 0.83 | 0.84 | 0.88 |

These timings exclude building the Blood executable, process startup, imports, XLA compilation, buffer transfer and execution. The programs wrote 6,657 and 12,631 bytes of text respectively. A hot training step need not regenerate any text. Language, abstraction level, generated program and specialisation all differ. This experiment cannot attribute the gap to Blood alone.

[The execution comparison](https://github.com/marin-community/marin-logbooks/blob/a4fe699d21b644c2b7aa0a7813db61ca27827d3a/logbooks/230-levanter-blood/compare.py) used an already-built program on each side and identical resident arrays. Each cell is the median of seven fresh process medians. Each process alternated execution order, warmed up ten pairs and measured 101 pairs of 32 active updates. The compile/load columns are single calls per process and include any cache effects. The Blood module compiled first. The JAX module had already run through JIT for correctness before raw compilation. Treat these compile times as descriptive.

| Precision | Blood compile/load (ms) | JAX compile/load (ms) | Blood call (µs) | JAX call (µs) |
|---|---:|---:|---:|---:|
| FP32 | 57.69 | 66.44 | 90.39 | 81.48 |
| BF16 dots | 65.48 | 72.09 | 103.09 | 96.97 |

JAX had the lower median execution time in all seven processes for each precision. The differences were small in absolute time and include PJRT dispatch and host synchronization. They are unsuitable for extrapolating GPU or TPU throughput.

## Reproduce the CPU results

Use [the fork at c352f24](https://github.com/hammer/blax/tree/c352f24632b12601f9c2cda9c24fef19f743d087) and [the comparison at a4fe699](https://github.com/marin-community/marin-logbooks/blob/a4fe699d21b644c2b7aa0a7813db61ca27827d3a/logbooks/230-levanter-blood/compare.py). The final exporter generated 13 modules. The original nine compared byte for byte equal across all revisions. On the final tree, `blood check`, `blood lint` and all three focused tests passed. Workspace-wide, 47 tests passed and the same 29 Apple-dependent tests could not link. Upstream’s [MIT license](https://github.com/hammer/blax/blob/c352f24632b12601f9c2cda9c24fef19f743d087/LICENSE) remains in the fork.

Use Linux x86-64 with Clang 18, uv, and Blood 0.0.24 on PATH. The [release archive](https://github.com/anomalyco/blood/releases/tag/v0.0.24) used here was `blood-0.0.24-linux-x86_64.tar.gz`, SHA-256 `e17a873659d8efbc8b772a50fdfda5d4caa34918f03d69b7bbc519028aceda94`. Run these commands in a new directory.

```bash
git clone --depth 20 --single-branch -b levanter-xla https://github.com/hammer/blax.git
git -C blax checkout --detach c352f24632b12601f9c2cda9c24fef19f743d087
git clone --depth 20 --single-branch -b codex/230-levanter-blood https://github.com/marin-community/marin-logbooks.git research
git -C research checkout --detach a4fe699d21b644c2b7aa0a7813db61ca27827d3a
out=$(mktemp -d)
(
  cd blax
  blood pkg fetch
  blood check
  blood lint
  blood test stablehlo_tests.blood
  blood build hlo.main --release -o "$out/export"
)
"$out/export" "$out"
"$out/export" --graph-time 2>"$out/graph-time.txt"

cd research
uv venv --python 3.12 "$out/venv"
uv pip install --python "$out/venv/bin/python" 'jax[cpu]==0.11.1' jaxlib==0.11.1 \
  numpy==2.6.0 scipy==1.18.1 ml-dtypes==0.7.0 opt-einsum==3.4.0 \
  equinox==0.13.8 jaxtyping==0.3.11 safetensors==0.8.0
export JAX_PLATFORMS=cpu PYTHONPATH=lib/levanter/src
unset XLA_FLAGS
task=logbooks/230-levanter-blood
run=(uv run --no-project --python "$out/venv/bin/python" python)
"${run[@]}" "$task/compare.py" "$out"
"${run[@]}" "$task/stress.py" "$out"
"${run[@]}" "$task/frontend.py" "$out/graph-time.txt"

export JAX_NUM_CPU_DEVICES=2
replicas=("${run[@]}" "$task/replicas.py" "$out" --backend cpu --seed-start 160 --seeds 128)
"${replicas[@]}" --global-result f32
export XLA_FLAGS=--xla_allow_excess_precision=false
"${replicas[@]}" --global-result bf16
unset JAX_NUM_CPU_DEVICES
"${run[@]}" "$task/rounding.py"
"${run[@]}" "$task/stress.py" "$out"
unset XLA_FLAGS
```

For the two expected failures, use `--global-result bf16` with XLA flags unset and `--global-result f32` with excess precision disabled. The driver checks local means against the weighted reference and the global policy against the full batch. It prints the cross-comparisons too. It exits nonzero if the chosen targets fail. Repeat `compare.py` seven times in fresh processes and the two frontend timing commands three times for the timing protocol. To replay the exact timed Blood executable, use the [second fork revision](https://github.com/hammer/blax/tree/7d92802e6f2a421f6d71b1a71047b1fc4f6fca5a) for the frontend timer. The original execution timings used the modules from the [first revision](https://github.com/hammer/blax/tree/cbe432cbca573dce39adb0a0f293f9c9dc7846b8). No private data, training checkpoints or hosted services are needed.

### Verification from clean checkouts

On December 30 I repeated the build, single-device comparison, first 4,096-seed stress run, frontend measurement, both matched two-replica tests and JAX rounding diagnostic from fresh clones of the linked source commits. All checks passed, and the diagnostic reproduced the 128, 128, 64 and zero misses above. The second stress run with strict rounding also passed on the original checkout.

## Final decision

Keep native JAX as the trainer. Preserve the fork as an independent way to test a small graph and numerical policies. The [next experiment](https://github.com/marin-community/marin-logbooks/issues/230) should measure one real compile bottleneck against optimized JAX and check accelerator results before committing more than a small engineering budget. No Marin contribution PR and no change to production. The reference loader still uses jaxlib, and [StableHLO’s compatibility guarantees](https://openxla.org/stablehlo/compatibility) apply to portable artifacts. This prototype emits version-pinned text.

No GPU, TPU, Metal, multi-host, expert routing, general scan transpose, random-state replay or end-to-end throughput claim follows from these results.

## Erythro

### 2026-12-30 • Can a fresh implementation train the entire small decoder?

[Erythro](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/README.md) started with `blood new`. The new code has no shared history or source with blax. The earlier fork motivated the question. This experiment tests whether a separate Blood implementation can reproduce a complete Levanter update, and how much confidence to place in isolated BF16 checks.

The [first revision](https://github.com/hammer/erythro/tree/2ea34a552db1895e528d59950a899e25586b2211) introduces typed tracing, reverse-mode differentiation, a second transpose for Jacobian-vector products, batching and StableHLO lowering. [The comparison scripts](https://github.com/hammer/erythro/tree/9a58149b4a4e2dab918963e914d13f914e3091f3) use [Marin's native Llama](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/llama_native.py#L428-L534), packed examples, Grug attention, a Snowball expert bank, Mochi's sampled policy objective and Grug Muon. No production code changed. All models and batches are synthetic. Python supplies a CPU client and buffer management via JAX and jaxlib. XLA is common to both sides.

### Revisions and negative results

* The first `comparisons.py` run passed the strict BF16 forward attention check. In the same fixture 1,654 query and 949 key gradient elements differed. [Preserving the group axis](https://github.com/hammer/erythro/tree/c85aa21748f76da35556d598c4efc3fcd8972a86) cleared this fixture. `precision.py --start 31 --count 16` still found two differences per rounding mode.
* [Changing contraction order](https://github.com/hammer/erythro/tree/dfa522683d894815fdfbc1f9e7426366c51f3ee0) and [implementing general transposes](https://github.com/hammer/erythro/tree/2fd6bd13ed8a3b9a3368df12f82f00732e8b6834) left 81 and 78 unequal elements per mode respectively on `precision.py --start 500 --count 128`. [Changing softmax normalization and its derivative](https://github.com/hammer/erythro/tree/2c2012cf79be180636cd5fddbd0f94137607eaaa) gave zero differences on 512 fresh batches with FP32 softmax.
* [The first timing driver](https://github.com/hammer/erythro/tree/d515aedf8b2a4cc407a8984a4ac3ae4e50845e51) could not compile the JAX module because the client received an invalid layout. [Enabling SPMD and Shardy for both programs](https://github.com/hammer/erythro/tree/47c963d0356d2cff3a306937c9c54d3c45f07ce0) resolved that failure. Four preliminary processes gave median hot calls of 395 µs and 522 µs. The final timings below use the updated decoder.
* [The first mixed decoder](https://github.com/hammer/erythro/tree/4c9cc7c7fe3ebdb7e9713a05d3e42b6fa93dc24b) failed on all 32 development initializations with strict BF16 scores. [Direct BF16 division](https://github.com/hammer/erythro/tree/3435ffb7f04775bc1732bb0ca31f09e3c09485d3) removed all 7,532 forward logit mismatches. [One reduction over all broadcast axes](https://github.com/hammer/erythro/tree/be47b559064ad4563053e4e571f3a153298c339c) cut unequal gradient elements from 1,773 to 465, now confined to seed 122. Use `mixed.py --start 100 --count 32` on these three revisions.

### Fresh inputs and controls

[The paired comparisons](https://github.com/hammer/erythro/tree/be47b559064ad4563053e4e571f3a153298c339c) used unchanged reference code from the Marin base in this notebook. All 32 FP32 examples with grouped or multi-head attention passed, including the logits, packed masks, losses and 672 named gradients. The maximum absolute gradient difference was 4.77 × 10⁻⁶. All 168 gradient tensors in eight additional sharded cases passed on four logical CPU devices. For FP32 the threshold is `1e-5 + 1e-5 × abs(reference)` per element.

The 26-step fixed-batch comparison against Levanter and Optax had relative L2 loss error of 6.57 × 10⁻⁸ over the last 20 observations. All 64 state arrays matched exactly between individual Erythro calls and the compiled loop, including the separate test of six disabled positions with NaN loss weights and an in-memory restart. No disk checkpoint was involved. The [other workloads](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/RESULTS.md#other-marin-workloads) passed their paired checks. The [extreme common-offset example](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/RESULTS.md#two-controls-narrow-down-the-difference) intentionally exposes a disagreement in cross-entropy arithmetic.

Both softmax policies gave zero unequal attention values or gradients on seeds 1000–1511 under default and strict XLA settings. Each setting tests the same 6,291,456 elements. The full decoder behaved differently on seeds 2000–2127. Strict rounding (`xla_allow_excess_precision=False`) with BF16 scores gave identical logits and 123 of 128 models with identical gradients. The default setting gave 44,275 unequal logits and zero exact gradient matches. Under strict rounding with upcast queries and keys, four models still had a gradient difference.

[Diagnostic controls](https://github.com/hammer/erythro/tree/4b332ba130b721ff8e49b5909fa80c40909a89c5) changed only the JAX side. For BF16 scores, unrolling Levanter's layers removed the default forward disagreement. Median gradient error fell from 1.091% to 0.0661%. Replacing the loss head reduced 1,427 unequal gradient elements to four under strict rounding. Jointly these changes still left four unequal elements under strict rounding. These tests indicate sensitivity to layer scheduling and the loss head without isolating a compiler pass.

In four fresh CPU processes, median generation of the AdamW module took 3.39 ms in Blood, 246.56 ms with fresh JAX lowering, 15.47 ms when reusing the JAX function. Median compile and load times were 391 ms and 664 ms. Median synchronized calls on resident buffers took 396 µs and 550 µs. [The protocol](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/RESULTS.md#timing) alternates compile order between processes and execution order within a process. This flat parameter interface makes the JAX program rebuild the stacked model. The two programs differ in layout and layer scheduling.

### Do differences accumulate?

[The changing-batch experiment](https://github.com/hammer/erythro/tree/b5bd928c2f52b9bf1381da447cd0b6f248e2d747) returns the pre-update loss and AdamW state together. Each implementation runs independently through 26 batches from identical initial weights. Use the L2 norm of the final parameter difference divided by the L2 norm of the native change since initialization. Across eight fresh seeds (3000–3007), median ratios were 0.000088% in FP32, 0.000011% with strict BF16 and 2.29% with default BF16 scores and rounding. Respectively eight, six and zero final states met the same elementwise threshold across all weights, moments and the clock. With strict rounding and FP32 scores, seven passed. The [full table](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/RESULTS.md#what-happens-after-26-updates) includes worst cases and the second attention policy.

Seed 2027 is a separate stress case selected because it had the largest relative single-step gradient error with strict BF16 scores. Weight differences reached 4.19% of the first update and 2.19% of the final change with that policy. This case warrants a trace of the gradient and AdamW denominator before making a platform decision. No model quality or accelerator speed claim follows from a CPU test of two 16-wide layers.

### Reproduction and decision

Use [the pinned setup and commands](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/REPRODUCE.md). Linux x86-64, AMD EPYC 9554P VM, Clang 18.1.3, [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) Linux archive SHA-256 `6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b`, Python 3.12.3 and JAX/jaxlib 0.11.1. The import environment includes [the tested Python dependencies](https://github.com/hammer/erythro/blob/24571a440e1c411d6be10a34f9435e77fe156f0b/marin-requirements.txt). No live infrastructure, credentials or external datasets are needed.

Starting in Erythro with `MARIN` pointing to the Marin checkout at `a9e370a0e9b5387d62db5ef94c296e5eff354b26` and a populated Python environment, the commands are as follows.

```bash
export PYTHONPATH="$MARIN:$(printf '%s:' "$MARIN"/lib/*/src)"
export JAX_PLATFORMS=cpu
unset XLA_FLAGS JAX_NUM_CPU_DEVICES
run=(uv run --no-project --python .venv/bin/python python)
blood check && blood lint && blood test && blood test --engine native && blood build --release
"${run[@]}" -m unittest -v test_core
"${run[@]}" comparisons.py
"${run[@]}" decoder.py
JAX_NUM_CPU_DEVICES=4 "${run[@]}" mesh.py
for softmax in fp32 bf16; do
  "${run[@]}" precision.py --start 1000 --count 512 --softmax "$softmax"
done
for variant in native unrolled centered both; do
  "${run[@]}" mixed.py --start 2000 --count 128 --reference "$variant"
done
for order in blood,jax jax,blood blood,jax jax,blood; do
  "${run[@]}" timing.py --order "$order"
done
for program in step step-bf16 step-upcast; do
  "${run[@]}" trajectory.py "$program"
done
```

A fresh public clone reproduced the decoder, mesh, component and isolated attention checks at `be47b55`. After updating the clone to `b5bd928`, the VM and native Blood tests and four standalone Python tests passed. Every JSON record matched across two runs of all 54 changing-batch trajectories. The AdamW, scan, FP32 and mixed decoder modules emitted identical bytes before and after adding that driver.

Keep Levanter on JAX. Use Erythro as a numerical comparison tool. Measure a real code change with the same loss and layer schedule on both sides before budgeting accelerator work. GPU and TPU execution, multi-host expert dispatch, checkpoint recovery, random-state replay and differentiation through the lowered loop remain open.
