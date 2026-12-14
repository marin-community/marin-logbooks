# Reproduce the fixed-work decode comparison

The harness measures completion of 16 groups of eight simultaneous requests.
It makes no training updates. Use an authorized Iris environment and a
fresh private output directory. Prompt token IDs stay in that directory.
Keep the inputs, per-request outputs and probe log probabilities private.

## Inputs

Start from the root of this research checkout. Use the root CPU environment
with the versions in `uv.lock`. GPU workers bootstrap the SkyRL production
environment from `vendor/skyrl/uv.lock`. Set the following shell variables
to authorized locations. Never pass credentials on the command line.

- `SOURCE_RUN` and `ATTEMPT` identify a completed pipelined SkyRL run.
- `OUTPUT` is a storage directory accessible to the coordinator and workers.
- `MODEL` is the Mochi SFT step 400407 vLLM export.
- `DRAFT` is the two-layer interleaved DSpark checkpoint for Mochi.
- `CLUSTER` and `MARIN_PREFIX` select a compatible deployment and same-region storage.
- `RUN` is a unique short suffix for the allocation and result files.

Run the selector on a CPU host with access to the rollout archive.

```bash
book=logbooks/140-mochi-levanter
python -m logbooks.140-mochi-levanter.decode_inputs "$SOURCE_RUN" "$ATTEMPT" "$OUTPUT"
```

Set `SHA256` to the digest on the resulting `WORK` line. The study used
`475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4`.
For a different panel, retain its digest and report it separately. The
[selector](decode_inputs.py) sorts complete groups by a hash of policy step
and prompt identifier. It picks a contiguous window that minimizes the
sum of relative errors in total tokens and count at the cap. The targets
are half the observed mean warm batch size in loss tokens and 28 capped
requests. The panel contains prompt token IDs and response lengths.

## Prepare the TP2 overlay

The [model patch](tp2.patch) applies to the Apache-2.0
[Marin vLLM fork](https://github.com/marin-community/vllm/blob/36cef9c0caf3/vllm/model_executor/models/grugmoe.py).
Use the source file from the
[pinned wheel](https://github.com/marin-community/vllm/releases/tag/marin-vllm-gpu-20261124-36cef9c0caf3)
or the matching tree. Set `GRUGMOE` to its absolute filename.
Verify both hashes before submission. Python reads this copy only for TP2.

```bash
set -eu
echo "b3c4562e628a55e8721b7f9ab9727bc4686c2d66f3f4e8b2ae016b04803b1b2f  $GRUGMOE" | shasum -a 256 -c -
patch -o "$book/tp2_overlay/grugmoe.py" "$GRUGMOE" < "$book/tp2.patch"
echo "c7d544db1f1710f5f8ba188c5a1267f506f39aa0fd3f1a45122ae5a284777a73  $book/tp2_overlay/grugmoe.py" | shasum -a 256 -c -
```

Keep the generated model file out of Git. Include it in the Iris workspace
bundle. The [worker launcher](serve_decode.sh) checks the installed wheel
and original source. The [coordinator](decode_submit.py) checks the patched
source for TP2. The model splits Q, K, V and output projections, the
attention gate, short-convolution state and shared experts. The global
K/V split uses six logical heads even where storage has twelve.

## Run the comparison

The command reserves 16 GB200s in one NVLink domain. Run once per panel
and only after confirming batch capacity. It submits four sequential arms
with a 40-minute execution cap per arm and zero retries.

```bash
iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \
  --target-cluster "$CLUSTER" --reserve 4:GB200x4 --priority batch \
  --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
  --extra cpu --tracking-category rl \
  --tracking-gh-issue https://github.com/marin-community/marin/issues/13311 \
  --description "Mochi fixed decode comparison on 16 GB200s" \
  --max-retries 0 --timeout 21600 --job-name "mochi-decode-grid-$RUN" \
  -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
  -- python -m logbooks.140-mochi-levanter.decode_submit \
  "$RUN" "$OUTPUT" "$SHA256" "$MODEL" "$DRAFT" tp1 tp2 tp1ds tp2ds
```

A failed arm stops the coordinator. Preserve its logs, diagnose the cause
and retry only remaining arms with a new suffix. Use the same baseline,
panel, model and draft for a resumed comparison. Each successful arm writes
`<arm>-<run>.json`. TP1 also saves `baseline.json` for the probes. Keep the
runtime's loopback listener, compilation and CUDA graphs enabled.

## Interpret the results

[The client](decode_worker.py) checks 32 greedy next-token positions
before timing. Each candidate needs at least 90% argmax agreement with
TP1. The mean absolute change in the reference argmax log probability
must stay at or below 0.10 and the maximum at or below 0.50. A changed
choice must fall within 0.35 of the best reference log probability.
These probes can detect large errors. They cannot validate a whole policy.

After 64 warm-up requests for 32 tokens each, the timer starts before
scheduling all 128 requests and ends at the last validated HTTP completion.
The server samples at temperature 0.7 and top-p 1 with fixed request seeds
and ignores EOS to enforce every length. The median group duration uses
the last response in each group. Report makespan, output tokens/s, group
latency and speculative accepted tokens divided by proposed tokens.
Startup, training, route recording and weight synchronization are outside
the timer. Identical lengths allow comparisons even when sampled text differs.
