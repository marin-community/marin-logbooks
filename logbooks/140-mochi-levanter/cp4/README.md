# Reproduce the CP4 PPO routing comparison

Compare two MoE transports on the same six full-context PPO updates.
Start from [the integration commit](https://github.com/marin-community/marin/commit/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1)
in [Marin #13398](https://github.com/marin-community/marin/pull/13398).
Apply one patch per baseline arm and at most one variant overlay. The unmodified base is provenance only.

| Arm | Patch | Transport | Original version and job |
| --- | --- | --- | --- |
| control | [control.patch](control.patch) | Pooled receiver waves at 1.125 | 2026.12.14.401, `mochi-ppo-cp4-pooled-1214-01` |
| candidate | [shared.patch](shared.patch) | Shared capacity factor 1.625 and four overflow rows per local token | 2026.12.14.402, `mochi-ppo-cp4-overflow-1214-01` |

Both arms use deterministic SM100 attention, the reviewed mask path,
a 32,768-token halo bound and deferred dQ. Each 262,144-token document
triggers the full K/V fallback on global layers. Sliding layers exchange
bounded history. The [manifest](sources.json) records the base Git archive
digest, both patch digests, all three unpacked tree digests and the 18
paths that differ between the original arms.

### Choose a combine variant

For the original pair use `VARIANT=shared`. For another pair select one
overlay on top of the shared candidate. Each keeps the same frame sizes
and overflow policy. The source checker verifies the patch SHA-256 and
the full candidate tree in the manifest. Each `PAIR` must be a fresh
directory. Use a distinct candidate version and reuse the same pooled
receipt for comparison.

| VARIANT | Overlay | Mechanism | Original candidate version and job |
| --- | --- | --- | --- |
| `one` | [one.patch](one.patch) | Restore every returned assignment to its original slot and combine all eight once. Keep the existing backward. | 2026.12.14.403, `mochi-ppo-cp4-combine-1214-01` |
| `paired` | [paired.patch](paired.patch) | Combine once in forward and restore input gradients before transposing the dispatch gather. | 2026.12.14.404, `mochi-ppo-cp4-paired-combine-1214-01` |
| `direct` | [direct.patch](direct.patch) | Advance each expert's input and return offsets by its sent count. Return into disjoint assignment slots. | 2026.12.14.405, `mochi-ppo-cp4-direct-combine-1214-01` |

The first two overlays change only `ep_ragged_all_to_all.py`. The direct
variant also adjusts `ep_common.py` and adds a repeated-input regression
to `test_grugformer_moe_shadow.py`. The original direct freeze inherited
the 18-path difference list. The manifest here restores the missing
19th path, `ep_common.py`, with unchanged tree and patch digests. Expert
weight gradients still accumulate separately for split experts. Shadow
experts remain off in this comparison.

## Stage and inspect without submitting

Use Bash in a Marin checkout containing the base commit. Use the pinned
Marin CPU environment with its Python and Iris commands on PATH.
Set `KIT` to this directory's absolute path and `PAIR` to a new absolute
directory outside both repositories. The [source checker](verify_sources.py)
uses Git archives, preserves links and executable bits and verifies all
files. The [Iris patch](submitter.patch) only sets the submitting client's
preemption retry limit to zero. It lives outside both job workspaces.

```bash
export BASE=be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1
git cat-file -e "$BASE^{commit}"
export PYTHONDONTWRITEBYTECODE=1
: "${VARIANT:?choose shared, one, paired or direct}"
python -B "$KIT/verify_sources.py" stage "$PAIR" --variant "$VARIANT"
```

Use authorized access to the original Mochi SFT step 400407 export with
ID `a9ad15fed82f10a8cdde422e706dceb2cd2504deb8360f0abbd845c8c834fee8`.
Set `CAPTURE` to a private copy of the original frozen capture matching
the digest below. Reuse the same URI in both arms. If the capture has
expired, an exact comparison requires a byte-identical copy. Never
substitute a fresh capture. The packed token digest must be
`06ff034243400fd950f45a643cf40c361d784c02c3181250a7802276c8301927`.

Set `MARIN_PREFIX` to an authorized private study root. Use distinct fresh
versions and job names for reruns. Choose one `ARM` at a time, starting with
`control`. Set `VERSION` to that arm's fresh version. The plan prints private
paths, so keep its output local.

```bash
export SHA=01344eca1636c95b6013a7cfbf8e94e3e32b1f774d64b05707fe8cc24d487cd3
case "$ARM" in
  control)   transport=(--pooled-transport-capacity-factor 1.125) ;;
  candidate) transport=(--overflow-rows-per-token 4) ;;
  *) exit 1 ;;
esac
args=(-m experiments.post_training.mochi_levanter.benchmark --version "$VERSION"
      --objective ppo --workload capture --context-parallel 4 --microbatch-rows 16
      --capture-updates 6 --profile-last-update --top-k 0 --packed-document-length 32768
      --archive "$CAPTURE" --sha256 "$SHA" "${transport[@]}")
(
  cd "$PAIR/$ARM" || exit 1
  export PYTHONPATH="$PWD:$(echo "$PWD"/lib/*/src | tr ' ' ':')"
  JAX_PLATFORMS=cpu python -B "${args[@]}"
)
python -B "$KIT/verify_sources.py" verify "$PAIR" --variant "$VARIANT"
```

The original plans differed only in run identity and expert transport.
Check six updates with optimizer offload, constant MuonH rates 0.00001
and 0.000002307692307692308, PPO clip bounds 0.2, temperature 0.7,
importance cap 2.0 and score centering off. Use CP4 and EP16 on a
single 64-GB200 NVLink domain. Each step processes the same 16 complete
documents in one pass, 4,194,304 inputs and 262,144 targets.

## Submit one arm

Only this block submits work. Set `JOB` to a fresh name. For the original
pair the hub example takes a `CLUSTER` argument and a 1,800-second parent
timeout. Each follow-up uses the regional 08a controller directly and a
1,660-second parent timeout. All use batch priority with zero retries. The coordinator checks the destination and input digest before
dispatch. Wait for both coordinator and GPU child to succeed, and for
the reservation to release, before running the other arm.

```bash
(
  set -euo pipefail
  python -B "$KIT/verify_sources.py" verify "$PAIR" --variant "$VARIANT"
  tree=$(python - "$KIT/sources.json" "$ARM" "$VARIANT" <<'PYTHON'
import json, sys
manifest, arm, variant = sys.argv[1:]
with open(manifest) as handle:
    pins = json.load(handle)
if arm == "candidate" and variant != "shared":
    print(pins["variants"][variant]["candidate_tree"])
else:
    print(pins["trees"][arm])
PYTHON
)
  if [[ "$VARIANT" == shared ]]; then
    config=lib/iris/config/marin.yaml
    selection=(--target-cluster "$CLUSTER")
    timeout=1800
  else
    config=lib/iris/config/cw-us-east-08a.yaml
    selection=()
    timeout=1660
  fi
  destination="$MARIN_PREFIX/rl/mochi-levanter/capture/ppo/$VERSION"
  cd "$PAIR/$ARM"
  PYTHONPATH="$PAIR/submitter" iris --config "$config" job run --no-wait \
    --enable-extra-resources "${selection[@]}" --reserve 16:GB200x4 --priority batch \
    --container-profile CONTAINER_PROFILE_PRIVILEGED --cpu 4 --memory 16GB --disk 64GB \
    --extra cpu --tracking-category rl --tracking-gh-issue https://github.com/marin-community/marin/issues/13309 \
    --max-retries 0 --timeout "$timeout" --job-name "$JOB" \
    --description "Mochi frozen CP4 PPO $ARM, 64 GB200, step 400407, source sha256 $tree" \
    -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$BASE" \
    -- bash -ec '
      archive=$1 digest=$2 output=$3
      shift 3
      python "$@"
      python - "$archive" "$digest" "$output" <<PY
import hashlib, sys
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
configure_coreweave_s3()
archive, digest, destination = sys.argv[1:]
if StoragePath(destination).exists():
    raise FileExistsError("Use a fresh destination")
with StoragePath(archive).open("rb") as source:
    if hashlib.file_digest(source, "sha256").hexdigest() != digest:
        raise ValueError("Wrong capture")
PY
      exec python "$@" --run
    ' bash "$CAPTURE" "$SHA" "$destination" "${args[@]}"
)
```

## Check both receipts offline

Retrieve each arm's unmodified `results.json` from its own destination
using the study reader. Keep the files private. Set `CONTROL` and
`CANDIDATE` to the local receipt paths. Pass the versions used for this
pair. The [checker](compare.py) calls the pinned benchmark's
[throughput check](https://github.com/marin-community/marin/blob/be5c52f7a299214b5258ec5cdf2a2f6ecf7071b1/experiments/post_training/mochi_levanter/check_throughput.py).
Omit the second receipt to check just the control.

```bash
(
  cd "$PAIR/candidate" || exit 1
  export PYTHONPATH="$PWD:$(echo "$PWD"/lib/*/src | tr ' ' ':')"
  python -B "$KIT/compare.py" "$CONTROL" "$CANDIDATE" --archive "$CAPTURE" \
    --control-version "$CONTROL_VERSION" --candidate-version "$CANDIDATE_VERSION"
)
```

Check every step for matching input and target counts, the token digest
and zero drops. Normalize 16,777,216 inputs by the sum of synchronized
update seconds on steps 2–5. Check the 145,000 input tokens/s target,
peak memory, per-step loss and gradient norm differences and sensitivity
to leaving out each warm pair. Exclude staging, compilation, cold step 1
and profiled step 6 from the warm timer. Sequential allocations can differ
in placement and drift. The benchmark checks captured routes at input
and reports drops. It does not independently count executed replay hits.
Scalar agreement cannot establish full gradient or state equivalence.

## Reproduce the CPU rounding checks

Set `SHARED_PAIR` to the baseline pair staged with `VARIANT=shared`.
Set `PAIR` and `VARIANT` to the pair to check, which can also be the
baseline. Use a CPU environment with the pinned Levanter dependencies.

```bash
(
  set -euo pipefail
  python -B "$KIT/verify_sources.py" verify "$SHARED_PAIR"
  python -B "$KIT/verify_sources.py" verify "$PAIR" --variant "$VARIANT"
  src="$PAIR/candidate"
  export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH="$src/lib/levanter/src:$src/lib/haliax/src:$src"
  python -B "$KIT/numerics.py" "$PAIR" "$SHARED_PAIR" "$VARIANT"
)
```

The [CPU probe](numerics.py) substitutes a dense all-gather for ragged
all-to-all and checks receive sizes and unique destinations. It compares
FP32 and BF16 on synthetic balanced, skewed, padded, zero-gate and empty
inputs, with exact and expert-side gate gradients. It reports relative
L2 error, fraction unequal and maximum absolute error for each tensor.
The repeated-prompt case uses two groups of eight copies on 16 simulated
expert ranks. The direct variant also compares both expert projections
against a single receiver pass and counts zero-weight gate gradients.
These probes exercise portable ragged-dot kernels. They cannot qualify
GPU collectives, fused kernels or an optimizer trajectory.
