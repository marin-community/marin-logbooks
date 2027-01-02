# Snowball compact release study

[Study notebook](notebook.md) · [Task #172](https://github.com/marin-community/marin-logbooks/issues/172)

## 2026-12-28 A release target for a single compact checkpoint

The 544-question result depended on routing and a high rate of cutoffs. Reopen the study with the [release post's Figure 2](https://marin.community/blog/2026/10/29/post-training-in-the-open/) as the accuracy target. A candidate must match or beat **8.126357078552246** (lower is better) against the same 13 peers. The [published comparison](https://gist.github.com/penfever/b7deea3a2eaec1642a56c0d67ba1e41a/191228e26bc3c2ef1a3c2496a7fd192d10f3c1d8) fixes the peer cells, order and uncertainties. Figure 1 picked a checkpoint within the family. Figure 3 adjusts for compute. Neither answers the comparison with shipped models at observed accuracy.

1. Replay all 14 published mean ranks exactly using the original campaign routine. Then substitute the candidate for Snowball, keeping the draw positions fixed. Use full-precision scores and SEMs adjusted by division by √0.9, 100,000 draws (seed 20260924), clipping to [0, 1], within-task midranks and equal task weights. Report task deltas too. A rank tie meets the numerical target but cannot establish statistical equivalence.
2. Use the [release policy](https://github.com/marin-community/marin/issues/10197) and the [sampling correction](https://github.com/marin-community/marin/issues/10283#issuecomment-6659903935). Match the original deployed defaults (temperature 1, top-p 1) and task overrides. Check effective request logs. Keep the original grader and reasoning parser behavior. Check coverage, exclusions, retries, recovered rewards and length control before scoring. A partial suite can only screen a candidate.
3. Use one deployable checkpoint with the same interface for every task. Start with the earlier ratio checkpoint without routing or task-specific instructions. Compare short samples against the identical release setup before a full evaluation. If needed, continue development on disjoint practice data. Keep release answers and traces out of training. Freeze the checkpoint, tokenizer, chat template and generation configuration before confirmation.
4. Measure reasoning and all generated tokens separately against matched release requests, including unsuccessful attempts, tool turns and cutoffs. Count model output only for the model under test. Retain the threefold thresholds for both totals, report joint successes and per-task regressions, and audit missing or malformed traces. If token coverage is incomplete, leave the cost claim open. Passing the rank calculator alone cannot qualify an artifact. Keep private records outside Git.

Use a clean checkout of [75a5690b](https://github.com/marin-community/marin/tree/75a5690b0ff2e1510d73e576649e3e059f06da9a) except for SWE-bench Verified, which needs [eed79cc7](https://github.com/marin-community/marin/tree/eed79cc7c616e4f77db19ac62270c04435cd2b1b). Select 15 Evalchemy and eight Harbor tasks explicitly. The default suite also runs PIQA, FinanceBench and TriviaQA, which the release omitted from the ranking. Launch τ³ and SWE-bench separately so their context overrides apply. Run the following previews in those two isolated checkouts with the pinned lockfiles. Omit the first three invocations in the SWE-bench checkout and the last invocation in the main checkout.

```bash
unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
uv sync --frozen
export PATH="$PWD/.venv/bin:$PATH" UV_FROZEN=1 PRIORITY=batch
# Offline previews only
export HF_TOKEN=offline-dry-run TOGETHER_API_KEY=offline-dry-run HF_HUB_OFFLINE=1
campaign=experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled
model=open-athena-Snowball-Smartie-RL-2026.10.15.32-step14
preview=(bash "$campaign/launch-campaign.sh" --model "$model" --version ih172-release28)
"${preview[@]}" --suite nonagentic --evalchemy math500 --evalchemy humanevalplus \
  --evalchemy mbppplus --evalchemy olympiadbench --evalchemy gsm8k-0shot \
  --evalchemy winogrande --evalchemy boolq --evalchemy truthfulqa --evalchemy aime24 \
  --evalchemy mmlu-pro --evalchemy gpqa-diamond --evalchemy cruxeval --evalchemy ifbench \
  --evalchemy mrcr --evalchemy nupa
"${preview[@]}" --suite agentic --harbor ot-tblite-recovery --harbor tb2-recovery \
  --harbor ds-1000-local --harbor bfclparity-pi --harbor bixbench-pi --harbor sotopia-hard
"${preview[@]}" --suite agentic --harbor tau3-pi
# In the SWE-bench checkout only
"${preview[@]}" --suite agentic --harbor swebench-verified
```

## 2026-12-28 All 14 ranks reproduce exactly

The [replay code](https://github.com/marin-community/marin-logbooks/blob/f283a03af08068ad3915920c23d0aca72cb59177/experiments/post_training/capabilities172/release_rank.py) reproduced the published 14-model vector exactly from 322 score and uncertainty cells. Snowball scored **8.126357078552246** and GPT-OSS-20B scored **8.931351661682129**. Replacing Snowball with its own 23 cells under a different label gave zero rank change and 23 zero task deltas. This control tests the comparison itself. Four offline tests passed, including task reordering, ties, missing, repeated and unexpected tasks. The repository lint checks and targeted type check passed.

Run from the research checkout with Python 3.12.13, NumPy 2.3.5 and SciPy 1.17.0. The comparator verifies four input hashes before ranking. The fifth file maps archive locations.

```bash
set -euo pipefail
root=scratch/release28
mkdir -p "$root"
gist=b7deea3a2eaec1642a56c0d67ba1e41a
revision=191228e26bc3c2ef1a3c2496a7fd192d10f3c1d8
curl -fsSL "https://api.github.com/gists/$gist/$revision" | jq '.files | map_values(.raw_url)' > "$root/raw.json"
for file in baseline_cell_statistics.csv critical_difference_uncontrolled.csv model_flops.csv snowball_selection.json TRACE_ARCHIVE_URI_MAP.csv; do
  curl -fsSL "$(jq -er --arg key "$file" '.[$key]' "$root/raw.json")" -o "$root/$file"
done
uv run --no-sync python -m experiments.post_training.capabilities172.release_rank "$root"
uv run --no-sync python - <<'PY'
import csv
from pathlib import Path
root = Path("scratch/release28")
with (root / "baseline_cell_statistics.csv").open() as src, (root / "identical.csv").open("w") as dst:
    reader = csv.DictReader(src)
    writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
    writer.writeheader()
    for row in reader:
        if row["model"] == "open-athena/Snowball-Smartie-RL-2026.10.15.32-step14":
            writer.writerow(dict(row, model="identical-control"))
PY
uv run --no-sync python -m experiments.post_training.capabilities172.release_rank "$root" --candidate "$root/identical.csv"
```

All four batch previews passed. The 15 Evalchemy tasks, six standard Harbor tasks, τ³ and SWE-bench match the 23 published names exactly after lowercasing. The normal checkout pins Evalchemy at `c1d5c62cdc3939b42f64411af44fd50716b53454` and Harbor at `016dd78b301b621ee4089f2da5776ebe80236820`. SWE-bench uses vendored Harbor from `9d099696a567f489a111dc7e3c61183c98f007f0`. The main model uses eight H100s, TP 1, DP 8 and context 73,728. Both long-context overrides use 131,072.

The archive map (SHA-256 `1e163c3e6dbc1f7d1b8db64840176e1c2972cf07e74064fbb40978bb1867f73b`) has entries for every Snowball result. Availability of complete reasoning and usage records remains unverified. Use fresh paired requests to establish the cost comparison and check whether the release still reproduces under the pinned harness. Keep the original published ranks fixed.

### First single-model screen

Dry runs passed for the release and the [step-31 packing checkpoint](notebook.md#2026-12-28-the-packing-checkpoint-passed-verification) on 50 MATH500 and 50 zero-shot GSM8K items each. MATH500 requests thinking and GSM8K disables it under this policy. Use GSM8K to check accuracy and output length separately from the reasoning comparison. The effective task files, launch options and model settings matched after accounting for model name, location and explicit tokenizer pin. The dry run checks configuration only. No new requests ran. Recheck the temporary checkpoint and access before submitting.

Use the main pinned checkout with the offline preview environment above for both runs. The candidate takes the release tokenizer at the same revision. Supply the two model configurations locally. Keep checkpoint locations and access details private.

```bash
source "$campaign/common.sh"
validate_marin_checkout
prepare_judge_environment
for file in "$RELEASE_CONFIG" "$CANDIDATE_CONFIG"; do
  run_campaign_launch 0 --model-config "$file" --federated_cluster "$FEDERATED_CLUSTER" \
    --priority batch --version ih172-release28-screen --limit 50 \
    --evalchemy-config "$EVALCHEMY_CONFIG_DIR/math500.yaml" \
    --evalchemy-config "$EVALCHEMY_CONFIG_DIR/gsm8k-0shot.yaml"
done
```

## 2026-12-28 Count reasoning tokens before text cleanup

The release template emits special tokens 128002 and 128003 around reasoning. In a local tokenizer check, decoding with special tokens skipped joined the reasoning and final text with no boundary. Counting the decoded answer alone can miss the entire trace. The pinned campaign measures all generated tokens through vLLM's cumulative counters. That total includes tokens the grader never sees.

Use [the pinned vLLM output processor](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/v1/engine/output_processor.py) on both sides. The research meter reads each completed request's retained token IDs at the statistics callback. The [detokenizer](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/v1/engine/detokenizer.py) retains the final stop ID even when the text omits it. Count delimiter and stop IDs toward generation. Count only tokens inside reasoning spans toward reasoning, including unfinished spans up to cutoff. Count malformed boundaries separately. Keep requests, outputs, IDs and individual counts out of logs.

Run the following from the research branch to stage the observer in the pinned launch checkout. The observer adds a single middleware argument to both model configurations for a separate instrumented screen. It changes the serving configuration, so record the difference from the uninstrumented policy and check response parity before interpreting the result.

```bash
meter=experiments/post_training/capabilities172/release_meter.py
install -m 644 "$meter" "$POLICY_ROOT/experiments/evaluation/campaigns/ih172_release_meter.py"
uv run --no-sync python -m pytest experiments/post_training/capabilities172/test_release_meter.py
```

Append `--middleware` and `experiments.evaluation.campaigns.ih172_release_meter.ReleaseMeter` to `serve.vllm_extra_args` in each screen configuration. Otherwise use the paired preview above. Verify the promoted wheel, tokenizer IDs and middleware import on the actual workers. Use the observer only in the evaluated server. Keep the judge separate. The module observes completion of the original statistics method in that process and forwards the existing responses. It relies on a private method specific to this wheel. Test integration with the live server before expanding beyond the screen.

Compare the numeric `IH172_USAGE` snapshots at isolated evaluation boundaries with the controller record using `release_meter.window(before, after, record)`. Require the same server lifetime and an exact match of both generated-token deltas with the campaign count. Never select scrape pairs by score or use a partial run. Missing boundaries, ambiguous spans, unmatched aborts, counter resets or incomplete coverage leave the cost claim unresolved. Inspect requests with no reasoning against the task's thinking mode. The meter provides totals only. Inspect private records separately for paired successes.

## 2026-12-28 Meter checks and prior GSM8K exposure

The [first observer](https://github.com/marin-community/marin-logbooks/blob/05300ffa377499faa063b4c6fb003bb47303fadc/experiments/post_training/capabilities172/release_meter.py) missed gzip-encoded Prometheus scrapes. A local test with the Prometheus ASGI app reproduced the decoding failure. The [corrected observer](https://github.com/marin-community/marin-logbooks/blob/8b436096270970a3352aa20915445166862827e0/experiments/post_training/capabilities172/release_meter.py) decompresses its private copy of the metrics response. Its SHA-256 is `48821de44cbaf226d582a371da877de3dca4d9af3e669fa742b63c144d38156b`. The tokenizer SHA-256 is `6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45`. Both delimiter IDs matched.

After a separate four-token warmup, two local worker processes contributed three synthetic outputs through Prometheus multiprocess counters. The gzip scrape difference recovered all 13 generated tokens, five reasoning tokens, two reasoning requests and one unfinished trace at cutoff. All three meter tests passed along with lint and type checks. The two 50-item-per-task previews also passed after staging the corrected module. Comparing the snapshots against the original previews confirmed identical benchmark files, dependency pins and model configuration apart from the observer. The cohort label changed to distinguish these runs.

**Live verification remains open.** These checks cover token counting, metric transport and launcher configuration. They do not exercise the vLLM callback on GPU or verify that the packaged worker can import the observer. Check a known request and a cutoff under the instrumented and original configurations before evaluating either checkpoint. Require equal sampled outputs under deterministic settings for the instrumentation check only. Restore release sampling for scored runs. Reconcile the two request windows independently.

**GSM8K has already influenced development.** The four earlier plain release panels contained 256, 256, 512 and 256 distinct GSM8K test IDs. These cover 1,280 of 1,319 test rows, including 48 of the first 50 in source order. The rerendered step-31 training file matched its pinned hash. None of the 1,024 training prompts exactly matched any of the 1,319 questions. This checks literal overlap only. Retain GSM8K for agreement with the release and disclose prior exposure when reporting the aggregate. Use separate, unseen practice questions for further development.

Reproduce the exposure audit with the private pilot files and [pinned GSM8K split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main). Only counts leave the workspace.

```bash
uv run --no-sync python - <<'PY'
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from experiments.post_training.capabilities172 import gsm_transfer, trace_sft

data = trace_sft.mixed_documents("scratch/compact27/base", "ratio")
assert hashlib.sha256(data).hexdigest() == "948a7a282948fec016527e93dcda755e23b395623bf549f09234848689b13c38"
prompts = {json.loads(row)["messages"][0]["content"] for row in data.splitlines()}
cases = gsm_transfer.make_cases(pq.read_table(Path("scratch/gsm") / gsm_transfer.SOURCE_FILE).to_pylist())
known = {case.case_id for case in cases}
seen = set()
for name in ("compact27/base/general", "trace28/release/confirmation", "trace28/replica/replication", "trace28/reserve/reserve"):
    with Path("scratch", name + "-plain.jsonl").open() as stream:
        subset = {json.loads(row)["id"] for row in stream} & known
    assert seen.isdisjoint(subset)
    seen.update(subset)
print(len(prompts), len(prompts & {case.question for case in cases}), len(seen), sum(c.case_id in seen for c in cases[:50]))
PY
```

## 2026-12-28 Live observer check

Before scoring either checkpoint, run [the parity coordinator](../../experiments/post_training/capabilities172/release_parity.py) on the Smartie step-14 release weights. Stage both source files in the campaign workspace alongside the middleware staged above.

```bash
policy=/tmp/ih172-policy-75a5690b
target="$policy/experiments/evaluation/campaigns/ih172"
mkdir -p "$target"
install -m 644 experiments/post_training/capabilities172/release_{meter,parity}.py "$target/"
```

Prepare the instrumented release batch above with the two 50-item definitions. This check uses only its server configuration. Run the following with the current Iris client, the current Marin controller configuration and the pinned campaign workspace at `75a5690b0ff2e1510d73e576649e3e059f06da9a`. The older checkout uses a retired authentication path. Clear evaluation environment overrides before submission. The coordinator requires no explicit secrets.

```python
from experiments.evaluation.campaigns.ih172.release_parity import run
from iris.cli.connect import open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec

with open_iris_client(config_file=config, workspace=policy) as client:
    job = client.submit(
        entrypoint=Entrypoint.from_callable(run, batch),
        name="ih172-release28-parity",
        resources=ResourceSpec(cpu=4.0, memory="16g", disk="80g"),
        environment=EnvironmentSpec(env_vars={}),
        constraints=[Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-02a")],
        max_retries_failure=0,
        priority_band=batch.priority_band,
    )
```

Run two consecutive batch servers on eight H100s each. Keep TP1, DP8, expert parallelism and a 73,728-token context. Compare the entire response choice including generated IDs for a synthetic arithmetic question at temperature zero, seed 42 and limits 1,024 and 1. Require a complete reasoning span in the first response and a length cutoff in the second. Independently reconcile the observer against client IDs and native usage in each window. Discard individual responses after comparison. These probes contribute no benchmark scores.

### Align the candidate's inference defaults before scoring

The step-31 export still matches the private manifest with SHA-256 `2be998f1dd3ed9fab21bebdc4a701c038a7a6ce37ed6f67b1a1e1b2c3686ade7`. The 79 weight files total 268,315,593,568 bytes. Its generation file requests temperature 0.6, top-p 0.95 and an additional stop token (128008). Its chat template differs too. Leaving those settings in place would confound a weights comparison.

Use the Smartie tokenizer and template at `6783e9743478bd25a9ce03ab3460e84d6a9814b0` for both arms as above. Its tokenizer configuration, chat template, model configuration and generation file matched the shipped release at `adc0078a19a4383bc998fcdb43867b3360baf5f3` byte for byte. The [pinned server](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/config/model.py) reads special tokens separately from sampling overrides. Supply the whole release generation file to the candidate. Keep the raw checkpoint intact.

```bash
curl -fsSL https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.1/resolve/adc0078a19a4383bc998fcdb43867b3360baf5f3/generation_config.json -o "$target/generation_config.json"
echo "fef404c3c02c0c5120a18a55820caac75222b507f27e1aef0e4cd482ba887d73  $target/generation_config.json" | sha256sum -c -
```

Apply the following to the resolved candidate model before preparing the batch. Keep the instrumented Smartie configuration unchanged. Verify the file digest inside the workspace bundle. Only submit the release screen after parity succeeds, then the candidate after verifying the release records. Use one batch at a time.

```python
from dataclasses import replace
from experiments.evaluation.launch import launch_group

options = ("--generation-config", "experiments/evaluation/campaigns/ih172", *model.serve.vllm_extra_args)
model = replace(model, serve=replace(model.serve, vllm_extra_args=options))
# Prepare the corresponding 50-item batch with the model above.
with open_iris_client(config_file=config, workspace=policy) as client:
    group = launch_group(batch, client)
```

The local candidate preview verified the generation file inside the transport bundle and the pinned tokenizer revision. Live loading and the scored comparison remain open.

### 2026-12-28 Move the pending parity check to Reno

The East coordinator ran [108796990f](https://github.com/marin-community/marin-logbooks/commit/108796990f7644ca02cb075a4571299d4ab56e09). It finished caching the release after one CPU preemption. At 22:07 UTC the first worker still reported `SchedulingGated` with zero attempts at inference. No benchmark request had run.

Use `federated_cluster="cw-rno2a"` in the launch specification for the parity batch and both matched screens. For parity use `name="ih172-release28-parity-reno"` and set the coordinator's cluster constraint to `batch.accelerator.target_cluster` (Reno). Preserve batch priority, the pinned campaign runtime, eight H100s and the checks above. The release preview resolved both task definitions in Reno. Before submitting, confirm that the East worker is still awaiting admission, retire that exact job tree and verify both entries are terminal. Keep the first East cache under its existing expiry policy.

### 2026-12-28 Restore the storage credential path for the release loader

The first Reno coordinator used [42a4e906](https://github.com/marin-community/marin-logbooks/commit/42a4e9069907cc6b7211bcde1ab4fc66a86bc277). The release cache finished with 39 weight shards. The first worker selected the pinned GPU wheel. Both worker attempts failed in RunAI while reading object storage, before registering an endpoint. Neither the observer nor any benchmark ran.

The failure matches [Marin #13142](https://github.com/marin-community/marin/pull/13142). The pinned RunAI 0.16.1 native loader cannot use the credential process now mounted by Iris. Apply just the upstream boto3 environment default to the pinned campaign checkout, leaving the loader, model, GPU topology, compilation and sampling unchanged. Use that same transport for both sides of parity and both scored models. This diagnosis still needs a live load.

```bash
server=lib/marin/src/marin/inference/vllm_server.py
git show 6bb206c518ae393baa8f6d53e15fa431b75bd55d --format= -- "$server" | git -C "$policy" apply -
echo "5993332365a3f0793932f1d3f540f4687b17630046eff739045e7eec7486a896  $policy/$server" | sha256sum -c -
(
  cd "$policy"
  unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
  uv run --no-sync --with pytest-xdist python -m pytest -q -n 0 tests/inference/test_vllm_server.py \
    -k 'test_vllm_env_allows_large_streamed_checkpoints_to_finish_loading or test_subprocess_environment_overrides_reach_vllm'
)
```

Both tests passed. The launch preview verified the file hash inside the Iris workspace bundle and confirmed that the subprocess environment resolves `RUNAI_STREAMER_NO_BOTO3_SESSION=0`. Use the same Reno parity command above with `name="ih172-release28-parity-reno-boto"` after verifying that the failed tree is terminal.

### 2026-12-28 Defer the dashboard tool catalog until use

The Reno run with the credential fix used [87f0596e](https://github.com/marin-community/marin-logbooks/commit/87f0596e4f778a9dfe13a72075cd52fa7cf246ba). All eight ranks loaded the release weights on both attempts. Both then failed during dashboard startup with a DNS error fetching ShellSim's package catalog. Neither attempt registered an endpoint. No parity or benchmark responses were collected.

Apply the three runtime files from [Marin #10351](https://github.com/marin-community/marin/pull/10351) on top of the credential fix. This moves the optional dashboard tool download to the first tool invocation. The synthetic parity requests and two screening tasks use no dashboard tools. Keep the model, serving geometry, sampling and evaluation code unchanged. Use the same runtime on both sides. The new parity job name is `ih172-release28-parity-reno-lazy`.

```bash
fix=1b2cc4dd37220d29c4d29a643b940e1cd66f90bf
git show --format= "$fix" -- lib/marin/src/marin/inference/{dashboard_server,python_tool_routes,shellsim_runtime}.py | git -C "$policy" apply -
s=$(mktemp -d)
for test in test_serve test_dashboard_tools; do
  git show "$fix:tests/inference/$test.py" > "$s/$test.py"
done
(
  cd "$policy"
  unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
  mkdir -p "$s/upstream/tests/inference"
  touch "$s/upstream/tests/__init__.py"
  cp tests/inference/fake_vllm_server.py "$s/upstream/tests/inference/"
  export PYTHONPATH="$s/upstream:$PWD"
  uv run --no-sync --with pytest-xdist python -m pytest -c pyproject.toml -q -n 0 "$s/test_serve.py" "$s/test_dashboard_tools.py" \
    -k 'test_dashboard_serves_ui_and_reverse_proxies_streaming or test_dashboard_tokenization_preserves_backend_payload_and_errors or test_dashboard_health_reports_loading_when_upstream_down or test_dashboard_prepares_runtime_on_demand_without_blocking_other_requests'
)
```

An installed package named `tests` masked the local test helper during initial collection. With the isolated import path above, six tests passed. The Reno preview also verified the three changed source files against the packaged workspace. Live observer verification remains pending.

### 2026-12-28 Live parity passed on both probes

The Reno coordinator ran the [archived parity check](https://github.com/marin-community/marin-logbooks/blob/1a3feaa5105e6dd833deac4b0da1ed3944b033f7/experiments/post_training/capabilities172/release_parity.py) with both transport fixes above. It exited successfully, with zero failures and zero preemptions. Both workers selected the same `01911be34fac` wheel, registered an endpoint and returned HTTP 200 for both requests. Iris marks the workers killed because the coordinator closes each server after its two requests.

The full response choice, including generated token IDs and finish reason, matched on **2 of 2** deterministic requests. One contained a completed reasoning span and one stopped at the one-token limit. In each window, the meter agreed with client token counts, the client-side count of reasoning tokens and the server's generation counter. The reference finished at 22:57:27 UTC and the coordinator logged `IH172_PARITY verified` at 23:01:49 UTC. These probes test instrumentation on one synthetic prompt. They do not establish accuracy, compression or coverage of tool calls.

The release screen uses the same [revision](https://github.com/marin-community/marin-logbooks/commit/1a3feaa5105e6dd833deac4b0da1ed3944b033f7) and the metered batch configuration above. Run `launch_group(batch, client)` in Reno at batch priority with version `ih172-release28-meter` and limit 50 per task. Restore the campaign's sampling settings. MATH500 enables thinking and zero-shot GSM8K disables it. Require complete records and independent token reconciliation for both tasks before evaluating the candidate. No benchmark result enters the release comparison at this stage.

### 2026-12-28 Remove an unused credential field from local evaluation jobs

The first release screen failed before client admission. The pinned runner supplied the literal placeholder `local-endpoint` in `OPENAI_API_KEY`. Iris rejects nonempty credential fields in job environments. Both records show failed status, no evaluation child, no coverage, and zero prompt and generation tokens. The one-token server warmup was outside both evaluation windows. There are no first answers to replay.

Remove the unused field for the local server. [Evalchemy at the campaign pin](https://github.com/marin-community/evalchemy/blob/c1d5c62cdc3939b42f64411af44fd50716b53454/pyproject.toml) uses [lm-eval v0.4.12](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.12/lm_eval/models/openai_completions.py), whose local chat client accepts an absent key. Neither task uses an external judge. Apply the following change to both screens in the pinned checkout after the earlier two runtime fixes.

```bash
(
  cd "$policy"
  file=lib/marin/src/marin/evaluation/evalchemy/runner.py
  sed -i '/^                OPENAI_API_KEY="local-endpoint",$/d' "$file"
  echo "64cfcb2ac3b67604e1d13410e1b49b5574598a13560bc898192aabe3656ba492  $file" | sha256sum -c -
  unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
  uv run --no-sync --with pytest-xdist python -m pytest -q -n 0 tests/evaluation/test_evaluation.py \
    -k 'test_policy_evalchemy_configs_override_model_thinking_mode or test_evalchemy_generation_budget_preserves_benchmark_protocol'
)
```

All 17 selected tests passed. Capturing the two prepared child environments before submission and running Iris's `validate_task_credentials` on each confirmed that both passed with the field absent. The bundled source matched the digest above. The preview retained 50 items per task with thinking on for MATH500 and off for zero-shot GSM8K. Repeat only the release screen using the existing Reno command with a fresh group ID. Preserve the failed records separately.

### 2026-12-28 Use the direct Reno endpoint for both screening runs

The second release screen also stopped before client admission. Iris rejected `EVALCHEMY_CLIENT_CONFIG`. The live runner inserts a signed capability URL into this JSON field. The first offline check used a local address and missed that step. Both saved records report zero prompt and generation tokens, empty coverage and no client job. No benchmark answers were collected.

Use the existing direct serving path within Reno, as in the parity check. Leave Iris credential validation enabled. Allow the batch to specify the same optional origin that the pinned inference configuration accepts.

```bash
(
  cd "$policy"
  file=lib/marin/src/marin/evaluation/runner.py
  sed -i 's/^    capability_origin: str$/    capability_origin: str | None/' "$file"
  echo "df57d66c10ff309fd20fce6b0604bd99f4016c342d925ea926f4823ed02c855e  $file" | sha256sum -c -
)
```

Apply this change after preparing each screening batch and before submitting it.

```python
from dataclasses import replace

assert batch.accelerator.target_cluster == "cw-rno2a"
assert not batch.secret_env and not batch.judge
batch = replace(batch, capability_origin=None)
```

The [routed endpoint change](https://github.com/marin-community/marin/commit/b983e927516c303bd24bcc7cafe17c7ae11e132c) addressed worker relocation after preemption. Direct addresses can become stale. Reject any screen with a worker replacement during evaluation or a broken counter window. Preserve partial answers for diagnosis. Keep the batch priority, task settings, 50-item limits and metering identical across arms.

All 19 selected routing, placement, thinking and budget tests passed. The offline check now exercises remote inference setup with simulated Iris job and endpoint registration. For both models, it fails if the session requests a capability. All four prepared client environments used the registered direct address and passed Iris credential validation. Live client connectivity remains to be verified. Submit only the release baseline first.

### 2026-12-28 Recover the first release screen from the completed clients

Both clients in the direct Reno screen succeeded on attempt zero. The coordinator failed at artifact validation for both tasks. The serving worker stayed on attempt zero through the final scrape and stopped on cleanup. Keep the original records marked `artifact_failed`. Recover the scores from the first answers without sending another inference request.

| Release screen | Scored | Correct | Generated tokens | Reasoning tokens |
| --- | ---: | ---: | ---: | ---: |
| MATH500, thinking enabled | 50 | 49 | 105,730 | 104,903 |
| Zero-shot GSM8K, thinking disabled | 50 | 47 | 21,670 | Unresolved |

All 50 MATH500 requests had complete reasoning spans with no cutoffs or malformed boundaries. GSM8K emitted two malformed boundaries. Its reasoning count stays unknown. The screening plan uses that task for accuracy and total output length only. The canonical flexible extraction scored 47 correct. Strict matching scored zero, so preserve the distinction. Prior GSM8K development exposure also limits interpretation. Neither score qualifies a checkpoint for release.

The first request was a one-token warmup. At 1, 51 and 101 completed requests the observer and vLLM both reported cumulative generation counts of 1, 105,731 and 127,401. Each difference matches its controller record. Use `release_meter.window` on MATH500. For GSM8K the malformed-span check precludes a reasoning estimate. Verify the generated and native differences independently against the record and retain both flags. Across the 100 requests the release used 127,400 generated tokens.

#### Replay the artifact checks

Private copies of both original archives reproduced the duplicate `_gen` error. The compacted shards already store generation numbers. The old reader appended a second column with the same name. Use only the version-column loop from [FineStore #10216](https://github.com/marin-community/marin/commit/d90a640a9fcecdd8fe7b2f1eec6f6c7808df3ca6) in the pinned policy checkout. Within `_scan_plan` replace the generation append and commit handling immediately before `parts.append(part)` with this block.

```python
        for name, value, data_type in (
            (SystemColumns.GENERATION, generation, pa.int32()),
            (SystemColumns.COMMIT, commit_sequence, pa.int64()),
        ):
            index = part.schema.get_field_index(name)
            if index < 0:
                part = part.append_column(name, pa.array([value] * part.num_rows, type=data_type))
            elif part.column(index).null_count:
                part = part.set_column(index, name, pc.fill_null(part.column(index), value))
```

```bash
(
  cd "$policy"
  echo "1b2bef53a897a2451e14e73436fbbc41975807f04848bcca2ac090486666f8e9  lib/finestore/src/finestore/reader.py" | sha256sum -c -
  unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV
  uv run --no-sync --with pytest-xdist python -m pytest -q -n 0 \
    lib/finestore/tests/test_finestore.py lib/finestore/tests/test_eval.py \
    tests/evaluation/test_evaluation.py -k 'finestore or evalchemy'
)
```

All 112 selected tests passed. For each run, copy the results tree to a disposable private directory. Replace the original root in the copied HEAD and manifest paths with the local file URI. Keep the Parquet shards unchanged. With `output` set to this URI, replay the pinned reader and scorer.

```python
from marin.evaluation.evalchemy import runner

metrics = runner.FineStoreEvalchemyResult(path=output).task_metrics()
summary = runner.summarize_native_eval_samples(output)
if runner.preserved_sample_sources(output):
    runner.rebuild_lm_eval_samples(output, tasks=summary.tasks, writer_id="ih172-offline")
runner.normalize_rollouts(output, writer_id="ih172-offline-rollouts")
summary = runner.summarize_native_eval_samples(output)
coverage = runner._coverage_with_aggregate_counts(summary.coverage, metrics)
assert not summary.recovered_metrics
```

Each archive contained 50 distinct document IDs. GSM8K has two extraction filters per document. Both tasks had 50 attempted, 50 scored, zero unanswered and no grading errors. The readback succeeded without changing either grader. Use the same patched reader in the candidate coordinator.

#### Matched candidate configuration

Use the direct Reno batch configuration above, 50 items per task, the step-31 packing checkpoint, release tokenizer and pinned generation configuration. The export receipt rechecked all 79 shards (268,315,593,568 bytes), configuration and index against manifest SHA-256 `2be998f1dd3ed9fab21bebdc4a701c038a7a6ce37ed6f67b1a1e1b2c3686ade7`. The prepared candidate clients passed credential and thinking-mode checks. Require identical item IDs and prompts before comparing paired outcomes. Do not use the screening subset to estimate the 23-task rank.

### 2026-12-29 The packing checkpoint lost 11 answers and saved 39% of generation

Stop this checkpoint at the two-task screen. Both Reno clients succeeded on the first attempt, and both candidate records have 50 scored requests with no infrastructure errors. The coordinator was still running at the job-list snapshot. The following comparison uses the completed client records and the recovered release grades above.

| Task | Release correct | Candidate correct | Both correct | Lost | Gained | Neither | Release generated | Candidate generated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH500 | 49 | 41 | 41 | 8 | 0 | 1 | 105,730 | 67,854 |
| Zero-shot GSM8K | 47 | 44 | 43 | 4 | 1 | 2 | 21,670 | 9,985 |
| Screen | 96 | 85 | 84 | 12 | 1 | 3 | 127,400 | 77,839 |

The candidate generated 1.64× fewer tokens. Threefold compression on this sample would allow at most 42,466. Two candidate math responses were unanswered. Neither model hit a generation cutoff after warmup. The candidate had one malformed and one unclosed reasoning boundary on MATH500, potentially on the same request. Its reasoning total fails validation. Zero-shot GSM8K disabled thinking and had one malformed boundary on the candidate. Strict extraction scored zero for both models. The table uses the campaign's flexible extraction. Prior pilots evaluated 1,280 GSM8K test questions.

Read only the active samples shard in each FineStore HEAD manifest. Check its digest and size, select the `none` filter on MATH500 or `flexible-extract` on GSM8K and join by document ID within task. Require 50 unique IDs, binary grades and equal documents, targets, task source digests and Evalchemy configuration across models. All checks passed. All 50 stored MATH500 prompts matched exactly. Neither GSM8K archive retained rendered prompts, so the matching source questions, settings and 4,093 prompt tokens per arm provide a weaker check. MATH500 used 4,866 prompt tokens in each arm.

The candidate counters after 1, 51 and 101 finished requests were 1, 67,855 and 77,840 generated tokens. The observer, vLLM and both native record deltas agree on one worker attempt. The strict reasoning check rejected the ambiguous spans. No 23-task rank or release claim follows from this screen.

As a separate diagnostic, tokenize stored MATH500 output text with the release tokenizer and `add_special_tokens=False`. Median length fell from 608 to 208. On the 41 joint successes, rendered tokens fell from 67,137 to 35,000. On the eight losses, they rose from 20,417 to 32,534. A single candidate loss accounted for 30,207 tokens, leaving just 2,327 across the other seven. A shorter cap alone cannot recover those seven answers. Rendered lengths omit special tokens and are unsuitable for the release cost test.

### Next experiment on independent worked solutions

Test whether concise worked solutions with explicit intermediate steps preserve accuracy better than the packing mixture. Start again from the release. Keep ordinary prompts and the release chat template, without routing or per-task decoding changes. Use the [Marin training source pins](https://github.com/marin-community/marin/blob/fb5910e8838b57ebf4494a90654082f969041407/experiments/post_training/task_curation/datasets/skyrl/math.py) for the algebra and GSM8K training splits. Exclude test data from training and reserve practice items before fitting. Screen on that independent practice set before spending more release-suite compute.

| Training split | Revision | File SHA-256 | Rows | Exact overlaps | Template overlaps | Remaining unique |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| EleutherAI/hendrycks_math algebra | `21a5633873b6a120296cce3e2df9d5550074f4a3` | `73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f` | 1,744 | 0 | 11 | 1,634 |
| openai/gsm8k main | `740312add88f781978c0658806c59bc2815b9866` | `ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d` | 7,473 | 0 | 0 | 7,471 |

Compare every training question to all 500 MATH500 and 1,319 GSM8K test questions. Normalize with Unicode NFKC, case folding and whitespace removal. For the template check also replace each run of digits with a single #. Exclude any template shared with evaluation or repeated within its training split. These filters cannot rule out paraphrases. Of the remaining rows, 1,598 algebra solutions contain a single boxed expression and 7,471 GSM8K answers contain one final-answer separator. These counts measure availability. No new training run has started.

### 2026-12-29 Freeze a worked-solution checkpoint and a private practice panel

The packing coordinator and both clients finished successfully. The worker stopped during coordinator cleanup. The paired counts above stand. Keep this checkpoint out of the full suite.

The next hypothesis is that worked mathematical derivations can reduce long answers while retaining intermediate steps that the packing mixture omitted. This trial also halves the peak learning rate to 1.25e-6 to limit changes to the release. The combination tests a candidate recipe. It cannot isolate the effect of the data from the learning rate.

Use [release_worked.py](../../experiments/post_training/capabilities172/release_worked.py) with the training sources above. Remove shared templates across both training files before selection. Reserve 128 eligible questions per subject by deterministic shuffle before fitting any solution to the sequence limit. The first pass found an oversized algebra solution. Skip oversized training rows and take the next eligible full solution without changing the panel.

| Training examples | Count | Assistant target |
| --- | ---: | --- |
| Algebra | 512 | Worked solution inside the reasoning markers, then a boxed answer |
| GSM8K | 256 | Visible arithmetic without calculator annotations, followed by the answer with thinking off |
| Synthetic practice | 128 | Previously verified short responses to single-turn practice questions |
| Program execution | 128 | Explicit intermediate values from the deterministic program generator |

Two complete renders produced identical files. The release template and training preprocessor verified the mode and exact assistant-only supervision on 1,024 rows, 222,499 supervised tokens and a maximum length of 1,812. The 256 reserved items have SHA-256 `e433717881c81403acc845264059d6553297a50e5bbf9c3336d50a0425d00863`. Keep them private and separate from the training artifact. No release test answers or model outputs from the two-task screen enter training.

Use the pinned release initializer and 32 updates of 32 unpacked sequences with context 2,048. Request four nodes with eight H100s each on the Reno batch queue. The training graph preview, lint, type checks and 17 focused tests passed.

```bash
set -euo pipefail
umask 077
module=experiments.post_training.capabilities172.release_worked
sha=aac19b41a9c594db062004f96d3e6c3d281c7eea50859de8a9ea39aadefd7a69
uv run --no-sync python -m "$module" prepare "$practice" \
    --math-test "$math_test" --gsm-test "$gsm_test" --practice "$paired_samples"
echo "$sha  $practice/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha"
```

The practice directory contains `algebra.parquet` and `gsm.parquet` from the pinned training splits. Point the two exclusions at the original MATH500 JSONL and GSM8K test Parquet. Use the earlier verified pair of synthetic practice files as `paired_samples`. Stage only `verified.jsonl` under `worked/$sha/` in the private experiment prefix and byte-compare it before submitting. The coordinator checks the digest again. After checking existing jobs and the submission lock, use the same prefix on the coordinator.

```bash
uv run --no-sync iris --cluster=marin job run --no-wait \
    --job-name "ih172-release28-worked-${sha:0:12}" --target-cluster cw-rno2a \
    --priority batch --cpu 4 --memory 16G --disk 25G --enable-extra-resources \
    --extra cpu --max-retries 0 --timeout 43200 --tracking-category sft \
    --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 \
    --description "Train Snowball on checked worked solutions and general practice" \
    --exclude '^scratch/' -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
    -- python -m "$module" train "$sha" --run
```

Verify all trainer tasks, all 32 finite losses and the step-31 export before evaluation. Use the same practice questions, decoding settings and modes for the release and candidate. Report paired accuracy, unanswered items, cutoffs and both costs. Keep practice separate from the 23-task ranking.

### 2026-12-29 Practice protocol before seeing candidate grades

The worked-solution trainer started all four tasks on the first attempt. The coordinator and cache builder were running at the same check. No checkpoint has qualified for evaluation yet.

Freeze [collection](../../experiments/post_training/capabilities172/release_practice.py) and [paired reporting](../../experiments/post_training/capabilities172/practice_report.py) before inference. Use the 256-item panel identified above. These are held-out questions from the training splits for development. The new screen cannot measure the blog rank.

1. Keep targets local. Send the same ordered questions to each model with one user turn each. Append the same boxed-answer instruction on algebra. Enable thinking for algebra and disable it for GSM8K. Use temperature 1, top-p 1, a 32,768-token limit and seed 172000 plus the zero-based item index. Run 16 requests concurrently. Count cutoffs as failures.
2. Use the same pinned workspace and direct Reno setup as the release screen. Stage the collector beside the parity module. Pass the prepared metered batch, the result of `prompts(panel_bytes)` and a fresh private destination to `release_practice.run` through a batch coordinator. Use the release first, then the verified step-31 export with the same release tokenizer revision and generation configuration. Preserve the private start record, conditional per-item claims and first replies. Investigate an interrupted claim before any recovery.
3. Require the 128 completion counts in each family to reconcile with the server counters on the same worker. Count unfinished reasoning up to cutoff. A malformed boundary invalidates the reasoning total for the affected group. Count all generated tokens, including those on failed items. Require paired request hashes and prompt lengths and check model identities against the launch records.
4. Score algebra with VerifyIt's math text grader and GSM8K with the flexible numeric extractor. Apply each to the final decoded answer, excluding reasoning. Treat unclosed reasoning as unanswered. Report gains, losses and costs on joint successes separately. Advance to a release screen only after checking both accuracy and token savings, including whether the gains persist on jointly solved items.

The release preview verified the pinned workspace bundle. Ten tests passed, including first-answer protection, input isolation, malformed-marker accounting and rejection of unmatched native token counts. All 256 reference answers scored correctly in a local grader check. This tests the extractors against known references only. No inference ran during these checks.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.practice_report \
  "$practice/practice.jsonl" "$release_private_copy" "$worked_private_copy"
```

### 2026-12-29 The worked checkpoint passed export checks

The training coordinator and four trainer tasks succeeded in Reno with zero failures and zero preemptions. Finelog recorded finite losses for all 32 steps in one execution. Loss went from 0.704165 at step 0 to 0.496965 at step 31. The step-31 export matched the release architecture and tensor names. All 79 indexed shards were present and nonempty, totaling 268,315,593,568 bytes. The private manifest has SHA-256 `1d77d6818e7146165acfaa17df56cfafc4a821880aeab4a25c029a845ad1546a`. These checks establish structural completeness. Accuracy and token savings remain unmeasured.

The release baseline entered the Reno batch queue for the frozen 256-question practice screen. The first local launch stopped before submission because the launcher cleared the storage prefix before computing the destination. Resolve the private destination before clearing evaluation environment variables. Both arms use the [archived protocol](https://github.com/marin-community/marin-logbooks/blob/6419898e9f4fe5f76df3bb3a98b5c25b1f3bc257/logbooks/172-snowball-capabilities/release.md#2026-12-29-practice-protocol-before-seeing-candidate-grades). Verify all baseline replies and token counts before submitting the candidate.

### 2026-12-29 Release practice baseline

The release coordinator completed both groups before the serving worker stopped. All 256 saved first replies matched the model, request hashes and claims. Both groups reconciled with the worker counters. No answer was empty, cut off or malformed.

| Practice group | Correct | Generated tokens | Reasoning tokens |
| --- | ---: | ---: | ---: |
| Algebra with thinking | 128/128 | 95,366 | 92,114 |
| GSM8K without thinking | 116/128 | 26,736 | 0 |
| Combined | 244/256 | 122,102 | 92,114 |

The worked checkpoint entered the Reno batch queue after baseline verification. On this panel, a threefold reduction would allow at most 40,700 generated tokens and 30,704 reasoning tokens. Algebra has no room for accuracy gains here. Report any algebra losses separately from GSM8K gains. The release decision still requires the 23-task comparison.

### 2026-12-29 The worked checkpoint lost 48 correct answers

Keep this checkpoint out of the release suite. The worked coordinator finished both groups. The inference child stopped during cleanup. Both models returned 256 first replies with matching request hashes and prompt lengths. Generated counts reconciled against the native server counters, including failures. No reply hit the token limit. The [frozen grader](https://github.com/marin-community/marin-logbooks/blob/6419898e9f4fe5f76df3bb3a98b5c25b1f3bc257/experiments/post_training/capabilities172/practice_report.py) gave these paired results.

| Group | Correct, release → worked | Gains | Losses | Generated, release → worked | Reasoning, release → worked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algebra | 128 → 106 | 0 | 22 | 95,366 → 52,180 | 92,114 → 51,010 |
| GSM8K | 116 → 90 | 5 | 31 | 26,736 → 11,866 | 0 → unknown |
| All | 244 → 196 | 5 | 53 | 122,102 → 64,046 | 92,114 → unknown |

Generated tokens fell 1.91× overall and 1.65× on the 191 joint successes (81,367 → 49,292). On the 106 algebra questions both models solved, reasoning fell 1.55× (63,534 → 41,009). Two algebra replies left reasoning open and had no usable final answer. On GSM8K, five replies contained a closing reasoning marker without an opening marker. Three were joint successes. Those markers invalidate both reasoning comparisons involving GSM8K.

All 128 release GSM8K answers contained a boxed expression, compared with 13 for the worked checkpoint. The training data used prose endings for GSM8K. The shift in style suggests testing native release solutions. Formatting alone cannot account for the regression. Even excluding the two unclosed algebra replies, the candidate missed 20 algebra questions with boxed answers.

### 2026-12-29 Test direct release solutions as training data

Can direct answers from the release provide short derivations without changing its answer format? First measure yield on the same 512 algebra and 256 GSM8K **training** questions. Keep the practice panel for development only. Use the verified worked training file identified above. The ordered question-only payload has SHA-256 `37d589026ff0b65b8d5ea6244acf74ccf6cd3d3f41529e58139812b982c7400e`. Local checks verified 768 distinct questions and no normalized template overlap with practice.

Use the same pinned release, metered Reno batch setup and workspace as the baseline. Stage [release_practice.py](../../experiments/post_training/capabilities172/release_practice.py) alongside the meter and parity modules. Invoke `sample_teacher(batch, training_questions(raw), destination)` on a fresh private destination with the verified training file bytes as `raw`. Only questions and family labels enter the coordinator. Use direct mode for both groups, temperature and top-p 1, one sample per question, seed 272000 plus position, a 2,048-token limit and 16 concurrent requests. Keep claims and first replies private. Lint, type checks, 11 focused tests and the pinned workspace preview passed.

Before training, reconcile both counter windows and check model, seed and request identities. Reject cutoffs, unexpected reasoning markers, missing or ambiguous boxes, wrong answers and overlength rendered examples. Check the final box against the training reference. Measure how many algebra solutions contain a derivation that can be separated from the final box. Require at least 384 usable algebra and 192 usable GSM8K solutions before considering a new fit. Report coverage by question length to check for selection bias. Correct final answers do not establish the validity of intermediate steps.

### 2026-12-29 Freeze the direct solution audit

The Reno sampling job uses [the archived sampler](https://github.com/marin-community/marin-logbooks/blob/49de7b95820025c6dab97d38ee63007fd8a8588d/experiments/post_training/capabilities172/release_practice.py) and the release revision from the practice comparison. The worker was warming up at the first check. The private store contained the start record and no sample claims or replies.

The [offline audit](../../experiments/post_training/capabilities172/release_direct.py) requires the verified capture receipt before reading solutions. To reproduce the receipt after coordinator success, verify the start record against the submitted job and model. Match each claim and reply against the question index, model and hash of the exact teacher request. Reconcile each group's usage with its before and after counters using `verify_counts`. Hash the bytes of each of the 768 claim and reply pairs plus the start record and the two group summaries. Save the SHA-256 digest of the sorted-key JSON filename-to-hex-digest mapping in `teacher.verified` beside the private `teacher` directory.

Use one terminal box and grade its balanced contents with VerifyIt against the training reference. For algebra, require at least 40 characters before the box after removing a standalone answer heading and opening display delimiter. Complete a trailing equality with the sampled value. Keep the box as the final answer. Preserve the original direct GSM8K response. Reject rendered sequences above 2,048 tokens. Group coverage by equal-count quartiles of question token length within each family. The prefix length is a filter for bare answers and cannot verify derivations. Lint, type checks and 18 focused tests passed.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.release_direct "$practice"
```

### 2026-12-29 Direct release answers missed both training thresholds

The sampling coordinator succeeded. All 768 first replies matched their claims and request identities. Native generation counts reconciled in both groups. The [frozen audit](https://github.com/marin-community/marin-logbooks/blob/0e093f7b5f2128c976bcbafa7fa0574201b7409e/experiments/post_training/capabilities172/release_direct.py) accepted 279 of 512 algebra replies and 48 of 256 GSM8K replies. Both missed the 75% minimum. Do not train on this batch.

| Training group | Generated | Cutoff | Marker | Format | Wrong box value | Usable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Algebra | 279,313 | 20 | 155 | 47 | 11 | 279 |
| GSM8K | 51,321 | 0 | 1 | 206 | 1 | 48 |

The table counts each rejection at the first failed check. Of 154 algebra replies with unmatched closing markers, one also hit the cap. Two additional replies contained a complete reasoning span despite direct mode. For GSM8K, all 206 format rejections had trailing material after the box, including 22 with further digits. Rejections for format do not establish that the answer was wrong.

| Question length quartile | Algebra tokens | Usable of 128 | GSM8K tokens | Usable of 64 |
| --- | ---: | ---: | ---: | ---: |
| Shortest | 9–28 | 89 | 18–42 | 8 |
| Second | 28–39 | 80 | 42–52 | 7 |
| Third | 39–57 | 63 | 53–69 | 15 |
| Longest | 57–812 | 47 | 69–142 | 18 |

Selecting these solutions would underrepresent long algebra questions. Preserve the original responses and thresholds. No test or practice items enter this analysis.

### 2026-12-29 Paired equation instruction

Test whether asking for concise equations with units before a separate final box improves coverage. Change only the user instruction. Use the same ordered training questions, direct mode, seeds, release revision, Reno batch resources and 2,048-token limit. The new instruction replaces the old algebra suffix and also applies to GSM8K. It applies only during sampling.

Use [sample_equations](../../experiments/post_training/capabilities172/release_practice.py) in place of `sample_teacher` in the same pinned workspace. Collect into a separate private destination. The launch preview verified 768 distinct new request hashes with no overlap with the original set. Lint, type checks and 20 focused tests passed. The updated offline command reproduced the original audit byte for byte.

Verify the new receipt independently against the equation requests. Run the same checks with `uv run --no-sync python -m experiments.post_training.capabilities172.release_direct "$practice" --source equations`. Report paired gains and losses in usable examples, changes in generation and quartile coverage. Require at least 384 algebra and 192 GSM8K solutions from this arm alone before considering a fit. Preserve both first replies for each pair.

### 2026-12-29 The equation prompt improved coverage but missed both thresholds

The equation sampling coordinator completed all 768 first replies under the [frozen instruction](https://github.com/marin-community/marin-logbooks/blob/bc5f0a5113d9a29334bfbbdc9b875b4f7de357c5/experiments/post_training/capabilities172/release_practice.py). The serving worker stopped during cleanup. Both groups reconciled with native generation counters. The instruction reduced generation by 40.2%, from 330,634 to 197,682 tokens. These counts measure training data collection only.

| Group | Usable direct → equations | Gained | Lost | Generated direct → equations | Minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algebra | 279 → 348 | 151 | 82 | 279,313 → 158,124 | 384 |
| GSM8K | 48 → 162 | 125 | 11 | 51,321 → 39,558 | 192 |

Do not train on this batch. The equation arm missed the minimum by 36 algebra and 30 GSM8K examples. Usable counts from shortest to longest question quartile were 97, 95, 85 and 71 of 128 for algebra and 45, 44, 38 and 35 of 64 for GSM8K. Selection still favors short questions.

| First rejection reason | Algebra | GSM8K |
| --- | ---: | ---: |
| Cutoff | 10 | 1 |
| Unexpected reasoning marker | 83 | 20 |
| Answer format | 29 | 54 |
| Incorrect box value | 42 | 19 |

The audit checks format before correctness. More replies reached the correctness check, so counts of wrong box values alone cannot establish how the prompt changed accuracy. Even recovering all 20 GSM8K marker rejections would leave the batch ten short.

### 2026-12-29 Greedy sampling with reasoning markers discouraged

Test the combined effect of greedy decoding and discouraging reasoning markers during direct solution collection. Use the same equation instruction, 768 ordered training questions, seeds, release revision, 2,048-token cap, concurrency and Reno batch configuration. Set temperature to zero and apply logit bias −100 to token IDs 128002 and 128003. Preserve the original evaluation settings on all practice and release runs. This comparison cannot isolate the effects of the two sampling changes.

Use [sample_greedy](../../experiments/post_training/capabilities172/release_practice.py) in the pinned workspace with a new private destination. The preview confirmed that the 768 request hashes are distinct from the 1,536 prior hashes. Lint and type checks passed. All 22 focused tests passed. The paired command reproduced the original equation comparison. Require a fresh verification receipt, apply the same filters and require 384 usable algebra and 192 usable GSM8K examples from this single arm. Keep all claims and replies private.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.release_direct \
    "$practice" --source greedy --compare equations
```

### 2026-12-29 Greedy direct sampling passed both coverage thresholds

The Reno coordinator completed all 768 requests under the [archived settings](https://github.com/marin-community/marin-logbooks/blob/a15449c6021aa4345ab9eea941481f3f31f542ef/logbooks/172-snowball-capabilities/release.md#2026-12-29-greedy-sampling-with-reasoning-markers-discouraged). Both counter intervals matched the first replies and native generation counts. The serving worker stopped during cleanup. Both groups cleared 75% on this arm alone.

| Training group | Usable equations → greedy | Gained | Lost | Generated equations → greedy |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 348 → 418 | 113 | 43 | 158,124 → 184,236 |
| GSM8K | 162 → 216 | 73 | 19 | 39,558 → 31,064 |

Greedy sampling removed all reasoning markers and increased collection cost from 197,682 to 215,300 generated tokens. Cutoffs rose from 11 to 43, accounting for 88,064 tokens in the greedy arm. A 12-token sequence occurred at least five times within 42 of those 43 replies, versus 4 of 11 in the previous arm. This diagnostic counts overlapping sequences. It cannot distinguish every valid repeated expression from a loop.

| Group | Usable by length quartile, shortest first | Cutoffs | Format | Wrong value | Short prefix |
| --- | --- | ---: | ---: | ---: | ---: |
| Algebra | 111, 115, 101, 91 of 128 each | 42 | 25 | 25 | 2 |
| GSM8K | 56, 52, 53, 55 of 64 each | 1 | 27 | 12 | 0 |

### 2026-12-29 Freeze a single checkpoint trained on direct solutions

The [distillation recipe](../../experiments/post_training/capabilities172/release_distill.py) tests whether native direct solutions can teach concise reasoning while preserving the release answer format. Use the original questions without the collection instruction or decoding changes. Move algebra work into the reasoning span and retain the final box. Keep GSM8K in direct mode with the original reply. Retain the 128 general practice and 128 code examples from the worked run. Both prompt modes and the original shuffled order are preserved for retained questions.

The first render included eight algebra replies flagged by the repetition diagnostic. Before training, exclude replies with any 12-token span repeated at least five times in the derivation or final answer. This extra selection rule leaves the coverage results above unchanged. Draw without replacement by cycling over the four original question length quartiles, skipping depleted bins. The final file has 99, 98, 98 and 89 algebra examples by quartile and 48 per quartile for GSM8K. Confirmed 832 unique questions, no held-out template collisions, 224,238 supervised tokens and a maximum rendered length of 1,485. All assistant masks and modes matched the expected text. Lint, type checks, 24 tests and the dry run passed.

Start from the release with 26 updates of 32 unpacked sequences, context 2,048 and peak learning rate 1e-6. The lower peak and shorter schedule aim to limit drift after the worked model lost 48 answers. This tests the complete recipe. A correct final box does not guarantee a sound derivation.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=9f0fd352d4a4390f4ec311b4aeed3eb636f0b0b5abc172414abdc8b5b93d2517
uv run --no-sync python -m "$module" prepare "$practice" "$distill"
echo "$sha  $distill/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha"
```

Use the worked run's Reno batch command with this module and digest, coordinator name `ih172-release28-distill-9f0fd352d4a4`, and input prefix `distill/$sha/`. Upload only the verified file and compare bytes before submission. Require coordinator and trainer success, four completed tasks, all 26 finite losses from one execution and a verified step-25 export. Reuse the 256 original release replies on the identical practice panel. Keep release decoding unchanged and compare paired outcomes before any benchmark evaluation.

### 2026-12-29 Distilled checkpoint and matched practice evaluation

The distillation coordinator and all four trainer tasks succeeded in Reno without failures or preemptions. Finelog recorded 26 finite losses in one execution, from 0.294787 at step 0 to 0.147463 at step 25. All four processes reported finishing the export before the connection warnings during shutdown. The step-25 architecture and tensor names matched the release. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `3c5d389680a857d5c9e8f80e4670f41ee95c22032c8b4728587e0bf3fb75270e`.

Run only the distilled checkpoint as `ih172-release28-practice-distill-e433717881` in the Reno batch queue. Reuse the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and the original 256 release replies. The saved release files matched their receipt. The launch preview verified the pinned workspace, release tokenizer revision, generation configuration and 256 distinct requests. Keep the collection-only greedy settings out of evaluation. Use the step-25 replies as the second directory in the paired report. Compare against 244 correct answers, 122,102 generated tokens and 92,114 reasoning tokens. Meeting both threefold targets on this panel requires at most 40,700 generated and 30,704 reasoning tokens. The panel screens candidates for further study. Only the full 23-task comparison can establish the blog rank.

### 2026-12-29 Distillation lost seven correct answers and reduced generation 1.45×

Keep this checkpoint out of the release suite. The practice coordinator succeeded and verified both groups before the inference worker stopped. Iris marked the worker killed. All 256 first responses matched their claims and model identities. Request hashes and prompt lengths matched across arms, and both counter windows reconciled. No response hit the token limit.

| Group | Correct, release → distilled | Gains | Losses | Generated, release → distilled | Reasoning, release → distilled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algebra | 128 → 123 | 0 | 5 | 95,366 → 64,662 | 92,114 → 63,497 |
| GSM8K | 116 → 114 | 4 | 6 | 26,736 → 19,395 | 0 → unknown |
| All | 244 → 237 | 4 | 11 | 122,102 → 84,057 | 92,114 → unknown |

On the 233 joint successes, generation fell from 102,772 to 73,578 tokens (1.40×). Reasoning on the 123 joint algebra successes fell from 78,041 to 56,701 (1.38×). Two algebra replies left reasoning open and lacked a final answer. Four GSM8K responses had a closing marker without an opening marker, including two joint successes. This invalidates the combined reasoning total. Algebra alone exceeds both full-panel token budgets. Even removing the eight longest algebra completions would leave 54,622 generated tokens across the panel.

### 2026-12-29 Pair short math solutions across reasoning modes

The prior training mix assigned a single mode to each math subject. The 256 general examples accounted for 125,543 reasoning tokens when encoded separately, over half the 224,238 supervised tokens. Test whether pairing the same short math solutions across modes and reducing the share of long general examples improves boundary handling and brevity. This experiment changes the mixture and length distribution together. Selection for shorter solutions can favor easier questions even within a question length quartile.

Use the [distillation module](../../experiments/post_training/capabilities172/release_distill.py) with the frozen, digest-checked input from the previous fit. Within each family, group by tokenized question length into four equal bins. In each bin select the shortest complete solutions for 64 algebra and 32 GSM8K questions, plus 16 short general examples from each general bin. Keep the original math questions. Place the same derivation before a separate boxed answer in direct mode and inside reasoning markers in thinking mode. Keep general examples unchanged. Shuffle with the fixed seed in the module.

Checked 384 paired questions, 64 single general examples and no held-out template collisions. Median direct math target lengths were 123.5 tokens for algebra and 84 for GSM8K before the turn terminator. All 832 rows passed exact assistant mask and mode checks. The longest sequence had 944 tokens, with 114,094 supervised tokens across the file. Lint, type checks, 26 focused tests and the graph preview passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=ecc34b13c0c2ee61c5a675dd564df0628abef71a33705d6c1a4d547cbe16ab4a
uv run --no-sync python -m "$module" prepare "$practice" "$modes" --arm modes
echo "$sha  $modes/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm modes
```

Reuse the Reno batch command with name `ih172-release28-modes-ecc34b13c0c2`, input prefix `modes/$sha/` and training arguments `train "$sha" --arm modes --run`. Verify the uploaded bytes. Initialize from the release and retain the 26 updates, 32 unpacked sequences per update, 2,048 context and 1e-6 peak. Require the same coordinator, four trainer tasks, finite loss and step-25 export checks before the frozen practice comparison. Use the saved release replies and the original grading and token accounting rules.

### 2026-12-29 Paired reasoning modes passed export checks

The Reno coordinator and all four trainers succeeded without failures or preemptions. Finelog recorded all 26 finite losses in one execution, from 0.450704 to 0.272681. All four processes finished saving before the connection warnings during shutdown. The step-25 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `a48bd6c1231b14832e39aadb4cfeab09af95ceb1801a79b96daa0b55de3bb03e`.

Use `ih172-release28-practice-modes-e433717881` for the [frozen practice comparison](#2026-12-29-practice-protocol-before-seeing-candidate-grades) in the Reno batch queue. The preview checked the same 256 requests, tokenizer and generation settings. The original release replies matched their receipt. Pass the new replies as the second model directory to the paired report. Check both groups for unclosed and unmatched markers alongside paired accuracy and costs. The practice thresholds remain 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens.

### 2026-12-29 Paired modes solved 242 of 256 practice questions

Keep the paired-mode checkpoint out of the release suite. The practice coordinator verified both counter windows before the inference worker stopped. Iris marked the coordinator successful and the worker killed. The 256 first replies matched their claims, request hashes and model identities. Prompt lengths matched the release, and no reply hit the generation limit.

| Group | Correct, release → paired modes | Gains | Losses | Generated, release → paired modes | Reasoning, release → paired modes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algebra | 128 → 125 | 0 | 3 | 95,366 → 53,169 | 92,114 → 51,995 |
| GSM8K | 116 → 117 | 6 | 5 | 26,736 → 17,569 | 0 → unknown |
| All | 244 → 242 | 6 | 8 | 122,102 → 70,738 | 92,114 → unknown |

Generated tokens fell 1.73× overall and 1.78× on the 236 joint successes (113,963 → 64,183). On the 125 algebra questions both models solved, reasoning fell 1.81× (89,076 → 49,342). One algebra reply left reasoning open and had no usable final answer. Three GSM8K replies had an unmatched closing marker, including one joint success. They invalidate both combined reasoning comparisons. Algebra alone used more than the 30,704 reasoning tokens allowed across the panel.

The eight longest algebra responses accounted for 17,794 tokens. Even subtracting those responses in full would leave 52,944 generated tokens, above the 40,700 budget. Median generated lengths fell from 454 to 231 for algebra and from 193.5 to 121.5 for GSM8K. Further savings must extend beyond a few outliers.

### 2026-12-29 Test a shorter equation instruction for training data

Can a soft target of 80 tokens shorten ordinary calculations while retaining enough screened examples? Use [sample_terse](../../experiments/post_training/capabilities172/release_practice.py) in the pinned release environment with a fresh private destination and Reno batch job `ih172-release28-terse-37d589026f`. Compare with the original greedy collection. Change only the user instruction on the same ordered 512 algebra and 256 GSM8K training questions. Keep direct mode, the 2,048-token limit, seeds, temperature zero, marker biases and concurrency of 16. Keep the original questions and release settings for evaluation. The preview verified that all 768 new requests are distinct from each other and from the 2,304 prior requests.

Require the coordinator receipt, matching first replies and both native counter windows. Use the [direct solution audit](../../experiments/post_training/capabilities172/release_direct.py) to report coverage, rejection reasons and paired changes. Compare generated tokens on the questions with usable solutions in both arms, separately from the cost of collecting every reply. Require at least 384 usable algebra and 192 usable GSM8K examples in the new arm alone and lower token totals on joint usable examples in each family before considering a fit. Check repetition and mode boundaries before drawing any training subset.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.release_direct \
    "$practice" --source terse --compare greedy
```

Lint and type checks passed, along with 28 focused tests. The revised audit reproduced the previous greedy versus equation coverage and rejection counts. For the 305 algebra questions usable in both earlier collections, the equation and greedy arms used 56,774 and 58,188 tokens respectively. The corresponding totals for 143 GSM8K questions were 16,066 and 15,295.

### 2026-12-29 Shorter equations improved coverage and cut training data costs

The Reno coordinator completed all 768 training questions before the inference worker stopped. Both counter windows matched the first replies. The [shorter instruction](https://github.com/marin-community/marin-logbooks/blob/b6d41ffd58e1ed5140cb7b088364886b5eabcc1e/experiments/post_training/capabilities172/release_practice.py) passed the coverage and paired length checks. Collection used 131,020 generated tokens versus 215,300 previously, down 39.1%. The reduction includes fewer cutoffs.

| Group | Usable, greedy → shorter | Gains | Losses | All generated tokens | Usable in both | Generated tokens on jointly usable questions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Algebra | 418 → 447 | 68 | 39 | 184,236 → 110,798 | 379 | 73,663 → 51,431 |
| GSM8K | 216 → 237 | 34 | 13 | 31,064 → 20,222 | 203 | 21,791 → 15,668 |

Among questions usable in both collections, generation fell 30.2% for algebra and 28.1% for GSM8K. Algebra yielded 110, 121, 116 and 100 usable solutions per 128 questions in order of increasing question length. First rejections included 19 cutoffs, four format errors, 27 wrong boxes and 15 short derivations. GSM8K yielded 60, 61, 60 and 56 per 64 questions. All 19 rejections had wrong values. Neither group emitted reasoning markers. Screening for paired modes removed one repetitive algebra solution and four GSM8K replies with insufficient work, leaving 446 and 233 eligible.

### 2026-12-29 Train on shorter equations in both modes

The [training module](../../experiments/post_training/capabilities172/release_distill.py) checks the coverage and joint token gates against the two verified collections. Use only the shorter collection for math targets. Exclude missing derivations and any 12-token span repeated five times in the source or paired work. Apply the prior quartile selection, shuffle and paired format. Select 384 algebra and 192 GSM8K candidates before taking the shortest eligible solutions within each question length quartile for 256 algebra and 128 GSM8K pairs. Keep the same 64 general examples. Only 250 of 384 selected math questions overlap with the earlier fit, so the comparison includes a change in question selection.

Median direct target lengths fell from 123.5 to 90 tokens for algebra and from 84 to 63 for GSM8K. All 832 rows passed the mode and assistant mask checks. No training template overlapped with the held-out practice panel. The file contains 89,662 supervised tokens versus 114,094 previously, with a maximum rendered length of 838. The updated preparation command reproduced the previous paired file byte for byte. Lint, type checks, 29 focused tests and the training preview passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=7598821abca72d06ee862e7178589d0bb8536912331bc7bb6d47751f737cb629
uv run --no-sync python -m "$module" prepare "$practice" "$tersepairs" --arm tersepairs
echo "$sha  $tersepairs/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm tersepairs
```

Verify uploaded bytes under `tersepairs/$sha/`. Use the same Reno batch command with name `ih172-release28-tersepairs-7598821abca7` and arguments `train "$sha" --arm tersepairs --run`. Start from the release with 26 updates of 32 unpacked sequences, 2,048 context and 1e-6 peak learning rate. Require coordinator and four trainer successes, 26 finite losses and the step-25 export checks before comparing with the original 256 release replies. Keep the evaluation prompts and decoding fixed. Training data savings alone cannot establish any release savings.

### 2026-12-29 Shorter equation checkpoint passed export checks

The Reno coordinator and four trainer tasks succeeded without failures or preemptions. Finelog recorded 26 finite losses in one execution, from 0.629080 to 0.296767. All four processes finished saving before the connection warnings during shutdown. The step-25 architecture and tensor names matched the release. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `8ab4a625ffc58e2f23288f1965525b65d9a246949018b02c0bbd2f3ab815c591`.

Run `ih172-release28-practice-tersepairs-e433717881` as a Reno batch job under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The original 256 release replies matched their receipt. The only changes to the collector since the previous screen added two training sampling functions. The preview verified the pinned workspace, tokenizer revision, generation configuration and 256 distinct practice requests. Keep the 80-token instruction out of evaluation. Compare the original release replies with the step-25 replies using the same paired report. Check for at least 244 correct answers and at most 40,700 generated and 30,704 reasoning tokens, with complete token accounting.

### 2026-12-29 Shorter equations increased generation at evaluation

The Reno evaluation completed both groups before the inference worker shut down. All 256 first replies matched the original release prompts by hash and token count. Native generated token counts agreed with the collector. No reply was empty, truncated or left a reasoning span open.

| Practice group | Release correct | Shorter equations correct | Gained / lost | Release generated | Shorter equations generated | Release reasoning | Shorter equations reasoning |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Algebra | 128 | 126 | 0 / 2 | 95,366 | 64,860 | 92,114 | 63,505 |
| GSM8K | 116 | 114 | 4 / 6 | 26,736 | 14,315 | 0 | Unknown |
| Total | 244 | 240 | 4 / 8 | 122,102 | 79,175 | 92,114 | Unknown |

Generation fell 1.54× relative to release. On the 236 questions both solved, generation fell from 109,413 to 69,354 tokens (1.58×). For the 126 joint algebra successes, reasoning fell from 84,497 to 56,986 (1.48×). Algebra alone exceeded the full reasoning budget. Reject this checkpoint for the release suite.

The previous paired fit solved 242 questions with 70,738 generated tokens. Both fits produced 26 algebra replies longer than 512 tokens, but those replies grew from 31,121 to 42,671 tokens. The GSM8K median fell from 121.5 to 93 tokens. Despite thinking being disabled on GSM8K, 54 replies had an unmatched closing marker, up from three. This includes 45 of 110 joint successes. In 41 of the 54 cases a boxed expression immediately followed the marker after whitespace. We retain the full generated counts and leave reasoning totals unknown.

### 2026-12-29 Test distinct derivation boundaries

Both paired fits used the identical derivation in thinking and direct replies to each math question. The next token after that shared text should either close reasoning or continue the direct answer. The shared prefix could explain why markers appear just before a box, though it was also present in the better fit. Test whether distinguishing these contexts reduces marker errors. Wrap only the math reasoning field in ordinary `<work>` and `</work>` lines, leaving the template's reasoning markers intact. Count all emitted tokens under the existing scorer. No changes to inference or prompt text.

The [preparation code](../../experiments/post_training/capabilities172/release_distill.py) requires the exact previous input digest. An independent comparison verified that only 384 math reasoning fields changed. All 384 direct and 64 general rows stayed identical, in the same order. Mask checks passed on 832 rows with 92,080 supervised tokens, up from 89,662. Maximum rendered length stayed at 838. Lint, type checks, 30 focused tests and the training preview passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=26a95aa2bf6dc74c3131b68b7aee80e0abfc5877963c752f073cf00f8f3614b0
uv run --no-sync python -m "$module" prepare "$tersepairs" "$framed" --arm framed
echo "$sha  $framed/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm framed
```

Verify the uploaded bytes under `framed/$sha/`. Use the same Reno batch command with name `ih172-release28-framed-26a95aa2bf6d` and arguments `train "$sha" --arm framed --run`. Fit the original release for 26 updates of 32 unpacked sequences at length 2,048 and peak learning rate 1e-6. Require coordinator and four trainer successes, 26 finite losses and verified step-25 export before practice. Compare unmatched markers with 54 on the same 128 GSM8K prompts. Promotion still requires complete accounting, at least 244 correct of 256, at most 40,700 generated tokens and at most 30,704 reasoning tokens. A format improvement alone cannot qualify a checkpoint.

### 2026-12-29 Framed derivations passed export checks

The Reno coordinator and four trainer tasks succeeded without failures or preemptions. Finelog recorded 26 finite losses in a single execution, from 0.725743 to 0.282769. All four workers finished saving before the connection warnings at shutdown. The step-25 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `7e7922d8b08223a15752b7fa9696a9dbe5b2b9b6b49b0c454853391361b262d9`.

Use `ih172-release28-practice-framed-e433717881` for the Reno batch evaluation under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The original 256 release replies matched their receipt. The preview verified 256 distinct requests and the pinned evaluation code, release tokenizer revision and generation configuration. Keep the prompts and decoding unchanged. Count any framing tokens and compare the unmatched closing marker count with 54 on GSM8K. Apply the same accuracy and token thresholds before considering the full suite.

### 2026-12-29 Framing appeared in six complete pairs and missed the practice thresholds

The practice coordinator succeeded. The inference child served both groups before shutdown. All 256 first replies matched their claims, model identities, request hashes and release prompt lengths. The server recorded one one-token request with a cutoff before the algebra window. Subtracting those starting counters gives 82,320 generated tokens and zero cutoffs, matching the saved token IDs.

| Group | Correct, release → framed | Gained / lost | Generated, release → framed | Reasoning, release → framed |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 124 | 0 / 4 | 95,366 → 65,333 | 92,114 → 64,093 |
| GSM8K | 116 → 115 | 3 / 4 | 26,736 → 16,987 | 0 → unknown |
| All | 244 → 239 | 3 / 8 | 122,102 → 82,320 | 92,114 → unknown |

Only six algebra replies included both framing tags. Four had just the opening tag. Two replies left reasoning open and had no usable final answer. GSM8K unmatched closing markers fell from 54 to 42 relative to the same training data without framing. No GSM8K reply contained the new tags. Low uptake and a single fit limit what this comparison says about the cause of the marker errors.

Generated tokens fell 1.48× relative to release. On 236 joint successes, generation fell from 110,192 to 73,979 (1.49×). Reasoning on 124 joint algebra successes fell from 85,076 to 58,995 (1.44×). The 33 malformed joint GSM8K successes leave combined reasoning unknown even for that subset. Reject this checkpoint for the full suite.

### 2026-12-29 Double the peak learning rate on the original paired data

Return to [paired modes](#2026-12-29-paired-modes-solved-242-of-256-practice-questions), the closest fit to release accuracy so far. Shorter supervised solutions and explicit framing each cost more tokens at evaluation. Test whether a larger update on the original examples strengthens the learned preference for shorter solutions. It may also hurt accuracy or amplify marker errors. Compare with 242 correct, 70,738 generated tokens and three unmatched GSM8K markers, alongside the fixed release comparison.

The [training module](../../experiments/post_training/capabilities172/release_distill.py) requires the original paired digest. Both local and remote files matched byte for byte. All 832 examples passed the assistant mask checks in their original order, with 114,094 supervised tokens and maximum length 944. The graph preview reproduced the original input, document and release model steps with a distinct checkpoint destination. The optimizer settings matched except for the peak. Lint, type checks and 30 focused tests passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=ecc34b13c0c2ee61c5a675dd564df0628abef71a33705d6c1a4d547cbe16ab4a
uv run --no-sync python -m "$module" prepare "$modes" "$modes2x" --arm modes2x
echo "$sha  $modes2x/verified.jsonl" | sha256sum -c -
cmp "$modes/verified.jsonl" "$modes2x/verified.jsonl"
uv run --no-sync python -m "$module" train "$sha" --arm modes2x
```

Reuse the verified `modes/$sha/` input and the Reno batch command with job name `ih172-release28-modes2x-ecc34b13c0c2` and arguments `train "$sha" --arm modes2x --run`. Initialize from the original release and raise the peak from 1e-6 to 2e-6 for the same 26 updates of 32 unpacked sequences at length 2,048. Require coordinator and four trainer successes, 26 finite losses and verified step-25 export before practice. Keep release replies, prompts, generation settings and grading fixed. Require complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens to advance.

### 2026-12-29 The higher learning rate checkpoint passed export checks

The Reno coordinator and four trainer tasks succeeded without failures or preemptions. Finelog recorded 26 finite losses in one execution, from 0.449536 to 0.194629. The original paired fit began at 0.450704 despite identical input bytes. With one run per setting, small differences could reflect run variability.

All four processes finished saving before the shutdown connection warnings. The step-25 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `83240c1ed82c2f99690da6717aaeed1deabdea0bd350d480590dc366922d9ea6`.

Use Reno batch job `ih172-release28-practice-modes2x-e433717881` under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The original release receipt matched all 256 saved replies. The preview verified distinct requests, the pinned evaluation code, release tokenizer revision and generation settings. Compare with the saved release and original paired-mode responses. Keep the same accuracy, token and completeness thresholds.

### 2026-12-29 Doubling the peak shortened algebra and lost six GSM8K answers on net

The practice coordinator verified both counter windows before the inference worker shut down. The 256 first replies matched their claims, request hashes and release prompt lengths. A one-token request before the algebra window accounts for the only cutoff in the server totals. No practice reply hit the limit.

| Group | Correct, release → higher peak | Gained / lost | Generated, release → higher peak | Reasoning, release → higher peak |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 125 | 0 / 3 | 95,366 → 38,588 | 92,114 → 37,430 |
| GSM8K | 116 → 111 | 4 / 9 | 26,736 → 17,881 | 0 → unknown |
| All | 244 → 236 | 4 / 12 | 122,102 → 56,469 | 92,114 → unknown |

Generated tokens fell 2.16× overall and 2.21× on the 232 joint successes (113,839 → 51,405). On the 125 joint algebra successes, reasoning fell 2.46× (89,722 → 36,505). One algebra reply left reasoning open without a final answer. Sixteen GSM8K replies contained an unmatched closing marker, including 14 joint successes. All 16 contained a box. Reject this checkpoint. Algebra alone exceeded the total reasoning budget.

Against the original paired fit, algebra gained three and lost three. Generation fell from 53,169 to 38,588 and the median from 231 to 174 tokens. GSM8K gained four and lost ten. Its median fell from 121.5 to 109, but the eight longest replies grew from 2,975 to 3,852 tokens combined. Total GSM8K generation rose from 17,569 to 17,881. Unmatched markers rose from three to 16. These are single runs with different initial losses.

### 2026-12-29 Separate direct GSM8K work from thinking examples

Test whether distinct derivations for the two modes recover GSM8K accuracy and reduce marker errors while preserving algebra savings. The [training module](../../experiments/post_training/capabilities172/release_distill.py) reconstructs the original paired data and checks its digest before substituting the worked derivations from the corresponding GSM8K training rows. Preserve the model's screened final boxes. The earlier worked fit used prose endings and changed the entire mixture. This comparison changes both style and length within direct GSM8K. It cannot separate their effects.

An independent comparison against the higher peak file verified that all 128 direct GSM8K replies changed, their final boxes stayed fixed, and the other 704 examples remained identical in order. Direct GSM8K target tokens before turn terminators fell from 11,241 to 9,527 and the median from 84 to 68.5. All 832 rows passed assistant mask checks, with 112,380 supervised tokens and maximum rendered length 944. Lint, type checks, 31 focused tests and the training preview passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=106fc8e4cab6ac4e2cc887259224fa8b1bb7db0be814f3e61ec48a9dbc01985e
uv run --no-sync python -m "$module" prepare "$practice" "$gsmwork" --arm gsmwork
echo "$sha  $gsmwork/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm gsmwork
```

Verify the uploaded bytes under `gsmwork/$sha/`. Use the same Reno batch command with name `ih172-release28-gsmwork-106fc8e4cab6` and arguments `train "$sha" --arm gsmwork --run`. Start from the release at peak 2e-6 with 26 updates of 32 unpacked sequences at length 2,048. Require coordinator and four trainer successes, 26 finite losses and verified step-25 export. Compare against the frozen release and higher peak replies with the same prompts and decoding. Report each group's gains, losses and costs, including failures. Require complete token accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens before promotion.

### 2026-12-29 The GSM8K derivation checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Training continued after a lease renewal timeout. Finelog recorded 26 finite losses in one execution, from 0.466164 to 0.211887. All four workers finished saving before the shutdown connection warnings. The step-25 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `4611893116b292a1a378b3e477ca3f5204bb11a68f749f8c746be3ba0abfc388`.

Use the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) with the GSM8K derivation checkpoint in Reno at batch priority. All 256 saved replies for each of the release and higher peak comparisons matched their receipts. The preview verified 256 distinct requests and the pinned evaluation code, tokenizer revision and generation settings. Compare paired accuracy and token counts against both sets of replies. Report unmatched closing markers relative to 16 on the previous GSM8K run and retain the original promotion thresholds.

### 2026-12-29 Reference GSM8K work shortened direct answers but cost four algebra answers on net

The practice coordinator succeeded. The inference worker served both groups before shutdown. The collector verified 256 first replies against their claims and the release prompt lengths. The native counters matched both windows after excluding a one-token request before the panel. No practice reply hit the generation limit.

| Group | Correct, release → reference work | Gained / lost | Generated, release → reference work | Reasoning, release → reference work |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 121 | 0 / 7 | 95,366 → 41,688 | 92,114 → 40,513 |
| GSM8K | 116 → 111 | 5 / 10 | 26,736 → 13,567 | 0 → unknown |
| All | 244 → 232 | 5 / 17 | 122,102 → 55,255 | 92,114 → unknown |

Generation fell 2.21× overall and 2.19× on the 227 joint successes (109,433 → 49,965). Reasoning fell 2.24× on the 121 joint algebra successes (86,103 → 38,365). Two algebra replies left reasoning open with no usable final answer. Twelve GSM8K replies had unmatched closing markers, including ten joint successes. This precludes a combined reasoning claim. Reject the checkpoint for the full suite.

Relative to the higher peak fit on the original paired data, GSM8K gained seven answers and lost seven. Generation fell from 17,881 to 13,567 and unmatched markers fell from 16 to 12. Algebra gained one answer and lost five. Generation rose from 38,588 to 41,688. The longest eight algebra replies in each run accounted for 13,061 and 18,178 tokens respectively. On the 224 items both fits solved, generated tokens rose slightly from 49,319 to 49,543. The aggregate reduction therefore did not carry over to this shared set of successes.

### 2026-12-29 Select shorter reasoning while preserving direct replies

Return to the [higher peak paired fit](#2026-12-29-doubling-the-peak-shortened-algebra-and-lost-six-gsm8k-answers-on-net). Test whether shortening the thinking targets alone reduces algebra costs while preserving the direct answer style. The earlier shorter equation experiment changed which questions were selected and changed both modes together. Here all prompts, direct replies, final boxes and general examples stay fixed. This changes the wording as well as the length of the reasoning targets.

The [training module](../../experiments/post_training/capabilities172/release_distill.py) first reconstructs the original paired file and verifies its digest. It audits the saved terse, equation and initial teacher collections against the training questions and references. Retain the shortest available screened derivation with an identical final box on the same question. Prefer the original on ties, then follow the collection order above. Reject alternatives with a 12-token span repeated five times. A verified answer cannot guarantee the intermediate steps are valid.

The independent file comparison found 176 shorter algebra and 75 shorter GSM8K reasoning fields. The other 581 rows were identical. For the 256 algebra thinking targets, separately encoded reasoning tokens fell from 31,535 to 24,515 and the median from 117 to 85. The 128 GSM8K thinking targets fell from 10,394 to 8,575 and the median from 77 to 62. All 832 rows passed mask checks with 105,255 supervised tokens and maximum rendered length 944. Lint, type checks, 32 focused tests and the training preview passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=c988366c49c9f256524275db4437716c9882f2a70674f5160809cf8d65b0c34d
uv run --no-sync python -m "$module" prepare "$practice" "$shortwork" --arm shortwork
echo "$sha  $shortwork/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm shortwork
```

Verify uploaded bytes under `shortwork/$sha/`. Use the same Reno batch command with name `ih172-release28-shortwork-c988366c49c9` and arguments `train "$sha" --arm shortwork --run`. Start from the release at peak 2e-6 with 26 updates of 32 unpacked sequences at length 2,048. Require coordinator and four trainer successes, 26 finite losses and a verified step-25 export before scoring. Use the original practice prompts, settings and frozen comparison replies. Compare with both release and the higher peak fit. Require complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens to advance.

### 2026-12-29 The shorter reasoning checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 26 finite losses in a single execution, from 0.483793 to 0.240444. All four workers finished saving before the shutdown connection warnings. The step-25 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `c229441727947094ffa4585965a77565663439c4707ba52a6596a9f15dbf302b`.

Evaluate the shorter reasoning checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 higher peak replies matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare algebra reasoning tokens with 37,430 for the higher peak fit and report unmatched GSM8K markers relative to 16. Retain the release accuracy and token thresholds.

### 2026-12-29 Shorter reasoning targets increased total generation

The Reno coordinator succeeded. The inference worker served both groups before shutdown. All 256 first replies matched their claims and the frozen release prompt lengths. Native counters agreed after excluding a one-token request before the panel. No practice reply hit the limit.

| Group | Correct, release → shorter targets | Gained / lost | Generated, release → shorter targets | Reasoning, release → shorter targets |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 122 | 0 / 6 | 95,366 → 41,145 | 92,114 → unknown |
| GSM8K | 116 → 108 | 3 / 11 | 26,736 → 21,734 | 0 → unknown |
| All | 244 → 230 | 3 / 17 | 122,102 → 62,879 | 92,114 → unknown |

Generation fell 1.94× versus release and 1.93× on 227 joint successes (105,275 → 54,550). Reasoning fell 2.09× on 122 joint algebra successes (81,997 → 39,158). Three algebra replies left reasoning open without a usable final answer. A fourth had six closing markers for one opening marker. Ten GSM8K replies had unmatched closing markers, including eight joint successes. These marker errors prevent a complete reasoning count. Reject this checkpoint for the full suite.

Compared with the higher peak fit on the original paired data, each group gained three correct answers and lost six. Total generation rose from 56,469 to 62,879, and from 49,017 to 53,956 on the 224 shared successes. Algebra median generation fell from 174 to 158.5 tokens, but the eight longest replies grew from 13,061 to 16,950 tokens in total. Fourteen replies above 512 tokens used 21,111 tokens, over half of algebra generation. GSM8K median generation rose from 109 to 128 and the total rose from 17,881 to 21,734 despite fewer unmatched markers (16 → 10).

### 2026-12-29 Remove the unpaired general examples

The 64 general examples contributed 23,506 of the 65,435 reasoning tokens in the original paired fit. Test whether removing them reduces long algebra replies and stray closing markers in direct responses. This may hurt performance outside math. The practice panel can screen for failure but cannot establish generalization.

The [training module](../../experiments/post_training/capabilities172/release_distill.py) verifies the original paired file digest and keeps prompts with both modes. All 768 retained rows matched the original bytes in order. The 256 algebra and 128 GSM8K pairs retain 64 and 32 pairs per quartile respectively. Rendering verified both modes and assistant masks, with 90,332 supervised tokens and a maximum sequence length of 944. Start from release at the same 2e-6 peak, with 32 unpacked sequences of length 2,048 per update. One pass now takes 24 updates instead of 26. Batch composition and the learning rate schedule also change, limiting attribution to the removed examples alone.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=945cb0f557f646765a4f3aa23ffa8b497b1d05951c50a0784af2c5d9570e8606
uv run --no-sync python -m "$module" prepare "$modes" "$mathonly" --arm mathonly
echo "$sha  $mathonly/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm mathonly
```

Verify uploaded bytes under `mathonly/$sha/`. Use the same Reno batch command with name `ih172-release28-mathonly-945cb0f557f6` and arguments `train "$sha" --arm mathonly --run`. Require successful coordinator and four trainer tasks, 24 finite losses and a verified step-23 export before scoring. Compare with release and the higher peak fit on the frozen practice panel. Require complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens to advance.

### 2026-12-29 The math-only checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 24 finite losses in a single execution, from 0.563625 to 0.181193. All four workers finished saving before the shutdown connection warnings. The step-23 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `5c7fb0ded181d41342b7115ff9431c8bcb2336889c09e6068aed3daa646dd50f`.

Evaluate the math-only checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 higher peak replies matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare the count and token cost of algebra replies over 512 tokens with the higher peak fit (13 replies using 16,195 tokens). Also compare unmatched GSM8K markers with its 16. Retain the release accuracy and token thresholds.

### 2026-12-29 Math alone shortened the longest algebra replies but missed both thresholds

The coordinator succeeded and the serving worker stopped after both groups completed. All 256 first replies matched the claims, model identities and request hashes. Prompt lengths matched release. Both counter windows reconciled with native generation after excluding a one-token request before the panel. No panel answer hit the limit.

| Group | Correct, release → math only | Gained / lost | Generated, release → math only | Reasoning, release → math only |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 124 | 0 / 4 | 95,366 → 31,626 | 92,114 → unknown |
| GSM8K | 116 → 111 | 5 / 10 | 26,736 → 19,835 | 0 → unknown |
| All | 244 → 235 | 5 / 14 | 122,102 → 51,461 | 92,114 → unknown |

Generation fell 2.37× overall and 2.60× on 230 joint successes (113,538 → 43,744). Three algebra replies had extra closing markers and twelve GSM8K replies had unmatched closing markers. Fourteen of these fifteen replies were joint successes, so neither comparison has complete reasoning counts. One additional algebra reply left reasoning open without a usable final answer. Reject this checkpoint for the release suite.

Compared with the higher peak paired fit, algebra gained two answers and lost three. Its median length rose from 174 to 183.5 tokens while the replies over 512 tokens fell from 13 to 11 and their cost fell from 16,195 to 9,976. GSM8K gained and lost five answers each. Unmatched markers fell from 16 to 12, but generation rose from 17,881 to 19,835. Even omitting all 9,976 tokens of the long algebra replies would leave 41,485 generated tokens, above the budget of 40,700.

### 2026-12-29 Collect solutions in the intended reasoning mode

The paired data used identical derivations before two different endings. Test whether the math-only checkpoint itself produces enough correct, short examples with clean boundaries in the intended mode. Use the [collector](../../experiments/post_training/capabilities172/release_practice.py) on the original 512 algebra and 256 GSM8K training questions. Half of each group appeared in the checkpoint's training data. Report coverage separately for seen and unseen prompts. These are training samples and cannot establish improvement on the practice panel or the blog suite.

Use the verified step-23 math-only export with the same pinned release tokenizer, generation configuration and metered Reno batch setup as practice. Launch `ih172-release28-native-37d589026f` with `sample_native(batch, training_questions(worked_bytes), destination)`. Keep the practice instruction and mode for each family, temperature 1, top-p 1, one first response per question, seed 372000 plus index and a training limit of 2,048 tokens. The preview verified the question digest, 768 distinct requests disjoint from all four prior teacher collections and the model identity. The serving input contains only questions and family labels. Lint and type checks passed along with 35 focused tests.

Require all private claims and replies and reconcile both counter windows. Screen locally for correct final answers under the practice graders, clean mode boundaries, complete turns, no repeated 12-token span occurring five times, and fit within the training context. Within each family and question-length quartile, measure the shortest 48 usable algebra or 24 usable GSM8K replies. Require all eight quotas and a mean of at most 158 generated tokens across the 288 selected examples before using this collection alone. Inspect reasoning costs separately. Retain the frozen evaluation thresholds and exclude all practice and release replies from training.

### 2026-12-29 Native solutions met all eight training quotas

The Reno coordinator verified both counter windows and succeeded. The inference worker stopped after serving the panel. The [audit](../../experiments/post_training/capabilities172/release_native.py) used all 768 private first replies, matching claims and request identities. They cost 134,097 generated tokens on algebra and 32,266 on GSM8K. Eight algebra replies hit the cap. Seven algebra and 34 GSM8K replies had malformed markers, so total reasoning cost is unknown.

| Training family | Usable on seen questions | Usable on unseen questions | Usable by length quartile | Selected | Selected from seen | Selected generated | Selected reasoning |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Algebra | 244/256 | 226/256 | 121, 124, 110, 115 | 192 | 140 | 22,567 | 20,829 |
| GSM8K | 110/128 | 102/128 | 58, 51, 53, 50 | 96 | 68 | 8,364 | 0 |

All eight bins supplied the required number of clean examples. The 288 selected replies averaged 107.4 generated tokens against the 158-token ceiling. The teacher had trained on half of the original questions and 208 of the 288 selected questions. Selecting short answers favored familiar questions and may favor easier ones. These counts measure training yield only.

### 2026-12-29 Continue the math-only checkpoint on its own screened replies

Test whether reinforcing correct short replies in their original mode reduces long generations and malformed boundaries on held-out practice. Use [one shuffled pass](../../experiments/post_training/capabilities172/native_sft.py) from the verified math-only step-23 weights with a fresh optimizer. Use nine updates of 32 unpacked sequences at length 2,048, peak learning rate 1e-6. Preserve the sampled prompts and both reasoning modes. The exported chat template changes the default when the mode is omitted. With the mode explicit, all 288 prompts and full turns produced identical token IDs under the export and release tokenizers. Assistant masks covered 30,931 tokens and the longest sequence had 925 tokens. The template separation check, 39 tests, lint, type checks and graph preview passed.

Use the private native collection, verified math-only manifest and training file. Place the teacher tokenizer files under `$output/tokenizer` and set `$initializer` to the verified checkpoint location from that manifest.

```bash
umask 077
module=experiments.post_training.capabilities172.native_sft
sha=07d5f4b2fee656df3d8bb061d3034a932965ae219f273fe91a58a8f6548ef5f5
uv run --no-sync python -m "$module" prepare "$practice" "$mathonly" "$output"
echo "$sha  $output/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --initializer "$initializer"
```

Verify the uploaded bytes under `selftrain/$sha/`. Use the same Reno batch command with name `ih172-release28-selftrain-07d5f4b2fee6` and arguments `train "$sha" --initializer "$initializer" --run`. Require a successful coordinator, four successful training tasks, nine finite losses and a verified step-8 export. Compare with release and the math-only parent on the frozen practice panel. Report malformed replies and the cost of long algebra replies. Require complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before advancing.

### 2026-12-29 The continuation checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded nine finite losses in a single execution, from 0.298847 to 0.243628. All four workers finished saving before the shutdown connection warnings. The step-8 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `679756d9f431673ee28c09202321a4b6775a597235968ad9a98813f2a0545f62`.

Evaluate the continuation checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 math-only parent replies matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare the count and token cost of algebra replies over 512 tokens with the math-only parent (11 replies using 9,976 tokens). Compare malformed replies with the parent’s three on algebra and twelve on GSM8K. Retain the release accuracy and token thresholds.

### 2026-12-29 The continuation gained three answers but increased generation and marker errors

The coordinator succeeded. The serving worker stopped after both groups completed. All 256 first responses matched their claims, model identities and prompt lengths. The native counters reconciled with both groups after excluding the one-token request before the panel. No reply hit the limit or left reasoning open.

| Group | Correct, release → continuation | Gained / lost | Generated, release → continuation | Reasoning, release → continuation |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 125 | 0 / 3 | 95,366 → 36,279 | 92,114 → unknown |
| GSM8K | 116 → 113 | 5 / 8 | 26,736 → 21,151 | 0 → unknown |
| All | 244 → 238 | 5 / 11 | 122,102 → 57,430 | 92,114 → unknown |

Generation fell 2.13× versus release and 2.05× on the 233 joint successes (105,072 → 51,319). Of 37 malformed replies, 35 were joint successes, preventing a reasoning total for either comparison. Reject this checkpoint for the full suite.

Relative to the math-only parent, algebra gained three and lost two correct answers, and GSM8K gained four and lost two. Generation increased from 51,461 to 57,430 overall and from 43,018 to 48,637 on 231 joint successes. Algebra replies over 512 tokens rose from 11 to 15 and their cost from 9,976 to 15,047 tokens. Malformed algebra replies rose from three to 17 and malformed GSM8K replies from twelve to 20.

In all 17 malformed algebra replies a boxed expression preceded the second closing marker. In 15 the two closing markers were within 12 tokens of each other. All 20 malformed GSM8K replies contained a closing marker without an opening marker and a box after that closing marker. As an exploratory diagnostic, the standalone word “final” occurred in the last 30 tokens before the first closing marker on 109 release algebra replies, two parent replies and 14 continuation replies, ignoring case. These observations suggest testing a distinct transition into the final answer. They cannot establish causality.

### 2026-12-29 Add a final answer cue to the paired math targets

Start again from release and compare directly with the math-only fit. Append one newline and the sentence “Ready to give the final answer.” to the reasoning field only. This gives the closing marker a distinct immediate context while retaining the same underlying derivation in both modes. The added sentence also lengthens the targets. The earlier framing experiment used tags, a different dataset and a lower peak. No practice replies enter training.

The [preparation code](../../experiments/post_training/capabilities172/release_distill.py) reconstructs the paired math rows from the pinned original file. An independent check found 384 reasoning-only extensions and 384 byte-identical direct rows in the same order. All assistant masks and modes passed. Supervised tokens increased from 90,332 to 93,168 and the longest sequence from 944 to 952. The preview, 40 focused tests, lint and type checks passed.

```bash
umask 077
module=experiments.post_training.capabilities172.release_distill
sha=fd1ba1fcd406d15cae0a646c297fd6732610cbdd026a83de3c17e21e4a080441
uv run --no-sync python -m "$module" prepare "$modes" "$finalcue" --arm finalcue
echo "$sha  $finalcue/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm finalcue
```

Verify uploaded bytes under `finalcue/$sha/`. Use the same Reno batch command with name `ih172-release28-finalcue-fd1ba1fcd406` and arguments `train "$sha" --arm finalcue --run`. Keep 24 updates, peak 2e-6, 32 unpacked sequences per batch and length 2,048. Require coordinator and four trainer successes, 24 finite losses and a verified step-23 export. Compare with release and the math-only fit under the frozen practice protocol. Count exact cue adoption before the first closing marker, malformed replies in each mode and algebra replies over 512 tokens. Require complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens before advancing.

### 2026-12-29 The final answer cue checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 24 finite losses in a single execution, from 0.621053 to 0.171455. All four workers finished saving before the shutdown connection warnings. The step-23 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `c869649d2989b42294eb58d426ab11e7c279e2bd855d114296f25acaab419d5b`.

Evaluate the final answer cue checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 math-only replies matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare the count and token cost of algebra replies over 512 tokens with the math-only fit (11 replies using 9,976 tokens). Compare malformed replies with its three on algebra and twelve on GSM8K. Count exact uses of the cue immediately before the first closing marker on algebra. Retain the release accuracy and token thresholds.

### 2026-12-29 The final answer cue left 40 algebra replies open

The coordinator completed both groups before the serving worker shut down. The 256 first replies matched their claims, model identities, request hashes and release prompt lengths. Both generated counts reconciled with native counters after excluding one token before the panel. No panel reply hit the limit.

| Group | Correct, release → cue | Gained / lost | Generated, release → cue | Reasoning, release → cue |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 86 | 0 / 42 | 95,366 → 39,174 | 92,114 → unknown |
| GSM8K | 116 → 111 | 5 / 10 | 26,736 → 17,870 | 0 → 0 |
| All | 244 → 197 | 5 / 52 | 122,102 → 57,044 | 92,114 → unknown |

Generation fell 2.14× overall and 2.06× on the 192 joint successes (84,924 → 41,304). Of 31 malformed algebra replies, 29 were joint successes, preventing complete reasoning counts. All 40 unclosed replies contained a boxed expression inside the open reasoning span. The grader treated them as unanswered. One also had an extra opening marker. Reject this checkpoint for the release suite.

The exact cue immediately preceded the first closing marker in 16 of 128 algebra replies. On algebra the cue fit lost 38 correct answers against the math-only fit and gained none. Replies over 512 tokens increased from 11 to 15 and their cost from 9,976 to 18,056. On GSM8K the cue fit gained and lost six correct answers each. Malformed replies fell from twelve to zero. Across both groups, the 191 questions both fits solved used 34,238 tokens for math only and 41,143 for the cue fit.

### 2026-12-29 Collect short examples from the original release in both modes

Test whether three completed examples can elicit short, correctly delimited solutions from the original release without inserting a fixed ending into training targets. Earlier direct collections disabled thinking for algebra. The previous native collection used the math-only checkpoint, which had already seen half of these training questions. Changes in both the model and context limit causal comparisons with that collection.

Use the [collector](../../experiments/post_training/capabilities172/release_practice.py) with the original release, the pinned metered Reno batch setup and job name `ih172-release28-examples-37d589026f`. Call `sample_examples(batch, training_questions(worked_bytes), destination)` once. Keep one first reply for each of 512 algebra and 256 GSM8K training questions. Use seed 472000 plus index, temperature 1, top-p 1 and a 2,048-token training cap. The last user turn and mode match the single-question format. Only the sampling request includes the three synthetic examples. The evaluation remains unchanged.

The examples had no normalized template overlap with the training or practice questions. All 768 prompts rendered locally with three reasoning spans for algebra and none for GSM8K. Lengths ranged from 237 to 1,044 tokens. The preview checked distinct requests against all five earlier training collections. Lint, type checks and 42 focused tests passed.

Require complete claims and first replies, both native usage windows and matching local and server prompt lengths. Use the [native audit](../../experiments/post_training/capabilities172/release_native.py) with `--collection examples`. The seen and unseen strata indicate membership in the math-only fit only. Require correct final answers, clean boundaries, complete turns and the same repetition and training length checks. Strip the demonstrations from every training row. For a standalone fit require the shortest 48 usable algebra and 24 usable GSM8K solutions per question-length quartile with a combined mean at most 158 generated tokens. Record failures and reasoning cost separately. No evaluation replies enter training.

### 2026-12-29 The release supplied 288 short training solutions

The coordinator succeeded with 768 distinct claims and first replies. Both usage windows reconciled with the native token counters after excluding one warmup token. Every local prompt length matched the server. The reasoning counter for the full algebra collection includes incomplete replies and cannot establish a clean reasoning average.

| Training split | Replies | Generated tokens | Recorded reasoning tokens | Usable by question length quartile | Selected | Selected generated | Selected reasoning |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Algebra | 512 | 259,718 | 254,794 | 124, 124, 121, 106 | 192 | 38,692 | 36,910 |
| GSM8K | 256 | 16,999 | 0 | 55, 50, 42, 42 | 96 | 3,877 | 0 |

Algebra exclusions were 21 cutoffs, one boundary failure, 11 repetitions, two incorrect answers and two overlength turns. GSM8K exclusions were 65 incorrect answers and two boundary failures. Among questions used in the earlier math-only fit, 253 of 256 algebra and 104 of 128 GSM8K replies qualified. Among the remaining questions, 222 of 256 and 85 of 128 qualified. The selection included 137 algebra and 62 GSM8K questions from that earlier fit. These counts describe question overlap. The original release supplied every reply.

The selection passed all eight quotas and averaged 147.8 generated tokens per reply against the limit of 158. Selection favors easy questions within each quartile. Its token cost does not predict the held-out compression ratio.

### 2026-12-29 Fit the original release on its shortest qualifying replies

Test whether native reasoning and answer boundaries improve completion while retaining the short style without demonstrations at inference. Start from the pinned release to avoid carrying forward the math-only fit's boundary errors. Use [native_sft](../../experiments/post_training/capabilities172/native_sft.py) with `prepare PRACTICE MATH_ONLY OUTPUT --collection examples`, then `train-examples DIGEST --run`. The math-only inputs identify prior question overlap. The initializer is the original release.

Use one pass, nine updates, batch size 32 and peak learning rate 2e-6. Use the existing unpacked assistant-only recipe on four preemptible Reno nodes at batch priority. The input SHA-256 is `c4e50163212bd5732f046d1b74657f69361b05ce6271f2a6d15c2e18c22b353f`. The dry run, lint, type checks and 42 tests passed. All 288 distinct training conversations contained one user turn and one assistant turn. The longest rendered example had 1,124 tokens. The supervised spans contained exactly 42,569 tokens in total.

Require coordinator and all four trainers to succeed, nine finite steps and a verified step-8 export. Compare against the release on the unchanged practice panel. Require at least 244 correct of 256, at most 40,700 generated and 30,704 reasoning tokens and complete accounting before advancing. The release decision still requires the full matched 23-task comparison.

### 2026-12-29 The fit on short release replies passed export checks

Reno preempted the first attempt during the native checkpoint save and the next during setup. Iris rescheduled the same job. The coordinator and all four workers succeeded. The final execution recorded nine finite training losses from 0.647385 to 0.481858. Its metrics were separated by execution ID from the first attempt. All four workers finished saving before the shutdown connection warnings.

The step-8 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `76ab182e7f5ddda5211a027b2a948903ff4ffb55c78fda1f64f35927f06da929`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Use job name `ih172-release28-practice-examplefit-e433717881`. The preview verified 256 distinct requests, the pinned evaluation source, the release tokenizer revision and generation settings. The 256 saved release replies and 256 math-only replies matched their receipts. Use the release for the accuracy and token thresholds above. Compare malformed replies and the cost of algebra replies over 512 tokens with the math-only fit as secondary diagnostics. The practice panel contains no demonstrations.

### 2026-12-29 Short release replies lost accuracy on both practice groups

The coordinator succeeded. All 256 saved first replies matched their request and model identities and both usage windows reconciled after warmup. There were no cutoffs, empty answers or unclosed reasoning spans. Five direct replies contained unmatched closing markers, including four that both models answered correctly. This leaves the overall reasoning count unknown.

| Group | Correct, release → fit | Gained / lost | Generated, release → fit | Reasoning, release → fit |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 125 | 0 / 3 | 95,366 → 53,182 | 92,114 → 51,934 |
| GSM8K | 116 → 105 | 2 / 13 | 26,736 → 15,690 | 0 → unknown |
| Total | 244 → 230 | 2 / 16 | 122,102 → 68,872 | 92,114 → unknown |

The fit used 1.77× fewer generated tokens. On the 228 shared successes, generated tokens fell from 107,599 to 61,883. On the 125 shared algebra successes, reasoning tokens fell from 84,385 to 48,176. Algebra alone exceeded the entire reasoning budget of 30,704. Reject this fit for the full suite.

Against the math-only fit, malformed replies fell from three to zero on algebra and from twelve to five on GSM8K. Algebra accuracy rose from 124 to 125 while GSM8K fell from 111 to 105. Algebra replies above 512 tokens increased from 11 to 23 and their cost rose from 9,976 to 29,460 tokens. Selecting short native examples did not prevent long held-out solutions.

### 2026-12-29 Give direct solutions a distinct opening

The earlier final cue removed the stray closing markers on GSM8K but left 40 algebra reasoning spans open. Test whether a cue at the beginning of direct replies separates the two modes without changing the reasoning targets. Start from the original release. Use the same 384 paired questions as the math-only fit. Prefix only the direct replies with `Solution:\n`. This comparison tests the effect of that heading, including its token cost. Use no demonstrations or extra prompt instructions at evaluation.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=08551638171837f03f3cf193df30c881955c134869f0df114ed1a4b3c9669eec
uv run --no-sync python -m "$module" prepare "$modes" "$directstart" --arm directstart
echo "$sha  $directstart/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm directstart
```

Verified the same order, byte-identical thinking rows and exactly the prefix change in every direct row. The 768 rows contain 91,100 supervised tokens. The longest rendered example has 946 tokens. The dry run, lint, type checks and 43 tests passed.

Verify uploaded bytes under `directstart/$sha/`. Use the Reno batch command with name `ih172-release28-directstart-085516381718` and arguments `train "$sha" --arm directstart --run`. Keep 24 updates at peak 2e-6, batch size 32 and unpacked length 2,048. Require coordinator and four worker successes, 24 finite losses from one execution and a verified step-23 export. Under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades), compare heading adoption in each mode, malformed counts and algebra replies above 512 tokens with the math-only fit. Require complete accounting, at least 244 of 256 correct, at most 40,700 generated and 30,704 reasoning tokens before the full matched comparison.

### 2026-12-29 The direct heading checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 24 finite losses in a single execution, from 0.586993 to 0.187200. All four workers finished saving before the shutdown connection warnings. The step-23 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `ff8919b8051ad0bba0d830568f2974e8bcd6c19bc7f049209b707405df500db7`.

Evaluate the direct heading checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 math-only control replies matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare the count and token cost of algebra replies over 512 tokens with the math-only control (11 replies using 9,976 tokens). Compare malformed replies with the control’s three on algebra and twelve on GSM8K. Count replies that begin with the trained heading in each mode, including any use inside the reasoning span. Retain the release accuracy and token thresholds. Use job name `ih172-release28-practice-directstart-e433717881`.

### 2026-12-30 The direct heading left 25 replies open

The practice coordinator completed both groups. The serving worker stopped after the requests finished. All 256 first replies passed identity, prompt length and usage checks. Counts exclude the single warmup token and its cutoff. No panel answer hit the generation cap.

| Group | Correct, release → heading | Gained / lost | Generated, release → heading | Unclosed | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algebra | 128 → 107 | 0 / 21 | 95,366 → 31,603 | 16 | 2 |
| GSM8K | 116 → 108 | 7 / 15 | 26,736 → 16,436 | 9 | 7 |
| Total | 244 → 215 | 7 / 36 | 122,102 → 48,039 | 25 | 9 |

On the 208 joint successes, generation fell from 92,079 to 37,711 tokens. Five of those successes had malformed boundaries. The overall reasoning total is unknown. All 25 open replies lacked a usable final answer, even though 24 contained a boxed expression. Reject the checkpoint for the full suite.

After skipping special tokens and leading whitespace, the heading appeared first in 109 GSM8K replies and one algebra reply. One reply in each group began its reasoning span with the heading. Neither group used the heading immediately after a closing marker. The math-only control used no headings. Relative to that control, malformed counts fell from three to two on algebra and twelve to seven on GSM8K, but open replies rose from one to 25. Algebra replies above 512 tokens fell from eleven to ten while their combined cost rose from 9,976 to 10,143 tokens. The heading did not reliably separate modes.

### 2026-12-30 Train on one mode per question

In the paired data, identical derivations lead to a closing marker in one mode and a final answer in the other. Test whether using each question once reduces boundary errors. This also changes the source mix, number of distinct questions and update count, so a difference cannot be attributed to pairing alone.

Use the four previously verified collections of training replies from the release. Keep each question's shortest qualifying derivation by token count in direct format. The first preparation exposed a currency-formatted answer that the parser could not use as a reference during mode conversion. Restrict GSM8K training boxes to the plain integer format of the references. Keep the original correctness checks. The practice grader is unchanged. This left 180 eligible GSM8K questions. Reduce the planned 192 to 160, the largest count that fits both the equal mode split and full batches with 384 algebra questions.

Within each subject, divide eligible questions into four groups by prompt length. Take the 96 shortest algebra solutions and 40 shortest GSM8K solutions per group. Randomly assign adjacent solutions by length to opposite modes, then shuffle the training set. This favors easier questions within each group. No practice answers enter selection.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=8074099e5e6fede19edccc7244d59477cacfac188c1296030dba295bcac360fc
uv run --no-sync python -m "$module" prepare "$practice" "$singlemode" --arm singlemode
echo "$sha  $singlemode/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm singlemode
```

Verified 544 distinct training questions with no practice template overlap. Each mode contains 192 algebra and 80 GSM8K questions. The longest example has 944 tokens and the supervised spans total 51,664 tokens. Lint, type checks, 44 tests and the dry run passed.

Verify uploaded bytes under `singlemode/$sha/`. Use the Reno batch command with name `ih172-release28-singlemode-8074099e5e6f` and arguments `train "$sha" --arm singlemode --run`. Start from the original release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four worker successes, 17 finite losses in one execution and a verified step-16 export. Compare unclosed and malformed replies by mode and algebra replies above 512 tokens against the math-only control. Keep the frozen practice gate of complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The checkpoint trained on distinct prompts passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 17 finite losses in a single execution, from 0.734364 to 0.290983. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `1cf013b3707a082e67a9b396cf6516059d7e7540858f43044d7e061e6e541f42`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 math-only control replies matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare the count and token cost of algebra replies over 512 tokens with the math-only control (11 replies using 9,976 tokens). Compare malformed replies with the control’s three on algebra and twelve on GSM8K. Compare unclosed reasoning spans with the control’s one on algebra and zero on GSM8K. Retain the release accuracy and token thresholds. Use job name `ih172-release28-practice-singlemode-e433717881`.

### 2026-12-30 Distinct training prompts recovered accuracy but leaked closing markers

The coordinator completed both groups. All 256 saved first replies passed the identity and prompt length checks. The two usage windows matched native generation after excluding the one-token warmup and its cutoff. No panel answer hit the cap or left a reasoning span open.

| Group | Correct, release → distinct prompts | Gained / lost | Generated, release → distinct prompts | Reasoning, release → distinct prompts |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 125 | 0 / 3 | 95,366 → 35,624 | 92,114 → 34,436 |
| GSM8K | 116 → 117 | 3 / 2 | 26,736 → 14,745 | 0 → unknown |
| Total | 244 → 242 | 3 / 5 | 122,102 → 50,369 | 92,114 → unknown |

Generated tokens fell 2.42× overall and 2.30× on the 239 joint successes (101,041 → 43,935). Reasoning fell from 75,394 to 31,790 tokens on the 125 joint algebra successes. All algebra replies had valid markers. Thirty GSM8K replies had one unmatched closing marker, including 24 joint successes. These invalidate the overall reasoning count. The fit missed the accuracy threshold by two answers and exceeded the generation budget by 9,669 tokens. Algebra alone exceeded the reasoning budget. Reject this checkpoint for the full suite.

Compared with math only, accuracy rose from 235 to 242 (12 gains and five losses). Algebra went from three malformed replies and one open span to none. GSM8K went from 12 unmatched closing markers to 30. Algebra replies above 512 tokens fell from eleven to nine but their cost rose from 9,976 to 15,306 tokens. The longest reply used 7,190 tokens and was the only one with a 12-token sequence repeated more than five times. Even omitting that entire reply would leave 43,179 generated tokens.

### 2026-12-30 Repeat the verified box inside reasoning

All 30 stray markers immediately preceded a boxed answer after stripping whitespace. In algebra, the release included a boxed expression inside the reasoning span on 128 of 128 replies, compared with 81 for the distinct prompt fit. The complete final answer text occurred within the reasoning span on 111 release replies, but only one span ended with that exact text. These are exploratory diagnostics on the practice panel.

Test whether both modes can learn to emit a box at the end of the derivation before deciding whether to close reasoning. Append one newline and the existing boxed answer inside each training reasoning span. Keep the final answer outside the span. This tests a simplified transition and charges the extra tokens. It may move the stray marker to after the box. Check marker position, unclosed replies and total generation under the unchanged practice protocol. Compare against the distinct prompt fit and retain the original release as the threshold reference.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=87fa99c946dfaa6673797150be3062151b2683244f764c795956b55c9078bcdb
uv run --no-sync python -m "$module" prepare "$singlemode" "$innerbox" --arm innerbox
echo "$sha  $innerbox/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm innerbox
```

Verified the frozen input digest, identical ordering, 272 byte-identical direct rows and exactly the intended change on 272 thinking rows. The longest example has 944 tokens. Supervised tokens rose from 51,664 to 53,355. The dry run, lint, type checks and 45 tests passed.

Verify uploaded bytes under `innerbox/$sha/`. Use the Reno batch command with name `ih172-release28-innerbox-87fa99c946df` and arguments `train "$sha" --arm innerbox --run`. Start from the release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four worker successes, 17 finite losses in a single execution and a verified step-16 export. Require complete accounting, at least 244 correct of 256, at most 40,700 generated and 30,704 reasoning tokens before the 23-task comparison.

### 2026-12-30 The checkpoint with an extra boxed answer passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 17 finite losses in a single execution, from 0.742595 to 0.274932. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `79e5bffaad086101397c420c48da2c936c0bff7173676b9fa5d827b19ce14e9b`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the distinct prompt control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare unclosed spans and the position of stray closing markers relative to the box. The control had no open spans and 30 stray closing markers, all on GSM8K and immediately before a boxed answer. Compare long algebra replies against the control’s nine replies over 512 tokens using 15,306 tokens. Retain the release accuracy and token thresholds. Use job name `ih172-release28-practice-innerbox-e433717881`.

### 2026-12-30 The extra box moved marker errors into algebra

The practice coordinator completed both groups. All 256 first replies matched the model, claim, request and prompt length checks. Both usage windows reconciled after excluding the warmup token and its cutoff. No reply reached the generation cap or left a reasoning span open.

| Group | Correct, release → extra box | Gained / lost | Generated, release → extra box | Malformed, extra box |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 126 | 0 / 2 | 95,366 → 33,105 | 14 |
| GSM8K | 116 → 116 | 5 / 5 | 26,736 → 13,819 | 9 |
| Total | 244 → 242 | 5 / 7 | 122,102 → 46,924 | 23 |

Generation fell 2.60× overall and 2.53× on the 237 shared successes (106,454 → 42,095). Eighteen shared successes had malformed markers. Reasoning totals are unknown for both groups. The checkpoint missed the practice thresholds by two answers and 6,224 generated tokens. Reject it for the full suite.

Against the distinct prompt control, four answers improved and four regressed. GSM8K replies with a stray closing marker fell from 30 to nine. Six of those nine had boxes both before the marker and immediately after it, two had a box only immediately after it, and one had neither pattern. Algebra went from zero to 14 malformed replies. Thirteen had two opening markers and one had three, all with a single closing marker. All 15 extra openings followed a box somewhere earlier in the reply. Both fits had nine algebra replies above 512 tokens. Their cost fell from 15,306 to 11,994 tokens.

### 2026-12-30 Punctuate the box inside reasoning

On the practice algebra panel, 126 of 128 release reasoning spans ended with a period and 47 ended with a closing brace followed by a period. On the extra box fit those counts were 30 and 17. This exploratory observation suggests testing whether punctuation can distinguish the end of a reasoning span from the end of a direct reply. No practice text enters training.

Append a period after the inner box only. Keep the outer answer and all direct examples unchanged. Use the same distinct prompt source as the extra box fit.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=885975a5d65c370d2e1b515373f94734f08f988f3e42086ff6b412474544db3b
uv run --no-sync python -m "$module" prepare "$singlemode" "$boxperiod" --arm boxperiod
echo "$sha  $boxperiod/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm boxperiod
```

Verified all 272 direct rows byte for byte against the extra box fit and only the intended period change on each of 272 thinking rows. The longest example has 944 tokens. Supervised tokens rose from 53,355 to 53,381. Lint, type checks, 46 tests and the dry run passed.

Verify uploaded bytes under `boxperiod/$sha/`. Use the Reno batch command with name `ih172-release28-boxperiod-885975a5d65c` and arguments `train "$sha" --arm boxperiod --run`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require successful coordinator and four trainers, 17 finite losses in one execution and a verified step-16 export. Compare extra algebra openings, stray GSM8K closings, open spans and algebra replies over 512 tokens against the extra box fit. Keep the practice thresholds of complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The punctuation checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 17 finite losses in a single execution, from 0.761021 to 0.277422. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `c26f988a85a86e5cfcffc70c165fe97fc6164b82952dc2012857d45402e6d2f6`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the extra box control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare replies with extra opening markers on algebra and stray closings on GSM8K against 14 and nine respectively for the control. Check for open spans in both groups. Compare long algebra replies against the control’s nine replies above 512 tokens using 11,994 tokens. Retain the release accuracy and token thresholds. Use job name `ih172-release28-practice-boxperiod-e433717881`.

### 2026-12-30 Punctuation reduced extra openings but missed the practice thresholds

The coordinator completed both groups. All 256 saved first replies matched their claims, request hashes, model identities and release prompt lengths. Both usage windows reconciled after excluding the warmup token and its cutoff. No panel answer reached the generation cap or left reasoning open.

| Group | Correct, release → punctuation | Gained / lost | Generated, release → punctuation | Malformed, punctuation |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 125 | 0 / 3 | 95,366 → 34,576 | 8 |
| GSM8K | 116 → 118 | 6 / 4 | 26,736 → 12,448 | 9 |
| Total | 244 → 243 | 6 / 7 | 122,102 → 47,024 | 17 |

Generated tokens fell 2.60× overall and 2.63× on the 237 shared successes (116,035 → 44,093). Fifteen shared successes contained malformed markers. Neither group has a reliable reasoning total. Reject this checkpoint for the full suite. It missed the practice thresholds by one answer and 6,324 generated tokens.

Compared with the extra box control, the punctuation fit gained six answers and lost five. Algebra replies with extra opening markers fell from fourteen to eight. GSM8K stayed at nine stray closings. All nine immediately preceded a boxed answer and six also followed an earlier box. Algebra used 1,471 more tokens and GSM8K used 1,371 fewer. Both fits had nine algebra replies above 512 tokens. Their cost rose from 11,994 to 13,945 tokens. The longest used 5,152 tokens, so eliminating even that entire reply would leave 41,872 tokens.

### 2026-12-30 Place the inner answer in a sentence

All eight extra algebra openings in the punctuation fit followed a newline and occurred after an earlier boxed expression. None occurred in the nine longest algebra replies. The extra box control also produced all 15 extra openings after a newline. These observations on a reused practice panel motivate a separate check of boundary errors and long replies.

Replace the newline immediately before the inner box with a space, the words “The answer is” and a space. Keep the period after the inner box and preserve the outer answer. Test whether a different transition from work to answer in the two modes reduces marker errors. This changes both wording and whitespace. Keep prompts and decoding unchanged and charge all extra tokens.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=0ba823a03bfe1a5cfdb09902e736c8ab2f04e11b9059d9efb795e779c6fd21c0
uv run --no-sync python -m "$module" prepare "$singlemode" "$inlinebox" --arm inlinebox
echo "$sha  $inlinebox/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm inlinebox
```

Verified original order, 272 unchanged direct rows and only the intended transition change on each of the 272 thinking rows against the punctuation fit. The longest example has 944 tokens. Supervised tokens rose from 53,381 to 54,114. Lint, type checks, 47 tests and the dry run passed.

Verify uploaded bytes under `inlinebox/$sha/`. Use the Reno batch command with name `ih172-release28-inlinebox-0ba823a03bfe` and arguments `train "$sha" --arm inlinebox --run`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require successful coordinator and four trainers, 17 finite losses from one execution and a verified step-16 export. Compare extra openings after newlines, stray closings, unclosed spans and the cost of algebra replies over 512 tokens against the punctuation fit. Require complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The inline answer checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 17 finite losses in a single execution, from 0.741419 to 0.280608. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `4632d87a37efebf664c0e0df594bea18b5a8622011549c3b6903e17878d35e04`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the punctuation control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. Compare replies with extra opening markers after newlines on algebra and stray closings on GSM8K against eight and nine respectively for the control. Check for open spans in both groups. Compare long algebra replies against the control’s nine replies above 512 tokens using 13,945 tokens. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-inlinebox-e433717881`.

### 2026-12-30 The inline answer eliminated extra openings and increased generation

The coordinator verified both groups before the inference worker stopped. All 256 first replies matched their claims, model identities, request hashes and release prompt lengths. The two usage windows reconciled after excluding one warmup token and its cutoff. No panel reply reached the generation cap. One algebra reply left reasoning open and had no final answer.

| Group | Correct, release → inline | Gained / lost | Generated, release → inline | Malformed, inline |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 126 | 0 / 2 | 95,366 → 38,814 | 0 |
| GSM8K | 116 → 117 | 5 / 4 | 26,736 → 15,971 | 22 |
| Total | 244 → 243 | 5 / 6 | 122,102 → 54,785 | 22 |

Generated tokens fell 2.23× overall and 2.32× on the 238 shared successes (116,826 → 50,386). Sixteen shared successes contained malformed markers. Algebra alone used 37,647 reasoning tokens. Stray closing markers on GSM8K prevent a reliable combined reasoning count. Reject this checkpoint for the full suite. It fell one answer short, exceeded the generated budget by 14,085 tokens and exceeded the reasoning budget by at least 6,943.

Against the punctuation fit, seven answers improved and seven regressed. Extra algebra openings fell from eight to zero, but GSM8K replies with stray closings rose from nine to 22. Of those 22, thirteen had a box before the marker and another immediately after, eight had a box only immediately after and one had neither pattern. The nine algebra replies above 512 tokens cost 18,069 tokens, up from 13,945. Even the remaining 119 algebra replies plus GSM8K used 36,716 tokens, leaving just 3,984 for those nine replies.

### 2026-12-30 Assign the training mode by subject

Changing the transition into a boxed answer moved marker errors between modes. Test a different explanation. Mixing the two response formats within each subject may make the boundary harder to learn. Use the [distinct prompt fit](#2026-12-30-train-on-one-mode-per-question) as the control and use the same 544 solutions without adding answer cues. Train all 384 algebra replies with thinking enabled and all 160 GSM8K replies in direct mode. This also increases the share of thinking examples from half to 71%. It risks learning the subject as a shortcut for the requested mode. The reused practice panel cannot establish transfer to other tasks.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=2fec4519da6bd0f2e35c35a56f6fef403aa7365aa6ee7c6d027a6f8fb1c99120
uv run --no-sync python -m "$module" prepare "$practice" "$subjectmode" --arm subjectmode
echo "$sha  $subjectmode/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm subjectmode
```

Verified all 544 questions, derivations and final answers in the same order as the control. Exactly 272 examples changed mode. The longest example has 944 tokens and the supervised spans total 51,850 tokens. Lint, type checks, 47 tests and the dry run passed.

Verify uploaded bytes under `subjectmode/$sha/`. Use the Reno batch command with name `ih172-release28-subjectmode-2fec4519da6b` and arguments `train "$sha" --arm subjectmode --run`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require a successful coordinator and four trainers, 17 finite losses from one execution and a verified step-16 export. Compare the control’s 30 stray GSM8K closings, zero extra algebra openings, zero open spans and nine algebra replies over 512 tokens costing 15,306 tokens. Require complete accounting, at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The checkpoint trained by subject passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 17 finite losses in a single execution, from 0.732708 to 0.278415. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `aff610881cff57a270973f4db55d66e7d55e5709e053d95f74de00d5cceebc8b`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the distinct prompt control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced zero extra algebra openings, 30 stray GSM8K closings and zero unclosed spans. Check each count again on this checkpoint. Compare long algebra replies against the control’s nine replies above 512 tokens using 15,306 tokens. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-subjectmode-e433717881`.

### 2026-12-30 Assigning modes by subject cost 13 answers against release

The coordinator verified both groups before the inference worker stopped. All 256 first replies matched the claims, request hashes, model identities and release prompt lengths. Both usage windows reconciled after excluding a one-token warmup and its cutoff. No practice reply hit the limit, lacked an answer or left reasoning open.

| Group | Correct, release → by subject | Gained / lost | Generated, release → by subject | Reasoning, release → by subject |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 117 | 0 / 11 | 95,366 → 31,390 | 92,114 → 30,207 |
| GSM8K | 116 → 114 | 5 / 7 | 26,736 → 14,352 | 0 → unknown |
| Total | 244 → 231 | 5 / 18 | 122,102 → 45,742 | 92,114 → unknown |

Algebra reasoning fell 3.05× overall and 2.95× on the 117 shared algebra successes (74,331 → 25,170). All 128 algebra replies had exactly one opening and one closing marker. GSM8K had 38 unmatched closing markers across 37 replies, including 31 shared successes. This leaves the combined reasoning count unknown. Generation fell 2.67× overall and 2.64× on the 226 shared successes (98,674 → 37,335). Reject this checkpoint for the full suite. It missed the practice thresholds by 13 answers and 5,042 generated tokens.

Against the distinct prompt control, the fit gained four answers and lost fifteen. Algebra replies over 512 tokens rose from nine to eleven while their cost fell from 15,306 to 11,781 tokens. GSM8K replies with stray closings rose from 30 to 37. Fourteen questions had the error in both fits, 16 only in the control and 23 only in the new fit. Comparing these two runs cannot separate the effect of subject assignment from the change in mode balance.

### 2026-12-30 Train all 544 solutions in direct mode

Test whether short direct derivations transfer to thinking requests without teaching the model to emit closing markers before boxed answers. Use the same [distinct prompts](#2026-12-30-train-on-one-mode-per-question), derivations, final boxes and shuffle. Change the remaining 272 thinking examples to direct mode. This removes all reasoning delimiters from the supervised replies. The model may revert to long algebra reasoning or fail to close a span. Keep the original evaluation requests with thinking enabled for algebra and disabled for GSM8K. Count all generated tokens in both modes.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=e63e285fbfa25cad82250020d93d45a7d06d6e97859fe3dc9f563d728ecb53df
uv run --no-sync python -m "$module" prepare "$practice" "$directonly" --arm directonly
echo "$sha  $directonly/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm directonly
```

Verified the 544 math solutions in order against both prior training files after joining work and final answer with a newline. The 160 direct GSM8K examples match the by-subject fit exactly. The longest rendered example has 944 tokens. The assistant masks cover 51,203 tokens. Lint, type checks, 47 tests and training preview passed.

Verify the uploaded bytes under `directonly/$sha/` before running `train "$sha" --arm directonly --run` as `ih172-release28-directonly-e63e285fbfa2` in the Reno batch queue. Start from the original release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses from one execution and a verified step-16 export. Compare GSM8K stray closings, algebra reasoning coverage, unclosed spans and the count and cost of algebra replies over 512 tokens against the distinct prompt control. Retain complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens as prerequisites for the 23-task run.

### 2026-12-30 The direct-only checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded without failures or preemptions. Finelog recorded 17 finite losses in a single execution, from 0.736780 to 0.281348. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `2d86b831d8c92d81b97173cc555726529c2ed38d20191fd91fcd7b63c9d4ecb7`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the distinct prompt control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced zero extra algebra openings, 30 stray GSM8K closings and zero unclosed spans. Check these counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare long algebra replies against the control’s nine replies above 512 tokens using 15,306 tokens. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-directonly-e433717881`.

### 2026-12-30 Direct training left ten algebra replies open

The coordinator verified both groups before the serving worker stopped. All 256 saved first replies matched their claims, request hashes, model identities and release prompt lengths. Both usage windows reconciled after excluding the one-token warmup and its cutoff. No practice reply hit the cap.

| Group | Correct, release → direct training | Gained / lost | Generated, release → direct training | Malformed, direct training |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 116 | 0 / 12 | 95,366 → 62,972 | 13 |
| GSM8K | 116 → 115 | 4 / 5 | 26,736 → 14,020 | 2 |
| Total | 244 → 231 | 4 / 17 | 122,102 → 76,992 | 15 |

Generated tokens fell 1.59× overall and 1.57× on the 227 shared successes (101,989 → 65,007). Fourteen shared successes had malformed markers. Neither group has a reliable reasoning total. All 128 algebra replies began reasoning. Ten left the span open without a final answer. A separate 13 replies had 14 extra openings, all after newlines. Reject this checkpoint for the full suite. It fell 13 answers short and exceeded the generation budget by 36,292 tokens.

Against the distinct prompt control, direct training gained four answers and lost fifteen. GSM8K replies with stray closings fell from 30 to two. Algebra replies over 512 tokens rose from nine to 27 and their cost rose from 15,306 to 38,339 tokens. Removing thinking supervision did little to shorten direct generation (14,745 → 14,020) and increased algebra generation by 27,348 tokens.

### 2026-12-30 Raise the peak on the punctuation data

The punctuation fit came within one answer of release accuracy. Its nine algebra replies over 512 tokens accounted for 13,945 of 47,024 generated tokens. The earlier [paired learning rate comparison](#2026-12-29-doubling-the-peak-shortened-algebra-and-lost-six-gsm8k-answers-on-net) shortened algebra but increased unmatched markers on GSM8K. Test a smaller relative increase on the punctuation data, from 2e-6 to 3e-6. Track both errors and lengths on the same practice questions. The panel has informed repeated choices and cannot establish the release rank.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=885975a5d65c370d2e1b515373f94734f08f988f3e42086ff6b412474544db3b
uv run --no-sync python -m "$module" prepare "$singlemode" "$boxpeak" --arm boxpeak
echo "$sha  $boxpeak/verified.jsonl" | sha256sum -c -
cmp "$boxperiod/verified.jsonl" "$boxpeak/verified.jsonl"
uv run --no-sync python -m "$module" train "$sha" --arm boxpeak
```

All 544 rendered examples matched the punctuation control byte for byte. The longest had 944 tokens and supervision covered 53,381 tokens. The source and staged dataset paths and fingerprints matched. Only the run name and peak learning rate changed in the recipe. Both learning rate comparisons rejected an incorrect input digest. Lint, type checks, 47 tests and the preview passed.

Verify the existing bytes under `boxperiod/$sha/` before using `train "$sha" --arm boxpeak --run` as `ih172-release28-boxpeak-885975a5d65c` in the Reno batch queue. Initialize from release, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses from one execution and a verified step-16 export. Compare the control’s eight extra algebra openings, nine GSM8K stray closings, zero open spans and long algebra cost. Keep the practice thresholds of complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The 3e-6 punctuation checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded. Iris recorded four trainer preemptions before attempt 5 completed the run. Finelog recorded 17 finite losses in a single execution, from 0.761021 to 0.252122. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `bf73766e56a9c949f9ef93824f976358e5c901e616bf46210ac2e8f9683f585b`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the 2e-6 punctuation control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced eight extra algebra openings, nine stray GSM8K closings and zero unclosed spans. Check these counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare long algebra replies against the control’s nine replies above 512 tokens using 13,945 tokens. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-boxpeak-e433717881`.

### 2026-12-30 The higher peak cleared the generation budget and lost accuracy

The 3e-6 checkpoint used 29.6% as many generated tokens as release (3.37× shorter) on the practice panel. It missed the accuracy threshold by 12 answers. Eleven GSM8K replies had unmatched closing markers, so the combined reasoning count is unknown. Reject this checkpoint for the full suite.

Both usage windows passed verification. All 256 first replies matched their claims, request hashes, identities and release prompt lengths. No panel reply hit the cutoff. The one-token warmup is excluded.

| Practice group | Correct, release → 3e-6 | Gains / losses | Generated tokens | Reasoning tokens |
| --- | --- | --- | --- | --- |
| Algebra | 128 → 121 | 0 / 7 | 95,366 → 23,583 | 92,114 → 22,400 |
| GSM8K | 116 → 111 | 5 / 10 | 26,736 → 12,599 | 0 → unknown |
| Total | 244 → 232 | 5 / 17 | 122,102 → 36,182 | 92,114 → unknown |

On the 227 questions both answered correctly, generated tokens fell from 98,751 to 29,978 (3.29×). Seven of those replies had malformed markers. On the 121 shared algebra successes, reasoning tokens fell from 74,728 to 19,297. Across algebra, the eight extra openings at 2e-6 disappeared at 3e-6, but one span remained open with no final answer. GSM8K stray closings rose from nine to eleven. Each preceded a boxed answer and nine followed an earlier box.

Compared with 2e-6, accuracy fell from 243 to 232, with five gains and 16 losses. The nine algebra questions that took over 512 tokens at 2e-6 used 13,945 tokens then and 4,569 at 3e-6. They accounted for 9,376 of the 10,842 tokens saved and two of the 16 losses. The other 119 algebra questions cost 20,631 → 19,014 tokens and had two gains and four losses. GSM8K cost 12,448 → 12,599 tokens and had three gains and ten losses. Only one of those ten losses had a stray closing marker.

### 2026-12-30 Test the midpoint on the same 544 examples

Test whether a peak of 2.5e-6 keeps the savings on the nine longest control replies while retaining more of the shorter answers. Compare both endpoints on the same questions and separately count unclosed spans, extra openings and stray closings. Repeated use of this development panel makes the matched 23-task comparison essential.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=885975a5d65c370d2e1b515373f94734f08f988f3e42086ff6b412474544db3b
uv run --no-sync python -m "$module" prepare "$singlemode" "$boxmid" --arm boxmid
echo "$sha  $boxmid/verified.jsonl" | sha256sum -c -
cmp "$boxperiod/verified.jsonl" "$boxmid/verified.jsonl"
uv run --no-sync python -m "$module" train "$sha" --arm boxmid
```

All 544 rendered examples matched the punctuation control byte for byte. The longest had 944 tokens and supervision covered 53,381 tokens. The source and staged dataset paths and fingerprints matched. Only the run name and peak learning rate changed in the recipe. The midpoint configuration rejected an incorrect input digest. Lint, type checks, 47 tests and the preview passed.

Verify the existing bytes under `boxperiod/$sha/` before using `train "$sha" --arm boxmid --run` as `ih172-release28-boxmid-885975a5d65c` in the Reno batch queue. Start from release with batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. The practice thresholds remain complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens.

### 2026-12-30 The midpoint run failed after writing the inference export

The 2.5e-6 run failed the required coordinator and trainer success checks. Exclude it from release evaluation. The inference export permits a separate practice diagnostic to decide whether this learning rate warrants a clean run.

Iris recorded six preemptions. Attempt 3 completed all 17 training steps in one execution with finite losses from 0.761021 to 0.265471. It saved the native checkpoint at step 16 before an interruption during export. Two partial executions each recorded nine losses. Attempts 6 and 7 each logged a zero from the final hooks on restore. We excluded the partial executions and both placeholders.

On attempt 7, all four workers loaded the same native checkpoint, reported that training was complete and ran only the final hooks. Each worker logged a 79-shard Hugging Face save and completion at the expected destination. On trainer exit, all four then failed while waiting for the asynchronous native checkpoint write. TensorStore reported a Zarr chunk shape mismatch (2,560 versus 80 or 256 versus 8). Treat the rewritten native checkpoint as unverified.

The inference export has 79 nonempty shards totaling 268,315,593,568 bytes. The config and index digests and individual shard sizes match both successful controls. Each safetensors header maps to the indexed keys with contiguous offsets ending at the file boundary. All 502 tensor descriptors match the 3e-6 control. These checks verify layout only. The private diagnostic manifest has SHA-256 `00668f7c899e46b2a76f82d8488f5be81359c10a41ab0c7ee36f1148cb3b4b22`. No successful training receipt was issued.

### 2026-12-30 Practice diagnostic for the midpoint export

Use the [frozen protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) in Reno at batch priority as `ih172-release28-practice-boxmid-e433717881`. The preview verified the pinned evaluator, tokenizer and 256 distinct requests. The saved release, 2e-6 and 3e-6 replies matched their respective receipts. Compare first replies on the same panel, including gains, losses, malformed spans and the cost of the nine algebra questions that exceeded 512 tokens at 2e-6. Keep the practice targets of 244 correct, at most 40,700 generated tokens, at most 30,704 reasoning tokens and complete accounting. Even a passing diagnostic would require a successful training run before promotion.

### 2026-12-30 The midpoint diagnostic missed all three practice requirements

The diagnostic coordinator succeeded and verified both usage windows before the serving worker stopped. All 256 first replies matched their claims, request hashes, model identities and release prompt lengths. Counts exclude the one-token warmup and its cutoff. No panel reply hit the cap, left reasoning open or had an empty final answer.

| Practice group | Correct, release → 2.5e-6 | Gains / losses | Generated tokens | Malformed at 2.5e-6 |
| --- | --- | --- | --- | --- |
| Algebra | 128 → 123 | 0 / 5 | 95,366 → 31,553 | 2 |
| GSM8K | 116 → 116 | 6 / 6 | 26,736 → 12,483 | 16 |
| Total | 244 → 239 | 6 / 11 | 122,102 → 44,036 | 18 |

Generation shortened 2.77× overall. Restricting to the 233 shared successes gives 111,188 → 35,639 tokens (3.12×), excluding questions either model missed. Sixteen shared successes had malformed markers. Neither group has a reliable reasoning total. The midpoint missed by five correct answers and 3,336 generated tokens. Reject a clean rerun at this rate.

Compared with 2e-6, the midpoint gained six answers and lost ten. The nine algebra questions that originally exceeded 512 tokens used 13,945 → 12,560 tokens, with two losses and no gains. The other 119 used 20,631 → 18,993 tokens. GSM8K used 12,448 → 12,483. Compared with 3e-6, the midpoint gained 15 answers and lost eight while generating 7,854 more tokens.

### 2026-12-30 Reserve the box for the final answer

All 128 algebra replies included reasoning. Both extra openings followed a newline. All 16 stray GSM8K closings immediately preceded a box, and 13 also followed an earlier box. That second pattern appeared in six of nine stray closings at 2e-6 and nine of eleven at 3e-6. Test whether changing the inner answer delimiters reduces confusion between the reasoning boundary and the end of a direct reply.

Return to the successful 2e-6 punctuation control. Inside reasoning only, replace the last line `\boxed{value}.` with `\(value\).`. Keep the newline, period, screened answer, final box, order and mode assignment. The direct examples stay unchanged. Compare stray closings with and without an earlier box, extra openings and unclosed spans. Track the same nine long algebra questions separately from the other 119.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=5984ca53c5e5a890de6ee48217dd582e6ac56064db07e18f38b1dd615fa3c97d
uv run --no-sync python -m "$module" prepare "$singlemode" "$mathspan" --arm mathspan
echo "$sha  $mathspan/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm mathspan
```

All 272 direct examples matched the control byte for byte. Each of the remaining 272 examples changed only the inner delimiters. The longest example had 944 tokens. Supervision covered 53,131 tokens, down from 53,381. Lint, type checks, 48 tests and the dry run passed.

Verify uploaded bytes under `mathspan/$sha/`. Use Reno batch job `ih172-release28-mathspan-5984ca53c5e5` with `train "$sha" --arm mathspan --run`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. The practice thresholds remain complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The math delimiter checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded. Iris recorded one trainer preemption before attempt 1 completed the run. Finelog recorded 17 finite losses in a single execution, from 0.798735 to 0.294807. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `7a6f12b47611dd39aa73cb6876e11860fe3bb6a53d589736d4108ba420b0b0ad`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the 2e-6 punctuation control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced eight extra algebra openings, nine stray GSM8K closings and zero unclosed spans. Six stray closings followed an earlier box. Check these counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare the same nine algebra questions that required more than 512 tokens each in the control (13,945 tokens combined) and report the remaining 119 separately. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-mathspan-e433717881`.

### 2026-12-30 Math delimiters increased marker errors at unchanged accuracy

The practice coordinator verified both usage windows and succeeded. All 256 first replies matched their claims, request hashes, model identities and release prompt lengths. The one-token warmup and its cutoff are excluded. No practice reply reached the cap.

| Practice group | Correct, release → math delimiters | Gains / losses | Generated tokens | Malformed with math delimiters |
| --- | --- | --- | --- | --- |
| Algebra | 128 → 125 | 0 / 3 | 95,366 → 36,101 | 15 |
| GSM8K | 116 → 118 | 5 / 3 | 26,736 → 14,198 | 17 |
| Total | 244 → 243 | 5 / 6 | 122,102 → 50,299 | 32 |

Generation shortened 2.43× overall and 2.46× on the 238 shared successes (116,536 → 47,410 tokens). Of these successes, 28 contained malformed markers. Neither group has a reliable reasoning total. Reject this checkpoint for the full suite. It missed by one answer and 9,599 generated tokens.

Compared with the punctuation control, six answers improved and six regressed, split evenly between the two groups. The nine algebra questions that exceeded 512 tokens in the control used 13,945 → 13,485 tokens with no change in correctness. The other 119 used 20,631 → 22,616 tokens. GSM8K used 12,448 → 14,198.

All 128 algebra replies contained reasoning. Extra openings rose from eight to 15, all after newlines. One separate reply left reasoning open and had no final answer. GSM8K stray closings after a box fell from six to four, but those without an earlier box rose from three to 13. Of the 17 stray closings, 16 immediately preceded a box. The change moved errors away from an earlier box while increasing the overall count.

### 2026-12-30 Label the final box in direct replies

In the punctuation control, a newline followed by a box can lead to either a reasoning closure after a period or the end of a direct reply. Test whether labeling the direct final line distinguishes those transitions. Insert `Answer: ` immediately before the final box only in direct training replies. Keep the punctuation control’s thinking targets and the original evaluation prompts. The earlier direct heading trial changed the start of the reply on a different, paired dataset.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=1e35fa87cfa88101fe9dad9a3e861f66f70020b674c2a96c06b760de4c70ae3c
uv run --no-sync python -m "$module" prepare "$singlemode" "$answerline" --arm answerline
echo "$sha  $answerline/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm answerline
```

All 272 thinking examples matched the punctuation control byte for byte. The only change in each of 272 direct examples was the label. The longest example had 946 tokens. Supervision covered 53,925 tokens, up from 53,381. Lint, type checks, 49 tests and the dry run passed.

Verify uploaded bytes under `answerline/$sha/`. Use Reno batch job `ih172-release28-answerline-1e35fa87cfa8` with `train "$sha" --arm answerline --run`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. Check label use, misplaced openings and closings, open spans, and cost on the same nine long algebra questions. The practice thresholds remain complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task comparison.

### 2026-12-30 The direct answer label checkpoint passed export checks

The Reno coordinator and all four trainer tasks succeeded. Iris recorded no preemptions or failures. Finelog recorded 17 finite losses in a single execution, from 0.753237 to 0.277426. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `322626f3cff2f16f0820f5b0fa3a3ad887fff2681d1a3280f50bf9ebf97bbb7c`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the 2e-6 punctuation control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced eight extra algebra openings, nine stray GSM8K closings and zero unclosed spans. Six stray closings followed an earlier box. Count replies with the new label immediately before a box in each group. Check marker counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare the same nine algebra questions that required more than 512 tokens each in the control (13,945 tokens combined) and report the remaining 119 separately. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-answerline-e433717881`.

### 2026-12-30 Labeling direct answers increased marker errors in both groups

The first serving attempt failed to bind a port before any question was claimed. Iris restarted the worker in the same job. The coordinator verified both usage windows and succeeded. All 256 first replies matched their claims, request hashes, model identities and release prompt lengths. After excluding the one-token startup probe, no reply hit the cap or left reasoning open.

| Group | Correct, release → label | Gained / lost | Generated tokens, release → label | Malformed with label |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 124 | 0 / 4 | 95,366 → 40,408 | 15 |
| GSM8K | 116 → 117 | 4 / 3 | 26,736 → 12,997 | 21 |
| Total | 244 → 241 | 4 / 7 | 122,102 → 53,405 | 36 |

Generation shortened 2.29× overall and 2.34× on the 237 shared successes (106,582 → 45,541 tokens). Of those successes, 29 had malformed markers. Reasoning totals are unreliable. Reject this checkpoint for the full suite. It missed by three answers and 12,705 generated tokens.

Against the punctuation control, five answers improved and seven regressed. On the same nine long algebra questions, generation rose from 13,945 to 14,082 tokens with one loss. On the other 119, generation rose from 20,631 to 26,326 with three gains and three losses. All 128 algebra replies contained reasoning. The number with a label before a box rose from one to 38. Replies with extra openings rose from eight to 15, with 18 extra openings after newlines.

On GSM8K, 92 replies used the label before a box, up from zero. Stray closings rose from nine to 21. Fifteen followed an earlier box, up from six. The label also appeared in thinking mode and failed to separate the two formats.

### 2026-12-30 Keep one thinking solution per four questions

Direct-only training produced two stray GSM8K closings but left ten algebra replies open. The balanced punctuation control produced nine stray closings and zero open spans. Test whether retaining one thinking example in four preserves closure while reducing stray markers. Within each subject and question length quartile, retain the control's thinking target in every other pair ordered by solution length. Use the existing direct version for both questions in the intervening pairs.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=82ceac364b191df22bbbcc237af32f951b45a6fd09dd0f7bd6e2a0fc537e386e
uv run --no-sync python -m "$module" prepare "$practice" "$quarterbox" --arm quarterbox
echo "$sha  $quarterbox/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm quarterbox
```

All 544 questions matched the punctuation control in order. The 136 retained thinking targets and 272 original direct targets matched byte for byte. The remaining 136 matched the direct-only control. The longest example had 944 tokens and supervision covered 52,285 tokens. Lint, type checks, 50 tests and the dry run passed.

Verify uploaded bytes under `quarterbox/$sha/`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Use `train "$sha" --arm quarterbox --run` as Reno batch job `ih172-release28-quarterbox-82ceac364b19`. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. Compare reasoning coverage, marker counts, open spans and the same nine long algebra questions against the punctuation control. Require complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task evaluation.

### 2026-12-30 The checkpoint trained with one quarter thinking examples passed export checks

Iris preempted the first trainer group during initialization. The coordinator resumed, and all four replacement workers and the coordinator succeeded. Across both groups, Finelog recorded 17 distinct steps with finite losses in a single execution, from 0.750250 to 0.287129. Both records for step 16 had the same loss. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `7e5e40b3431a5fb37fcfeead0643fc99092d43f3f9416ff2ac6a98ee613f9c30`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the 2e-6 punctuation control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced eight extra algebra openings, nine stray GSM8K closings and zero unclosed spans. Six stray closings followed an earlier box. Check whether reducing the share of thinking examples reduces stray closings while keeping all reasoning spans closed. Direct-only training left ten algebra replies open. Check marker counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare the same nine algebra questions that required more than 512 tokens each in the control (13,945 tokens combined) and report the remaining 119 separately. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-quarterbox-e433717881`.

### 2026-12-30 Fewer thinking examples reduced marker errors and increased token use

The practice coordinator verified both usage windows and succeeded. All 256 first replies matched their claims, request hashes, model identities and release prompt lengths. Counts exclude the one-token startup probe. No practice reply hit the cap.

| Group | Correct, release → 25% thinking | Gained / lost | Generated tokens, release → 25% thinking | Malformed with 25% thinking |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 120 | 0 / 8 | 95,366 → 46,598 | 5 |
| GSM8K | 116 → 115 | 6 / 7 | 26,736 → 13,320 | 7 |
| Total | 244 → 235 | 6 / 15 | 122,102 → 59,918 | 12 |

Generation shortened 2.04× overall and 2.10× on the 229 shared successes (109,324 → 52,126 tokens). Eleven shared successes contained malformed markers. Neither group has a reliable reasoning total. Reject this checkpoint for the full suite. It fell nine answers short and exceeded the generation budget by 19,218 tokens.

Against the balanced punctuation control, six answers improved and 14 regressed. All 128 algebra replies contained reasoning. Extra openings fell from eight to five, all after a newline. Two other algebra replies left reasoning open and supplied no final answer. GSM8K stray closings fell from nine to seven. Three followed an earlier box and all seven immediately preceded a box.

The same nine long algebra questions used 13,945 → 19,995 tokens with one loss. The other 119 used 20,631 → 26,603 tokens with three gains and seven losses. The number of algebra replies over 512 tokens rose from nine to 17. GSM8K used 12,448 → 13,320 tokens.

### 2026-12-30 Exclude reasoning markers from training loss

Changing the mode balance altered both solution length and marker errors. Test whether teaching the short solutions while removing the direct loss on reasoning markers preserves the release model's handling of those markers. The markers remain in context and the model still predicts them at inference. A risk is that the model ends its derivation without closing the span. Count those replies separately and grade them as unanswered.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=8603858a03da1c6eb41aed591d281f7388aab92542ab72983eaf8e09ee55f49b
uv run --no-sync python -m "$module" prepare "$singlemode" "$maskmarkers" --arm maskmarkers
echo "$sha  $maskmarkers/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm maskmarkers
```

The training preprocessor verified that every input token matched the balanced punctuation control on all 544 rows. The per-example template excludes only the opening and closing markers from the loss on 272 thinking rows. All 272 direct loss masks are unchanged. The exported template and evaluation settings stay fixed. Supervised tokens fell from 53,381 to 52,837 and the longest example still had 944 tokens. Lint, type checks, 51 tests and the dry run passed.

Verify uploaded bytes under `maskmarkers/$sha/`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Use `train "$sha" --arm maskmarkers --run` as Reno batch job `ih172-release28-maskmarkers-8603858a03da`. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. Compare reasoning coverage, extra openings, stray closings, open spans and the same nine long algebra questions against the punctuation control. Require complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task evaluation.

### 2026-12-30 The checkpoint trained without marker loss passed export checks

The Reno coordinator and all four trainer tasks succeeded. Iris recorded no preemptions or failures. Finelog recorded 17 finite losses in a single execution, from 0.764296 to 0.277242. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `97ba79743b3c73d46010ce14abec8dfb9f82a2a77d96c6c9c6f32679f782572b`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). The 256 saved release replies and 256 replies from the 2e-6 punctuation control matched their respective receipts. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The control produced eight extra algebra openings, nine stray GSM8K closings and zero unclosed spans. Six stray closings followed an earlier box. Count unanswered replies from unclosed reasoning separately from malformed replies. Check marker counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare the same nine algebra questions that required more than 512 tokens each in the control (13,945 tokens combined) and report the remaining 119 separately. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-maskmarkers-e433717881`.

### 2026-12-30 Removing both marker losses suppressed algebra openings

The coordinator verified both usage windows and succeeded. All 256 first replies matched their claims, request hashes, model identities and release prompt lengths. The counts exclude the one-token warmup and its cutoff. No practice reply reached the cap.

| Group | Correct, release → both markers excluded | Gained / lost | Generated tokens, release → both markers excluded | Malformed with both excluded |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 122 | 0 / 6 | 95,366 → 32,888 | 65 |
| GSM8K | 116 → 117 | 4 / 3 | 26,736 → 13,125 | 1 |
| Total | 244 → 239 | 4 / 9 | 122,102 → 46,013 | 66 |

Generation shortened 2.65× overall and 2.59× on the 235 shared successes (105,704 → 40,786 tokens). Of those shared successes, 65 had malformed markers. Neither group has a reliable reasoning total. Reject this checkpoint for the full suite. It fell five answers short and exceeded the generation budget by 5,313 tokens.

Only 24 of 128 algebra replies opened a reasoning span. Of these, 22 closed it and two left it open with no final answer. Of the remaining 104, 39 emitted neither marker and 65 emitted only a closing marker. All 65 stray closings immediately preceded a box and 63 also followed an earlier box. On GSM8K, stray closings fell from nine in the punctuation control to one.

Against the punctuation control, four answers improved and eight regressed. The same nine long algebra questions used 13,945 → 10,210 tokens with one loss. The other 119 used 20,631 → 22,678 with three gains and five losses. GSM8K used 12,448 → 13,125 with one gain and two losses.

### 2026-12-30 Restore loss on the opening marker

Test whether restoring supervision of the opening marker recovers reasoning coverage on algebra while retaining the reduction in stray GSM8K closings. Keep the closing marker in context and exclude only that position from loss. The model must still generate both markers when thinking is enabled. Track missing openings separately from stray openings, stray closings and unclosed spans.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=4a0bf751894dd7815bcda6e29f63a2d12995fc6285670fe2a8e4465351f659fa
uv run --no-sync python -m "$module" prepare "$singlemode" "$maskclose" --arm maskclose
echo "$sha  $maskclose/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm maskclose
```

All 544 examples matched the balanced punctuation control token for token. The training preprocessor verified that only the closing marker in each of 272 thinking replies changed loss eligibility. The direct loss masks, exported template and evaluation settings stay fixed. Supervision covers 53,109 tokens and the longest example has 944 tokens. Both training templates matched their respective rendered files. Lint, type checks, 52 tests and the dry run passed.

Verify uploaded bytes under `maskclose/$sha/`. Use Reno batch job `ih172-release28-maskclose-4a0bf751894d` with `train "$sha" --arm maskclose --run`. Initialize from release at peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. Compare against release, the punctuation control and the trial excluding both markers. Track the same nine long algebra questions separately. Require complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task evaluation.

### 2026-12-30 The checkpoint trained without closing marker loss passed export checks

The Reno coordinator and all four trainer tasks succeeded. Iris recorded no preemptions or failures. Finelog recorded 17 distinct steps with finite losses in a single execution, from 0.761428 to 0.275906. All four workers finished saving before the shutdown connection warnings. The step-16 export matched the release architecture and tensor names. All 79 indexed shards were nonempty and totaled 268,315,593,568 bytes. The private manifest has SHA-256 `f1be5821afc2fbf18ccdf03c95704fe5ab3539560e62af6dea727ef1aa49841d`.

Evaluate this checkpoint in Reno at batch priority under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). All three sets of 256 saved replies matched their receipts. Compare against release, the 2e-6 punctuation control and the checkpoint that excluded both markers from loss. The latter opened reasoning on only 24 algebra questions and produced one stray closing on GSM8K. The preview verified 256 distinct requests with the pinned evaluation code, tokenizer revision and generation settings. The punctuation control produced eight extra algebra openings, nine stray GSM8K closings and zero unclosed spans. Six stray closings followed an earlier box. Count unanswered replies from unclosed reasoning separately from malformed replies. Check marker counts and whether all 128 algebra responses still include reasoning with thinking enabled. Keep thinking disabled for GSM8K. Compare the same nine algebra questions that required more than 512 tokens each in the control (13,945 tokens combined) and report the remaining 119 separately. Require at least 244 correct replies, at most 40,700 generated tokens and 30,704 reasoning tokens, and no malformed replies before evaluating all 23 tasks. Use job name `ih172-release28-practice-maskclose-e433717881`.

### 2026-12-30 Restoring opening supervision recovered coverage but left seven replies open

The practice coordinator verified both usage windows and succeeded. All 256 first replies matched their claims, request hashes, model identities and release prompt lengths. Counts exclude the one-token startup probe. No practice reply reached the cap.

| Group | Correct, release → closing marker excluded | Gained / lost | Generated tokens, release → closing marker excluded | Malformed with closing marker excluded |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 128 → 119 | 0 / 9 | 95,366 → 39,398 | 4 |
| GSM8K | 116 → 117 | 4 / 3 | 26,736 → 13,095 | 3 |
| Total | 244 → 236 | 4 / 12 | 122,102 → 52,493 | 7 |

Generation shortened 2.33× overall and 2.52× on the 232 shared successes (104,942 → 41,667 tokens). Six shared successes had malformed markers. Neither group has a reliable reasoning total. Reject this checkpoint for the full suite. It missed by eight answers and 11,793 generated tokens.

Restoring opening supervision raised algebra reasoning coverage from 24 to 128. There were 117 single complete spans, four replies with an extra opening after a newline and seven separate unclosed spans. All seven unclosed replies contained a box inside reasoning and had no final answer. They used 788 tokens in total. Relative to excluding both markers, five algebra answers improved and eight regressed. GSM8K correctness was unchanged on every question, but stray closings increased from one to three. All three immediately preceded a box without an earlier box.

Compared with the punctuation control, four answers improved and eleven regressed. Extra algebra openings fell from eight to four and GSM8K stray closings from nine to three. The same nine long algebra questions cost 13,945 → 17,480 tokens with one loss. The other 119 cost 20,631 → 21,918 with three gains and eight losses. GSM8K used 12,448 → 13,095 tokens.

### 2026-12-30 Remove the box from labeled direct answers

The model sometimes ended the reply after a box inside reasoning. Test whether removing boxes from direct training targets separates the end of a direct reply from the transition to a final answer in thinking mode. Use the earlier direct label trial as the paired control. Keep its `Answer: ` prefix, derivations, answer values, full marker supervision and thinking replies. Remove only the outer box from each labeled direct answer. None of the training prompts requested a box. Evaluation prompts and scoring stay fixed.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=8317941f0b32acec75ac4fd89ea79d10e3155ac6ad8f3d7e7d493cf6a8993c78
uv run --no-sync python -m "$module" prepare "$singlemode" "$plainanswer" --arm plainanswer
echo "$sha  $plainanswer/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm plainanswer
```

All 272 thinking examples matched the labeled control byte for byte. The 272 direct examples preserved all text except the outer box command and braces, including nested braces in the answer. Supervision covers 53,144 tokens and the longest example has 943 tokens. Lint, type checks, 53 tests and the dry run passed.

Verify uploaded bytes under `plainanswer/$sha/`. Use Reno batch job `ih172-release28-plainanswer-8317941f0b32` with `train "$sha" --arm plainanswer --run`. Initialize from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export. Compare with release, the punctuation control and the labeled direct answer control. Check label use, boxes in final answers, marker errors, unclosed replies and the same nine long algebra questions. Require complete accounting, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task evaluation.

### 2026-12-30 Unboxed direct answers remain diagnostic after a native save failure

The trainer and coordinator failed after six preemptions. Attempt 3 recorded all 17 finite losses in one execution, from 0.768339 to 0.283595, and saved step 16 before preemption during export. We excluded the other training attempts and the zero values from the final hooks on attempts 4 and 6.

On attempt 6, all four workers loaded that native checkpoint and ran only the final hooks. Each finished the Hugging Face export before failing on trainer exit while waiting for the asynchronous native write. TensorStore expected Zarr chunk sizes of 2,560 or 256 and found 80 or 8, respectively. The rewritten native checkpoint is unverified.

The inference export matched the punctuation and labeled controls on config and index hashes and all 79 shard sizes (268,315,593,568 bytes total). The headers covered the indexed keys with contiguous offsets through each file boundary. All 502 tensor descriptors matched the labeled control. These checks cover layout only. The diagnostic manifest has SHA-256 `285aaafe966b931733e8d47905f90929f5cd9b5b5d7949167c21b2f9ff015b75`. There is no successful training receipt.

Use the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) for one Reno batch diagnostic, `ih172-release28-practice-plainanswer-e433717881`. The preview verified the pinned evaluator, tokenizer and 256 distinct requests. All three controls matched their saved receipts. Apply the comparisons and thresholds above. A passing diagnostic still requires a successful training run before the 23-task evaluation.

Iris preempted the diagnostic coordinator while its inference worker was waiting for batch admission. The restarted coordinator stopped at the existing start marker. The original job ended with zero claims, zero replies and zero usage windows. We preserved the marker and verified all three control receipts again.

Use a separate destination and lock for `ih172-release28-practice-plainanswerb-e433717881`. The replacement preview matched the original model, evaluation bundle, tokenizer, 256 requests and Reno batch settings. Keep the original thresholds and diagnostic restriction.

### 2026-12-31 Interactive scheduling for the practice diagnostic

The second coordinator timed out after the inference worker spent four hours waiting for placement. The worker never started. We verified zero claims, replies and usage windows and preserved the start marker.

Request interactive priority for both the coordinator and inference worker in Reno under `ih172-release28-practice-plainansweri-e433717881`. Use a separate lock and destination. The preview checked the same inference export, evaluator, tokenizer and 256 distinct requests. All three control receipts matched. The scoring rules, thresholds and diagnostic restriction remain unchanged. Future study jobs also request interactive priority.

### 2026-12-31 Unboxed direct answers missed the practice thresholds

Iris recorded interactive priority for both jobs. We verified all 256 first replies against the saved requests and both usage windows. Removing the box from labeled direct targets saved 6,913 generated tokens and cost five correct answers against the labeled control. The entire saving came from algebra. The export remains diagnostic because the native save failed.

| Practice run | Algebra correct / 128 | Algebra tokens | GSM8K correct / 128 | GSM8K tokens | Correct / 256 | Generated tokens | Malformed replies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 128 | 95,366 | 116 | 26,736 | 244 | 122,102 | 0 |
| Punctuation | 125 | 34,576 | 118 | 12,448 | 243 | 47,024 | 17 |
| Labeled box | 124 | 40,408 | 117 | 12,997 | 241 | 53,405 | 36 |
| Unboxed label | 120 | 33,491 | 116 | 13,001 | 236 | 46,492 | 22 |

Against release, six answers improved and fourteen regressed. Generation fell by a factor of 2.63. Six algebra replies had extra openings, including one unclosed reply with no graded answer. Sixteen GSM8K replies had stray closing markers. No reply hit the token limit. These marker errors prevent a reliable reasoning count. The answer label appeared in 42 algebra replies but in none of their graded portions. It appeared in 103 graded GSM8K replies, and 30 still contained boxes.

On the same nine long algebra questions, generated tokens fell from 14,082 with the labeled box to 11,123 with the unboxed label, with one loss and no gains. The other 119 fell from 26,326 to 22,368, with two gains and five losses. GSM8K added four tokens with four gains and five losses. Keep the full evaluation closed.

### 2026-12-31 Boxed direct answers without intermediate steps

The punctuation control missed the generated token ceiling by 6,324 tokens. Holding algebra fixed would leave 6,124 tokens for 128 GSM8K replies, about 48 per reply. Changing the final answer label and box left the direct replies near 100 tokens each. Test whether reserving worked steps for thinking mode reduces direct generation and stray closing markers. This may reduce arithmetic accuracy or cause premature stops on algebra.

Use the punctuation control as the paired comparison. Retain every thinking target and replace each direct reply with its original final box alone. We verified all 544 rows in order, including 272 unchanged thinking examples and 272 direct targets. The longest example has 896 tokens. There are 29,722 supervised tokens, so the relative loss contribution from direct replies also changes.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=7add84aca76f43461d17409866052eaf6509397a62915c6fa8d84f922a75530c
uv run --no-sync python -m "$module" prepare "$singlemode" "$barebox" --arm barebox
echo "$sha  $barebox/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm barebox
```

Verify uploaded bytes under `barebox/$sha/`. Use Reno job `ih172-release28-barebox-7add84aca76f` with interactive priority for the coordinator and all children. Run `train "$sha" --arm barebox --run` from release at peak 2e-6, batch size 32, unpacked length 2,048 for one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export.

Use the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Compare paired grades and generated tokens against release and punctuation, separating the same nine long algebra questions. Check direct replies for boxes and stray markers, and all 128 algebra replies for reasoning coverage and unclosed spans. Require complete accounting, zero malformed replies, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the matched 23-task evaluation.

### 2026-12-31 Practice evaluation for boxed direct answers without intermediate steps

The coordinator and all four training workers succeeded on their first attempt. One execution recorded 17 distinct finite losses from step 0 through 16, starting at 0.788177 and ending at 0.259366. The native checkpoint write completed. The inference export matched the punctuation control on config and index hashes and all 79 shard sizes (268,315,593,568 bytes). The step-16 manifest has SHA-256 `f54fb04e07a794f0ba15d2897e8044ceccc29288305d365f9ea8e1ebd55b18ac`.

Use Reno job `ih172-release28-practice-barebox-e433717881` with interactive priority for both coordinator and inference worker. The preview verified the pinned evaluator, tokenizer, generation settings and all 256 distinct requests. The saved release and punctuation replies matched their receipts. Apply the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and comparisons above to the first replies. Keep the 23-task evaluation closed until the accuracy, length and accounting requirements all pass.

### 2026-12-31 Removing direct steps cost 72 GSM8K answers against punctuation

Both jobs ran at interactive priority. The coordinator verified both usage windows and succeeded. The inference worker stopped after serving the panel. All 256 first replies matched the saved requests and claims. No reply was empty, hit the cutoff or left reasoning open.

| Group | Correct, release → punctuation → final box alone | Generated tokens, same order | Malformed replies, same order |
| --- | ---: | ---: | ---: |
| Algebra | 128 → 125 → 126 | 95,366 → 34,576 → 38,699 | 0 → 8 → 1 |
| GSM8K | 116 → 118 → 46 | 26,736 → 12,448 → 3,397 | 0 → 9 → 1 |
| Total | 244 → 243 → 172 | 122,102 → 47,024 → 42,096 | 0 → 17 → 2 |

Against release, two answers improved and 74 regressed. Generation shortened 2.90× and exceeded the practice ceiling by 1,396 tokens. All algebra replies contained reasoning, one with an extra opening. One direct reply had a stray closing and one contained reasoning despite direct mode. All 256 graded replies contained a box. The two malformed replies prevent a reliable reasoning count. Reject this checkpoint for the full evaluation.

Against punctuation, removing direct steps saved 9,051 GSM8K tokens with 72 losses and no gains. The same nine long algebra questions grew from 13,945 to 14,122 tokens with unchanged grades. The other 119 grew from 20,631 to 24,577 with three gains and two losses. Retain direct work in the next comparison.

### 2026-12-31 A space before the direct answer box

The punctuation control produced eight extra algebra openings, each after a newline and an earlier box. Its nine stray GSM8K closings all immediately preceded a box. Both training modes put a box on a new line after the derivation, but only thinking mode should continue after that box. Test whether using a space at that boundary in direct mode lets the model distinguish the endings while retaining arithmetic work.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=e834c2f0c45828bb86de249bedbc6e037fd31b21a64767eba16041866e99d50e
uv run --no-sync python -m "$module" prepare "$singlemode" "$directspace" --arm directspace
echo "$sha  $directspace/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm directspace
```

Compared all 544 rows in order with the punctuation control. All 272 thinking targets matched. Only the newline immediately before each direct final box changed to a space. The longest example has 943 tokens and supervision covers 53,295 tokens. The dry run, 57 tests, lint and type checks passed.

Verify uploaded bytes under `directspace/$sha/`. Start from release with peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Run `train "$sha" --arm directspace --run` under `ih172-release28-directspace-e834c2f0c458` in Reno with interactive priority throughout. Require successful coordinator and four trainer tasks, 17 finite losses in one execution and a verified step-16 export.

Follow the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Compare paired grades, marker errors and generated tokens against release and punctuation. Track the same nine long algebra questions separately. Count extra openings after newlines and stray closings before boxes. Require complete accounting, all 128 algebra replies with reasoning, no malformed replies, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before evaluating the full suite.

### 2026-12-31 Practice evaluation for a space before the direct answer box

The coordinator and all four training workers succeeded on their first attempt. One execution recorded 17 distinct finite losses from step 0 through 16, starting at 0.766038 and ending at 0.281000. The native checkpoint write completed. The inference export matched the punctuation control on config and index hashes and all 79 shard sizes (268,315,593,568 bytes). The step-16 manifest has SHA-256 `b2b07b6d3253f1f8b50a6c90fff2b5cef05161ece0b58f8b6bcee79151312d95`.

Use Reno job `ih172-release28-practice-directspace-e433717881` with interactive priority for both coordinator and inference worker. The preview verified the pinned evaluator, tokenizer, generation settings and all 256 distinct requests. The saved release and punctuation replies matched their receipts. Apply the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and comparisons above to the first replies. Keep the 23-task evaluation closed until the accuracy, length and accounting requirements all pass.

### 2026-12-31 A space reduced extra openings but cost four GSM8K answers

The coordinator and inference worker both received interactive priority. The coordinator verified both metered windows and completed all 256 requests. Each first reply matched its claim and request. No answer was empty, hit the cutoff or left a reasoning span open.

| Practice group | Correct, release → punctuation → space | Generated tokens, same order | Malformed replies, same order |
| --- | ---: | ---: | ---: |
| Algebra | 128 → 125 → 125 | 95,366 → 34,576 → 35,207 | 0 → 8 → 2 |
| GSM8K | 116 → 118 → 114 | 26,736 → 12,448 → 15,264 | 0 → 9 → 11 |
| Total | 244 → 243 → 239 | 122,102 → 47,024 → 50,471 | 0 → 17 → 13 |

Against release, five answers improved and ten regressed. Generated tokens fell by a factor of 2.42. All 128 algebra replies contained reasoning. Both extra openings followed a newline. All 11 stray GSM8K closings immediately preceded a box. The malformed markers prevent a reliable reasoning total. Reject this checkpoint for the full evaluation.

Against punctuation, the same nine long algebra questions used 13,945 → 12,189 tokens with unchanged grades. The other 119 used 20,631 → 23,018 with two gains and two losses. GSM8K added 2,816 tokens with one gain and five losses. The separator change reduced one kind of marker error while increasing the other.

### 2026-12-31 Three thinking solutions per four questions

Moving from one quarter to one half thinking targets reduced algebra generation from 46,598 to 34,576 and increased correct answers from 120 to 125. Test whether another 136 thinking targets reduce long algebra replies further. Less supervision on direct replies may hurt GSM8K accuracy or increase stray closings. Return to the punctuation control's original newline and peak learning rate.

Within each subject and question length quartile, keep the first pair of each four in the balanced assignment and train the second pair entirely in thinking mode. Hold the selected questions, derivations, answer values and shuffle fixed.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=fc9c14aa0696bf9b6674b7c0cf2b1f76786a62062af0cdbbd4c204a0809dbfc0
uv run --no-sync python -m "$module" prepare "$practice" "$threequarter" --arm threequarter
echo "$sha  $threequarter/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm threequarter
```

All 544 questions matched the punctuation control in order. The 272 original thinking targets and 136 retained direct targets matched exactly. The other 136 preserved the work and answer with the punctuation control's thinking format. Thinking targets cover 288 of 384 algebra and 120 of 160 GSM8K examples. The longest example has 944 tokens and supervision covers 54,496 tokens. The dry run, 58 tests, lint and type checks passed.

Verify uploaded bytes under `threequarter/$sha/`. Use Reno job `ih172-release28-threequarter-fc9c14aa0696` with interactive priority for the coordinator and children. Run `train "$sha" --arm threequarter --run` from release at peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require a successful coordinator and four trainer tasks, 17 finite losses in one execution and a verified step-16 export.

Compare first replies against release, the punctuation control and the quarter-thinking trial on the [frozen practice panel](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Report paired grades, marker errors and token totals, separating the same nine long algebra questions. Require full accounting, all 128 algebra replies with reasoning, zero malformed replies, at least 244 correct, at most 40,700 generated tokens and at most 30,704 reasoning tokens before the 23-task comparison.

### 2026-12-31 Practice evaluation for three thinking solutions per four questions

The coordinator and all four training workers succeeded on their first attempt. One execution recorded 17 distinct finite losses from step 0 through 16, starting at 0.761976 and ending at 0.272163. The native checkpoint write completed. The inference export matched the punctuation control on config and index hashes and all 79 shard sizes (268,315,593,568 bytes). The step-16 manifest has SHA-256 `3cb9e56f167a082df2657dc20f536291a61f4706c9ea8962b74000a1d3b26cab`.

Use Reno job `ih172-release28-practice-threequarter-e433717881` with interactive priority for both coordinator and inference worker. The preview verified the pinned evaluator, tokenizer, generation settings and all 256 distinct requests. The saved release, punctuation and quarter-thinking replies matched their receipts. Apply the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and comparisons above to the first replies. As an additional [mode diagnostic](https://github.com/marin-community/marin-logbooks/blob/accf47f3371bd4750ce446ea5d0d2e021d3e30c1/logbooks/172-snowball-integrity/notebook.md), count algebra replies with exactly one leading nonempty reasoning span and direct replies with no markers. Report these alongside the unchanged official counts. Keep the 23-task evaluation closed until the accuracy, length and accounting requirements all pass.

### 2026-12-31 Balanced training beat both quarter mixes on practice

The 75% thinking checkpoint got 238 of 256 questions right and generated 52,586 tokens (2.32× shorter than release). The coordinator succeeded. All 256 first replies matched the requests, and both family totals matched the server counters.

| Thinking share | Algebra correct | Algebra tokens | GSM8K correct | GSM8K tokens | Total correct | Generated | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release reference | 128 | 95,366 | 116 | 26,736 | 244 | 122,102 | 0 |
| 25% | 120 | 46,598 | 115 | 13,320 | 235 | 59,918 | 12 |
| 50% | 125 | 34,576 | 118 | 12,448 | 243 | 47,024 | 17 |
| 75% | 122 | 38,126 | 116 | 14,460 | 238 | 52,586 | 21 |

The 75% checkpoint gained five answers and lost eleven against release. The 233 joint successes cost 113,780 → 47,764 generated tokens. Against 25% it gained fifteen and lost twelve, with 50,725 → 42,875 tokens on 223 joint successes. Against 50% it gained six and lost eleven, with 43,091 → 47,776 tokens on 232 joint successes. The same nine long algebra questions kept their grades against 50% and used 13,945 → 14,511 tokens. The other 119 used 20,631 → 23,615. All three groups grew, including direct GSM8K.

All 128 algebra replies opened reasoning. Nine contained a total of twelve extra openings, all after newlines. One other reply left reasoning open and yielded an empty final answer. Twelve direct replies contained stray closings, eleven immediately before a box. The strict mode checks passed on 118 algebra and 116 direct replies. No reply hit the token limit. The official reasoning total remains unknown.

Keep the 23-task evaluation closed. The [independent marker study](https://github.com/marin-community/marin-logbooks/blob/5c68a6dd786acc44a6625ce1e817794c5cfd5b60/logbooks/172-snowball-integrity/notebook.md#decision-for-172) cleared boundary errors with serving constraints, but even its shortest guarded run exceeded both budgets. Keep the original sampler and both marker labels.

### 2026-12-31 Give shorter worked solutions more weight

Test whether more exposure to concise derivations shortens work before the first box. Within each subject, question length quartile and response mode of the balanced punctuation control, replace the longest quarter by a second copy of the shortest quarter. Rank by token count in the direct rendering before adding the thinking cue. Preserve the mode at each position, the original shuffle permutation and all optimizer settings. This reduces question diversity and may hurt accuracy on harder problems.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=e74caeb1ea6d32a843488d7229a40b1a710fd5b771708ba3f80d5346a4fffbcd
uv run --no-sync python -m "$module" prepare "$practice" "$shortrepeat" --arm shortrepeat
echo "$sha  $shortrepeat/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm shortrepeat
```

Verified all 16 groups against the punctuation control. Of 408 distinct questions, 272 appear once and 136 twice. The 544 slots retain 272 thinking and 272 direct replies. Supervised tokens fell from 53,381 to 42,683. The longest rendered example has 944 tokens. The training preview, 59 tests, lint and type checks passed.

Verify the uploaded bytes under `shortrepeat/$sha/` before running `train "$sha" --arm shortrepeat --run` from release. Use Reno job `ih172-release28-shortrepeat-e74caeb1ea6d` at interactive priority for coordinator and children. Use peak 2e-6, batch size 32, unpacked length 2,048 and one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export.

Compare first replies to release and the balanced punctuation control under the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Report paired grades, joint costs, both marker checks and generation on the same long nine, remaining algebra and direct GSM8K. Before any 23-task comparison, require 256 complete replies in the intended modes, no malformed markers, at least 244 correct, at most 40,700 generated and at most 30,704 reasoning tokens.

### 2026-12-31 Practice evaluation with repeated short solutions

The coordinator and all four training workers succeeded on their first attempt. One execution recorded 17 distinct finite losses from step 0 through 16, starting at 0.836442 and ending at 0.277730. The native checkpoint write completed. The inference export matched the punctuation control on config and index hashes and all 79 shard sizes (268,315,593,568 bytes). The step-16 manifest has SHA-256 `ddc88bde600598d75a7645c48392f5124a8eab1f3693e2e30f2095f8708364da`.

Use Reno job `ih172-release28-practice-shortrepeat-e433717881` with interactive priority for both coordinator and inference worker. The preview verified the pinned evaluator, tokenizer, generation settings and all 256 distinct requests. The saved release and punctuation replies matched their receipts. Apply the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and comparisons above to the first replies. As an additional [mode diagnostic](https://github.com/marin-community/marin-logbooks/blob/5c68a6dd786acc44a6625ce1e817794c5cfd5b60/logbooks/172-snowball-integrity/notebook.md), count algebra replies with exactly one leading nonempty reasoning span and direct replies with no markers. Report these alongside the unchanged official counts. Keep the 23-task evaluation closed until the accuracy, length and accounting requirements all pass.

### 2026-12-31 Repeating short solutions saved tokens on nine questions but cost five answers overall

The checkpoint scored 238/256 on practice, six below release. It generated 45,885 tokens (2.66× shorter than release), exceeding the practice budget by 5,185. Eleven malformed replies prevent a reliable reasoning total. The coordinator succeeded, all 256 first replies matched the requests and both family totals matched the server counters. Keep the 23-task comparison closed.

| Practice group | Correct, release → punctuation → repeated | Generated tokens, same order | Malformed replies, same order |
| --- | ---: | ---: | ---: |
| Algebra | 128 → 125 → 123 | 95,366 → 34,576 → 32,885 | 0 → 8 → 3 |
| GSM8K | 116 → 118 → 115 | 26,736 → 12,448 → 13,000 | 0 → 9 → 8 |
| Total | 244 → 243 → 238 | 122,102 → 47,024 → 45,885 | 0 → 17 → 11 |

Against release, the checkpoint gained four answers and lost ten. The 234 joint successes used 113,594 → 41,988 generated tokens. Against the punctuation control, it gained four and lost nine. The 234 joint successes in that comparison used 43,291 → 41,576 tokens. All three models solved the same nine long algebra questions. These used 27,110 → 13,945 → 11,849 tokens, saving 2,096 against punctuation, while the other 119 used 20,631 → 21,036 and lost two correct answers on net. Direct GSM8K used 552 more tokens and lost three on net. The reduction came entirely from the long group. Fewer distinct training questions may have contributed to the accuracy loss.

All algebra replies opened reasoning. Three contained an extra opening after a newline. Eight direct replies contained stray closings, seven immediately before a box. The strict mode checks passed for 125 algebra and 120 direct replies. There were no empty answers, unclosed spans or cutoffs.

### 2026-12-31 Give answer transitions more weight on all 544 questions

Return to the balanced punctuation control. The [marker audit](https://github.com/marin-community/marin-logbooks/blob/5c68a6dd786acc44a6625ce1e817794c5cfd5b60/logbooks/172-snowball-integrity/notebook.md#decision-for-172) suggests strengthening the transition into the direct box and out of the inner box. Test whether this reduces stray closings and extra openings without losing accuracy. These errors alone cannot explain the generation gap. Fewer supervised derivation tokens may also weaken the learned short style.

Keep every input token, including the worked solution. Within each subject and question length quartile, order the examples by direct solution length as in the control. In each group of four, keep full assistant loss on the first pair and exclude only the work through the newline before the box on the second pair. Each pair has one thinking and one direct example. Retain all reasoning markers, boxes, punctuation and end-of-turn labels. This changes relative supervision by masking, with no change to the deployed template or sampler.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=d6e2211bfc6d82ae934d7d248f3afd34b0c35b4f4c71c8d8f1d9b6ae5b107880
uv run --no-sync python -m "$module" prepare "$practice" "$boxfocus" --arm boxfocus
echo "$sha  $boxfocus/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm boxfocus
```

All 544 messages and mode assignments matched the control in order. The preprocessor checked the altered loss masks against the original token sequences. The 272 masked examples split evenly across modes in each subject and question length quartile. Supervised tokens fell from 53,381 to 29,255 and the longest example retained 944 tokens. The training preview, 60 tests, lint and type checks passed.

Verify uploaded bytes under `boxfocus/$sha/`. Use Reno job `ih172-release28-boxfocus-d6e2211bfc6d` at interactive priority for the coordinator and children. Run `train "$sha" --arm boxfocus --run` from release at peak 2e-6, batch size 32, unpacked length 2,048 for one pass. Require coordinator and four trainer successes, 17 finite losses in one execution and a verified step-16 export.

Compare first replies to release and balanced punctuation under the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Report paired grades and joint costs, both marker checks, and generation on the fixed nine, remaining algebra and direct GSM8K. Require 256 complete replies in the intended modes, zero malformed markers, at least 244 correct, at most 40,700 generated and at most 30,704 reasoning tokens before the 23-task comparison.

### 2026-12-31 Practice evaluation with extra weight on answer transitions

Iris recorded a coordinator preemption during setup. The first trainer group stopped before recording any training loss. The coordinator and all four replacement training workers succeeded. One execution recorded 17 distinct finite losses from step 0 through 16, starting at 0.783903 and ending at 0.265053. The native checkpoint write completed. The inference export matched the punctuation control on config and index hashes and all 79 shard sizes (268,315,593,568 bytes). The step-16 manifest has SHA-256 `f913fa8a80d5584e1a9eeec702b55edba80fed23b944dd2a74b2658d9f37f2e2`.

Use Reno job `ih172-release28-practice-boxfocus-e433717881` with interactive priority for both coordinator and inference worker. The preview verified the pinned evaluator, tokenizer, generation settings and all 256 distinct requests. The saved release and punctuation replies matched their receipts. Apply the [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and comparisons above to the first replies. As an additional [mode diagnostic](https://github.com/marin-community/marin-logbooks/blob/5c68a6dd786acc44a6625ce1e817794c5cfd5b60/logbooks/172-snowball-integrity/notebook.md), count algebra replies with exactly one leading nonempty reasoning span and direct replies with no markers. Report these alongside the unchanged official counts. Keep the 23-task evaluation closed until the accuracy, length and accounting requirements all pass.

### 2026-12-31 Boxfocus placement timeout

The inference worker reached CUDA graph capture, then Iris preempted it. While the worker waited for placement again, the coordinator reached its four-hour placement deadline. Both jobs ended. The private record contained only the startup receipt, with zero request claims, replies or metered windows. This attempt contributes no grades.

Run one replacement, `ih172-release28-practice-boxfocusq-e433717881`, with a separate lock and output directory. Keep both jobs at interactive priority in Reno. The placement deadline runs from the original wait even after requeueing. Allow twelve hours for placement to cover a second queue wait after preemption. In the isolated evaluation workspace apply this single change to `lib/marin/src/marin/inference/iris.py`.

```diff
-_ENDPOINT_PLACEMENT_TIMEOUT_SECONDS = 4 * 3600.0
+_ENDPOINT_PLACEMENT_TIMEOUT_SECONDS = 12 * 3600.0
```

The preview compared all 3,405 bundled files. Only that file changed, from SHA-256 `372b6710eecaa8b88513e5cfc0845ddd05506d0031b02fa2ee6bc1a6bc3bef9e` to `dc7e8bf78a2d2042e181a6c44b232ac0b665b35589621c95df3cdedb3d972adf`. The checkpoint manifest and both control receipts still match. Keep the same server startup limit, request timeouts, 256 requests, first-reply rule, scoring and thresholds.

### 2026-12-31 Boxfocus practice results

Boxfocus matched release accuracy on the practice panel but spent 19,590 tokens over budget. The replacement coordinator succeeded. All 256 first replies matched their requests, and both metered windows agreed with the saved records. Neither family had empty answers, cutoffs or unclosed reasoning.

| Model | Algebra correct | GSM correct | Total correct | Generated tokens | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 128 | 116 | 244 | 122,102 | 0 |
| Boxperiod | 125 | 118 | 243 | 47,024 | 17 |
| Boxfocus | 125 | 119 | 244 | 60,290 | 5 |

Against release, Boxfocus gained six answers and lost six. It used 2.03× fewer generated tokens. Only 127 of 128 algebra replies had one leading nonempty reasoning span and 124 of 128 GSM replies had no markers. One algebra reply had an extra opening after a newline and four GSM replies had a stray closing before the box. These errors prevent a complete reasoning token count.

| Fixed group | Boxperiod tokens | Boxfocus tokens | Correct gains | Correct losses |
| --- | ---: | ---: | ---: | ---: |
| Nine algebra replies above 512 tokens on Boxperiod | 13,945 | 15,989 | 0 | 0 |
| Other 119 algebra replies | 20,631 | 30,400 | 3 | 3 |
| 128 GSM replies | 12,448 | 13,901 | 3 | 2 |

Masking half the worked derivations reduced marker errors but added 13,266 generated tokens relative to Boxperiod. The other 119 algebra questions accounted for 9,769 of those extra tokens. Even on the 238 questions both models answered correctly, generation rose from 44,099 to 50,993 tokens. Keep full supervision on the worked steps in the next comparison. Boxfocus fails the 40,700 generated token limit and the zero malformed requirement. The 30,704 reasoning token limit remains unverified. Do not advance this checkpoint to the 23-task evaluation.

### 2026-12-31 Replace GSM8K prose with checked calculator steps

Can shorter derivations teach the model to use fewer tokens without dropping the calculations? Removing all direct work cost 72 GSM8K answers against Boxperiod. Reducing supervision on worked steps increased generation. This trial keeps full supervision and changes only the work before the first box on eligible GSM8K training questions. Keep both response modes, all reasoning marker labels, both answer formats, all 384 algebra examples and the original order of all 544 questions.

Start with the frozen Boxperiod training file and the pinned GSM8K training parquet from the worked split. Extract the ordered calculator annotations. Use the entire sequence, one equation per line, only if every equation checks with exact rational arithmetic, the final result matches both the reference and screened answer, and the sequence costs fewer tokens. Otherwise retain the screened work. Arithmetic checks establish the stated equalities. They cannot guarantee that the equations capture every inference in the question.

| GSM8K training mode | Changed / total | Work tokens before | Work tokens after |
| --- | ---: | ---: | ---: |
| Thinking | 74 / 80 | 5,276 | 1,809 |
| Direct | 72 / 80 | 5,205 | 2,024 |

After rendering, supervised tokens fell from 53,381 to 46,835. The longest example still has 944 tokens. The preview, 66 tests, lint and type checks passed. To reproduce, put the Boxperiod verified.jsonl and the original training gsm.parquet in the input directory and create the output directory.

```bash
module=experiments.post_training.capabilities172.release_distill
sha=b607da5644315972f24b6dce581ba791c6844b6b263fbc24c3c28acdeaf2ff21
uv run --no-sync python -m "$module" prepare "$input" "$output" --arm calcsteps
echo "$sha  $output/verified.jsonl" | sha256sum -c -
uv run --no-sync python -m "$module" train "$sha" --arm calcsteps
```

Use Reno job `ih172-release28-calcsteps-b607da564431` with interactive priority on the coordinator and its workers. Keep the Boxperiod initialization, batch size 32, 17 updates, sequence length 2,048 and peak learning rate 2e-6. Verify the native save and export before practice. Compare the first 256 replies with release and Boxperiod using the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Report paired gains and losses, costs on GSM8K, the fixed nine long algebra questions and the other 119, and marker errors by mode. If algebra cost stays fixed at 34,576 tokens, GSM8K must fall from 12,448 to at most 6,124 tokens to meet the total budget. This is a test of transfer from training to generation.

Keep the 23-task comparison closed unless at least 244 replies are correct, generation costs at most 40,700 tokens and reasoning costs at most 30,704. Require both usage windows, complete first replies, no empty, truncated, unclosed or malformed outputs, one leading nonempty reasoning span on each algebra reply and no reasoning markers on GSM8K.

### 2026-12-31 On-policy training for clean termination

The [Nanbeige study, sections 3.2.2 and 3.2.3](https://arxiv.org/html/2607.22083v1#S3.SS2.SSS2) separates general response quality from difficulty-dependent length pressure. Test that separation on Snowball. Begin with a rule-based stopping reward and no explicit length penalty. This tests a narrower intervention than the paper's learned reward model. If the pipeline works, assess whether the behavior transfers across reasoning modes before adding a length cost.

Start from the verified Boxperiod step-16 export (receipt SHA-256 `c26f988a85a86e5cfcffc70c165fe97fc6164b82952dc2012857d45402e6d2f6`). The SkyRL artifact loader inventories the export itself, which contains 79 weight shards. The copied initializer metadata describes only 39 shards and cannot verify this export. Use the pinned Smartie tokenizer. The Calcsteps trial is independent.

Shuffle the 512 algebra questions in the verified worked training data with seed 1721231. Reserve 144 for greedy monitoring before training and after each update. The remaining 368 supply training prompts. All reference answers passed the same anchored math grader as practice. The longest prompt used 840 tokens. No question template overlaps the frozen practice panel. These internal checks can include prior SFT examples and cannot establish generalization.

Use the existing Snowball data-medium layout in Reno with 32 policy H100s and eight rollout H100s. Run one two-update smoke, 128 groups per update, four draws per group at temperature 1 and top-p 1, a 4,096-token training response limit, and a learning rate of 5e-7. The greedy internal monitor inherits the 1,024-token response limit from the earlier practice recipe. Keep the release practice protocol unchanged for any subsequent comparison.

Subtract 0.25 once per rollout with malformed reasoning. A failed rollout with a detected loop or abnormal stop loses another 0.25 in total, even when both occur. Correct rollouts retain their task reward apart from any malformed span penalty. Neither successful length nor excess length carries a charge. These rules cannot detect every semantic repetition. Verify both updates, finite losses, reward components, monitoring coverage, checkpoint and terminal export before promoting the smoke to a practice comparison. Report marker errors and both token counts alongside correctness. Preserve the [practice gates](#2026-12-29-practice-protocol-before-seeing-candidate-grades).

Use the study storage prefix with the existing worked input and Boxperiod export. Both the coordinator route and resolved worker request use interactive priority. The worker timeout is two hours, or at most 80 allocated H100-hours. The expected cost is 20–40 H100-hours including startup and export. The version identifies this smoke only.

```bash
module=experiments.post_training.capabilities172.release_rl
uv run --no-sync python -m "$module" --version 2026.12.31.1
uv run --no-sync python -m "$module" --version 2026.12.31.1 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

The local argument parser rejected a bare issue number before submission. The command above uses the validated full issue URL. The graph and experiment version are unchanged.

### 2026-12-31 Synchronous stopping pilot

The first SkyRL worker group stopped during prompt loading, before any policy update. Its asynchronous buffer allowed two stale steps and opened three batches of 128 prompts. With one spare, the loader needed 385 distinct prompts. The training split contains 368. This attempt provides no evidence about looping or accuracy.

Set maximum staleness to zero so each update draws from the current policy. The native dispatch calculation now requires 129 prompts. The study also checks that both updates fit within 256 distinct training slots without needing to reuse prompts. Keep the same Boxperiod weights, split, seed, rewards, optimizer, sampling settings and monitoring protocol. The new version stages separate artifacts. Local checks accepted all 512 reference answers, found no practice template overlap and measured a maximum prompt length of 840 tokens. All 28 targeted tests passed, including a regression for the three-batch failure.

After the previous coordinator exits, use the same interactive allocation and two-hour worker cap. The new attempt has an estimated cost of 20–40 H100-hours and an upper bound of 80 H100-hours.

```bash
module=experiments.post_training.capabilities172.release_rl
uv run --no-sync python -m "$module" --version 2026.12.31.2
uv run --no-sync python -m "$module" --version 2026.12.31.2 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Calcsteps export and practice comparison

The Calcsteps coordinator and all four training workers succeeded without preemption. The 17 training losses were finite, starting at 0.87356 and ending at 0.30244. The trainer saved the native checkpoint and finished exporting step 16. The configuration and weight index match Boxperiod byte for byte. All 79 weight shards have the expected names and sizes, totaling 268,315,593,568 bytes. These checks verify the export layout. The private manifest has SHA-256 `2824240535ba6bb1c569250404ce016f68a0c29e1950fae9599d29dd72d675be`.

Use `ih172-release28-practice-calcsteps-e433717881` for the [planned comparison](#2026-12-31-replace-gsm8k-prose-with-checked-calculator-steps) against the frozen release and Boxperiod controls. The preview checked 256 distinct requests and interactive priority for the coordinator and inference worker. Of 3,405 bundled files, only the inference placement timeout differs from the pinned base. The 12-hour queue allowance leaves the generation and scoring settings unchanged. The training loss alone gives no evidence of shorter generation or preserved accuracy.

### 2027-01-01 Stopping rewards alone

Two synchronous updates from Boxperiod gained one correct answer and lost none on the 144-question internal algebra monitor. The final policy generated 637 more tokens (+2.38%). All of the increase was inside reasoning spans. The number of length stops stayed at two. This small pilot provides no evidence of compression. The greedy monitor uses training-source questions held out from RL, a 1,024-token limit and one response per question. It cannot establish release performance.

| Policy | Correct / 144 | Gains / losses vs initial | Generated tokens | Reasoning tokens | Length stops | Complete single spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 138 | 0 / 0 | 26,750 | 25,410 | 2 | 142 |
| Update 1 | 140 | 2 / 0 | 27,101 | 25,761 | 2 | 142 |
| Update 2 | 139 | 1 / 0 | 27,387 | 26,047 | 2 | 142 |

For each readout, the 144 unique task IDs and prompts matched the monitoring split. Each record contained one generation. Count every generated token and apply the [release meter](../../experiments/post_training/capabilities172/release_meter.py) to the token IDs, including unfinished reasoning. Each readout had two unclosed spans and no nested openings or orphan closing markers. The verifier totals, response counts and length stops agree with the trainer metrics.

[Version 2026.12.31.2](https://github.com/marin-community/marin-logbooks/blob/fea181f8880031b96a29ecab5fcb01eba51a1f25/experiments/post_training/capabilities172/release_rl.py) ran after an initial setup preemption. Both updates had finite losses, 512 sampled responses each and zero measured policy staleness. Across 1,024 training responses, the reward charged 26 reasoning span penalties, three loop penalties and 11 nontermination penalties. These count charges, which can overlap. Twelve responses hit the training limit. Successful length carried no cost. The sparse loop signal and short run leave the effect of longer training unresolved.

The coordinator, five training workers and four export workers succeeded. The native checkpoint marker and terminal receipt both specify step 2. The export has 39 shards and all 502 expected tensor names. Header offsets and sizes account for 134,157,778,944 payload bytes, matching the reference. The 26 router biases use float32 and the other 476 tensors use bfloat16. Tokenizer bytes match the pinned reference. The private manifest digest is `bbe98dac68c5619faf7f974a8d94cf53672bba378283482c98fa53c0d1adf4aa`.

Keep the full suite closed. The next length experiment can use 254 of the 256 sampled training questions with at least one verified, complete, single-span success. Of those, 213 have four usable responses, 32 have three, seven have two and two have one. Freeze per-question medians before the next update, keep monitoring and practice replies out of the budgets, and leave questions without a budget unpenalized. Check whether excess-length charges preserve correctness on hard questions.

### 2027-01-01 Calcsteps practice results

[Shortening the worked GSM8K examples](#2026-12-31-replace-gsm8k-prose-with-checked-calculator-steps) saved 549 generated tokens on GSM8K against Boxperiod but added 7,301 on algebra. The net increase was 6,752 tokens. Calcsteps lost two correct answers overall. Keep Boxperiod as the comparison for further training. Neither candidate qualifies for the release suite.

The practice coordinator succeeded. Iris reported two preemptions on the inference child, which ended in the killed state. The coordinator verified both usage windows. All 256 claims and first replies matched their request IDs and model. The private receipt digest is `f27df574a87c8b38e42c203576235d0fb67bcdfe91fb4e0aaf810ced8f7469bf`. The same checks covered both frozen controls.

| Model | Algebra correct | GSM8K correct | Total correct | Generated tokens | Malformed replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 128 | 116 | 244 | 122,102 | 0 |
| Boxperiod | 125 | 118 | 243 | 47,024 | 17 |
| Calcsteps | 126 | 115 | 241 | 53,776 | 9 |

Calcsteps gained five answers and lost eight against release. On the 236 questions both answered correctly, generation fell from 106,349 to 44,219 tokens. The table below uses the nine algebra questions selected by Boxperiod length before scoring Calcsteps. Gains and losses refer to Calcsteps against Boxperiod.

| Questions | Gains | Losses | Boxperiod tokens | Calcsteps tokens |
| --- | ---: | ---: | ---: | ---: |
| Nine long algebra | 0 | 1 | 13,945 | 16,001 |
| Other 119 algebra | 3 | 1 | 20,631 | 25,876 |
| All 128 GSM8K | 3 | 6 | 12,448 | 11,899 |
| All 256 | 6 | 8 | 47,024 | 53,776 |

The algebra increase extends beyond the longest replies. On the 115 jointly correct questions in the other algebra group, generation grew from 19,661 to 24,810 tokens. That increase alone exceeds the GSM8K saving.

Calcsteps had no empty answers, cutoffs or unclosed spans. Three algebra replies opened a second reasoning span after a newline, and six GSM8K replies had an orphan closing marker before the answer box. That leaves 125 valid algebra patterns and 122 valid GSM8K patterns. A reliable total reasoning count is unavailable. The [practice gates](#2026-12-29-practice-protocol-before-seeing-candidate-grades) require 244 correct answers, at most 40,700 generated tokens and 30,704 reasoning tokens, and clean output in both modes. Calcsteps fell three answers short and exceeded the generation limit by 13,076 tokens.

### 2027-01-01 Freeze training budgets

Use the [budget builder](../../experiments/post_training/capabilities172/release_budgets.py) on the original stopping pilot records. Group the four first draws for each training question. Keep only a correct task grade, a normal stop and one complete, nonempty leading reasoning span. Take the median length of the whole response, including the final answer. Leave half-token medians unrounded. Reject duplicate draws, reused groups, changed prompts and any change to the aggregate budget digest.

The builder reproduced the frozen medians from both the private archive and the original FineStore records. Of 368 training questions, 254 received a budget in task metadata, 112 had no group and two had no eligible success. The 144 validation questions received no budgets. Reading the staged parquet files back confirmed that prompts, IDs and graders stayed fixed. The sorted budget mapping has SHA-256 `50d7dff85982ed75c21cbf5f5cfa346c82afc54343aaf973676a18b0599534a3`. Keep the mapping private.

For a constrained update, test a cost of `0.25 × group pass fraction × clip(generated / budget − 1, 0, 1)` on clean successes only. Use the raw verifier pass fraction from the four current draws. Preserve the stopping rewards. Alternate with an update that carries no length cost. The historical budgets stay fixed, and questions without a budget incur no length cost.

Replaying this rule on the same draws used to estimate the medians would charge 457 of 1,024 responses. Of those, 435 were in groups with four correct answers. Multiplying the median by 0.85 would charge 797 responses, including both lone successes in groups with one correct answer. Keep the full median for the first experiment. This replay checks where the rule would apply. It gives no estimate of performance after training.

### 2027-01-01 Test alternating length costs

Start [LengthRL](../../experiments/post_training/capabilities172/release_length.py) from the verified step-2 stopping export. Use the same 368 training questions, four draws per group, 128 groups per update and synchronous training. Keep the existing verifier, marker and failed-termination costs. The [training hook](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) reads the [frozen median](#2027-01-01-freeze-training-budgets) from private task metadata. Update one charges excess length in proportion to the current group pass fraction. Update two removes that cost. A group with any excluded draw skips the extra cost. Evaluation never uses the budget.

Treat this pair as an integration check. Confirm that update one records successful length charges, update two records none, raw grades remain unchanged by shaping, and all 144 monitor questions are scored at steps 0, 1 and 2. Record paired correctness changes, token counts, stops and malformed spans. Two sequential updates cannot isolate the effect of training duration or establish convergence. A longer comparison would need an otherwise identical run without the length cost. The practice and release gates stay fixed.

The native probe, 31 targeted tests, lint, type checks and dry run passed. The private training records reproduced the frozen medians. The Iris workspace contains the training hook and its caller. The coordinator, training job and terminal export all request interactive priority. Version 2027.01.01.1 requests five eight-H100 nodes with a two-hour training timeout.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --version 2027.01.01.1
uv run --no-sync python -m "$module" --version 2027.01.01.1 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 LengthRL replay and paired monitor

[LengthRL at ed93cc2d84](https://github.com/marin-community/marin-logbooks/tree/ed93cc2d849379d7cc6e65bb9069ae0e6298f6d3/experiments/post_training/capabilities172) completed both updates and exported step 2. The terminal receipt matched the training attempt and checkpoint. The tokenizer matched byte for byte. All 39 shard headers matched the expected layout of 476 BF16 tensors and 26 FP32 router biases. This checks the export structure only.

The private archive contains 256 distinct groups of four training responses and 432 monitor responses. Replaying the cost from the archived task grades, stops, token IDs and frozen training medians reproduced the logged counts and mean contributions over all 512 responses per update. The raw verifier means matched the archived success fractions. The groups differed between updates.

| Update | Raw successes | Responses charged | Mean length contribution |
| --- | ---: | ---: | ---: |
| 1 | 486/512 | 243 | −0.0315921 |
| 2 | 476/512 | 0 | 0 |

The same 144 held-out algebra questions from the training source were scored greedily at each step. Gains and losses compare with this run's step 0. Every cutoff left an open reasoning span. Counts include all tokens through the cutoff. There were no additional marker faults.

| Step | Correct | Gains | Losses | Generated | Reasoning | Cutoffs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 139 | — | — | 26,736 | 25,399 | 2 |
| 1 | 137 | 0 | 2 | 27,918 | 26,584 | 3 |
| 2 | 138 | 0 | 1 | 27,857 | 26,524 | 3 |

One previously correct answer went from 588 tokens to the 1,024-token limit. That accounts for the one lost answer and 436 of the 1,121 additional tokens at step 2. On the 141 questions that finished both times, generation rose from 24,100 to 24,785. The other two questions hit the limit both times. The integration check passed. These two updates give no evidence of compression and cannot isolate the effect of the length cost. Keep this checkpoint out of practice and the release suite.

### 2027-01-01 Matched stopping comparison

Run a control and a treatment for 16 updates each from the same verified first-stage stopping export. Both use the same stopping costs, learning rate, seed 1721231, shuffled pool of 368 training questions, 128 groups per update and four responses per group. Allow reuse across updates. Check actual prompt pairing by update after training. Only the treatment receives frozen budget labels and charges eligible responses on odd updates. Keep the full median and the same 0.25 maximum cost.

Record the same 144-question greedy monitor before training and after each update. Compare the two terminal checkpoints at step 16, including each arm's change from its own baseline. Report paired gains, losses, generated and reasoning tokens, cutoffs and marker faults. Keep all limit hits in the totals. Use earlier steps to show the trajectory without selecting a winner from them. This is a single-seed algebra diagnostic. The mixed practice gates and the matched 23-task release comparison remain unchanged.

The [matched launcher](../../experiments/post_training/capabilities172/release_length.py) uses the unlabelled [stopping dataset](../../experiments/post_training/capabilities172/release_rl.py) for `stop16` and the same split with [training budgets](../../experiments/post_training/capabilities172/release_budgets.py) for `length16`. Both resolved recipes match, including the synchronous rollout settings, 5 × 10⁻⁷ learning rate, per-update evaluation and terminal checkpoint. The model reference matches the verified first-stage export. Separate output paths prevent checkpoint reuse between arms.

Both dry runs, 31 targeted tests, lint and type checks passed. The workspace bundle includes the launcher, the length hook and its caller. The coordinator, five-node training job and four-node export all request interactive priority. Each node has eight H100s. Run the arms sequentially. The training timeout is two hours per arm.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm stop16 --version 2027.01.01.2
uv run --no-sync python -m "$module" --arm length16 --version 2027.01.01.2
```

For submission, append `--tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run` to the selected command. Verify the control before submitting the treatment.

### 2027-01-01 Matched 16-update results

The alternating length cost slowed the growth of answers on the internal algebra monitor. It did not shorten answers relative to the treatment's own starting point. At the [prespecified endpoint](#2027-01-01-matched-stopping-comparison), the treatment used 5.05% fewer generated tokens and 5.30% fewer reasoning tokens than the stopping control. It answered three fewer questions correctly. Neither checkpoint advances to mixed practice or the release suite.

Both runs used the [archived launcher](https://github.com/marin-community/marin-logbooks/blob/09f4be56cf3551af7fcab9fa77c7fd31fb0177c9/experiments/post_training/capabilities172/release_length.py) at version `2027.01.01.2`. Each terminal receipt matched the expected attempt and checkpoint. Both tokenizers matched the reference bytes. Each export contained 39 shards with 476 BF16 tensors and 26 FP32 router biases, verified from the index and headers. Both runs finished without preemptions. Each private archive contained 8,192 training responses and 2,448 greedy monitor responses. All 16 sets of 128 training questions matched by update, covering 368 distinct questions. Both arms scored the same 144 monitor questions at all 17 measurements.

| Arm | Step | Correct | Generated | Reasoning | Cutoffs | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stopping control | 0 | 137 | 27,348 | 26,015 | 3 | 0 |
| Stopping control | 16 | 141 | 29,936 | 28,611 | 3 | 0 |
| Alternating cost | 0 | 138 | 27,776 | 26,445* | 3 | 1 |
| Alternating cost | 16 | 138 | 28,425 | 27,095 | 3 | 0 |

The meter counts tokens inside reasoning spans through the cutoff. All three cutoffs in each row left an open span. The starred count is provisional because one additional response had a malformed marker. Excluding that question from all four measurements gives 25,815 to 28,373 reasoning tokens for the control and 26,238 to 26,865 for the treatment. The primary comparison includes every question.

The starting scores differed despite the common checkpoint. The control gained five correct answers and lost one, adding 2,588 generated tokens. The treatment gained two and lost two, adding 649. The treatment's change relative to the control was four fewer correct answers and 1,939 fewer additional generated tokens. This single-seed monitor cannot establish a reproducible accuracy difference.

At step 16, the treatment gained one answer and lost four against the control. On the 140 questions that finished in both runs it gained none, lost three and saved 1,909 generated tokens. On the 137 questions both answered correctly, generation fell from 25,488 to 24,239 tokens. The treatment was shorter on 75, tied on 22 and longer on 40. The median saving was three tokens. These subsets help explain the difference and do not replace the full totals.

| Update | Control correct | Cost correct | Control generated | Cost generated | Training responses charged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 137 | 139 | 27,162 | 27,442 | 159 |
| 2 | 140 | 140 | 27,175 | 27,225 | 0 |
| 3 | 138 | 137 | 27,778 | 27,934 | 162 |
| 4 | 139 | 138 | 27,554 | 28,002 | 0 |
| 5 | 139 | 137 | 27,929 | 27,800 | 155 |
| 6 | 138 | 139 | 27,385 | 27,493 | 0 |
| 7 | 139 | 138 | 28,064 | 28,214 | 158 |
| 8 | 137 | 138 | 27,521 | 27,749 | 0 |
| 9 | 140 | 137 | 28,112 | 28,471 | 163 |
| 10 | 141 | 137 | 29,375 | 28,467 | 0 |
| 11 | 139 | 138 | 29,462 | 27,738 | 152 |
| 12 | 141 | 138 | 29,824 | 28,081 | 0 |
| 13 | 140 | 138 | 30,464 | 27,777 | 151 |
| 14 | 140 | 139 | 29,546 | 27,692 | 0 |
| 15 | 141 | 139 | 30,018 | 28,262 | 167 |
| 16 | 141 | 138 | 29,936 | 28,425 | 0 |

Replaying the frozen medians, archived grades, stop reasons and token counts reproduced the number and mean cost of the length charges at every update. The control incurred none. The treatment charged 1,267 of 4,096 responses on odd updates and none on even updates. The verifier accepted 7,825 training responses in the control and 7,794 in the treatment. Training length stops fell from 107 to 98 while reasoning marker penalties rose from 88 to 121. These are training counts.

On odd updates, 849 of the 1,024 treatment groups had four clean, correct responses. Every one of those 849 groups contained lengths that differed, but the frozen cost distinguished responses in only 513. Of the 1,267 charges, 101 fell on successes in groups with at least one failure. The remaining 37 outside the fully clean groups fell in groups with all four grades correct and at least one ineligible response.

The next hypothesis is to compare lengths within each group only when all four answers are clean and correct. Preserve the stopping and correctness rewards on every other group. This would give a length signal on more fully solved questions and leave partial successes alone. The replay measures eligibility only. A new trial must measure the effect on accuracy, cutoffs and both token totals.

### 2027-01-01 Prefer shorter replies on fully solved groups

Test whether the policy can learn concision on questions it already solves consistently. Use the [matched launcher](../../experiments/post_training/capabilities172/release_length.py) with the same starting export, seed, 16 updates, shuffled algebra split and greedy monitor as the [stopping control](#2027-01-01-matched-16-update-results). Reuse that control. Only training tasks carry the [group rule](../../experiments/post_training/capabilities172/release_budgets.py) in metadata.

On every update, require all four draws to pass the verifier, stop normally and contain a single nonempty leading reasoning span without a boundary penalty. Skip any group with an excluded draw. Let `m` be the shortest generated reply in the group and `n` the current reply's generated length, including the final answer. Subtract `0.25 × (1 − m/n)` from the reward of each eligible response. Shortest replies retain their full reward, including ties. All other groups keep their original stopping rewards. This changes both eligibility and frequency relative to the alternating cost, so compare the entire rule against the stopping control.

An offline replay on the control's private training grades, stops and tokens found 1,778 eligible groups out of 2,048. It would charge 5,293 of 8,192 responses, averaging 0.04166 across all responses. This measures exposure only. The primary comparison is the terminal checkpoint at step 16 on all 144 monitor questions. Check training panel overlap by update. Report changes from each starting point, paired gains and losses, both token totals, cutoffs and malformed spans. Keep the same mixed practice and release gates.

The data round trip verified the 368 labelled training tasks and the unchanged validation split. All 32 targeted tests passed, including the native probe for clean groups, ties, failures, cutoffs, nested markers and evaluation. Both recipes resolve to the same training settings and starting model. The runtime bundle includes the [cost implementation](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) and its caller. The coordinator, five-node trainer and four-node export request interactive priority. Each node uses eight H100s. Training has a two-hour timeout.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm solved16 --version 2027.01.01.3
uv run --no-sync python -m "$module" --arm solved16 --version 2027.01.01.3 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Fully solved groups at step 16

The [fully solved group rule](https://github.com/marin-community/marin-logbooks/tree/9b57f82556d27aa799dcf313512b40084a928108/experiments/post_training/capabilities172) reduced generated tokens by 14.89% and reasoning tokens by 15.55% against the [stopping control](#2027-01-01-matched-16-update-results). It lost five correct answers and gained none. Keep this checkpoint out of mixed practice and the release suite.

| Greedy algebra monitor | Correct out of 144 | Generated | Reasoning | Cutoffs | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control step 0 | 137 | 27,348 | 26,015 | 3 | 0 |
| Control step 16 | 141 | 29,936 | 28,611 | 3 | 0 |
| Solved16 step 0 | 138 | 27,517 | 26,184 | 3 | 0 |
| Solved16 step 16 | 136 | 25,480 | 24,163 | 4 | 0 |

All cutoffs in the table left an open reasoning span. The meter charges tokens through the limit. Starting scores differed despite the common checkpoint. Relative to its own start, Solved16 lost two answers, gained none and cut 2,037 generated tokens and 2,021 reasoning tokens. The control gained five answers, lost one and added 2,588 generated and 2,596 reasoning tokens. The differences between these changes are six fewer correct answers, 4,625 fewer generated tokens and 4,617 fewer reasoning tokens.

The 136 questions both checkpoints answered correctly accounted for 4,152 of the 4,456 generated tokens saved (93.2%). On those questions the control used 24,671 generated and 23,392 reasoning tokens. Solved16 used 20,519 and 19,241. It was shorter on 104, tied on 14 and longer on 18, with a median saving of 15 generated tokens.

All five control-only successes were questions the control initially missed. Solved16 also missed four of them at its own start. At step 16, four of the five losses had completed replies, which used 865 generated tokens in total against 1,872 for the control. The fifth hit the limit. Both arms hit the limit on the three remaining questions. The result suggests checking whether learning to solve those harder cases before adding length pressure helps. This is a single-seed diagnostic on training-source algebra, with no direct estimate of the Figure 2 rank.

Both runs saw the same 128-question set at each of the 16 updates. Solved16 covered 368 training questions in 2,048 four-draw groups. Of those groups, 1,731 had four eligible responses. Replaying grades, stops and token counts reproduced all 5,134 length charges and each update's mean penalty. The 8,192 training draws yielded 7,782 verifier successes, 98 length stops and 100 reasoning marker penalties, against 7,825 successes, 107 length stops and 88 marker penalties for the control. All 2,448 monitor responses were accounted for. The terminal receipt matched the attempt and step. Tokenizer bytes matched, and the 39 shard headers contained the expected 476 BF16 tensors and 26 FP32 router biases.

| Update | Control correct | Solved16 correct | Control generated | Solved16 generated | Solved16 reasoning | Solved16 cutoffs | Responses charged in training |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 137 | 139 | 27,162 | 27,863 | 26,529 | 3 | 278 |
| 2 | 140 | 138 | 27,175 | 27,606 | 26,282 | 3 | 310 |
| 3 | 138 | 138 | 27,778 | 27,968 | 26,638 | 3 | 318 |
| 4 | 139 | 140 | 27,554 | 27,075 | 25,739 | 2 | 287 |
| 5 | 139 | 138 | 27,929 | 27,074 | 25,744 | 3 | 313 |
| 6 | 138 | 139 | 27,385 | 26,621 | 25,281 | 2 | 327 |
| 7 | 139 | 139 | 28,064 | 27,142 | 25,809 | 3 | 324 |
| 8 | 137 | 138 | 27,521 | 27,023 | 25,699 | 3 | 330 |
| 9 | 140 | 138 | 28,112 | 26,343 | 25,016 | 3 | 317 |
| 10 | 141 | 137 | 29,375 | 26,300 | 24,970 | 3 | 339 |
| 11 | 139 | 136 | 29,462 | 25,706 | 24,386 | 4 | 311 |
| 12 | 141 | 135 | 29,824 | 26,233 | 24,912 | 4 | 321 |
| 13 | 140 | 137 | 30,464 | 25,325 | 23,995 | 3 | 348 |
| 14 | 140 | 136 | 29,546 | 26,269 | 24,945 | 3 | 346 |
| 15 | 141 | 135 | 30,018 | 26,162 | 24,843 | 4 | 326 |
| 16 | 141 | 136 | 29,936 | 25,480 | 24,163 | 4 | 339 |

Next, initialize from the verified step-16 control export and apply the same fully solved group rule for 16 updates. Keep the prompt split, seed, grader, optimizer settings and length rule fixed. Compare step 16 with that run's own step 0 on all 144 questions, tracking losses and recoveries as well as token counts. Use the original control and Solved16 endpoints for context. The continuation has more total training, so it can screen a candidate but cannot isolate the causal effect of training order. No evaluation questions or per-question outcomes enter training.

### 2027-01-01 Apply length pressure after stopping training

Can the model keep the answers it recovered during stopping training while cutting its token use? [Retain16](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from the verified step-16 Stop16 policy. The extra training makes this a candidate screen. It cannot isolate the effect of training order.

Keep the Solved16 recipe for 16 updates with seed 1721231, learning rate 5e-7 and the same shuffled training questions. Apply the [length cost](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) only when all four draws are eligible, correct, well formed and stop normally. For a reply of n generated tokens in a group whose shortest reply has m tokens, subtract `0.25 × (1 − m/n)` from its stopping reward.

Compare the terminal policy with its own step 0 on the 144 greedy monitor questions. Pair gains and losses, check the five recoveries that distinguished Stop16 from Solved16, and report generated tokens, reasoning tokens, cutoffs and malformed spans. Compare both earlier endpoints on the same questions. The [mixed practice gates](#2026-12-29-practice-protocol-before-seeing-candidate-grades) still require at least 244/256 correct, at most 40,700 generated and 30,704 reasoning tokens, complete usage records and clean replies in both modes before the full suite.

All 32 targeted tests passed. The data round trip verified 368 training questions and 144 validation questions. The resolved training settings and tokenizer match Solved16, with the starting weights changed and outputs isolated. The bundle includes the launcher, data builder, reward hook and its caller. The coordinator, five training nodes and four separate export nodes request interactive priority. Each GPU node uses eight H100s. Training has a two-hour timeout.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm retain16 --version 2027.01.01.4
uv run --no-sync python -m "$module" --arm retain16 --version 2027.01.01.4 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Retain16 keeps three of five recoveries

The [16-update continuation](https://github.com/marin-community/marin-logbooks/blob/089257d9af2c05cd625b172c01ab271efa144113/experiments/post_training/capabilities172/release_length.py) saved 11.30% of generated tokens and 11.78% of reasoning tokens against Stop16. It lost three correct answers and gained none. Two losses hit the limit and one finished with an incorrect answer. Keep this export out of mixed practice and the release suite.

| Greedy algebra monitor | Correct out of 144 | Generated | Reasoning | Cutoffs | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stop16 endpoint | 141 | 29,936 | 28,611 | 3 | 0 |
| Solved16 endpoint | 136 | 25,480 | 24,163 | 4 | 0 |
| Retain16 start | 141 | 31,214 | 29,880 | 3 | 0 |
| Retain16 endpoint | 138 | 26,554 | 25,241 | 5 | 0 |

Retain16 loaded the Stop16 export. Repeating the starting measurement changed which answers were correct, with one gain and one loss, and added 1,278 generated tokens. From that actual start, Retain16 gained one answer, lost four and saved 4,660 generated tokens (14.93%) and 4,639 reasoning tokens (15.53%). All five final cutoffs left open reasoning spans and count toward both totals.

Of the five Stop16 recoveries that Solved16 missed, Retain16 answered four correctly at initialization. Two were correct at both measurements, one became correct, one hit the limit and one finished incorrectly. Relative to Solved16, Retain16 gained those three answers and lost one other to a cutoff at a cost of 1,074 additional generated tokens. The extra updates and variation on reload limit conclusions about training order.

The 138 questions both Stop16 and Retain16 answered correctly used 25,470 versus 21,334 generated tokens and 24,175 versus 20,037 reasoning tokens. Retain16 was shorter on 102, tied on 15 and longer on 21, with a median saving of 12 generated tokens. The three lost answers cost 754 additional generated tokens, offsetting some of the savings.

The 16 training panels matched both earlier runs. Replay covered all 368 training questions, 8,192 training responses and 2,448 monitor responses. Of 2,048 four-draw groups, 1,877 qualified for length pressure. Replay reproduced all 5,570 charges and each update's mean cost. Training had 7,897 verifier successes, 93 length stops, 16 reasoning marker penalties and 18 loop penalties. The receipt, step, tokenizer bytes and 39 shard headers checked out, including 476 BF16 tensors and 26 FP32 router biases.

| Update | Retain16 correct | Generated | Reasoning | Cutoffs | Training responses charged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 141 | 29,442 | 28,124 | 3 | 355 |
| 2 | 140 | 30,182 | 28,867 | 4 | 360 |
| 3 | 141 | 30,398 | 29,077 | 3 | 348 |
| 4 | 141 | 30,431 | 29,106 | 3 | 332 |
| 5 | 141 | 30,394 | 29,075 | 3 | 358 |
| 6 | 138 | 31,604 | 30,296 | 5 | 346 |
| 7 | 139 | 30,462 | 29,147 | 4 | 349 |
| 8 | 138 | 30,101 | 28,779 | 4 | 353 |
| 9 | 141 | 30,270 | 28,936 | 2 | 353 |
| 10 | 139 | 28,484 | 27,154 | 3 | 345 |
| 11 | 139 | 27,651 | 26,327 | 3 | 350 |
| 12 | 139 | 27,542 | 26,205 | 2 | 354 |
| 13 | 141 | 26,480 | 25,134 | 1 | 342 |
| 14 | 140 | 25,413 | 24,076 | 2 | 357 |
| 15 | 139 | 26,144 | 24,820 | 3 | 334 |
| 16 | 138 | 26,554 | 25,241 | 5 | 334 |

Step 13 matched Stop16's 141 correct with two gains and two losses. It kept three of the five recoveries and saved 3,456 generated and 3,477 reasoning tokens. Only one response hit the limit. This observation comes from inspecting the trajectory after training. The run exported step 16 only.

Next, test 13 updates prospectively from the same Stop16 export with a fresh training seed (1721232). Keep the data split, reward, constant learning rate, optimizer settings and greedy monitor fixed. Report its terminal comparison with its own step 0 and Stop16, including the five recoveries. A promising result would match or beat 141 correct, use fewer tokens on both measures than both baselines and avoid increasing cutoffs or marker errors. This remains a screen on the same algebra questions. The [practice gates](#2026-12-29-practice-protocol-before-seeing-candidate-grades) and the Figure 2 comparison remain unchanged.

### 2027-01-01 Retain13 prospective screen

The [launcher](../../experiments/post_training/capabilities172/release_length.py) fixes the endpoint at update 13 before training. Use the Stop16 export, a fresh optimizer, seed 1721232 and the same 368 training and 144 monitor questions. A new training seed can change the order of the panels. Track that overlap separately. Compare the exported policy as specified [above](#2027-01-01-retain16-keeps-three-of-five-recoveries). Include every cutoff and keep the two token measures separate.

All 32 targeted tests and the data round trip passed. The resolved recipe matches Retain16 after adjusting the horizon, checkpoint and end-of-run evaluation intervals. The greedy callback still runs before training and after each update. The tokenizer and initial model match, and the output locations are separate. The bundle carries the same reward hook. The coordinator, trainer and export request interactive priority. Training requests five nodes of eight H100s for up to two hours, followed by four nodes of eight H100s for export.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm retain13 --version 2027.01.01.5
uv run --no-sync python -m "$module" --arm retain13 --version 2027.01.01.5 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Retain13 loses two completed answers

The [fresh-seed test](https://github.com/marin-community/marin-logbooks/blob/a7664b8063045c151308567aed5f5581c65749a9/experiments/post_training/capabilities172/release_length.py) fell two correct answers short of the [prospective threshold](#2027-01-01-retain16-keeps-three-of-five-recoveries). Relative to Stop16, it saved 4.66% of generated tokens and 4.87% of reasoning tokens. Both policies hit the limit on the same three questions. Retain13 lost two completed answers and gained none. Keep the checkpoint out of mixed practice and the release suite.

| Greedy algebra monitor | Correct out of 144 | Generated | Reasoning | Cutoffs | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stop16 endpoint | 141 | 29,936 | 28,611 | 3 | 0 |
| Retain16 exploratory step 13 | 141 | 26,480 | 25,134 | 1 | 0 |
| Retain13 start | 140 | 31,055 | 29,734 | 4 | 0 |
| Retain13 endpoint | 139 | 28,542 | 27,219 | 3 | 0 |

Of the five answers that Stop16 recovered and Solved16 missed, Retain13 got four right on reload and three at the endpoint. One hit the limit at initialization and finished incorrectly at step 13. The other changed from correct to incorrect. Relative to its own start, Retain13 lost one answer and saved 2,513 generated and 2,515 reasoning tokens. The 139 answers correct for both Stop16 and Retain13 account for 1,115 of the 1,394 generated tokens saved versus Stop16. Retain13 was shorter on 84, tied on 29 and longer on 26, with a median saving of four tokens.

The seed change preserved all 368 training and 144 monitor questions. None of the 13 sets of 128 training questions exactly matched Stop16 at the same update. Replay verified 6,656 training responses and 2,016 monitor responses. There were 6,400 training successes, 85 training length stops and 1,516 eligible groups out of 1,664. Replay reproduced all 4,502 length charges and the mean cost at each update. The step-13 receipt, tokenizer bytes and 39 shard headers matched expectations for 476 BF16 tensors and 26 FP32 router biases.

| Update | Correct | Generated | Reasoning | Cutoffs | Training responses charged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 142 | 28,697 | 27,362 | 2 | 353 |
| 2 | 142 | 30,437 | 29,096 | 2 | 346 |
| 3 | 142 | 30,330 | 28,992 | 2 | 351 |
| 4 | 141 | 29,926 | 28,604 | 3 | 356 |
| 5 | 140 | 30,234 | 28,913 | 4 | 340 |
| 6 | 141 | 30,750 | 29,416 | 3 | 336 |
| 7 | 140 | 30,785 | 29,463 | 4 | 345 |
| 8 | 142 | 30,052 | 28,710 | 2 | 363 |
| 9 | 142 | 28,966 | 27,633 | 2 | 335 |
| 10 | 141 | 29,080 | 27,758 | 3 | 341 |
| 11 | 141 | 28,948 | 27,626 | 3 | 355 |
| 12 | 141 | 27,688 | 26,356 | 3 | 344 |
| 13 | 139 | 28,542 | 27,219 | 3 | 337 |

The shortest correct draw may be unusually brief. Next, leave both shorter draws unpenalized. For a group of four clean successes use their current median generated length m and subtract `0.25 × max(0, 1 − m/n)` for a reply of length n. Replaying this rule on the same training draws would charge 2,986 responses and lower the mean cost across all draws from 0.04388 to 0.01600. This estimates exposure only. The rule changes both the reference length and effective strength.

Use the same Stop16 initialization, seed 1721232, 13 updates and split as Retain13. Check the training panels against Retain13 and compare the terminal policy to its own start, Retain13 and Stop16 on all 144 monitor questions. Require at least 141 correct, fewer tokens on both measures than Stop16 and its own start, and no increase in cutoffs or marker errors against either. Keep the [mixed practice gates](#2026-12-29-practice-protocol-before-seeing-candidate-grades) unchanged.

### 2027-01-01 Median13 training comparison

[Median13](../../experiments/post_training/capabilities172/release_length.py) uses the same Stop16 policy, seed 1721232, fresh optimizer, 13 updates and greedy monitor as Retain13. The only training change is the [within-group length rule](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) specified in the [Retain13 results](#2027-01-01-retain13-loses-two-completed-answers). The median is the average of the middle two generated lengths. A reply at or below the median carries no length cost. Compare the two endpoints only after replaying the costs and checking which training panels match.

The materialized training settings, starting weights and tokenizer match Retain13. The data round trip verified the training label on all 368 questions and the unchanged 144-question monitor. All 34 targeted tests passed, including native checks for fractional and tied medians, failures, cutoffs, nested spans and evaluation. The runtime bundle contains the launcher, dataset builder, reward hook and caller. The coordinator, five training nodes and four separate export nodes request interactive priority. Each GPU node uses eight H100s. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm median13 --version 2027.01.01.6
uv run --no-sync python -m "$module" --arm median13 --version 2027.01.01.6 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Median13 qualifies for mixed practice

[Median13](https://github.com/marin-community/marin-logbooks/blob/c6424174ef0ccabbd308a87f18a3a3e4001ccecd/vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) passed the [algebra screen](#2027-01-01-retain13-loses-two-completed-answers). It kept all five Stop16 recoveries. Its savings against Stop16 were small, 205 generated tokens (0.68%) and 209 reasoning tokens (0.73%). Repeating the starting measurement on the same Stop16 weights added 573 tokens on each measure. The observed savings are smaller than that variation.

| Greedy algebra monitor | Correct out of 144 | Generated | Reasoning | Cutoffs | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stop16 endpoint | 141 | 29,936 | 28,611 | 3 | 0 |
| Retain13 start | 140 | 31,055 | 29,734 | 4 | 0 |
| Retain13 endpoint | 139 | 28,542 | 27,219 | 3 | 0 |
| Median13 start | 141 | 30,509 | 29,184 | 3 | 0 |
| Median13 endpoint | 141 | 29,731 | 28,402 | 3 | 0 |

Relative to both Stop16 and its own start, Median13 gained one correct answer where a cutoff disappeared and lost one to a new cutoff. The three final cutoffs left open reasoning spans. The 140 questions both Stop16 and Median13 answered correctly used 26,539 versus 25,865 generated tokens and 25,225 versus 24,553 reasoning tokens. Median13 was shorter on 51, tied on 61 and longer on 28. The median change was zero.

The 13 training panels matched Retain13 at every update. Median13 finished with three gains and one loss against Retain13 and used 1,189 more generated and 1,183 more reasoning tokens. Median13 already had one extra correct answer at initialization. Relative to its own start, Median13 saved 778 generated and 782 reasoning tokens.

Replay covered 6,656 training responses and 2,016 monitor responses. Of 1,664 groups, 1,508 qualified for the cost. Replay reproduced all 2,978 charges and each update's mean penalty. The trainer recorded 6,396 verifier successes and 87 length stops. The receipt and tokenizer checked out. All 39 shard headers accounted for the expected 476 BF16 tensors and 26 FP32 router biases.

| Update | Correct | Generated | Reasoning | Cutoffs | Training responses charged |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 141 | 30,352 | 29,027 | 3 | 222 |
| 2 | 141 | 30,049 | 28,710 | 2 | 234 |
| 3 | 141 | 30,296 | 28,974 | 3 | 223 |
| 4 | 139 | 30,334 | 29,012 | 3 | 233 |
| 5 | 140 | 30,331 | 29,013 | 3 | 225 |
| 6 | 141 | 30,343 | 29,021 | 3 | 225 |
| 7 | 141 | 29,605 | 28,287 | 3 | 230 |
| 8 | 141 | 29,386 | 28,065 | 3 | 239 |
| 9 | 141 | 29,338 | 28,004 | 2 | 233 |
| 10 | 141 | 29,219 | 27,892 | 3 | 230 |
| 11 | 140 | 28,834 | 27,502 | 2 | 234 |
| 12 | 139 | 28,803 | 27,482 | 3 | 222 |
| 13 | 141 | 29,731 | 28,402 | 3 | 228 |

### 2027-01-01 Median13 mixed practice protocol

Run the verified step-13 export once under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Reuse the original release and Boxperiod controls. The preview verified 256 distinct requests, the pinned release tokenizer and generation configuration, and interactive priority for the coordinator and one worker with eight H100s. Among 3,405 bundled files only the inference placement deadline differs from the pinned workspace. Preserve the first replies and reconcile both usage windows.

Require at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens, zero empty, malformed, unclosed or truncated replies, one leading nonempty reasoning span for each algebra question and no reasoning markers on GSM8K. Check savings on joint successes. Only the matched 23-task evaluation can establish the release claim.

### 2027-01-01 Median13 mixed practice results

[Median13](#2027-01-01-median13-mixed-practice-protocol) fails the [practice gates](#2026-12-29-practice-protocol-before-seeing-candidate-grades). It scored 243/256, one below release, and used 54,645 generated tokens, 13,945 above budget. That is a 2.23× reduction relative to release. Algebra alone used 38,625 reasoning tokens, exceeding the total budget by 7,921. Malformed GSM8K replies prevent reporting an overall reasoning count. Keep the full suite closed.

| Policy | Algebra correct | GSM8K correct | Algebra generated | GSM8K generated | Total generated | Algebra malformed | GSM8K malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 128 | 116 | 95,366 | 26,736 | 122,102 | 0 | 0 |
| Boxperiod | 125 | 118 | 34,576 | 12,448 | 47,024 | 8 | 9 |
| Median13 | 126 | 117 | 39,805 | 14,840 | 54,645 | 0 | 15 |

All 128 Median13 algebra replies had one nonempty leading reasoning span. On GSM8K, 15 replies had an unmatched closing marker, 14 immediately before the box. All 15 scored correctly. Five of those questions also had malformed Boxperiod replies. No Median13 reply was empty, cut off or left open. The separate R1 scan found no structured tool calls, native tool IDs, unexpected role markers, tool markup or split thinking tags across these 256 replies. No tools were offered.

Against release, Median13 gained five answers and lost six. On the 238 joint successes it used 48,642 generated tokens against 110,108. Against Boxperiod it gained four and lost four. On those 239 joint successes it used 48,727 tokens against 44,384. The nine algebra questions where Boxperiod exceeded 512 tokens cost 390 fewer tokens under Median13. The other 119 algebra questions cost 5,619 more and GSM8K cost 2,392 more. Under Median13, 16 algebra responses exceeded 512 tokens and accounted for 20,766 generated tokens, including 14 correct responses.

The interactive coordinator succeeded. Iris reported the inference child killed with one preemption. The private capture verified the start record, 256 claims, 256 first replies and both server counter windows. The paired checks matched prompt token IDs across all three policies and verified request hashes. No replacement replies were needed.

### 2027-01-01 Plan a two-mode stopping test

The algebra-only continuation improved span integrity on the thinking task while the direct task still produced closing markers. Test whether a single policy can learn both boundaries. Start from Boxperiod to avoid inheriting the added length of the algebra-only continuation. Preserve the 368 training and 144 monitor algebra questions. The pinned worked split also has 256 distinct GSM8K questions, all with passing reference grades. None of the 768 training-source questions exactly matches a practice question. Shuffle the GSM8K questions with seed 1721231 and reserve 64 for internal monitoring. Keep the other 192 for training.

First verify the native prompt tokens, grader and penalty on both modes. Algebra needs one nonempty leading span. Direct replies must contain neither reasoning marker, including on otherwise correct answers. Keep the original grader outcomes separate. Use a short on-policy smoke to verify both modes before testing any length preference. Check disjointness, per-mode accuracy, strict marker counts, stops and token costs. This development monitor cannot estimate Figure 2 rank. Preserve the mixed practice and release gates.

### 2027-01-01 Two-mode stopping smoke

[Dualstop](../../experiments/post_training/capabilities172/release_dual.py) starts from the verified Boxperiod step-16 export and matches the first stopping trial’s resolved SkyRL settings. It mixes 368 algebra and 192 direct questions before sampling. Seed 1721231 shuffles the direct split and separately shuffles the mixed training set. The first two blocks of 128 rows contain 40 and 42 direct questions. Verify the actual sample mix from the archive. The greedy monitor holds 144 algebra and 64 direct questions.

The [mode label](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_modes.py) switches the template and adds missing boundary violations before the existing 0.25 per-rollout charge. Both modes use the anchored math verifier for training and monitoring. This differs from flexible numeric extraction on direct practice questions, so keep those scores separate. The practice and release graders are unchanged.

All 768 rows survived serialization, had distinct questions disjoint by exact match from practice, and passed reference grading in the native CPU runtime. With a local tokenizer standing in for the serving engine, the [native client probe](../../vendor/skyrl/cloud/iris/tests/ih172_dual_probe.py) matched every expected practice-style prompt token sequence. Switching modes changed every prompt. The longest prompt used 840 of 1,024 available tokens. All 35 targeted tests passed. The bundle includes the changed runtime and launcher. The coordinator, five training nodes and four separate export nodes request interactive priority in Reno with eight H100s per GPU node and a two-hour training limit.

Run two synchronous RLOO-N updates with four draws per prompt and no length charge. Before considering a longer trial, check that both modes actually occur in both updates, replay the raw grades and marker charges, and compare each monitor against step zero. Two steps can verify the mechanism but cannot establish that the policy learned to stop.

```bash
module=experiments.post_training.capabilities172.release_dual
uv run --no-sync python -m "$module" --version 2027.01.01.7
uv run --no-sync python -m "$module" --version 2027.01.01.7 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dualstop replay

The [two-update experiment](https://github.com/marin-community/marin-logbooks/blob/33b504b4c162b2afe2c9d33c35fc70353079da23/experiments/post_training/capabilities172/release_dual.py) applied the intended penalty in both modes. The direct monitor still had two replies with stray markers after training. Both scored correct. The monitor lost one other direct answer and used 235 more tokens.

| Greedy monitor | Step | Correct | Generated | Reasoning | Wrong mode | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Algebra | 0 | 139/144 | 27,158 | 25,818 | 2 | 2 |
| Algebra | 1 | 139/144 | 27,151 | 25,811 | 2 | 2 |
| Algebra | 2 | 139/144 | 27,215 | 25,882 | 3 | 3 |
| Direct GSM8K | 0 | 64/64 | 5,301 | 0 | 2 | 0 |
| Direct GSM8K | 1 | 63/64 | 5,455 | 0 | 2 | 0 |
| Direct GSM8K | 2 | 63/64 | 5,479 | 0 | 2 | 0 |

The two batches contained 88 and 86 algebra prompts plus 40 and 42 direct prompts, with four responses each. The 256 training prompts were distinct. The verifier accepted 654/696 algebra and 320/328 direct responses. Replay reproduced all 57 boundary charges, 26 then 31. The [mode check](https://github.com/marin-community/marin-logbooks/blob/33b504b4c162b2afe2c9d33c35fc70353079da23/vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_modes.py) added 10 algebra and all 29 direct charges beyond the default parser. Of the 28 algebra and 29 direct responses charged, 16 and 25 respectively passed verification. The trainer also logged ten nontermination penalties, one loop penalty and zero length penalties. These counts can overlap.

The interactive coordinator, five training workers and four export workers succeeded. The terminal receipt and step matched. Checks covered all 39 weight shards, 502 tensor headers and the tokenizer bytes. The local export inventory has SHA-256 `4626ecda6b1d9300e9cb864f0fafaad97ec13a534d35c61b1e9638a34fd6bd8c`. All 1,024 training and 624 monitor prompt token sequences matched the pinned preflight. Regrading each saved answer reproduced every binary grade. This monitor uses the anchored training grader. The frozen mixed practice and Figure 2 evaluations remain separate.

### 2027-01-01 Longer two-mode stopping test

Continue from Dualstop with a fresh optimizer for 16 synchronous updates, matching the algebra-only stopping continuation’s schedule. Retain both modes, fixed penalty weights and no length reward. Compare the terminal checkpoint with its own step zero on the same 208 greedy prompts. Track per-mode gains and losses, strict boundary faults, empty answers, cutoffs and both token totals at every step. Check whether the direct faults fall without sacrificing correct answers or increasing algebra cutoffs. Keep the full suite closed until mixed practice passes.

[Dual16](../../experiments/post_training/capabilities172/release_length.py) uses the verified step-two Dualstop export and seed 1721231. Its resolved SkyRL settings match Stop16, including shuffling, 128 prompts per update, four responses per prompt and zero staleness. The data builder and mode checks are unchanged from Dualstop. Verify the step-zero monitor again because a fresh launch can change greedy outputs. The endpoint is step 16. Earlier steps describe the trajectory only.

All 35 targeted tests passed. The dry run verified the input export and the bundle included the launcher, data builder and mode checks. The interactive coordinator requests five training nodes with a two-hour limit and a separate four-node export, all interactive in Reno with eight H100s per node.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm dual16 --version 2027.01.01.8
uv run --no-sync python -m "$module" --arm dual16 --version 2027.01.01.8 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dual16 clears the direct monitor faults but length increases

The [16-update continuation](https://github.com/marin-community/marin-logbooks/blob/5f44a2f255a7cc3e763d957138cb1c1ff0453692/experiments/post_training/capabilities172/release_length.py) improved from 201 to 202 correct on 208 greedy monitor questions. The three direct responses with stray markers at step zero fell to zero at step 16. The count fluctuated from zero to two over the last four steps, so the endpoint alone gives limited evidence of reliable stopping. Generated tokens increased by 1,953 (6.0%) and reasoning tokens by 1,860 (7.2%). Skip mixed practice for this checkpoint.

| Mode | Step | Correct | Generated | Reasoning | Wrong mode | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Algebra | 0 | 138/144 | 27,229 | 25,896 | 4 | 3 |
| Algebra | 16 | 139/144 | 29,086 | 27,756 | 3 | 3 |
| Direct GSM8K | 0 | 63/64 | 5,398 | 0 | 3 | 0 |
| Direct GSM8K | 16 | 63/64 | 5,494 | 0 | 0 | 0 |

On the 138 algebra questions answered correctly both times, generated tokens rose from 22,989 to 25,332. The median rose from 137 to 152. The same three algebra questions exhausted the 1,024-token monitor limit at both endpoints. One completed algebra answer became correct. On direct questions, one gain offset one loss. The starting measurement of the Dualstop export differed from its previous monitor by one algebra grade and 67 fewer generated tokens. Only 125 of 208 responses were token-identical. Use the within-run comparison and treat a one-answer difference cautiously.

The 8,192 training responses included 5,147/5,376 correct algebra and 2,656/2,816 correct direct answers. The boundary penalty applied to 148 algebra and 162 direct responses, including 67 and 140 verifier successes respectively. Across consecutive four-update blocks, total boundary charges fell from 91 to 85, 79 and 55 per 2,048 responses. The trainer also logged 70 nontermination penalties, 12 loop penalties and no length charges. The counts can overlap.

Iris preempted the coordinator during startup. Its first training group stopped before logging policy metrics. The original coordinator recovered automatically. The replacement trainer and export succeeded at interactive priority. The terminal receipt, step, tokenizer bytes, 39 shards and 502 tensor headers checked out. The local export inventory has SHA-256 `deb55a600186e1502bc539fa6578bf5ffc3bfb8ef68c6387409f0ac5818088cb`. All 11,728 prompt sequences and binary grades matched replay, including 3,536 monitor responses. The 310 boundary charges matched per update.

### 2027-01-01 Test length pressure on successful algebra groups

Start from Dual16. Keep both modes in training, including the direct marker penalty. Use the [shortest clean rule](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) only on algebra groups with four correct, completed responses and valid boundaries. The penalty for each such response of length n is 0.25 times one minus the shortest length divided by n. All other groups have zero length charge. This targets the extra tokens on successful algebra questions. The earlier algebra-only trial lost correct answers with this rule, so check paired regressions explicitly.

Use step 16 as the endpoint. For mixed practice require at least 139/144 algebra and 63/64 direct correct, no accuracy loss in either mode against the new step zero, zero direct markers, at most three algebra boundary faults and three cutoffs, and fewer generated and reasoning tokens than both step zero and Dual16. Report each gain and loss as aggregate counts. The frozen practice and release gates still apply.

[Dualshort](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from Dual16 step 16. It uses the same 16-update SkyRL configuration, seed 1721231 and mixed split. Verify actual training groups and charges against the archived draws. Reuse the monitor unchanged. The training comparison is within this run, since the starting policy differs from the previous continuation.

The data round trip verified all 560 training and 208 monitor rows. Only the 368 algebra training rows gained a length rule. The direct rows retain their mode label and have no length charge. All 36 targeted tests passed, including a native check of boundary penalties together with the length rule. Preflight verified the parent inventory, launcher bundle and interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm dualshort --version 2027.01.01.9
uv run --no-sync python -m "$module" --arm dualshort --version 2027.01.01.9 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dualshort saves tokens on correct algebra answers

[Dualshort](https://github.com/marin-community/marin-logbooks/blob/ffb53dac34347928185f2310802df921d04e0813/experiments/post_training/capabilities172/release_length.py) passed the mixed development screen. Over 16 updates, the model kept 204 of 208 answers correct and used 3,233 fewer generated tokens (9.4%) and 3,110 fewer reasoning tokens (11.2%). The length penalty applied only to algebra groups with four clean correct responses. The largest saving came from the 139 algebra questions answered correctly both times. They used 25,519 generated tokens at the start and 22,583 at the end, with the median falling from 159 to 134.

| Mode | Step | Correct | Generated | Reasoning | Wrong mode | Cutoffs |
|---|---:|---:|---:|---:|---:|---:|
| Algebra | 0 | 141/144 | 29,048 | 27,718 | 3 | 3 |
| Algebra | 16 | 141/144 | 25,944 | 24,608 | 2 | 2 |
| Direct GSM8K | 0 | 63/64 | 5,521 | 0 | 3 | 0 |
| Direct GSM8K | 16 | 63/64 | 5,392 | 0 | 0 | 0 |

Two algebra questions recovered from the 1,024-token limit. Two previously correct answers became wrong, one by exhausting the limit. One other question exhausted the limit both times. All direct grades stayed the same. The 63 correct direct responses saved just two tokens in total. Direct markers disappeared for the last four checks. Algebra accuracy varied from 138 to 141 in those checks.

Replaying 8,192 training responses and 3,536 monitor responses reproduced the recorded grades and penalties. Training yielded 5,146/5,376 correct algebra answers and 2,683/2,816 correct direct answers. There were 3,575 length charges, 160 boundary charges, 55 termination charges and 10 loop charges. All 16 training panels matched Dual16 by question ID. The export inventory covered 502 tensors across 39 shards and the tokenizer matched.

Remeasuring the Dual16 weights at step zero changed four grades, added three direct marker faults and reduced generated tokens by 11. Only 112 of 208 responses were token-identical. Dualshort ended below both starting measurements on both token counts. The within-run comparison uses a greedy training monitor with a different verifier from mixed practice. It cannot establish a Figure 2 rank or isolate the penalty effect from additional training.

### 2027-01-01 Dualshort mixed practice protocol

Run the verified step-16 export once under the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades). Reuse the original release and Boxperiod controls. The preview verified 256 distinct requests, the pinned release tokenizer and generation configuration, and interactive priority for the coordinator and one worker with eight H100s. Among 3,405 bundled files only the inference placement deadline differs from the pinned workspace. Preserve the first replies and reconcile both usage windows.

Require at least 244 correct, at most 40,700 generated and 30,704 reasoning tokens, zero empty, malformed, unclosed or truncated replies, one leading nonempty reasoning span for each algebra question and no reasoning markers on GSM8K. Check savings on joint successes. Only the matched 23-task evaluation can establish the release claim.

### 2027-01-01 Dualshort mixed practice results

[Dualshort](#2027-01-01-dualshort-mixed-practice-protocol) used 2.81× fewer generated tokens than release. It missed the [practice requirements](#2026-12-29-practice-protocol-before-seeing-candidate-grades) by two correct answers and 2,810 generated tokens. Five direct replies had unmatched closing markers, so the overall reasoning count is undefined. Keep the full suite closed.

| Policy | Algebra correct | GSM8K correct | Algebra generated | GSM8K generated | Total generated | Algebra malformed | GSM8K malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release | 128 | 116 | 95,366 | 26,736 | 122,102 | 0 | 0 |
| Boxperiod | 125 | 118 | 34,576 | 12,448 | 47,024 | 8 | 9 |
| Dualshort | 124 | 118 | 28,887 | 14,623 | 43,510 | 0 | 5 |

All 128 algebra replies had one nonempty leading reasoning span, totaling 27,705 reasoning tokens. All five direct marker faults occurred immediately before the answer box. Four of those replies scored correctly. Only one question also had a malformed Boxperiod reply. No reply was empty, cut off or left open. Both usage windows reconciled and all 256 first claims had replies. The independent integrity check found terminal EOS on all 256, with no tool calls, tool IDs, unexpected markup or split thinking tags.

Against release, Dualshort gained six answers and lost eight. On the 236 questions both solved, generated tokens fell from 104,650 to 37,108 (2.82×). Against Boxperiod it gained six and lost seven. The 121 jointly correct algebra answers saved 3,487 generated tokens. The 115 jointly correct direct answers added just 46. Two wrong direct responses longer than 512 tokens accounted for 2,417 tokens. Boxperiod had no direct responses that long. Even removing those two replies entirely would leave 41,093 generated tokens, above budget.

### 2027-01-01 Continue the mixed stopping trial

Direct marker faults on sampled training responses fell from 34/684 in the first four updates to 12/696 in the last four, with 21/704 and 26/732 in between. The greedy monitor had no direct faults at the endpoint, yet five appeared in practice. Track sampled faults alongside the greedy check. Direct length costs on four clean correct responses would have applied to 558 of 704 training groups and missed the long wrong replies by design.

Run Dualmore from the verified Dualshort step-16 export for 16 more on-policy updates with a fresh optimizer. Hold the split, seed, shaping and algebra length rule fixed. This tests whether continuing the recipe can reduce the remaining errors and length together. It cannot isolate the effect of restarting the optimizer.

Use only the final step for promotion. Require at least 141/144 algebra and 63/64 direct correct with neither below its own step zero, zero direct markers, at most two algebra boundary faults and at most two cutoffs. Both generated and reasoning tokens must fall below step zero and the prior endpoint (31,336 and 24,608). Compare sampled direct marker rates over the final four updates against the first four and the prior endpoint block. Report paired changes and any regressions. Keep all practice and release requirements unchanged.

[Dualmore](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from Dualshort step 16. It uses the same 16-update SkyRL configuration, seed 1721231 and mixed split. Verify actual training groups and charges against the archived draws. Reuse the monitor unchanged. Compare step 16 against this run’s step zero and the prior Dualshort endpoint.

The data round trip verified all 560 training and 208 monitor rows. Only the 368 algebra training rows carry a length rule. The direct rows retain their mode label and have no length charge. All 36 targeted tests passed, including a native check of boundary penalties together with the length rule. Preflight verified the parent inventory, launcher bundle and interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm dualmore --version 2027.01.01.10
uv run --no-sync python -m "$module" --arm dualmore --version 2027.01.01.10 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dualmore loses two completed algebra answers

[Dualmore](https://github.com/marin-community/marin-logbooks/blob/02ec5dfc61356ed56e22f5c3ac2344a4c6359df9/experiments/post_training/capabilities172/release_length.py) missed the [step-16 requirements](#2027-01-01-continue-the-mixed-stopping-trial). It finished at 138/144 algebra and 63/64 direct with three cutoffs. It needed at least 141 algebra successes and at most two cutoffs. Skip practice and the full suite. Earlier steps were diagnostic only.

| Greedy monitor | Algebra correct | Direct correct | Generated | Reasoning | Algebra cutoffs | Direct marker faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dualshort step 16 | 141 | 63 | 31,336 | 24,608 | 2 | 0 |
| Dualmore step 0 | 140 | 63 | 31,974 | 25,185 | 3 | 0 |
| Dualmore step 16 | 138 | 63 | 31,169 | 24,509 | 3 | 0 |

The same three algebra questions hit the 1,024-token cap at both Dualmore endpoints. Two other answers went from correct to wrong despite completing both times. Together those two grew from 797 to 1,000 tokens. The 138 jointly correct algebra replies fell from 22,536 to 21,658 generated tokens. All direct grades held, with 10 more tokens on the 63 jointly correct replies. Remeasuring Dualshort changed three algebra grades and added 638 generated tokens. The 167 generated and 99 reasoning tokens saved against the previous endpoint are small compared with that variation.

The export contained 502 tensors across 39 shards with matching tokenizer bytes. Replay checked all 8,192 training and 3,536 monitor records. All 16 training panels matched Dualshort by question ID. The verifier accepted 5,129/5,376 algebra and 2,702/2,816 direct responses. Training logged 3,505 length charges, 95 boundary charges, 41 termination charges and 15 loop charges.

Sampled direct marker faults fell from 93/2,816 in Dualshort to 43/2,816 in Dualmore. Across four successive blocks Dualmore had 10/684, 13/704, 10/732 and 10/696. The final block was close to Dualshort’s 12/696. Of the 43 malformed direct replies, 42 passed the answer verifier. The greedy direct monitor saw no faults at any of the 17 checks. It gives limited evidence about sampled formatting.

### 2027-01-01 Compare median and shortest references in mixed training

Run Dualmedian from the same Dualshort export as Dualmore. Keep the 16 updates, optimizer initialization, split, seed, boundary costs and direct training unchanged. For algebra groups with four clean correct completions, charge 0.25 times the fraction of each reply above the group median, floored at zero. On the archived Dualmore draws this would have charged 2,335 replies across 1,189 eligible groups, compared with 3,505 under the shortest rule. This counts exposure on fixed draws. Only a new on-policy run can measure the training effect.

Use the same [step-16 promotion criteria](#2027-01-01-continue-the-mixed-stopping-trial), including comparison against Dualshort and the new step zero. Check all 16 training panels against Dualmore, replay grades and costs, compare paired gains and losses and track sampled direct faults by block. Preserve the mixed practice and release gates.

[Dualmedian](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from Dualshort step 16. It uses the same 16-update SkyRL configuration, seed 1721231 and mixed split. Verify actual training groups and charges against the archived draws. Reuse the monitor unchanged. Compare step 16 against this run’s step zero and the prior Dualshort endpoint.

The data round trip verified all 560 training and 208 monitor rows. Only the 368 algebra training rows carry a length rule. The direct rows retain their mode label and have no length charge. All 37 targeted tests passed, including native checks of both length rules and boundary penalties. Comparing the staged tasks with Dualmore found only the 368 intended reference label changes. Preflight verified the parent inventory, launcher bundle and interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm dualmedian --version 2027.01.01.11
uv run --no-sync python -m "$module" --arm dualmedian --version 2027.01.01.11 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dualmedian loses one answer in each mode

[Dualmedian](https://github.com/marin-community/marin-logbooks/blob/33d878cb16c96fd8465a932ef5989595d2369d62/experiments/post_training/capabilities172/release_length.py) missed both accuracy thresholds and the cutoff limit. Skip mixed practice and the full suite. The export check covered 502 tensors across 39 shards and verified tokenizer bytes. Replay verified all 11,728 records. All 16 training panels matched Dualmore by question ID.

| Greedy monitor | Algebra correct | Direct correct | Generated | Reasoning | Cutoffs | Direct marker faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dualshort step 16 | 141 | 63 | 31,336 | 24,608 | 2 | 0 |
| Dualmore step 16 | 138 | 63 | 31,169 | 24,509 | 3 | 0 |
| Dualmedian step 0 | 141 | 63 | 31,448 | 24,739 | 2 | 0 |
| Dualmedian step 16 | 140 | 62 | 30,799 | 23,830 | 3 | 0 |

On 140 algebra questions answered correctly at both Dualmedian endpoints, generation fell from 23,341 to 21,987 tokens. One correct 583-token response became a cutoff and the same two other questions hit the cap both times. On 62 jointly correct direct questions, generation rose from 5,205 to 5,435 tokens. One completed direct answer became incorrect. Neither mode gained a correct answer. Remeasuring Dualshort at step zero changed two algebra grades despite identical counts. The one-answer endpoint advantage over Dualmore is too small to establish that the median rule preserves accuracy better.

The verifier accepted 5,140/5,376 algebra and 2,666/2,816 direct training responses. Training logged 2,369 length charges, 94 boundary charges, 48 termination charges and 14 loop charges. Direct marker faults across four successive blocks were 9/684, 14/704, 10/732 and 7/696 compared with 10, 13, 10 and 10 on the matched Dualmore blocks. Of 40 direct faults, 38 passed the verifier.

### 2027-01-01 Test length penalties on longer successful replies

Dualmedian’s 226 algebra training responses over 1,024 tokens used 528,765 of 1,494,379 algebra tokens. Of these responses, 124 were correct and 66 incurred a length charge. Dualmore charged 68 of 213 over that threshold. Both rules required all four replies to be clean and correct.

Start Dualtail from Dualshort with the same 16 updates, seed, questions, verifier and boundary costs as Dualmore and Dualmedian. Within each algebra group of four, use the larger of 256 tokens and the shortest clean correct completion as the reference. Charge a clean correct reply only for the fraction of its tokens above the reference, multiplied by 0.25. A single clean success pays nothing. A failed or malformed sibling cannot set the reference or invalidate a good pair. Direct responses retain their original training objective.

The 256-token floor exempts about three quarters of the algebra draws. Applying the proposed rule to the archived Dualmedian draws would charge 850 responses including 107 above 1,024 tokens. On Dualmore it would charge 875 including 108 above 1,024. This measures which replies receive a penalty on fixed draws. It does not predict the accuracy or length of the new policy.

Use only step 16 under the [same promotion criteria](#2027-01-01-continue-the-mixed-stopping-trial), including the comparisons with step zero and Dualshort. Replay the new costs, verify the training panels against Dualmore and report paired grade changes, long responses and sampled direct faults. Preserve the mixed practice and release requirements.

[Dualtail](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from Dualshort step 16. It uses the same 16-update SkyRL configuration, seed 1721231 and mixed split. Verify actual training groups and charges against the archived draws. Reuse the monitor unchanged. Compare step 16 against this run’s step zero and the prior Dualshort endpoint.

The data round trip verified all 560 training and 208 monitor rows. Only the 368 algebra training rows carry a length rule. The direct rows retain their mode label and have no length charge. All 38 targeted tests passed. The native [length penalty](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) test checks the floor, mixed grades, cutoffs, malformed spans and unchanged evaluation rewards. Comparing the staged tasks with Dualmore found only the 368 intended reference label changes. Preflight verified the parent inventory, launcher bundle and interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm dualtail --version 2027.01.01.12
uv run --no-sync python -m "$module" --arm dualtail --version 2027.01.01.12 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dualtail misses the length and algebra thresholds

[Dualtail](https://github.com/marin-community/marin-logbooks/blob/d820d7b3520758da17aa530985223c7d2833ff2f/vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) increased generated tokens by 1,111 and reasoning tokens by 453 from step zero. The final checkpoint failed the [promotion criteria](#2027-01-01-continue-the-mixed-stopping-trial). Skip mixed practice and the release suite. The export check verified 502 tensors across 39 shards and matching tokenizer bytes. All 11,728 archived records passed replay. All 16 training panels matched Dualmore by question ID.

| Greedy monitor | Algebra correct /144 | Direct correct /64 | Generated | Reasoning | Cutoffs | Direct marker faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dualshort step 16 | 141 | 63 | 31,336 | 24,608 | 2 | 0 |
| Dualmore step 16 | 138 | 63 | 31,169 | 24,509 | 3 | 0 |
| Dualmedian step 16 | 140 | 62 | 30,799 | 23,830 | 3 | 0 |
| Dualtail step 0 | 138 | 63 | 31,332 | 24,588 | 3 | 0 |
| Dualtail step 16 | 137 | 64 | 32,443 | 25,041 | 4 | 0 |

Remeasuring the Dualshort parent at step zero changed three algebra grades. During Dualtail training, one algebra answer recovered and two regressed, including a 517-token success that hit the 1,024-token cap. The same three other questions hit the cap at both endpoints. The 136 jointly correct algebra answers used 21,287 then 21,358 tokens. One direct answer recovered and none regressed. The 63 jointly correct direct answers used 5,261 then 5,590 tokens.

The verifier accepted 5,138/5,376 algebra and 2,686/2,816 direct training replies. Replay confirmed 888 length charges, 107 boundary charges, 49 termination charges and nine loop charges. Algebra replies over 1,024 tokens consumed 571,988 of 1,541,239 algebra tokens. Of those 239 replies, 141 scored correctly and 114 incurred a length charge. The rule reached more long replies than Dualmore (68/213) or Dualmedian (66/226). This did not translate to a shorter endpoint.

Direct marker faults in successive four-update blocks were 13/684, 11/704, 10/732 and 8/696. Dualmore had 10, 13, 10 and 10 on those panels. The verifier accepted 40 of the 42 faulty direct replies.

### 2027-01-01 Test a length cost on direct answers

[Dualshort practice](#2027-01-01-dualshort-mixed-practice-results) missed the total budget even after excluding the two longest direct errors. The three continuations only applied length costs to algebra. In the archived Dualmore draws, 604/704 direct groups had four correct, terminated replies without reasoning markers. Applying the shortest clean reply rule would charge 1,747 direct replies in those groups. Their 2,416 replies used 215,603 tokens in total. Replacing every length with its group minimum gives 178,868 tokens. This measures variation within solved groups and does not predict a training gain.

Start Dualboth from the same Dualshort export as Dualmore. Hold the optimizer restart, seed, training panels, 16 updates, monitor, algebra rule and boundary costs fixed. Add the same shortest-reply length cost to direct training groups only when all four replies are correct, terminate normally and contain no reasoning markers. Keep the original rewards for faulty or unsolved groups. The length cost cannot directly shorten wrong replies. Track the incidence and token share of direct replies above 512 tokens, sampled marker faults by block and paired correct-answer lengths by mode against Dualmore.

Use only step 16 with the [unchanged promotion criteria](#2027-01-01-continue-the-mixed-stopping-trial). Replay both modes and verify the training panels against Dualmore. Keep the mixed practice and release gates unchanged.

[Dualboth](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from Dualshort step 16. It uses the same 16-update SkyRL configuration, seed 1721231 and mixed split. Verify actual training groups and charges against the archived draws. Reuse the monitor unchanged. Compare step 16 against this run’s step zero and the prior Dualshort endpoint.

The data round trip verified all 560 training and 208 monitor rows. Both training modes carry the shortest-reply rule. All 39 targeted tests passed. The native [length penalty](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) test checks the direct cost, mixed grades, cutoffs, stray closing markers and unchanged evaluation rewards. Comparing the staged tasks with Dualmore found only the 192 intended direct label changes. Preflight verified the parent inventory, launcher bundle and interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm dualboth --version 2027.01.01.13
uv run --no-sync python -m "$module" --arm dualboth --version 2027.01.01.13 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Dualboth saves tokens but misses both accuracy thresholds

[Dualboth](https://github.com/marin-community/marin-logbooks/blob/8c4cd6a04067c5bb5557e7e3ad8e5ad3a13068bf/experiments/post_training/capabilities172/release_length.py) finished one correct answer short in each mode. Skip mixed practice and the release suite. The export check verified 502 tensors across 39 shards and matching tokenizer bytes. Replay verified all 11,728 records, including the same 16 training panels as Dualmore.

| Greedy monitor | Algebra correct /144 | Direct correct /64 | Generated | Reasoning | Cutoffs | Direct marker faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dualshort step 16 | 141 | 63 | 31,336 | 24,608 | 2 | 0 |
| Dualmore step 16 | 138 | 63 | 31,169 | 24,509 | 3 | 0 |
| Dualboth step 0 | 139 | 63 | 31,413 | 24,772 | 2 | 0 |
| Dualboth step 16 | 140 | 62 | 29,055 | 22,994 | 2 | 0 |

Remeasuring Dualshort at step zero changed four algebra grades. From step zero to step 16, Dualboth gained four algebra answers and lost three. One cutoff recovered, one correct answer became a cutoff and one cutoff persisted. The 136 jointly correct algebra answers used 21,156 then 20,366 tokens. Direct answers lost one grade without any gains. The 62 jointly correct direct answers used 5,128 then 4,540 tokens. Together these overlapping successes accounted for 1,378 of the 2,358 tokens saved.

Compared with Dualmore step 16, Dualboth gained three algebra answers and lost one, with 91 more tokens on 137 shared successes. It lost one direct answer and used 596 fewer tokens on 62 shared direct successes. This comparison supports shorter correct direct answers. The small grade differences remain difficult to distinguish from variation when remeasuring the same parent.

The training verifier accepted 5,136/5,376 algebra and 2,685/2,816 direct replies. Replay confirmed 3,546 algebra and 1,722 direct length charges, 102 boundary charges, 51 termination charges and seven loop charges. Direct marker faults by four-update block were 12/684, 15/704, 13/732 and 6/696 versus 10, 13, 10 and 10 on Dualmore. The verifier accepted 39/46 faulty direct replies. Direct replies above 512 tokens used 7,291/261,245 tokens (2.79%, ten replies) versus 6,221/271,841 (2.29%, seven replies) on Dualmore. Only two of those ten Dualboth replies incurred a length charge.

### 2027-01-01 Test a fixed 13-update endpoint with another seed

Dualboth step 13 scored 142/144 algebra and 63/64 direct with 28,547 generated tokens, 22,130 reasoning tokens, one cutoff and no direct marker faults. This was an exploratory observation on a repeatedly inspected monitor. The run committed to step 16 and cannot advance on step 13.

Run Both13 from the same Dualshort step-16 export with the Dualboth objective, training pool, monitor and optimizer. Use the existing 13-update schedule and seed 1721232 in place of 1721231. This tests whether a prospective shorter run retains the savings while meeting the accuracy thresholds. Changing the seed and duration together prevents attributing differences to duration alone.

Only the final step 13 qualifies for consideration. Apply the [same promotion criteria](#2027-01-01-continue-the-mixed-stopping-trial) against its own step zero and Dualshort. Verify training pool membership, group sizes, charges and paired results. Compare sampled direct marker and long-reply rates over the first 13 updates of both runs, accounting for different training panels. Keep practice and release requirements unchanged.

[Both13](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer from Dualshort step 16. It uses 13 updates, seed 1721232 and the Dualboth mixed split. Verify actual training groups and charges against the archived draws. Reuse the monitor unchanged. Compare step 13 against this run’s step zero and the prior Dualshort endpoint.

The data round trip verified all 560 training and 208 monitor rows. Both training modes carry the shortest-reply rule. All 39 targeted tests passed. The native [length penalty](../../vendor/skyrl/skyrl-train/skyrl_train/rollouts/ih172_length.py) test checks the direct cost, mixed grades, cutoffs, stray closing markers and unchanged evaluation rewards. All staged tasks matched Dualboth, including their labels. Preflight verified the parent inventory, launcher bundle and interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm both13 --version 2027.01.01.14
uv run --no-sync python -m "$module" --arm both13 --version 2027.01.01.14 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-01 Compare the unmodified v0.25 baseline

The [v0.25 report](https://public.applets.marina.oa.dev/a/fbbbc459-58d8-481f-ad29-77b92ed991fa/v/2/) compares a weight merge of v0.2 with the original v0.1 release. It reports 37.8% versus 30.5% on the December policy’s equal-weight mean across 23 families. The [original Figure 2 comparison](#2026-12-28-a-release-target-for-a-single-compact-checkpoint) still determines release eligibility. The December mean cannot establish a change in that rank or in generation length.

Use the public [v0.25 BF16 snapshot](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.25/tree/e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2) as a second starting checkpoint for the compact training study. The hub metadata lists 39 weight shards. Its weight index has the same 502 tensor names as [v0.1](https://huggingface.co/open-athena/Snowball-Smartie-RL-2026.10.15.32-step14/tree/6783e9743478bd25a9ce03ab3460e84d6a9814b0). The tokenizer, tokenizer configuration and chat template match byte for byte. The new generation configuration sets temperature 0.6, top-p 0.95 and an additional stop token. Keep the original generation configuration, including its two stop IDs, and the [frozen practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) for both controls. This isolates the weights under the study settings.

Use the [same collector](../../experiments/post_training/capabilities172/release_practice.py) with 128 thinking algebra and 128 direct GSM8K questions. Reuse verified v0.1 first replies. Check all claims, prompt lengths, counter windows and mode boundaries before comparing grades, total tokens, long replies, cutoffs and paired costs on shared successes. Treat this as a baseline comparison independent of Both13. A claim about the response to training requires comparing changes under matched training. Preserve the original budgets and rank target.

Preview confirmed interactive priority for the coordinator and one eight-H100 worker in Reno. The private archive binds the launcher, placement patch, capture code and pinned Hub inventory before submission.

### Matched Boxperiod training on v0.25

Freeze this comparison before inspecting the v0.25 practice grades. Does changing only the initial weights improve the response to the same short-solution training? Use the original Boxperiod input with SHA-256 `885975a5d65c370d2e1b515373f94734f08f988f3e42086ff6b412474544db3b`. The remote bytes match. Both tokenizers produced identical input IDs and assistant loss masks for all 544 examples, with 53,381 supervised tokens and a maximum sequence length of 944.

Run `uv run --no-sync python -m experiments.post_training.capabilities172.release_distill train-box025 --run` on the Reno interactive coordinator. The training workers inherit interactive priority. [The preset](../../experiments/post_training/capabilities172/release_distill.py) changes the pinned initializer and output name. Keep the same one pass, batch of 32, unpacked sequence length of 2,048 and peak learning rate of 2e-6. Require successful coordinator and four workers, 17 finite losses in one execution and a verified step-16 export before measuring practice performance.

Compare each trained model to its own starting checkpoint on the same 256 first replies. Report paired correctness gains and losses, total generated tokens, reasoning tokens where measurable, mode errors, cutoffs, replies over 512 tokens and costs on shared successes. Compare the changes between releases alongside their absolute scores. A stronger starting score alone cannot show that training helped more. A single pass tests this recipe only. Keep the original practice thresholds and Figure 2 release criteria.

### Does the generation configuration change the difference between releases?

Cross both pinned starting checkpoints with both generation configurations. Reuse the two verified original-setting controls. Collect only the missing cells on the same 128 algebra and 128 direct GSM8K prompts. This diagnostic keeps the original matched release comparison and all training and promotion gates unchanged.

For both additional cells, supply the [v0.25 generation file](https://huggingface.co/open-athena/Marin-Snowball-67B-A2B-v0.25/blob/e7237d90a6f4c572c3f7d2defaa618f1ff8e94f2/generation_config.json) via the server’s `--generation-config` directory. Verify its SHA-256 against [release_sampling.py](../../experiments/post_training/capabilities172/release_sampling.py). Its stop IDs are 128001, 128008 and 128009. Use `release_sampling.run` to set temperature 0.6 and top-p 0.95 explicitly. Keep the tokenizer, chat template, thinking flags, prompt order, seeds, limit of 32,768 tokens and first-reply policy fixed. Both previews matched the original requests except for temperature and top-p and verified interactive priority for the coordinator and one eight-H100 worker per run.

Use [practice_report.read_arm](../../experiments/post_training/capabilities172/practice_report.py) with `request_options=release_sampling.request_options` for the new cells. Verify claims and counters for every reply, then pair by prompt. Report correctness, generated tokens, measurable reasoning tokens, mode errors, long replies, empty answers and cutoffs. Compare changes within each checkpoint and the change in the gap between checkpoints. Include generation costs on shared correct answers. The comparison measures the combined effect of sampling and stopping. It cannot separate those three settings or establish response to training.

### Results of the generation configuration comparison

The [paired comparison](https://github.com/marin-community/marin-logbooks/issues/172#issuecomment-8291254350) found that the v0.25 settings narrowed the generation gap by 25%. With those settings, v0.1 scored 247/256 with 116,816 generated tokens and v0.25 scored 242/256 with 193,413. The v0.25 model still opened reasoning on all 128 direct prompts. Two failed algebra questions accounted for 69% of the remaining gap in generated tokens. These results motivate tracking both direct mode adherence and unusually long replies after training.

### Box025 checkpoint verification

The v0.25 Boxperiod coordinator and all four training workers completed successfully. The training record contains 17 finite losses from one execution and the final step-16 export passed verification. The model configuration and weight index match the v0.1 Boxperiod export byte for byte. Training loss fell from 0.736 to 0.292. Use the trained v0.25 checkpoint for one matched practice run with the original v0.1 generation file, tokenizer, seeds and reasoning modes. Compare the changes from each untrained control using the protocol above. Keep the alternative sampling experiment separate.

### Matched Boxperiod results

The [paired results](https://github.com/marin-community/marin-logbooks/issues/172#issuecomment-8291997189) favor starting from v0.1. With the same 17 updates, v0.1 went from 244 to 243 correct and v0.25 from 241 to 225. The v0.25 model reduced generation from 224,156 to 44,402 tokens. Its trained counterpart on v0.1 used 47,024 tokens. The v0.25 model lost 14 algebra answers on net and left 20 unmatched closing markers on GSM8K. Neither model cleared practice.

### 2027-01-01 Repair direct answer endings

Across six mixed RL training archives, 284 of 308 direct responses with marker faults still received a correct grade. In 296 of 308 the closing marker immediately preceded the answer box. [Boxfocus](#2026-12-31-boxfocus-practice-results) supervised the ending of worked examples from the original release and still had four stray closers. Test whether preserving the exact context that led the model to emit a stray closer helps Dualshort learn the transition.

[Repair](../../experiments/post_training/capabilities172/release_repair.py) uses only training draws from Dualshort, Dualmore, Dualmedian, Dualtail, Dualboth and Both13. Require a correct completed reply, a terminal box and an unchanged token prefix. Replace the stray marker after sentence punctuation with a space, regrade and supervise only the box transition through end of turn. Keep direct replies up to 128 tokens. Pair these with intact correct algebra draws up to 192 tokens, supervising the full reply. Use the shortest qualifying draw per question, deterministic hash selection and a fixed shuffle. The 560 training prompts were disjoint from monitor and practice prompts after normalizing whitespace, case and the added answer instruction.

The exported Dualshort tokenizer, tokenizer configuration and template matched the original release byte for byte. The independent preflight and preparation command produced identical bytes, SHA-256 `f2b2078084aa7ae4f3b0f604fea6e369876e891edbf34fc7e730d638e1a03660`. Each mode has 64 examples. The loss covers 400 direct and 5,262 algebra tokens. Equal example counts therefore give the algebra task more supervised tokens.

Run from Dualshort step 16 with a fresh optimizer, peak learning rate 1e-6, batch size 32 and one unpacked pass. Both coordinator and workers use interactive priority in Reno. Use the private study root, an output directory containing the exported tokenizer, and the pinned export as initializer.

```bash
module=experiments.post_training.capabilities172.release_repair
uv run --no-sync python -m "$module" prepare "$root" "$output"
uv run --no-sync python -m "$module" train --initializer "$initializer" --run
```

Require four successful training tasks, four finite losses in one execution and a verified step-3 export. Then compare the 256 first replies to Dualshort and the release under original decoding. Report direct marker faults, paired accuracy and token costs on shared successes. Keep all practice and release thresholds unchanged.

### Dualshort repair checkpoint verification

All four workers completed training. The four losses were finite and came from one execution. Training loss moved from 0.4473 on the first batch to 0.3815 on the last. The step-3 export contained all 79 weight shards and the expected parameter names. The practice preview verified 256 distinct request hashes and confirmed interactive priority for the coordinator and inference worker.

Use the same 256 prompts, generation settings, seeds and scoring as the original release. Compare the repair with its Dualshort starting point to measure the effect of four updates. Count unmatched reasoning markers on direct prompts separately from correctness. Compare token totals with the release and check savings on the questions both models answered correctly.

### Repair practice results

[Repair](https://github.com/marin-community/marin-logbooks/issues/172#issuecomment-8293475261) generated 40,393 tokens against the release’s 122,102. The ratio was 3.02× overall and 2.97× across 236 shared successes. It scored 241/256, three short of release. All 128 algebra replies had a single nonempty reasoning block, with 26,514 reasoning tokens. Three direct replies had unmatched closing markers, so the aggregate reasoning count is undefined. Four direct marker faults disappeared relative to Dualshort and two new ones appeared. Only two faults coincided with incorrect answers. Fixing both would still leave one accuracy loss. Keep the full suite closed.

### 2027-01-01 Risk selection

Test whether full correct solutions help recover accuracy while retaining compactness. Across the six mixed training archives used for Repair, 98 of 103 direct questions and 130 of 172 algebra questions with at least one completed, structurally valid wrong answer also had a short clean correct alternative. Use only these training questions. Rank each mode by wrong completed draws divided by all training draws, adding direct marker faults to the numerator on GSM. Count faults and wrong answers in disjoint categories. Break ties by a deterministic hash. Use the shortest qualifying correct response per question, capped at 128 tokens for direct and 192 for algebra.

[Risk](../../experiments/post_training/capabilities172/release_risk.py) takes 64 questions per mode. Regrade and supervise each entire assistant turn, including 4,707 direct and 6,406 algebra tokens. The training and held-out prompts were disjoint. The Repair export changes the default when the thinking option is absent. Set it explicitly for both modes. The exported and release tokenizer preparations matched the archived tokens and full assistant masks and produced identical training bytes, SHA-256 `fac294fcca9011427cf0ef8a31526b599cf6a6fbb2ef273960dc3beff7f90bec`.

Start from Repair step 3 with a fresh optimizer, peak learning rate 5e-7, batch size 32 and four updates. Use interactive priority for all jobs. Use the private study root and an output directory containing the exported tokenizer.

```bash
module=experiments.post_training.capabilities172.release_risk
uv run --no-sync python -m "$module" prepare "$root" "$output"
uv run --no-sync python -m "$module" train --initializer "$initializer" --run
```

Require four successful workers, four finite losses from a single execution and a verified step-3 export. Compare first replies against Repair and release under the original pinned tokenizer and generation settings. Keep the same practice gates for accuracy, length, marker integrity and savings on shared successes.

### Risk checkpoint verification

All four workers completed training. The four losses were finite and came from one execution. Training loss was 0.3658 on the first batch and 0.4512 on the last. The batches contained different questions. The step-3 export contained all 79 weight shards and the expected parameter names. The practice preview verified 256 distinct request hashes and confirmed interactive priority for the coordinator and inference worker.

Use the same 256 prompts, generation settings, seeds and scoring as the original release. Compare Risk with its Repair starting point to measure the effect of four updates. Count unmatched reasoning markers on direct prompts separately from correctness. Compare token totals with the release and check savings on the questions both models answered correctly.

### Risk practice results

[Risk](https://github.com/marin-community/marin-logbooks/issues/172#issuecomment-8294945131) scored 242/256 with 44,223 generated tokens. It recovered one algebra answer over Repair but spent 3,148 extra tokens on 124 shared algebra successes. Four direct answers contained stray closing markers. All four graded correct. The aggregate reasoning total remains undefined. Keep the release suite closed.

### 2027-01-02 Matched preferences

Use direct preference optimization (DPO) from Repair to test whether contrasting answers to the same training question can preserve accuracy and discourage unnecessary work. The labels come from grading, marker integrity and length. No human ratings enter the comparison.

[Pair preparation](../../experiments/post_training/capabilities172/preference_pairs.py) uses the same six mixed training archives as Repair. Take 48 separate prompts per group, regrade both alternatives and require exact prompt tokens and assistant masks. Normalize questions and exclude monitor and practice overlap. Never reuse a question across groups.

- On direct GSM and algebra separately, prefer a correct response over a wrong one within 0.8–1.25 times its length.
- For direct marker faults, prefer a space in place of the stray closing marker with all other text unchanged. Both replies must grade correct.
- On algebra, prefer a short correct solution over a correct alternative 1.5–2.5 times as long with identical final answer text.

The 192 pairs have 16,336 preferred and 19,100 rejected assistant tokens. The longest input on either side has 456 tokens. Both tokenizer checks agreed. The prepared file has SHA-256 `5752727fa9df2d44864faa93745087d2b4897ef3d673d8adc1e086dd689ae1b2`.

[Train](../../experiments/post_training/capabilities172/release_preference.py) with Repair step 3 as both initial policy and frozen reference, beta 0.1, peak learning rate 5e-7 and 12 batches of 16 pairs. Use eight nodes with eight H100s each to allow memory for the reference and initialization. Pad to 1,024 positions for 128 positions per context shard. Keep the 512-token pair preparation limit. The private study root includes the exported Repair tokenizer under the Risk preparation directory. Use an empty output directory and stage its verified file under the digest before training.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.preference_pairs "$root" "$output"
uv run --no-sync python -m experiments.post_training.capabilities172.release_preference --initializer "$initializer" --run
```

Require interactive priority throughout, eight successful workers, 12 finite losses in a single execution and a verified final policy export before practice. Check the initial DPO loss against log(2) and investigate deviations before interpreting training. Compare to Repair and release on the frozen 256 first replies. Keep all practice and release criteria unchanged.

### 2027-01-02. Memory failure during preference training

The first preference run failed in a training step. NCCL reported CUDA out of memory during an all-to-all collective. The coordinator and all eight training tasks had interactive priority. There is no verified policy to score from that run.

The revised run keeps the same 192 pairs, Repair initializer, reference, mesh, optimizer, batch size and 12 updates. The trainer drops its Python references to the random initial weights after constructing the training state so those weights can be freed when the loaded models replace them. The worker sets `XLA_CLIENT_MEM_FRACTION=0.70` and `NCCL_MAX_NCHANNELS=4` to leave more GPU memory for collectives and limit communication buffers. These changes address the failure together. They cannot identify the contribution of each change.

Use the training command above with the same input and the revised checkpoint version `2027.01.02.2`. The materialized configuration confirmed both worker settings and the unchanged batch schedule. Apply the same verification and practice criteria before considering a release evaluation.

### Preference checkpoint and initial loss audit

All eight workers completed the revised run at interactive priority. One execution recorded 12 finite losses. The step-11 policy export contained all 79 nonempty weight shards and the expected 502 parameter names.

**The initial loss diagnostic failed.** The first batch had loss 0.689450, which differs from log(2) by −0.003697. The diagnostic tolerance was 0.001. All eight workers initialized from Repair without resuming and each read all 79 verified Repair shards twice. Both models used the same source, yet their mean chosen-minus-rejected log probability margins differed by 0.075039 before the first update. Multiplying by beta gives 0.007504, consistent with the recorded reward difference. The cause of that forward-pass difference remains unresolved. The last batch had loss 0.631431 on different questions. These losses do not establish a training benefit.

The [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) measures the exported checkpoint directly. The preview verified 256 distinct request hashes, the pinned generation settings and interactive priority for both coordinator and inference worker. Compare first replies with Repair and the matched release. Report correctness, marker integrity, token totals and savings on shared successes. Keep the initial discrepancy visible when interpreting any difference from Repair.

### 2027-01-02 Preference practice results

The [step-11 checkpoint](#preference-checkpoint-and-initial-loss-audit) passed the reasoning and formatting checks on the [mixed practice panel](#2026-12-29-practice-protocol-before-seeing-candidate-grades). It missed the accuracy target by four answers and exceeded the generated-token budget by 1,262. Keep the full comparison on hold.

| Model | Algebra /128 | Direct GSM8K /128 | Total /256 | Reasoning tokens | Generated tokens | Malformed |
|---|---:|---:|---:|---:|---:|---:|
| Release | 128 | 116 | 244 | 92,114 | 122,102 | 0 |
| Repair | 124 | 117 | 241 | Undefined | 40,393 | 3 |
| Preference | 124 | 116 | 240 | 28,877 | 41,962 | 0 |

All 256 first replies matched their requests. Both usage totals reconciled and an independent audit reproduced the generated-token counts. The preference checkpoint produced one nonempty leading reasoning block on each algebra question and no markers on direct questions. There were no cutoffs, empty replies or unclosed blocks.

Relative to release, reasoning was 3.19× shorter and generation was 2.91× shorter. On 235 shared successes, reasoning fell from 80,612 to 25,859 tokens and generation from 105,273 to 36,417. Direct GSM8K gained five answers and lost five. All four net losses were on algebra.

Relative to Repair, the checkpoint gained six answers and lost seven. It saved 951 tokens across the 234 questions both solved. Two algebra questions together cost 2,759 extra tokens, one newly correct and one still wrong. Seven of the eight replies longer than 512 tokens were correct. This makes a uniform length cap risky. The [initial loss discrepancy](#preference-checkpoint-and-initial-loss-audit) remains unresolved, so the comparison describes checkpoint behavior without isolating the effect of preference training.

### 2027-01-02 Longpair training protocol

Can the preference checkpoint avoid long algebra detours while retaining correct answers? The first preference pass limited each alternative to 384 response tokens. This continuation includes contrasts beyond 512 tokens without imposing a generation cap.

[Prepare the pairs](../../experiments/post_training/capabilities172/long_preferences.py) from the same six verified training archives. Exclude all 192 questions from the preceding preference pass and keep the monitor and practice questions held out. Regrade both responses, verify the tokenizer and assistant masks and require each side including its prompt to fit in 1,024 positions. Use at most 320 response tokens for the preferred algebra answer and 128 for direct GSM8K.

| Comparison | Eligible questions before deduplication across groups | Selected |
|---|---:|---:|
| Correct algebra vs incorrect over 512 tokens | 18 | 16 |
| Correct vs incorrect algebra of similar length | 84 | 20 |
| Correct vs incorrect direct GSM8K of similar length | 12 | 12 |
| Shorter algebra vs correct over 512 tokens with the same final box | 66 | 16 |

Similar length means a rejected-to-preferred response length ratio from 0.8 to 1.25. Only 12 unused GSM8K questions qualified. Allocate the other four slots to length-matched algebra. The 64 distinct pairs have SHA-256 `100b3beff939d2c77b2d9adef22b658492447082fdcc5acb35748b1ee4895c1f`.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.long_preferences "$root" "$output"
uv run --no-sync python -m experiments.post_training.capabilities172.release_preference --initializer "$initializer" --run
```

Use a new output directory, stage its verified file under the digest in the longpair input directory, and use the preceding step-11 export for both models. Run four updates of 16 pairs with a fresh optimizer, beta 0.1, peak learning rate 5e-7 and the same eight-node configuration. Require interactive priority throughout. Before the first gradient, compare all policy weights at compute precision to the frozen reference and stop on any mismatch. Record initial loss against log(2) separately using the previous 0.001 diagnostic tolerance. Equal weights alone cannot establish identical forward computations.

Require the weight comparison, eight successful workers, four finite losses in one execution and a verified step-3 policy export before practice. Investigate any initial loss discrepancy. Compare the same 256 first replies against the starting checkpoint and release, including shared successes and the cost and correctness of replies longer than 512 tokens. Keep the practice and release criteria unchanged.

### Longpair export and initial loss audit

All eight workers completed the four updates at interactive priority. One execution recorded four finite losses. The step-3 policy export contained 79 nonempty weight shards and the expected 502 parameter names.

**The weights matched and the initial loss diagnostic failed.** All eight workers verified identical policy and reference weights at compute precision before the first gradient. The initial loss was 0.679083, or 0.014064 below log(2), outside the 0.001 tolerance. The mean chosen-minus-rejected log probability margin was 40.19381 for the policy and 39.89641 for the reference. With beta 0.1 that difference predicts the observed mean reward gap of 0.02974.

The logs show a single cross-entropy implementation, batched XLA. Its ordinary and differentiated forward paths call the same loss function. That leaves the source of the discrepancy unresolved. The final loss of 0.693037 comes from a different batch. We cannot infer a training benefit from this loss comparison.

The [practice protocol](#2026-12-29-practice-protocol-before-seeing-candidate-grades) compares the exported policy with the starting step-11 checkpoint and the matched release. The preview verified 256 distinct requests, pinned generation settings and interactive priority for the coordinator and inference worker. Measure first-reply accuracy, marker integrity, token totals and savings on shared successes. Report cost and correctness separately for replies longer than 512 tokens.

### 2027-01-02 Longpair practice results

**Longpair missed the practice gate.** It gained one correct answer over the starting checkpoint, used 677 more tokens and introduced a stray closing marker on an otherwise correct direct answer. Keep the 23-task evaluation on hold.

| Checkpoint | Algebra /128 | Direct GSM8K /128 | Correct /256 | Reasoning tokens | Generated tokens | Malformed |
|---|---:|---:|---:|---:|---:|---:|
| Matched release | 128 | 116 | 244 | 92,114 | 122,102 | 0 |
| Preference | 124 | 116 | 240 | 28,877 | 41,962 | 0 |
| Longpair | 124 | 117 | 241 | Undefined | 42,639 | 1 |

All 256 first replies matched their requests. The independent audit reproduced the generated totals. No reply was empty, truncated or left a reasoning block open. All 128 algebra replies had one valid leading block, totaling 29,828 reasoning tokens. The malformed direct reply prevents a combined reasoning comparison.

Longpair gained four answers and lost seven against release. Generation was 2.86× shorter overall and 2.73× shorter on the 237 questions both solved (99,819 vs 36,562 tokens). On the 124 shared algebra successes, reasoning fell from 74,472 to 26,459 tokens, a 2.81× reduction.

Against Preference, Longpair gained four answers and lost three. On their 237 shared successes, algebra cost 490 extra tokens and direct answers saved 368. The longer replies grew more frequent despite a lower maximum.

| Replies over 512 tokens | Count | Correct | Generated tokens | Maximum |
|---|---:|---:|---:|---:|
| Preference | 8 | 7 | 11,869 | 3,784 |
| Longpair | 11 | 8 | 13,670 | 2,684 |

Eight of ten long algebra replies were correct. The one long direct reply was incorrect. The [initial loss discrepancy](#longpair-export-and-initial-loss-audit) limits attribution. This checkpoint gave no evidence of a reduction in the total cost of long replies.

### 2027-01-02 Prefsolve training protocol

Can fresh on-policy updates shorten correct answers while preserving the clean marker behavior of the [preference checkpoint](#2027-01-02-preference-practice-results)? Longpair increased the cost of replies over 512 tokens. Return to the step-11 preference export and measure its own baseline before training. The initial preference loss discrepancy remains unresolved.

[Prefsolve](../../experiments/post_training/capabilities172/release_length.py) starts a fresh optimizer and repeats Dualboth’s 16 updates with seed 1721231. Both modes charge for length relative to the shortest clean success in fully solved groups. Use the same scorer, sampling settings and unchanged evaluation rewards. Compare with Dualboth to study sensitivity to the starting policy. Differences include all intervening training.

Only step 16 can advance. Apply the [mixed stopping criteria](#2027-01-01-continue-the-mixed-stopping-trial). Require at least 141/144 algebra and 63/64 direct correct, neither below step zero, no direct marker faults, at most two algebra boundary faults and at most two cutoffs. Generated and reasoning totals must each beat step zero and the Dualshort reference of 31,336 and 24,608 tokens. Replay training groups and charges, compare first and last four updates for sampled marker faults and long replies, and report paired changes on shared successes. Keep the practice and release gates unchanged.

The staged 560 training and 208 monitor rows matched Dualboth exactly. All 39 targeted tests passed. Preflight verified the model against the export manifest, matched the SkyRL recipe and checked interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm prefsolve --version 2027.01.02.4
uv run --no-sync python -m "$module" --arm prefsolve --version 2027.01.02.4 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-02 Prefsolve monitor results

**Prefsolve shortened correct algebra replies but missed the step-16 gate.** The endpoint needed 141 algebra and 63 direct successes, with at most two algebra boundary faults and two cutoffs. Three algebra responses reached the monitor limit without closing the reasoning block. Skip practice and the release suite for this checkpoint.

| Greedy monitor | Algebra /144 | Direct GSM8K /64 | Generated tokens | Reasoning tokens | Cutoffs | Direct marker faults |
|---|---:|---:|---:|---:|---:|---:|
| Dualshort step 16 | 141 | 63 | 31,336 | 24,608 | 2 | 0 |
| Dualboth step 16 | 140 | 62 | 29,055 | 22,994 | 2 | 0 |
| Prefsolve step 0 | 139 | 63 | 29,174 | 23,003 | 2 | 0 |
| Prefsolve step 16 | 139 | 62 | 28,390 | 22,138 | 3 | 0 |

The 137 algebra questions solved at both endpoints used 20,007 tokens before training and 18,702 after. Two answers recovered and two previously correct answers became cutoffs. The 62 shared direct successes saved ten tokens. One direct answer regressed. The net saving across all 208 questions was 784 tokens.

All 16 training panels matched Dualboth. On 138 algebra questions both final policies solved, Prefsolve used 1,869 fewer tokens. On 61 shared direct successes, it used 123 more. The training histories differ, so this comparison cannot isolate a preference-training effect.

Replay reproduced the grades for all 11,728 records and the length costs for 2,048 training groups. Of 8,192 sampled training replies, 5,232 incurred a length cost. Direct marker faults fell from 5/684 in the first four updates to 2/696 in the last four. Direct replies over 512 tokens rose from zero to two. Algebra boundary faults rose from 11/1,364 to 13/1,352. Algebra replies over 512 tokens rose from 113 to 129, consuming 150,518 then 185,567 tokens.

The training limit was 4,096 tokens and the monitor limit was 1,024. Of 197 sampled algebra replies longer than 1,024 tokens, 116 earned a correct grade. In 59 groups a reply over 1,024 tokens had a clean correct alternative within that budget. The existing length rule applied to 38 of those groups. This is a training diagnostic. The matched release generation settings remain fixed.

### 2027-01-02 Prefbudget training protocol

Does a shorter training budget reduce algebra cutoffs without losing clean successes? The [Prefsolve replay](#2027-01-02-prefsolve-monitor-results) lets us count the clean correct replies that would exceed a candidate limit, holding sampled lengths and grades fixed.

| Candidate limit | Clean algebra successes above limit | Groups losing every clean success | Groups with both a clean success within limit and a longer sibling |
|---|---:|---:|---:|
| 1,024 | 115 | 19 | 59 |
| 2,048 | 26 | 5 | 20 |

These counts cover 1,344 training groups of four. They measure exposure to the limit and cannot predict resampled answers. Choose 2,048 to preserve more successful examples. No clean direct success exceeded either limit.

[Prefbudget](../../experiments/post_training/capabilities172/release_length.py) starts from the same step-11 preference export as Prefsolve. Halve the training completion limit from 4,096 to 2,048 and reduce the request window from 5,120 to 3,072 to keep 1,024 prompt tokens available. Hold the 1,024-token greedy monitor, seed 1721231, fresh optimizer, 16 updates, split, grading and length charges fixed. Compare both endpoints to their own step zero and report the paired differences between final policies.

Only step 16 can advance. Apply the [mixed stopping criteria](#2027-01-01-continue-the-mixed-stopping-trial). Require at least 141/144 algebra and 63/64 direct correct, neither below step zero, no direct marker faults, at most two algebra boundary faults and at most two cutoffs. Generated and reasoning totals must each beat step zero and the Dualshort reference of 31,336 and 24,608 tokens. Replay training groups and charges, compare first and last four updates for sampled marker faults and long replies, and report paired changes on shared successes. Keep the practice and release gates unchanged.

The staged 560 training and 208 monitor rows matched Prefsolve exactly. All 40 targeted tests passed. Preflight verified the model against the export manifest, matched every SkyRL field outside the two training limits and checked interactive priority for the coordinator, five training nodes and four export nodes. Each GPU node uses eight H100s in Reno. Training has a two-hour limit.

```bash
module=experiments.post_training.capabilities172.release_length
uv run --no-sync python -m "$module" --arm prefbudget --version 2027.01.02.5
uv run --no-sync python -m "$module" --arm prefbudget --version 2027.01.02.5 --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/172 --run
```

### 2027-01-02 Prefbudget monitor results

**Halving the training budget did not reduce monitor cutoffs.** Prefbudget finished with three, the same as Prefsolve. It met the direct accuracy and token targets but missed the 141/144 algebra requirement and the limits of two cutoffs and two algebra boundary faults. Skip practice and release evaluation for this checkpoint.

| Greedy monitor | Algebra /144 | Direct GSM8K /64 | Generated tokens | Reasoning tokens | Cutoffs | Direct marker faults |
|---|---:|---:|---:|---:|---:|---:|
| Dualshort step 16 | 141 | 63 | 31,336 | 24,608 | 2 | 0 |
| Prefsolve step 0 | 139 | 63 | 29,174 | 23,003 | 2 | 0 |
| Prefsolve step 16 | 139 | 62 | 28,390 | 22,138 | 3 | 0 |
| Prefbudget step 0 | 139 | 63 | 28,410 | 22,208 | 2 | 0 |
| Prefbudget step 16 | 136 | 63 | 26,627 | 20,891 | 3 | 0 |

From step zero, Prefbudget lost three algebra answers and recovered none. One became a cutoff and two finished with incorrect answers. The two initial cutoffs persisted. All direct grades stayed the same. The 136 shared algebra successes used 19,861 then 18,027 tokens. The 63 shared direct successes used 4,807 then 4,355. That saves 2,286 tokens on shared successes and 1,783 overall.

All 16 training panels matched [Prefsolve](#2027-01-02-prefsolve-monitor-results). At step 16 Prefbudget lost three algebra answers and gained one direct answer relative to Prefsolve. It saved 1,130 tokens on 136 shared algebra successes and 409 on 62 shared direct successes. The same initial policy already varied by 764 generated tokens between runs. Four algebra grades flipped at step zero, two each way. Only 142 of 208 initial replies were identical token for token. The small final accuracy difference is difficult to attribute to the training budget alone.

Replay matched all 11,728 grades and reproduced the length penalties across 2,048 training groups. All responses respected the 2,048 training and 1,024 monitor token limits. Training cutoffs increased from 36 to 99 compared with Prefsolve. Among 5,376 algebra draws, 200 exceeded 1,024 tokens, compared with 197 for Prefsolve.

From the first four updates to the last four, sampled algebra boundary faults went from 31/1,364 to 31/1,352 and replies over 512 tokens from 109 to 126. Direct marker faults fell from 4/684 to 2/696 and direct replies over 512 tokens from two to zero.

## 2027-01-02 Does Prefmem transfer beyond the development panel?

Freeze training and compare the unmodified release with the existing Prefmem export. The two short online runs lost accuracy on the monitor, and the initial grades varied even with identical weights. Before another update, measure whether the length saving generalizes and whether losses concentrate on harder math or direct answers.

Use 128 new questions from each of eight training splits, each with two draws. Use the same question, mode and seed for both models. Enable thinking on MATH algebra, intermediate algebra, counting and probability, and number theory. Disable it on GSM8K, ARC-Challenge, BoolQ and WinoGrande XL. Keep the practice settings of temperature 1, top-p 1, 32,768 output tokens and 16 concurrent requests. Use seed 9172000 plus zero-based request index. Ship only request options and group sizes. Collect the first response once per request with the existing metered worker.

Use the existing verified practice inputs and the following Hugging Face parquet files. For each directory take train-00000-of-00001.parquet. For ARC, BoolQ and WinoGrande also take validation-00000-of-00001.parquet for exclusions.

| Repository | Revision | Directory → local stem |
| --- | --- | --- |
| EleutherAI/hendrycks_math | 21a5633873b6a120296cce3e2df9d5550074f4a3 | intermediate_algebra → intermediate, counting_and_probability → counting, number_theory → number_theory |
| allenai/ai2_arc | 210d026faf9955653af8916fad021475a3f00453 | ARC-Challenge → science |
| google/boolq | 35b264d03638db9f4ce671b711558bf7ff0f80d5 | data → boolq |
| allenai/winogrande | 01e74176c63542e6b0bcb004dcdea22d94fb67b5 | winogrande_xl → wino |

Append _val for validation and .parquet for all files. Exclude repeated normalized question stems and matches to the worked training and practice prompts, MATH500, GSM8K test and the three validation splits. This does not rule out pretraining exposure or semantic overlap. Use a private directory and umask 077.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.breadth "$BREADTH" "$PRACTICE" "$MATH_TEST" "$GSM_TEST"
# Run release_practice.collect_groups(batch, options, destination, groups) once per arm.
# Save verified records under release and prefmem inside the private directory.
uv run --no-sync python -m experiments.post_training.capabilities172.breadth_report "$BREADTH" --window first
```

The panel SHA-256 is 2ceb19aa2c09b84a7fe2587d020a013dcd675a3b477c2881152cd833b5a543ce. The ordered requests SHA-256 is c3d9ceb55634d5ac9b1b83fb71a0ed824e33f31ce121d3d6b165619407e21bad. Use the practice graders on math and GSM8K. Require just the option letter or yes/no on choices, ignoring case, surrounding whitespace and one terminal period or exclamation mark. Count cutoffs as failures. Retain every generated token, and withhold reasoning ratios where boundaries are malformed.

The primary comparison is the paired difference in accuracy across equally weighted subjects. Report the 95% interval from 10,000 bootstrap samples within subjects with both draws kept together. Break down the two modes, repeated losses and savings on jointly correct answers. Subject comparisons are exploratory. If losses persist across draws, first distinguish incomplete answers and format errors from wrong answers before changing training. If accuracy holds but length savings disappear outside algebra, prioritize coverage of compact correct demonstrations. If the interval spans zero, avoid claiming equivalence. This diagnostic cannot qualify a checkpoint for the release suite or estimate Figure 2 rank. The original practice and release requirements stand.

### 2027-01-02 Recover only unissued requests after one HTTP 502

The original release worker logged 1,151 successful completions and one HTTP 502. Other requests succeeded immediately before and after the failure. The coordinator exited after the in-flight batch drained. The private store contains exactly the first 1,152 consecutive claims, 1,151 matching responses and all eight first-draw counter windows. The only unanswered claim was in the second algebra window. The cause of the HTTP error is unresolved.

Preserve the first draw as the complete eight-subject comparison. Report it separately. Exclude the entire second algebra window from both models because its counters never closed. Preserve the partial records and never resubmit a claimed request. For a paired replication on the other seven subjects, continue the release arm with only the 896 unclaimed requests. Use the original ordered options starting at zero-based position 1152, including the original seeds, and the seven group sizes starting at position 9. Give the same metered collector a new private destination. Its local index zero corresponds to global index 1152. Require the same release identity, prompt tokens matching Prefmem and fresh counter windows on that worker.

Report the seven-subject two-draw comparison separately with the original paired bootstrap. The planned eight-subject two-draw estimate is unavailable. Do not pool incomplete draws, silently impute missing answers or treat this diagnostic as a release result.

Save the continuation in the private directory as `tail-release`. Use `--window first` for the eight-subject comparison. For the replication use `--window replication` to select the same seven subjects on both draws. Check the prompt IDs and claims against the original request positions before interpreting either report.

### 2027-01-02 First draw across eight subjects

**Hold Prefmem.** The [matched diagnostic](#2027-01-02-does-prefmem-transfer-beyond-the-development-panel) lost 212 correct answers on 1,024 distinct questions, down 20.70 percentage points (paired 95% bootstrap interval −22.95 to −18.46). Generated tokens fell 2.48×. On the 604 questions both models solved, generated tokens fell from 759,567 to 348,656, a 2.18× reduction. Neither the accuracy nor the length result supports promotion.

| Subject | Release correct /128 | Prefmem correct /128 | Release generated | Prefmem generated |
| --- | ---: | ---: | ---: | ---: |
| Algebra | 126 | 123 | 66,132 | 20,744 |
| Intermediate algebra | 123 | 109 | 567,203 | 258,748 |
| Counting and probability | 120 | 111 | 304,594 | 117,974 |
| Number theory | 124 | 119 | 331,939 | 112,018 |
| GSM8K | 120 | 121 | 26,169 | 10,454 |
| ARC-Challenge | 80 | 1 | 1,601 | 1,079 |
| BoolQ | 102 | 31 | 398 | 1,527 |
| WinoGrande | 35 | 3 | 1,740 | 1,388 |
| **Total** | **830** | **618** | **1,299,776** | **523,932** |

**Choice formatting accounts for most of the observed gap.** Only 44/384 Prefmem replies followed the requested form, compared with 272/384 for release. Of 183 losses, 180 were outside that form. We ran a post hoc sensitivity check accepting a single terminal boxed option in both arms. Prefmem emitted 288 such replies, including 213 correct options. Release emitted one, which was correct. This recovered 138 of the 183 losses. Choice scores under that alternative rule would be 248 vs 218, putting both models at 831/1,024 overall. The rule was chosen after observing failures, permits preceding text and does not establish equivalent accuracy. The original grades stand. Reproduce the check on verified records with the [format diagnostic](../../experiments/post_training/capabilities172/breadth_format.py).

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.breadth_format "$BREADTH" --window first
```

**Math accuracy also fell.** On 512 questions with thinking enabled, Prefmem scored 462 against 493, down 6.05 points (95% interval −8.79 to −3.52). It gained 10 answers and lost 41. All 41 losses finished with a boxed response that failed the math grader. Prefmem had no cutoffs in this draw. Release had five. Reasoning fell from 1,252,370 to 504,685 tokens on these four subjects, a 2.48× reduction. Intermediate algebra alone accounts for 14 of the 31 net math losses. Generated tokens on shared math successes fell only 2.17×.

The first-draw records matched their claims, prompt token IDs and server counters. An independent token audit found four malformed direct responses on release and two on Prefmem. Withhold whole-panel reasoning ratios. One Prefmem reply triggered a markup heuristic. Neither model made a structured tool call. This panel uses custom training-split questions and grading. It cannot estimate Figure 2 mean rank.

Keep training frozen through the seven-subject replication. If the pattern repeats, test whether compact math supervision can preserve the requested direct format. The [Repair selection rule](../../experiments/post_training/capabilities172/release_repair.py) required terminal boxes on all 64 direct examples. The [preference pair builder](../../experiments/post_training/capabilities172/preference_pairs.py) also selected boxed endings in both direct groups. This suggests a source of format transfer without isolating which training stage introduced it. Extra pressure on output length alone does not address the math regressions.

### 2027-01-02 Two draws confirm format and hard math losses

**Do not promote Prefmem.** The [seven-subject replication](#2027-01-02-recover-only-unissued-requests-after-one-http-502) includes 896 distinct questions with two paired draws each. It reuses the seven intact subjects from the first draw. All 896 continuation requests had a unique claim and matching response. Prompt token IDs, seeds, worker counters and independent token counts matched. The interrupted second algebra group is excluded from both models. The original eight-subject two-draw estimate remains unavailable.

| Group | Release correct | Prefmem correct | Release generated | Prefmem generated |
| --- | ---: | ---: | ---: | ---: |
| Intermediate algebra | 247/256 | 223/256 | 1,115,893 | 521,529 |
| Counting and probability | 244/256 | 222/256 | 593,991 | 263,739 |
| Number theory | 249/256 | 242/256 | 669,710 | 258,247 |
| GSM8K | 238/256 | 242/256 | 51,432 | 21,408 |
| Three choice tasks | 442/768 | 66/768 | 7,962 | 7,415 |
| **All seven** | **1,420/1,792** | **995/1,792** | **2,438,988** | **1,072,338** |

Accuracy fell 23.72 percentage points (paired 95% interval −25.78 to −21.71). The differences were −23.33 and −24.11 points on the two draws. Prefmem lost 136 questions on both draws and gained three on both. Generation fell 2.27× overall and 2.25× on the 968 shared successes. There were 10 malformed responses on release and seven on Prefmem. One release fault affected thinking, so neither the whole panel nor the combined math subset supports an exact reasoning ratio.

**Choice format.** Of 379 losses on choice tasks, 370 failed the requested format. Prefmem emitted a single terminal boxed option 568 times vs twice for release. The [post hoc sensitivity check](#2027-01-02-first-draw-across-eight-subjects) recovered 280 losses. Counting those boxes for both models would give 1,426 vs 1,422 overall. This aggregate hides the math loss and changes the grading rule. Keep the strict scores.

**Hard math.** Prefmem solved 687/768 vs 740/768 with thinking enabled, a drop of 6.90 points (paired 95% interval −9.51 to −4.43). It gained 16 and lost 69. All 69 losses were completed replies with a box that failed grading. Prefmem hit one cutoff vs seven on release. The following exploratory split uses the source MATH difficulty labels.

| Level | Attempts | Release correct | Prefmem correct | Release generated | Prefmem generated |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 34 | 34 | 33 | 10,540 | 2,846 |
| 2 | 98 | 98 | 97 | 67,151 | 21,011 |
| 3 | 164 | 161 | 156 | 182,488 | 55,211 |
| 4 | 178 | 178 | 162 | 323,824 | 109,598 |
| 5 | 294 | 269 | 239 | 1,795,591 | 854,849 |

Levels 4 and 5 accounted for 46 of 53 net math losses. Level 5 alone exceeded the 793,198 generated tokens that would represent a threefold reduction on all three math subjects combined. Even eliminating every token from the three choice tasks would save only 7,415 of the 259,342 excess tokens across seven subjects.

**Could better selection alone suffice?** As a post hoc upper bound, allow a grader to choose one of the two existing Prefmem replies for each of the 384 math questions, ignoring the cost of the other. Always choosing the shorter response, breaking ties in favor of correct answers, would score 335/384 in 334,829 tokens. Even with unlimited tokens and perfect information, only 367 questions had a correct reply in either draw. Matching the release mean would require 370 correct in at most 396,599 tokens. This bound applies to these saved draws only. It is not a proposed inference policy.

Reproduce with the [paired report](../../experiments/post_training/capabilities172/breadth_report.py) and [format diagnostic](../../experiments/post_training/capabilities172/breadth_format.py). Keep the three pinned MATH training files in the private directory for the difficulty split.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.breadth_report "$BREADTH" --window replication
uv run --no-sync python -m experiments.post_training.capabilities172.breadth_format "$BREADTH" --window replication
```

**Next decision.** Stop increasing uniform length penalties on Prefmem. Start from the original release and check whether disjoint training data can provide concise, verified solutions at levels 4 and 5. Preserve plain answers on direct tasks with explicit format instructions and examples. Compare against the same math training without those format examples, keeping the update budget and math exposure fixed. Check new held-out math accuracy, generated and reasoning totals, and instruction compliance before considering a longer optimization run. Keep these diagnostic questions out of training. The existing practice gates and full Figure 2 comparison still apply.

### 2027-01-02 Hardmix offline feasibility

Can a new fit learn compact solutions on the harder math subjects without imposing boxed answers on direct requests? The [paired diagnostic](#2027-01-02-two-draws-confirm-format-and-hard-math-losses) motivates two changes. Use source worked solutions from intermediate algebra, counting and probability, and number theory. Keep direct GSM8K solutions in plain text. Start from the unmodified release so that the comparison does not inherit Prefmem's preference for boxes.

The [preparation code](../../experiments/post_training/capabilities172/hardmix.py) reconstructs the original breadth panel and checks its hash. It excludes the same duplicate stems, test and validation templates, prior worked training prompts (including the mixed RL monitor), practice and breadth questions. These checks cover normalized question templates, not semantic overlap or pretraining. Filter out control markers, diagrams and labels that fail the matching grader. This checks label compatibility without independently validating the source derivations.

Within each subject and difficulty level, order the eligible questions by salted SHA-256. Reserve 32 questions at each of levels 4 and 5 per MATH subject plus 64 GSM8K questions before filtering for length. From the remainder select 64 level-4 and 96 level-5 examples per MATH subject plus 160 plain GSM8K examples. Cap training responses at 512 tokens including boundaries, with 2,048 tokens for the complete exchange. Require exact agreement with the generation prefix, mode-specific boundaries, decoded response and assistant loss mask. These are training filters only. Do not shorten the generation budget at evaluation.

Use the pinned breadth and practice inputs above. Create a fresh private output directory and set umask 077.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.hardmix \
  "$BREADTH" "$PRACTICE" "$MATH_TEST" "$GSM_TEST" "$OUTPUT"
```

The proposed control uses the same math prompts and responses in the same positions for both runs. Reserve 128 additional positions for identical nonmath questions, with either a natural full-sentence answer or an explicit short-format instruction and literal answer. Match the underlying labels, domains, update count, initialization, ordering and optimizer. Measure differences in supervised token counts as part of the intervention. Separate the held-out format check from both training arms. Use the same decoding and strict scoring for every checkpoint. Do not use the post hoc boxed-option rule to select a model.

This is a design and data check. Neither arm has been trained. Require a verified private file for each arm and a frozen held-out format panel before any launch. Keep the original practice and release criteria.

### 2027-01-02 Hardmix input and monitor checks

**Both inputs passed the offline checks.** After reserving the monitor and filtering for label compatibility, length and rendering, the harder math pools retained 441 intermediate algebra, 221 counting and probability, and 306 number theory solutions. The shared block contains 480 of these plus 160 direct GSM8K solutions. Its 640 supervised replies total 127,696 tokens, with a maximum of 510. These counts supersede the preliminary length-only estimates. A passing answer check does not certify the reasoning steps.

[Build the two arms](../../experiments/post_training/capabilities172/hardmix_format.py) from the private outputs of the preceding step. The same 128 ARC-Challenge training questions appear in both arms. Use 64 four-way questions balanced across letters. For 64 other items ask whether a proposed option is correct, with 32 positive and 32 negative labels. The sentence arm requests one complete sentence. The literal arm requests only the letter or yes/no. A common shuffle with seed 1720102 puts the 640 byte-identical math rows at the same positions in each file. Both have 768 rows and a maximum context of 858 tokens. Sentence has 128,592 supervised tokens and literal has 127,952. The comparison changes both instruction and target style, with a 640-token difference in supervision.

The [monitor](../../experiments/post_training/capabilities172/hardmix_monitor.py) contains 64 held-out items per subject across the three hard math subjects, GSM8K, ARC-Challenge, BoolQ and WinoGrande. Select ARC monitor questions before deriving any training variants. Reserve BoolQ and WinoGrande for transfer. A separate comparison of normalized question stems after removing format suffixes found no overlap with training or the previous practice and breadth panels. Keep target labels local.

```bash
module=experiments.post_training.capabilities172
uv run --no-sync python -m "$module.hardmix_format" \
  "$BREADTH" "$PRACTICE" "$MATH_TEST" "$GSM_TEST" "$OUTPUT"
uv run --no-sync python -m "$module.hardmix_monitor" prepare "$OUTPUT"
# After verifying model identities and first-response captures
uv run --no-sync python -m "$module.hardmix_monitor" compare "$OUTPUT" "$CONTROL" "$CANDIDATE"
```

| Private input | SHA-256 |
| --- | --- |
| Shared math | 934acafa028a6f4ab0643574d9cd14afd129e1f52117ef642125514fc2ad369e |
| Math monitor | 6e484ccaa288f8735e065f82623f017da2d775cde7751dea083c93a36a923b08 |
| Sentence | 99e18e23d7d354cec2c251d53f6e8e5bce5f3698a0529da48499d540c1c12173 |
| Literal | 0d8dfcab5d5d4e499e2306e019f8680c96df9b55262430c16bac4268cd71db82 |
| Full monitor | 3565e941786bdaee65ed94242a0fc2c9ccb8b448aa2b4e57b2b448a704b543fe |
| Ordered requests | f91256cde6754865b5be3cab93846c1bb9d33b14174fcfe11725c389a905a28a |

**Measure the unmodified release first.** Use the pinned metered collector on one interactive worker with seven consecutive windows of 64 first replies. Keep the breadth generation settings and seed 172010200 plus the zero-based position, identical across arms. Reconcile each window against the native server and compare prompt token IDs before scoring. Keep the strict choice grader. Count compliance even when a valid option is wrong. Report correct counts, paired gains and losses and both token totals on all replies and shared successes. Withhold affected reasoning ratios on malformed boundaries.

The main comparison between trained arms is the number of correctly formatted replies among 192 choice questions. Report accuracy on those same questions and performance on the 192 hard math and 64 direct GSM8K questions separately. A gain in formatting cannot compensate for lost math accuracy. This small monitor cannot establish release eligibility. Keep the original practice gates and 23-task comparison. No cluster experiment has run on these inputs yet.

### 2027-01-02 Hardmix baseline and training plan

**The original v0.1 release got 185 of 192 hard math questions right and spent 98.1% of its generated tokens there.** Only seven additional math answers could improve its score. In contrast, 57 of the 192 choice replies failed the requested format. We should measure whether teaching the literal format transfers to new subjects without sacrificing math accuracy.

All seven windows reconciled with the server. The monitor recorded one first reply per question and verified all 448 prompt token sequences. The release scored 342/448, including 101/192 on strict choice grading. It generated 764,144 tokens. Four replies hit the length limit and three replies had unclosed reasoning. Six malformed boundaries prevent an exact overall reasoning count. Each row below covers 64 questions. A dash means an undefined reasoning count or an inapplicable format check.

| Subject | Correct | Format compliant | Generated tokens | Reasoning tokens | Cutoffs | Malformed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate algebra | 62 | — | 326,561 | 321,988 | 1 | 0 |
| Counting and probability | 60 | — | 260,367 | — | 2 | 1 |
| Number theory | 63 | — | 162,799 | 160,473 | 1 | 0 |
| GSM8K | 56 | — | 12,015 | 0 | 0 | 0 |
| ARC-Challenge | 32 | 41 | 1,068 | — | 0 | 1 |
| BoolQ | 46 | 62 | 393 | — | 0 | 1 |
| WinoGrande | 23 | 32 | 941 | — | 0 | 3 |

[Train both arms](../../experiments/post_training/capabilities172/hardmix_train.py) independently from the same pinned v0.1 release. Stage each private file under `hardmix-$style/$sha/verified.jsonl` relative to the study prefix. Verify the remote bytes before submission and the digest again on the coordinator. Use the shared assistant-only recipe, batch 32, sequence length 2,048, one unpacked pass and a peak learning rate of 1e-6. The earlier worked-solution run lost accuracy, so we chose a smaller peak rate and fewer updates for both arms. This experiment isolates the instruction and target style together. It cannot separate their effects or attribute a change from the earlier run to learning rate alone.

```bash
module=experiments.post_training.capabilities172.hardmix_train
uv run --no-sync python -m "$module" sentence --run
uv run --no-sync python -m "$module" literal --run
```

Submit each command on its own interactive coordinator with interactive training workers in Reno. Require four successful trainer tasks, 24 finite training losses in one execution and a verified terminal step-23 export per arm. Evaluate only those exports on the frozen requests with the baseline decoding settings. Report the paired changes in choice compliance, strict accuracy and token counts separately for each subject. The choice comparison has only two noncompliant BoolQ replies to recover, so report regressions there as well. Keep the existing practice criteria before any full Figure 2 evaluation.

### 2027-01-02 Hardmix paired results

**Keep literal choice supervision as a lead for formatting. Retire both checkpoints.** Compared with sentence training, literal training improved compliance on 39 choice questions and hurt it on four. Strict choice accuracy gained 31 answers and lost five. Hard math gained eight and lost 16. The literal fit still lost 25 math answers on net against the original release. Counting and probability accounted for 14 of those 25.

Both [fits](#2027-01-02-hardmix-baseline-and-training-plan) finished all four trainer tasks, with 24 finite losses in a single execution and 79 verified weight shards at step 23. Both used the release tokenizer and generation settings. The [comparison](../../experiments/post_training/capabilities172/hardmix_monitor.py) matched prompt token IDs across all three models on 448 first replies each. All 21 subject windows reconciled with server counters.

| Measure | Release | Sentence | Literal |
| --- | ---: | ---: | ---: |
| Correct /448 | 342 | 301 | 323 |
| Hard math /192 | 185 | 168 | 160 |
| Direct GSM8K /64 | 56 | 43 | 47 |
| Strict choices /192 | 101 | 90 | 116 |
| Compliant choices /192 | 135 | 114 | 149 |
| Generated tokens | 764,144 | 519,774 | 501,748 |
| Cutoffs | 4 | 1 | 2 |
| Unclosed reasoning | 3 | 5 | 11 |
| Malformed boundaries | 6 | 22 | 25 |

Literal reduced generation by a factor of 1.52 against release. On their 286 shared successes the factor was 1.40. Malformed boundaries prevent exact reasoning ratios overall and on each pair’s shared successes.

**Format transfer.** The columns count adherent replies out of 64, including wrong answers in the requested format. Gains and losses compare literal with sentence on the same questions.

| Subject | Release | Sentence | Literal | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 41 | 25 | 46 | 22 | 1 |
| BoolQ | 62 | 56 | 58 | 4 | 2 |
| WinoGrande | 32 | 33 | 45 | 13 | 1 |

The improvement carried over to WinoGrande, which supplied no training examples. On BoolQ, literal gained one compliant answer and lost five against release. This comparison changed both the instruction and the supervised answer style. Each fit used one training seed and each prompt had one draw.

**Paired accuracy and cost.** Each subject has 64 questions. Gains and losses refer to the second model relative to the first. Token cells give generated / reasoning tokens. A dash marks an undefined total. The last two columns use only questions both models answered correctly.

#### Release and Sentence

| Subject | Correct release / sentence | Gained / lost | Release tokens | Sentence tokens | Both correct | Shared release | Shared sentence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate algebra | 62 / 55 | 0 / 7 | 326,561 / 321,988 | 242,906 / — | 55 | 204,653 / 201,207 | 164,504 / — |
| Counting and probability | 60 / 53 | 2 / 9 | 260,367 / — | 154,013 / 151,850 | 51 | 147,714 / 145,818 | 109,157 / 107,101 |
| Number theory | 63 / 60 | 0 / 3 | 162,799 / 160,473 | 112,417 / — | 60 | 123,783 / 121,482 | 101,855 / — |
| GSM8K | 56 / 43 | 1 / 14 | 12,015 / 0 | 5,992 / — | 42 | 7,004 / 0 | 3,713 / — |
| ARC-Challenge | 32 / 21 | 3 / 14 | 1,068 / — | 2,459 / — | 18 | 38 / 0 | 38 / 0 |
| BoolQ | 46 / 44 | 7 / 9 | 393 / — | 590 / — | 37 | 84 / 0 | 83 / 0 |
| WinoGrande | 23 / 25 | 6 / 4 | 941 / — | 1,397 / — | 19 | 42 / 0 | 41 / 0 |
| All | 342 / 301 | 19 / 60 | 764,144 / — | 519,774 / — | 282 | 483,318 / 468,507 | 379,391 / — |

#### Release and Literal

| Subject | Correct release / literal | Gained / lost | Release tokens | Literal tokens | Both correct | Shared release | Shared literal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate algebra | 62 / 54 | 2 / 10 | 326,561 / 321,988 | 196,947 / — | 52 | 196,145 / 192,972 | 130,096 / 127,634 |
| Counting and probability | 60 / 46 | 1 / 15 | 260,367 / — | 162,857 / — | 45 | 139,456 / 138,210 | 95,088 / — |
| Number theory | 63 / 60 | 1 / 4 | 162,799 / 160,473 | 131,373 / — | 59 | 101,252 / 98,959 | 86,582 / — |
| GSM8K | 56 / 47 | 3 / 12 | 12,015 / 0 | 7,513 / — | 44 | 7,123 / 0 | 5,118 / — |
| ARC-Challenge | 32 / 36 | 9 / 5 | 1,068 / — | 1,463 / — | 27 | 56 / 0 | 54 / 0 |
| BoolQ | 46 / 49 | 8 / 5 | 393 / — | 429 / — | 41 | 94 / 0 | 88 / 0 |
| WinoGrande | 23 / 31 | 13 / 5 | 941 / — | 1,166 / — | 18 | 40 / 0 | 38 / 0 |
| All | 342 / 323 | 37 / 56 | 764,144 / — | 501,748 / — | 286 | 444,166 / 430,141 | 317,064 / — |

#### Sentence and Literal

| Subject | Correct sentence / literal | Gained / lost | Sentence tokens | Literal tokens | Both correct | Shared sentence | Shared literal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate algebra | 55 / 54 | 3 / 4 | 242,906 / — | 196,947 / — | 51 | 151,308 / 148,423 | 126,196 / 123,757 |
| Counting and probability | 53 / 46 | 2 / 9 | 154,013 / 151,850 | 162,857 / — | 44 | 93,679 / 92,611 | 81,994 / — |
| Number theory | 60 / 60 | 3 / 3 | 112,417 / — | 131,373 / — | 57 | 82,408 / — | 83,317 / — |
| GSM8K | 43 / 47 | 6 / 2 | 5,992 / — | 7,513 / — | 41 | 3,557 / — | 3,734 / — |
| ARC-Challenge | 21 / 36 | 17 / 2 | 2,459 / — | 1,463 / — | 19 | 40 / 0 | 39 / 0 |
| BoolQ | 44 / 49 | 6 / 1 | 590 / — | 429 / — | 43 | 95 / 0 | 92 / 0 |
| WinoGrande | 25 / 31 | 8 / 2 | 1,397 / — | 1,166 / — | 23 | 49 / 0 | 48 / 0 |
| All | 301 / 323 | 45 / 23 | 519,774 / — | 501,748 / — | 278 | 331,136 / — | 295,420 / — |

#### How much shorter would new solutions need to be?

A retrospective lower bound allows free selection among all three saved replies to each prompt. Taking the shortest regardless of correctness costs 352,631 tokens, already above the 254,714 allowed by a threefold reduction on this monitor. On hard math alone the minimum is 346,275, against a corresponding budget of 249,909. To retain 185 correct math answers, start from the shortest replies and buy the cheapest upgrades to a correct reply until 185 are correct. That costs at least 364,349 tokens. The bound applies only to these saved draws.

Even discarding the entire cost of the 32 wrong literal math answers would leave 341,826 tokens for its 160 correct math answers alone. Fixing termination or choice formatting cannot by itself close the gap.

**Could stopping at the first box be enough?** On the 192 hard math prompts, 188 release replies contained a literal `\boxed` command. Counting only generated tokens strictly before the token containing its first backslash costs 471,323 tokens. Give every reply without a box a cost of zero, credit every first box as correct and discard the seven most expensive replies for free. The cheapest 185 still cost 329,632 tokens, above the 249,909 math budget. The same optimistic calculation gives 282,530 for sentence and 244,782 for literal. This bound says nothing about whether an answer could have been inferred earlier. It only prices waiting for the marker in the recorded replies.

**Next decision.** Before another fit, test whether the release can finish correctly from a shorter reasoning prefix on separate training questions. Compare with the original completion on the same question, charge both prefix and newly generated ending, and account for the direct answer baseline. Treat forced endings as a diagnostic only. Keep monitor replies out of training and retain the strict grader, original practice gates and full 23-task release comparison. These monitor results do not estimate Figure 2 mean rank.

Reproduce the comparisons from the three verified private captures.

```bash
module=experiments.post_training.capabilities172.hardmix_monitor
uv run --no-sync python -m "$module" compare "$OUTPUT" "$OUTPUT/release" "$OUTPUT/sentence"
uv run --no-sync python -m "$module" compare "$OUTPUT" "$OUTPUT/release" "$OUTPUT/literal"
uv run --no-sync python -m "$module" compare "$OUTPUT" "$OUTPUT/sentence" "$OUTPUT/literal"
```

### 2027-01-02 Early finish feasibility and protocol

**Can release already answer hard math correctly after 1,024 reasoning tokens?** The [first-box bound](#how-much-shorter-would-new-solutions-need-to-be) rules out waiting for a box on the previous release draws. It leaves open whether the model could give the answer earlier if asked to finish. Test the frozen v0.1 release before investing in another fit. This is a diagnostic on training questions. No checkpoint or decoding change qualifies for release on this evidence.

**Offline checks.** Among 192 saved Hardmix release math replies, 61 had already closed before the intervention and 131 would have required a new ending. Every interrupted prefix had one leading opening marker and no nested opening. The matched template encodes each reasoning marker as one token. The 1,024-token allowance leaves room for both markers and a final answer within the previous math budget of about 1,302 generated tokens per question. Evaluate against the new panel's own unrestricted totals.

Use [the panel builder](../../experiments/post_training/capabilities172/early_finish.py) with the pinned breadth training sources, practice directory, test exclusions and private Hardmix directory. Keep private labels and original outputs local. The question packet has no targets. The six remaining pools after the source and exclusion checks contained 180 and 192 intermediate algebra questions, 15 and 57 counting and probability questions, and 33 and 126 number theory questions at Levels 4 and 5 respectively. Choose 12 Level 4 and 20 Level 5 questions per subject by a fixed question hash. This gives equal subject weights, identical difficulty mixes and windows divisible by 16. We also checked the 96 selected question templates against 23,104 records from 41 previous input and practice files after normalizing numbers, whitespace and case. No match was found. These checks do not establish absence from pretraining.

```bash
module=experiments.post_training.capabilities172.early_finish
uv run --no-sync python -m "$module" "$BREADTH" "$PRACTICE" "$MATH_TEST" "$GSM_TEST" "$HARDMIX" "$OUTPUT"
```

| Private input | SHA-256 |
| --- | --- |
| 96 questions and labels | 1f5f353fbddf535ec056458d47a70bbed04a2cdb80a4ad76049347d6c42db79b |
| Paired chat requests | 5c08dadf1d474c1f4f7a5f7070ecd2c5eafd643753db40a6834aa96f1acf09b8 |
| Expected prompt token IDs | e6fef8be8200090226bc4603477739ad17da0307fe12251a04ac1323f7a36115 |

**Freeze the comparisons before collecting replies.**

1. Collect one normal thinking completion and one direct completion per question with the unchanged math instruction. Use the practice decoding settings, a 32,768-token maximum and common seed 172010300 plus the zero-based question index. Verify all prompt token IDs against local rendering, request identities and server counts. Keep the direct condition separate because its prompt changes the thinking header.
2. For a thinking reply, inspect only the opening marker and the next 1,024 tokens. If already closed, keep that entire original reply in both continuation conditions. Otherwise retain exactly the opening marker and those 1,024 tokens. Require a valid single open span. Stop for an audit on unexpected prefixes and keep all 96 items in the denominator.
3. Resume twice from the original prompt IDs and retained tokens. In one condition append the single closing token before resuming. In the control resume without it. Keep the same sampling settings and seed 172010500 plus the question index for both new endings. Reduce the original maximum by the retained output length including any inserted marker. Check that the server received the exact requested IDs. Verify fresh generation counters separately from the reconstructed output. Count retained tokens, any inserted close and the entire new suffix once per reconstructed reply. Record extra collection costs separately.
4. Grade every reconstructed answer with the existing strict math grader. Report correct counts, gains and losses, malformed and unclosed spans, cutoffs, generated and reasoning totals on all questions and joint successes. Include results by subject and on the subset requiring continuation. Withhold exact reasoning ratios where malformed markers prevent measurement. Keep the unrestricted first draw as the reference. The resumed control measures how much changing the sampling path affects the comparison.

**Decision.** A case for learning earlier termination requires matching the unrestricted correct count with clean boundaries and at most one third of each token total. Check whether the retained reasoning improves on direct answers and whether restarting alone explains the result. If forced endings lose accuracy, inspect the paired losses against the resumed control before considering any training. Keep the existing practice and 23-task release criteria intact. Only offline checks have run so far.

### 2027-01-02 Early finish baseline and continuation inputs

**Thinking solved 88 of 96 questions, compared with 71 in direct mode.** The six server windows reconciled with the saved token IDs. All 192 prompts matched local rendering. The 96 unrestricted replies contained 530,879 generated and 526,400 reasoning tokens, including five unclosed cutoffs. No malformed boundaries were detected. The direct replies used 363,834 generated tokens with one cutoff and 43 malformed boundaries, so their exact reasoning total is undefined. Changing the thinking header alone missed the diagnostic target.

Keep the 23 naturally closed replies unchanged. The remaining 73 prefixes comprise 30 intermediate algebra, 21 counting and probability, and 22 number theory questions. [Build the pairs](../../experiments/post_training/capabilities172/early_finish.py) from the verified baseline folder with `continuations(directory)`. Write the result with `json.dumps(packet).encode()` in private storage. SHA-256 is `70499689d968d3b49ab0107f5179ecd585e9d317aefc7be262b98bac64866d74`.

The [collector](../../experiments/post_training/capabilities172/release_practice.py) checks the packet digest and uses the pinned release server's raw completions endpoint. Send the resumed control first and the forced close second in each pair, with identical seeds and no extra special tokens. Require exact prefix IDs returned by the server and separately reconcile the 60, 42 and 44 newly sampled endings in the three subject windows. Count the reconstructed replies as specified in the [protocol](#2027-01-02-early-finish-feasibility-and-protocol). Matching the unrestricted correct count requires at least 88 correct with at most 176,959 generated and 175,466 reasoning tokens for this diagnostic.

### 2027-01-02 Forced early endings lost accuracy and exceeded the budget

**Closing at 1,024 reasoning tokens solved 80/96, eight fewer than unrestricted Snowball v0.1.** The reconstructed replies used 420,563 generated tokens, 2.38 times the 176,959 budget. The 29 malformed replies prevent an exact reasoning comparison. The matched restart without an inserted close solved 91/96. Restarting alone does not explain the loss.

All 146 continuations matched the requested prefixes. Three server windows reconciled with 417,381 newly sampled control tokens and 329,224 newly sampled forced tokens. The [scorer](../../experiments/post_training/capabilities172/early_finish_report.py) counts each retained prefix once, charges the extra closing token and includes every suffix token. The 23 naturally finished replies carry over unchanged from native to both reconstructed arms. Direct uses its own chat header on all 96 questions.

| Arm | Correct | Generated | Reasoning | Malformed | Unclosed | Cutoffs | Empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 88 | 530,879 | 526,400 | 0 | 5 | 5 | 5 |
| Direct | 71 | 363,834 | — | 43 | 0 | 1 | 0 |
| Resumed | 91 | 508,647 | 502,847 | 0 | 2 | 2 | 2 |
| Forced | 80 | 420,563 | — | 29 | 2 | 0 | 2 |

A dash marks an unknown reasoning total. The table below shows correct counts for the full groups and for the questions that needed a new ending. Gains and losses compare forced with resumed on the same questions.

| Group | N | Native | Direct | Resumed | Forced | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate algebra | 32 | 30 | 25 | 32 | 24 | 0 | 8 |
| Counting and probability | 32 | 28 | 22 | 28 | 25 | 1 | 4 |
| Number theory | 32 | 30 | 24 | 31 | 31 | 0 | 0 |
| Total | 96 | 88 | 71 | 91 | 80 | 1 | 12 |
| Intermediate algebra continued | 30 | 28 | 23 | 30 | 22 | 0 | 8 |
| Counting and probability continued | 21 | 17 | 12 | 17 | 14 | 1 | 4 |
| Number theory continued | 22 | 20 | 14 | 21 | 21 | 0 | 0 |
| Total continued | 73 | 65 | 49 | 68 | 57 | 1 | 12 |

On the 73 continued questions, forcing the close beat direct by eight correct answers but cost 61,523 more generated tokens. It lost eight intermediate algebra answers and four counting answers against the matched restart and gained one counting answer. Number theory retained the same correct answers as the restart, at 121,392 generated tokens versus 123,870.

For each comparison below, gains and losses describe the second arm relative to the first. Token pairs cover only the questions both solved, in arm order. The full totals above include every failure.

| Group | First / second | Gained | Lost | Both correct | Generated | Reasoning |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All | native / direct | 1 | 18 | 70 | 230,996 / 220,717 | 226,912 / — |
| All | native / resumed | 4 | 1 | 87 | 316,936 / 322,769 | 312,498 / 317,028 |
| All | native / forced | 2 | 10 | 78 | 273,168 / 264,062 | 268,823 / — |
| All | direct / resumed | 20 | 0 | 71 | 246,297 / 272,597 | — / 267,815 |
| All | direct / forced | 17 | 8 | 63 | 182,256 / 211,622 | — / — |
| All | resumed / forced | 1 | 12 | 79 | 301,031 / 283,435 | 296,501 / — |
| Continued | native / direct | 1 | 17 | 48 | 214,992 / 199,913 | 211,966 / — |
| Continued | native / resumed | 4 | 1 | 64 | 300,495 / 306,328 | 297,127 / 301,657 |
| Continued | native / forced | 2 | 10 | 55 | 256,727 / 247,621 | 253,452 / — |
| Continued | direct / resumed | 19 | 0 | 49 | 225,493 / 256,593 | — / 252,869 |
| Continued | direct / forced | 16 | 8 | 41 | 161,452 / 195,618 | — / — |
| Continued | resumed / forced | 1 | 12 | 56 | 284,590 / 266,994 | 281,130 / — |

#### What would a boundary repair have to fix?

**The long outputs and lost answers occurred mostly on different questions.** This exploratory split uses the observed forced endings, so it cannot tell a model when to stop. Of 73 forced replies, 31 had malformed or unclosed markers. They used 318,729 generated tokens, 76% of the full panel cost. Four of the twelve losses against resumed occurred in this group. The other 42 had clean boundaries and no cutoffs. They solved 34 versus 42 for resumed, using 85,393 generated and 68,307 reasoning tokens. Even in this group, reasoning exceeded the retained 43,008 tokens by 25,299. The inserted close allowed further reasoning spans.

On the eight clean losses, native and direct each solved six. The forced replies used exactly 8,192 reasoning tokens in total, so none of those eight resumed thinking after the close. Across all twelve losses native solved nine and direct solved eight. A formatting repair that leaves the clean replies unchanged would have to solve **all 31** damaged replies to tie native accuracy, up from 23. The 23 unchanged successes and 34 clean successes account for the other 57. That leaves 75,125 generated tokens for those 31 replies after charging 16,441 for unchanged replies and 85,393 for clean continuations.

**Decision.** Do not train a fixed stopping rule or promote a checkpoint from this test. The next question is whether the model can learn shorter solutions on the questions where a clean early answer was wrong. Use independent training examples to check whether verified short solutions cover those difficulty levels and subjects before another fit. Preserve this panel for diagnosis only. The existing practice gates and matched 23-task Figure 2 criteria still apply.

Reproduce from the verified private captures under `release` and `resume/resume` in the panel directory. The report includes per-subject counts and costs for each arm, joint successes, all continued questions and the exploratory loss split.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.early_finish_report "$OUTPUT"
```

### 2027-01-02 Could perfect selection recover the early finish target?

**Even the cheapest 88 correct replies on distinct questions cost 201,626 generated tokens.** That exceeds the 176,959 budget by 24,667 tokens while giving the eight remaining questions zero cost. This optimistic calculation allows direct mode, malformed replies, knowledge of the correct grades and free choice among the four saved replies per question. The result rules out selection among these particular draws. It does not bound what another draw or a trained model could produce.

| Eligible replies | Questions with a correct reply | Cheapest 96 replies | Minimum for 88 correct on 96 | Minimum for 88 with free failures |
| --- | ---: | ---: | ---: | ---: |
| All four arms | 93 | 205,297 | 240,434 | 201,626 |
| All four, clean only | 92 | 228,060 | 266,973 | 227,945 |
| Original thinking header | 93 | 330,896 | 338,715 | 240,781 |
| Original thinking header, clean only | 92 | Infeasible | Infeasible | 247,951 |

Clean replies have nonempty answers, intact boundaries and no cutoff. Two questions lacked any clean reply under the original thinking header. Even the cheapest unrestricted choice for every question exceeded the generated budget before imposing an accuracy or reasoning constraint. These are diagnostic bounds on a training panel. They give no estimate of Figure 2 rank.

Reproduce with the [early finish scorer](../../experiments/post_training/capabilities172/early_finish_report.py) command above and inspect `hindsight`. The [cost calculation](../../experiments/post_training/capabilities172/breadth_report.py) takes the shortest reply per question, preferring correct replies on ties. It then pays the cheapest increases needed to reach 88 correct. For free failures it sums the 88 shortest per-question correct minima. A separate dynamic program that tracked minimum cost by number correct after each question reproduced every target cost and the infeasible case.

#### Coverage of the available training draws

The 18 local RL archives contained 121,344 training draws on 560 distinct prompts. All mapped to the verified training split, with 96,196 draws on 368 algebra prompts and 25,148 on 192 GSM8K prompts. None of the normalized question templates matched the pinned Level 4 and 5 training rows in intermediate algebra (769), counting and probability (442) or number theory (500). This measures direct question coverage. It cannot rule out shared techniques or semantic overlap.

**Next decision.** Before collecting new training data, estimate the yield of short, clean, correct native replies by subject and difficulty from the existing independent diagnostics. Check how often an additional draw covers a new question. Keep all diagnostic replies out of training. The prior [Hardmix fit](#2027-01-02-hardmix-paired-results) already tested short textbook solutions. Another fit needs evidence that a different source can supply useful examples.

Reproduce the coverage check locally with the private study root as the argument. Only aggregate counts are printed.

```python
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from experiments.post_training.capabilities172 import breadth, release_practice, release_worked

root = Path(sys.argv[1])
training = release_practice.training_questions((root / "practice/verified.jsonl").read_bytes())
lookup = {release_practice.request_options(item, i)["messages"][0]["content"]: item for i, item in enumerate(training)}
sources = sorted(root.glob("*/archived-rollouts.jsonl"))
seen = set()
counts = Counter()
for source in sources:
    with source.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["attempt"]["phase"] != "train":
                continue
            (conversation,) = record["conversations"]
            question, _ = conversation["messages"]
            text = question["message"]["content"]
            counts[lookup[text]["family"]] += 1
            seen.add(text)
print(len(sources), counts, Counter(lookup[q]["family"] for q in seen))
patterns = {release_worked.pattern(lookup[q]["question"]) for q in seen}
for subject in breadth.MATH[1:]:
    source = breadth.checked(root / "breadth" / f"{subject}.parquet", breadth.PINS[subject])
    rows = pq.read_table(source, columns=["problem", "level"]).to_pylist()
    for level in ("Level 4", "Level 5"):
        pool = [r for r in rows if r["level"] == level]
        assert pool
        print(subject, level, len(pool), sum(release_worked.pattern(r["problem"]) in patterns for r in pool))
```

### 2027-01-02 How often did a second native draw add a short correct solution?

**On 54 Level 5 intermediate algebra questions, only three first draws qualified at 1,302 generated tokens and the second draw added none.** Across the other two panels, four of 52 first draws qualified in this stratum. These data give little support for a broad second pass to collect short intermediate algebra examples.

Count a question once when the original v0.1 release produced a strictly correct, nonempty answer with positive reasoning, clean boundaries and no cutoff. Apply the three length screens after generation. They correspond to the Hardmix response limit, the numeric early finish allowance and the approximate Hardmix math budget per question. Here all three limits count **generated** tokens. None changes decoding. Each Breadth cell gives first-draw coverage plus newly covered questions on the second draw. The last two columns use only the first native draw on each separate panel.

| Subject and level | Breadth N | ≤512 | ≤1,024 | ≤1,302 | Hardmix ≤1,302 | Early finish ≤1,302 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate algebra 4 | 26 | 2 + 1 | 5 + 4 | 7 + 5 | 9/32 | 4/12 |
| Intermediate algebra 5 | 54 | 1 + 0 | 2 + 0 | 3 + 0 | 4/32 | 0/20 |
| Counting and probability 4 | 27 | 11 + 2 | 20 + 2 | 21 + 2 | 23/32 | 9/12 |
| Counting and probability 5 | 51 | 1 + 1 | 4 + 4 | 6 + 3 | 8/32 | 2/20 |
| Number theory 4 | 36 | 9 + 2 | 20 + 5 | 26 + 1 | 20/32 | 10/12 |
| Number theory 5 | 42 | 2 + 1 | 6 + 2 | 11 + 2 | 12/32 | 6/20 |
| Total | 236 | 26 + 7 | 57 + 17 | 74 + 13 | 76/192 | 31/96 |

The first Breadth draw spent 1,074,521 generated tokens on these questions. The second spent 1,044,894 and added 13 qualifying questions at 1,302 tokens, about 80,376 generated tokens per addition. At that limit two draws covered 62/89 Level 4 questions and 25/147 Level 5 questions. These are fixed-panel observations. A second draw could also improve a solution on a question already covered, which this count ignores.

Subtracting the [early finish panel](#2027-01-02-early-finish-feasibility-and-protocol) from its screened pools leaves at most 507 questions before any further exclusions. Intermediate algebra has 168 Level 4 and 172 Level 5 questions, counting has 3 and 37, and number theory has 21 and 106. The largest Level 5 pool had the lowest observed yield. Keep all three diagnostics out of training.

**Decision.** Skip a blanket second pass and another fit on the same source mix. Before investing in a new teacher, check how much the hard math diagnostic can tell us about the actual 23-task objective. Separate the contribution of math to rank from its share of generated tokens. Report missing token evidence explicitly. No change to the practice gates or matched release protocol follows from these length screens.

The [audit](../../experiments/post_training/capabilities172/native_yield.py) checks panel and tokenizer digests, disjoint normalized templates, model and request identities, prompt lengths across draws and generation counters. It uses the original seed offsets for the seven-subject Breadth continuation. Run against the verified private study directory.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.native_yield "$STUDY"
```

### 2027-01-02 How much do the two screened tasks affect Figure 2?

**The two tasks have 8.70% of the rank weight. Their share of full-suite token cost is unknown.** MATH500 and zero-shot GSM8K each have one vote among 23 tasks regardless of how many examples or tokens they use. The hard math training panels do not map directly to either published score.

The [replay](../../experiments/post_training/capabilities172/release_sensitivity.py) reproduced all 14 published mean ranks exactly. Substituting an identical control changed the release rank by zero. On each of 100,000 draws, counting higher scores plus half the tied peers and adding one reproduced the original campaign's Snowball mean across tasks. The two task means were 7.81033 for MATH500 and 6.29201 for zero-shot GSM8K. The other 21 averaged 8.22877. These descriptive means use double precision. Averaging the 23 task means gives 8.126370, slightly different from the campaign's float32 reduction. Use the original routine and **8.126357078552246** for the release decision.

#### Hypothetical changes to published scores

The table gives full 23-task mean rank, lower is better. Change only the indicated release scores, leave all 13 peers and every other task fixed, and preserve model order, seed and draw positions. Subtract absolute percentage points from the published scores of 96.2% and 91.4%, or set the specified scores to 100%. Recompute the binary adjusted SEM as `sqrt(p * (1 - p) / (n - 1)) / sqrt(0.9)` with the original 500 and 1,319 trials. The calculations describe hypothetical scores. No candidate was evaluated.

| Changed scores | Minus 1 point each | Minus 5 points each | Perfect |
| --- | ---: | ---: | ---: |
| MATH500 | 8.189163 | 8.290893 | 7.831075 |
| Zero-shot GSM8K | 8.153343 | 8.297472 | 7.896324 |
| Both | 8.216120 | 8.462212 | 7.600977 |

Losing one point on both tasks worsens the aggregate by 0.089763 if everything else stays fixed. Even perfect scores on both improve it by only 0.525380. A small change to MATH500 matters more than the same small change to GSM8K here. The order reverses at five points. This is why a percentage-point difference on a practice panel cannot be converted into a fixed rank penalty.

#### What the token measurements establish

In the [matched screen](#2026-12-29-the-packing-checkpoint-lost-11-answers-and-saved-39-of-generation), 50 MATH500 requests accounted for 105,730 of 127,400 release generated tokens (83.0%). The other 50 requests were zero-shot GSM8K. The [release meter](#2026-12-28-recover-the-first-release-screen-from-the-completed-clients) counted 104,903 MATH500 reasoning tokens. GSM8K reasoning was unresolved. The packing checkpoint used 77,839 generated tokens against a screen budget of 42,466, with invalid reasoning accounting. These equal-size samples give no full-suite token shares. Published trial counts and score uncertainties cannot supply the missing counts for full tasks, tool turns or cutoffs.

**Decision.** Keep the existing practice gates. Before another fit, check whether the release archives already provide aggregate generated and reasoning counts by task, with attributable request coverage. Mark any gaps and preserve the requirement for a matched release run. Avoid optimizing a single subject on the assumption that it dominates cost. No training or evaluation jobs were needed for this analysis.

Use the [pinned public snapshot](#2026-12-28-all-14-ranks-reproduce-exactly) and the same campaign environment.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.release_sensitivity "$root"
```

### 2027-01-02 Historical generation counters shift the training priority

**MATH500 and zero-shot GSM8K accounted for 1.09% of the generation recorded across the 21 successful runs.** The [two-task screen](#2026-12-29-the-packing-checkpoint-lost-11-answers-and-saved-39-of-generation) gave those tasks equal sample counts. Its 83% share for MATH500 was specific to that screen. Even eliminating all generation on both tasks would save only 1,360,652 of 124,711,945 tokens in the successful historical windows.

The [record audit](../../experiments/post_training/capabilities172/release_usage.py) follows the pinned Snowball cells to their original campaign records. All 23 run IDs and result locations matched. The model location and its configuration both identified the published checkpoint. The records named 23 distinct inference jobs. Two reads gave identical record digests. The original locations were accessible directly. The separate R2 copy could not be verified through the available storage configuration.

| Successful campaign windows | Recorded generation | Share of successful total |
| --- | ---: | ---: |
| OT-TBLite recovery | 36,197,155 | 29.02% |
| NUPA | 33,749,938 | 27.06% |
| MMLU-Pro | 17,507,218 | 14.04% |
| τ³ | 15,587,638 | 12.50% |
| MATH500 and zero-shot GSM8K | 1,360,652 | 1.09% |
| Other 15 successful tasks | 20,309,344 | 16.29% |
| Total | 124,711,945 | 100% |

**Two additional windows ended in infrastructure failure.** TB2 recovery recorded 27,455,430 generated tokens and SWE-bench Verified recorded 9,643,818. Their published scores use recovered statistics. Neither counter has been reconciled to the recovered trial set. The ranking still includes all 23 tasks. The 21-window subtotal above describes the recorded workload only.

**What remains unknown.** No record reports a reasoning-token total. Twenty-one have a nonempty coverage field, and none has an explicit timing interval. Separate job IDs do not establish one-to-one coverage of scored requests, tool turns, retries and warmups. As a cross-check, the original FineStore manifests had 21 seals and two unsealed results, the same two failed runs. The numeric completion-count column was entirely null in all 15 Evalchemy rollout tables. Agent step counts also differed from the server counters. For example, OT-TBLite's recorded steps sum to 23,396,279 versus 36,197,155 at the server. Do not combine these sources or treat a missing count as zero. Neither the matched generation denominator nor the reasoning denominator is established.

**Decision.** Pause further hard math sampling. First check which parts of the four largest successful windows a compact checkpoint can change under the frozen harness. Together they account for 82.62% of recorded successful generation. NUPA and MMLU-Pro alone account for 51,257,156 tokens, more than one third of the successful subtotal. Prioritize representative disjoint practice for long numerical and multiple-choice responses and check multi-turn costs. Keep the previous practice gates and require a fresh matched 23-task comparison for any release claim.

Reproduce the campaign counter table with read access to the original run metadata and the [pinned snapshot](#2026-12-28-all-14-ranks-reproduce-exactly). The digest of the ordered record hashes is `359540e8fb26357f49f2ca904e2fa738558e99131ac7bb2e4ce3bf0bb5700dd3`. The command reads only the adjacent run records and prints aggregate counts. The separate schema cross-check used the HEAD manifests, Parquet footers and only the scalar `completion_tokens` column.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.release_usage "$root"
```

### 2027-01-02 What the highest-volume tasks require

**The earlier choice diagnostic tested a different mode and grader from MMLU-Pro.** It measured compliance with literal answers while thinking was disabled. MMLU-Pro explicitly enables thinking, asks for a worked answer and extracts an option letter. The [earlier losses](#2027-01-02-does-prefmem-transfer-beyond-the-development-panel) remain valid for those direct instructions. They do not estimate performance on MMLU-Pro. The [historical counters](#2027-01-02-historical-generation-counters-shift-the-training-priority) put 51,257,156 generated tokens in NUPA and MMLU-Pro together, 41.1% of the successful subtotal.

The [campaign configuration](https://github.com/marin-community/marin/tree/75a5690b0ff2e1510d73e576649e3e059f06da9a/experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled) pins the two chat tasks to zero-shot generation. Its regular Snowball server uses 73,728 context tokens. The task windows below include prompts. They are not output caps. The [generation adapter](https://github.com/marin-community/evalchemy/blob/c1d5c62cdc3939b42f64411af44fd50716b53454/eval/robust_api.py#L721-L737) removes implicit temperature and seed settings before applying caller overrides. The local task code's zero temperature therefore does not establish greedy sampling. Preserve the [release sampling correction](https://github.com/marin-community/marin/issues/10283#issuecomment-6659903935) of temperature 1 and top-p 1 for these chat tasks. Check actual request settings again on live evaluation.

| Task | Pinned behavior | What to measure on disjoint practice |
| --- | --- | --- |
| NUPA5K-Loose | 73,664 task window. The model supplies the thinking default. The [scorer](https://github.com/marin-community/evalchemy/blob/c1d5c62cdc3939b42f64411af44fd50716b53454/eval/chat_benchmarks/NUPA-Loose/scorer.py) extracts a typed answer and compares digit components. | Separate wrong arithmetic, invalid final representation and unfinished generation. Include integer, decimal, fraction and scientific formats. |
| MMLU-Pro | 65,536 task window. Explicit thinking. The [grader](https://github.com/marin-community/evalchemy/blob/c1d5c62cdc3939b42f64411af44fd50716b53454/eval/chat_benchmarks/MMLUPro/eval_instruct.py) checks answer phrases and falls back to a standalone option letter. | Report extracted correctness and literal format compliance separately. Keep the same options and order in each arm. |
| OT-TBLite recovery | Terminus-2 with a 32,768 input setting, three trial attempts and separate infrastructure retry rules. | Count all model turns and check final state. Record repeated actions, failures and unproductive turns. |
| τ³ | Pi via ACP with a user relay. The dedicated server has a 131,072 context and 32,768 output cap. | Track state changes, calls and final responses. Keep simulated users, tools and judges outside model generation totals. |

The two agent configurations do not prove which template parameters reached each turn. Test those paths separately. Do not infer agent reasoning totals from server counters. The following offline check verified that omitting the thinking flag and setting it to true give identical prompt IDs with the pinned tokenizer. Setting it to false changed the IDs in all four cases. This tests rendering only.

```python
from pathlib import Path
from levanter.tokenizers import load_tokenizer
from experiments.post_training.capabilities172 import breadth, hardmix, practice_report

root = Path("scratch/tokenizer")
for name, digest in (
    ("tokenizer.json", practice_report.TOKENIZER_SHA),
    ("tokenizer_config.json", hardmix.CONFIG_SHA),
    ("chat_template.jinja", hardmix.CHAT_SHA),
):
    breadth.checked(root / name, digest)
tok = load_tokenizer(str(root))
user = {"role": "user", "content": "Check the inventory."}
system = {"role": "system", "content": "Use the supplied inventory."}
tool = {"type": "function", "function": {"name": "inventory", "parameters": {"type": "object", "properties": {}}}}
call = {"role": "assistant", "content": "", "tool_calls": [
    {"id": "one", "type": "function", "function": {"name": "inventory", "arguments": {}}}
]}
reply = {"role": "tool", "tool_call_id": "one", "content": "Inventory checked."}
cases = [([user], []), ([system, user], []), ([user], [tool]), ([user, call, reply], [tool])]
for messages, tools in cases:
    encodings = [
        tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True, return_dict=False, **mode)
        for mode in ({}, {"enable_thinking": True}, {"enable_thinking": False})
    ]
    assert encodings[0] == encodings[1] and encodings[0] != encodings[2]
print(len(cases), "template checks passed")
```

#### Bounded practice design

Before further training, prepare 96 independent practice cases. Use 32 generated numerical questions balanced across the four representations and 32 knowledge questions from a disjoint training or development split with a fixed option order. Add 16 deterministic local command tasks and 16 simulated service dialogues with verifiable state. Use bounded local state machines without shell execution, external side effects or live benchmark problems. These exercises test transfer and cannot stand in for the official agents or graders.

Freeze the questions, exclusions, limits, grading tests and request settings before any collection. Begin with the release. Verify successful completion, boundaries, exact served prompts and reconciliation of generation counters before comparing one frozen checkpoint. Charge every turn including failures and report paired gains, losses and both token totals by family and on shared successes. Keep the four families separate because the sample counts do not reflect the release workload. Diagnose whether extra calls, long reasoning or long final answers account for generation. Preserve the existing 256-question practice gate and require a matched 23-task confirmation. No job was submitted for this design.

### 2027-01-02 First 64 transfer cases prepared offline

The [single-turn builder](../../experiments/post_training/capabilities172/transfer_single.py) produced 64 unique rendered requests. No model has answered these questions. The longest prompt used 215 tokens. Use the common 32,768 output cap and practice sampling settings with seed 172010400 plus the zero-based request index. The numerical requests leave thinking at the model default. The science requests explicitly enable thinking. The cap and deterministic seeds are for practice only.

- **Numerical.** Cross integer, decimal, fraction and scientific notation with addition and multiplication and four operand widths (4, 6, 8 and 10 digits). Check the 32 rendered expressions with rational arithmetic, reduced-fraction cross products and representation checks. This samples a subset of numerical operations and uses freshly generated operands.
- **Knowledge.** Select 32 ARC-Challenge training questions, eight per correct letter, preserving the displayed option order. Reuse the pinned Breadth exclusions and reconstruct the Hardmix split before rewriting instructions. A separate check matched the displayed options and labels to the original rows and compared normalized stems against 1,728 prior inputs from Breadth, the Hardmix monitor and both Hardmix training files. No selected stem matched. These four-option questions exercise extraction under thinking mode. They cannot establish MMLU-Pro accuracy or absence of pretraining overlap.

Rebuild in a new private output directory using the pinned Breadth sources and the previous private panels. Keep the targets local. Only the request packet is intended for the collector.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.transfer_single "$STUDY" "$MATH_TEST" "$GSM_TEST" "$OUTPUT"
```

| Private artifact | SHA-256 |
| --- | --- |
| Panel and labels | ec7fee4227679e15ddca7215db56a6552cc0acabc217833b48d689f56bfa89dc |
| Requests | 627aae7a3983a74679aefd485ad0c5e4a6649ee94b22342aad33a8847c44f012 |
| Expected prompt IDs | 02e46611398d68d122140420a2bad1796d3a48f9e6fbca5e94766f69e3a9d4bd |

Keep the [bounded design](#bounded-practice-design). Before collection, complete the two stateful families and test the grading and cost attribution rules. No change to the matched release criteria.

### 2027-01-02 Offline checks of the 32 stateful cases

The [simulator](../../experiments/post_training/capabilities172/transfer_state.py) completes the 96-case practice panel. No model has run on it. A scripted solver used only the user instructions and tool replies to complete all 32 episodes. Rendering every prefix before the next assistant turn produced 152 distinct prompts, at most 650 tokens each. Re-encoding the rendered text without extra special tokens reproduced the template token IDs. The check used the pinned tokenizer, default thinking, empty assistant content on tool calls and JSON argument strings. It checks local rendering only. Verify actual served prompts separately.

- **Workspace (16).** List the virtual files, read both inputs and create one report. Check the entire report, including the threshold boundary and sort order, and the final line count. The three commands operate only on in-memory state.
- **Service (16).** List offers, propose the cheapest feasible room, obtain explicit consent and book the approved code. Eight customers revise the party size before approval, requiring a different proposal. Check both the final reservation and the code returned to the customer. A deterministic tool relays the customer response.

Allow at most eight assistant turns including the final reply and 32,768 generated tokens in total per episode. Require one tool call per nonfinal turn. End an attempt on an invalid action, malformed call, exhausted budget or premature final reply and count all generated tokens through failure. Repeated reads spend turns. No retries or execution outside the simulator. These simple workflows test state retention and correct completion. They omit real terminal environments and open-ended customer behavior, so a pass cannot predict the full agent scores.

Reproduce the initial fixtures with `panel()` and the solving checks with [test_transfer_state.py](../../experiments/post_training/capabilities172/test_transfer_state.py). Hash the UTF-8 encoding of `json.dumps(rows, sort_keys=True, default=sorted)` in panel order.

| Private rows | SHA-256 |
| --- | --- |
| Initial states via `dataclasses.asdict(episode.state)` | 9cd783fa5468ea90855ab73ea59aaf85b0f3db6db3b29be0791a02ec1138fb6d |
| Initial messages and tools via `episode.initial()` | a3ea6a77d48373a9baf89b9857a2f8f8c6ead342a0bbada7f9b7c0d349c434ec |

Before collecting the release baseline, validate the single-turn graders and the multi-turn collector, including failed-turn accounting. Keep the [bounded practice design](#bounded-practice-design) and the original release gates.

### 2027-01-02 What the single-turn graders count

The [practice grader](../../experiments/post_training/capabilities172/transfer_grade.py) reports extraction, source correctness and literal agreement separately. Accept only a stopped, nonempty visible response with clean reasoning boundaries. Charge failed requests and give them zero credit. In particular, do not fall back to a reasoning-only completion. This is a practice restriction. It does not change official grading.

- **Numerical.** Use the [pinned source](https://github.com/marin-community/evalchemy/blob/c1d5c62cdc3939b42f64411af44fd50716b53454/eval/chat_benchmarks/NUPA-Loose/scorer.py) after SHA-256 verification. Its digit comparison ignores exponent signs and its repeated-reference recovery can credit two concatenated copies of a target. The local Taskcompendium extractor alone missed that recovery on all 32 doubled references. Preserve source correctness and also compare the stripped reply with the exact reference string. For a single bare number, compare its signed rational value separately. Report coverage of that diagnostic. Exclude unsupported forms, strings over 128 characters and exponents over three digits from that comparison.
- **Knowledge.** Reuse Taskcompendium’s MMLU-Pro extractor. Its letter matched the [pinned plain-text functions](https://github.com/marin-community/evalchemy/blob/c1d5c62cdc3939b42f64411af44fd50716b53454/eval/chat_benchmarks/MMLUPro/eval_instruct.py) on 1,280 constructed checks (32 labels × five prefixes × eight suffixes, with repetitions). A first answer phrase can take precedence over a later correction. The fallback can also credit the last standalone letter among alternatives. Literal agreement requires only the uppercase reference letter after stripping whitespace. This measures answer style because the practice prompt permits explanations.

All 64 reference strings passed both source and literal checks. Of 256 constructed numerical checks, all 32 doubled references and all eight scientific answers with reversed exponent signs received source credit. None of those 40 passed literal comparison. All eight sign changes failed signed equality. These are grader probes. They estimate neither model accuracy nor error frequency.

Reproduce the two numerical discrepancies with the pinned scorer file and the synthetic generator. No model or benchmark examples are required.

```bash
uv run --no-sync python - "$NUPA_SCORER" <<'PY'
import sys
from pathlib import Path
from experiments.post_training.capabilities172.release_meter import count_output
from experiments.post_training.capabilities172.transfer_grade import grade, load_nupa
from experiments.post_training.capabilities172.transfer_single import Form, numbers

scorer = load_nupa(Path(sys.argv[1]))
usage = count_output([20], "stop")
for row in numbers():
    target = row["target"]
    doubled = grade(row, target * 2, "stop", usage, scorer)
    assert doubled.correct and not doubled.literal
    if row["form"] == Form.SCIENTIFIC:
        flipped = grade(row, target.replace("e", "e-"), "stop", usage, scorer)
        assert flipped.correct and not flipped.literal and flipped.signed_equal is False
PY
```

Keep the practice metrics separate from the release aggregate. The next check is whether the collector can reconstruct each served turn and account for every generated token, including unsuccessful actions.

### 2027-01-02 Verify tool calls before changing state

The release [server configuration](https://github.com/marin-community/marin/blob/75a5690b0ff2e1510d73e576649e3e059f06da9a/experiments/evaluation/campaigns/eval-campaign-09-25-unlabeled/model-configs/open-athena-Snowball-Smartie-RL-2026.10.15.32-step14.yaml) selects Hermes. The pinned [Hermes parser](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/tool_parsers/hermes_tool_parser.py#L35-L113) can accept a JSON call missing its closing tag. The [chat server](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/entrypoints/openai/chat_completion/serving.py#L1067-L1100) can report `tool_calls` in place of a length stop. The [template preparation](https://github.com/marin-community/vllm/blob/01911be34fac8715347962a8d791ca34a879e01e/vllm/entrypoints/chat_utils.py) parses argument strings into objects before rendering.

The [practice episode driver](../../experiments/post_training/capabilities172/transfer_turn.py) requires one complete terminal call with unique keys matching the server action. It preserves the assistant prefix including reasoning, gives calls deterministic IDs and renders a copy of the history with parsed arguments. Require the server prompt IDs and counts to match before applying the action. A parsed call at the token cap without a stop token counts as a cutoff. Require exact reconciliation with the server meter before accepting any totals.

Use zero-based stateful case indices in panel order, then zero-based turn indices. Reserve eight slots per case and use seed `172010464 + 8 * case + turn`. Use automatic tool choice, default thinking, temperature and top-p of 1 and the remaining episode output budget on each turn. The driver charges each response before testing termination, including the final attempt on a failed case. It records a repeated action when a valid tool step leaves the simulated state unchanged.

An offline replay used scripted replies with a single synthetic reasoning token per turn and a terminal stop token. It matched 152 distinct expected prompt prefixes over 32 episodes, with a maximum of 662 tokens. It also stopped on an incomplete tool tag, premature answer, unclosed reasoning and an eight-turn loop. All four failures retained their usage. The [tests](../../experiments/post_training/capabilities172/test_transfer_turn.py) cover raw calls, prompt drift, cutoffs and counter mismatches. This verifies the local driver. Live transport, worker identity, native usage deltas and actual server rendering still need verification before a model comparison.

### 2027-01-02 Offline transport check across the four families

The [transfer collector](../../experiments/post_training/capabilities172/transfer_collect.py) uses the [practice meter](../../experiments/post_training/capabilities172/release_practice.py) and requires interactive priority. Its private input directory needs only `requests.json` from the [single-turn preparation](#2027-01-02-first-64-transfer-cases-prepared-offline) and the pinned `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. It verifies the files, the rendered single-turn prompt IDs, the initial simulated states and the initial tool requests before starting inference. The coordinator generates the simulated fixtures locally. The server receives only the current request.

Use a fresh private output directory per arm. Each request claims a slot before transmission. The collector saves replies before scoring and never resubmits claimed slots, even after an HTTP failure. The two single-turn families share one namespace and the simulated cases share another. Reconcile every turn within a separate server interval for each family, in order of numerical, knowledge, workspace and service.

A loopback HTTP test with scripted replies exercised the case collector at concurrency 16. The 96 cases used 216 distinct slots (32, 32, 80 and 72 respectively). All 32 scripted stateful sessions completed and all four usage totals matched the expected synthetic counts. Attempts to reuse the first slot in either namespace failed before transmission. The [transport tests](../../experiments/post_training/capabilities172/test_transfer_collect.py) also check that a failed request stays claimed and that the collector rejects a modified packet.

These counts exercise the client only. Before interpreting a live run, independently replay its stored claims and responses, check worker identity and reconcile each family against the actual server and native counters. No checkpoint comparison has been made on this panel.

### 2027-01-02 Launch the four-family transfer diagnostic

Start with Snowball v0.1 and compare the same 96 cases with the frozen Prefmem export used in the [breadth replication](#2027-01-02-two-draws-confirm-format-and-hard-math-losses). Prefmem shortened some math responses and lost accuracy across subjects. This comparison tests where its behavior transfers before choosing a new training mixture. The sample sizes are diagnostic and do not estimate each family's share of production generation.

The [archived collector](https://github.com/marin-community/marin-logbooks/commit/8191d31e2a27b3b47b04e399f3873bc9c3a45046) uses the pinned release checkout, tokenizer and sampling settings described above. Both previews required interactive priority on the coordinator and inference worker. The release run was submitted once. Hold the candidate until the release records and boundaries have been checked.

The [local replay](../../experiments/post_training/capabilities172/transfer_replay.py) requires an expected coordinator job and model, reconstructs every requested turn, verifies exact prompt IDs, checks saved episode outcomes and reconciles contiguous counter windows. It rejects missing, reused and extra records. Report each family separately with failures included. For a paired comparison also report gained and lost successes and costs on shared successes. Suppress reasoning totals for groups with malformed boundaries.

A scripted loopback replay verified 216 records across 96 cases and rejected three altered captures containing an extra claim, a gap between counter windows and a changed episode outcome respectively. These are local integrity checks. No model scores are available yet.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.transfer_replay \
    "$INPUTS" "$LABELS" "$NUPA_SCORER" \
    --release "$RELEASE_DIR" "$RELEASE_MODEL" "$RELEASE_JOB"
```

For the paired report add `--candidate "$CANDIDATE_DIR" "$CANDIDATE_MODEL" "$CANDIDATE_JOB"`. Keep the existing practice gates and matched 23-task confirmation.

### 2027-01-02 Release transfer results and boundary failures

Snowball v0.1 completed all 96 practice cases. The [replay](../../experiments/post_training/capabilities172/transfer_replay.py) verified 353 files, including 158 matching claims and replies, the initial model and coordinator identity, 32 episode summaries and four contiguous counter windows. Served prompt IDs matched. The original token IDs reconciled with every native generation delta. Both Iris jobs used interactive priority. The coordinator succeeded. Iris recorded the worker as killed with one preemption after all four windows were captured.

| Practice family | Correct | Model turns | Generated | Generated on successes | Reasoning | Cutoffs | Malformed | Unclosed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Numerical | 21/32 | 32 | 228,944 | 85,844 | 228,310 | 2 | 0 | 2 |
| Knowledge | 32/32 | 32 | 9,905 | 9,905 | 9,609 | 0 | 0 | 0 |
| Workspace | 6/16 | 50 | 52,908 | 7,100 | unknown | 1 | 3 | 2 |
| Service | 7/16 | 44 | 16,371 | 4,704 | unknown | 0 | 4 | 2 |

Cutoffs, unclosed traces and malformed boundaries can overlap. The numerical reasoning count includes all tokens inside unfinished traces through the cap. The two agent totals remain unknown because malformed traces make the boundaries ambiguous. The four families have different sampling weights from the blog suite.

**Numerical format.** The source scorer extracted 23 results and credited 21. Sixteen replies exactly matched their requested literal representation. All eight fraction cases received zero source credit and used 108,436 generated tokens. Seven finished. Six ended in a TeX fraction with the reference magnitude. This post hoc diagnostic compares unsigned integer ratios by exact rational arithmetic and permits trailing math delimiters, whitespace and periods. It ignores the sign and cannot establish a correct final answer. The requested representation was a reduced slash fraction. No grades changed.

**Tools.** Failed episodes used 57,475 of 69,279 generated tokens across the two simulations (83.0%). Ten episodes ended on invalid reasoning boundaries, six on invalid actions and three on wrong or premature final replies. Six of seven malformed turns occurred on the first request, before any simulated tool result or assistant history was added. A replay-only explanation cannot account for those six. The knowledge panel had no errors and cannot distinguish improvements at this sample size.

**Decision.** Keep the first captures and hold the paired Prefmem run because the clean-boundary requirement failed. Do not rerun the baseline or infer a threefold saving. Prioritize a disjoint training-data check for compact numerical replies in the requested representation and clean transitions from reasoning to tool calls. Require exact numeric values and successful simulated state changes when validating the training examples. Keep the 96 diagnostic cases out of training. The [release criteria](#2027-01-02-launch-the-four-family-transfer-diagnostic) remain unchanged.

### 2027-01-02 Offline fraction training check

The [fraction generator](../../experiments/post_training/capabilities172/transfer_fractions.py) prepared 256 new training examples after the release missed all eight fraction cases. Cross addition and multiplication with operand widths of 4, 6, 8 and 10 digits. Within each cell, half of the raw numerator and denominator pairs share a factor and half are already coprime. Balance four instruction wordings. Each worked reply computes the numerator, denominator and greatest common divisor, then returns the reduced slash fraction.

All 768 rational values across the inputs and targets are distinct and exclude the numerical diagnostic's fraction operands and targets. An offline check found no normalized prompt matches against 3,072 rows from Breadth, the Hardmix monitor, both Hardmix training files and the 64 single-turn transfer cases. It also checked each intermediate product, sum and divisor and found no shared values with the 34 distinct plain slash fractions extracted from those prompts. This narrow check cannot exclude overlap with other notation or pretraining.

[Exact cross products and coprimality](../../experiments/post_training/capabilities172/test_transfer_fractions.py) verified each final value. The pinned source grader accepted every canonical target. The chat preprocessor preserved the generation prefix and supervised only the complete assistant suffix, including both reasoning markers and the end of turn. The 256 examples contain 15,694 supervised tokens in total with at most 91 per reply. The private JSONL SHA-256 is `9731890e2f8f32153bd272e5f9f5f64b8ac9074355ca0d12a4a76a7fb2d08413`.

```bash
umask 077
uv run --no-sync python -m experiments.post_training.capabilities172.transfer_fractions "$TOKENIZER" "$OUTPUT_JSONL"
```

These checks establish data integrity only. The short calculations omit long multiplication steps, so test value accuracy separately from format compliance on unseen operands. Keep the existing transfer hold and practice gates. No model was trained or evaluated in this check.

### 2027-01-02 Offline multi-turn training check

[Generate synthetic practice](../../experiments/post_training/capabilities172/transfer_tools.py) for two workflows with different tools and prompts from the transfer monitor. [Independent replay](../../experiments/post_training/capabilities172/test_transfer_tools.py) verified 32 counter updates, 24 earliest eligible holds and 8 schedules requiring no change. Every schedule includes a departure exactly at the excluded cutoff. Varying the time gaps and number of eligible departures removes the fixed offset shortcut in the first draft.

The pinned tokenizer and Levanter chat preprocessor matched the serving prefix on all 216 assistant turns across 64 JSONL records. The loss mask covered each assistant reply through its end marker and excluded user and tool context. There were 5,902 supervised tokens and at most 466 total tokens per record. The private JSONL SHA-256 is `8762af7fa736fc4f01f49726ea69f465bc8cc8c27d4df1eb6f899fff926f07af`.

```bash
umask 077
uv run --no-sync python -m experiments.post_training.capabilities172.transfer_tools "$TOKENIZER" "$OUTPUT_JSONL"
```

This checks in-memory preprocessing after JSON decoding. Verify that the training reader preserves nested arguments and masks before training. The transfer hold and practice gates remain in effect. No model ran in this check.

### 2027-01-02 Mixed training reader and template parity

The default Snowball SFT recipe changed the input IDs on 64 of 320 synthetic records. The two templates differ in the default reasoning mode. The release tokenizer inserts `/think` when `enable_thinking` is absent. The launcher preset omits that instruction. The 64 tool examples omit the setting and the 256 fractions explicitly enable it.

The [offline reader check](../../experiments/post_training/capabilities172/transfer_reader.py) pins the release template in the SFT recipe. It reads one shuffled JSONL shard with the training URL reader, runs the local Levanter cache worker and loads ten batches of 32 with packing disabled. All 320 records preserved their nested fields, token IDs and assistant masks. The padded examples matched all shifted next-token weights, including zero loss on padding. There were 21,596 supervised positions. The longest conversation used 466 of 512 positions.

```bash
umask 077
JAX_PLATFORMS=cpu uv run --no-sync python -m experiments.post_training.capabilities172.transfer_reader \
    "$TOKENIZER" "$FRACTIONS_JSONL" "$TOOLS_JSONL"
```

Pin the same release template for training and export, and verify the exported tokenizer before evaluation. This finding concerns the proposed mixed data. It does not explain the release model's earlier errors. No model ran. Keep the transfer hold and all practice gates.

### 2027-01-02 Mixed pilot design and fresh arithmetic cases

Test whether compact supervision improves numerical answers and tool use on fresh inputs. Compare unmodified v0.1 with one final checkpoint initialized from v0.1. Use the [verified mixture and template](../../experiments/post_training/capabilities172/transfer_reader.py) for ten updates of 32 records, 512 positions, no packing and a learning rate of `1e-6`. Require one pass over all 320 records and verify the actual sampler before launch. This measures the combined intervention. It cannot attribute changes to either training source alone.

* [Fresh fractions](../../experiments/post_training/capabilities172/transfer_development.py) cross four widths, two operations and two reduction conditions with two cases per cell. [Independent arithmetic checks](../../experiments/post_training/capabilities172/test_transfer_development.py) verify exact reduced targets and exclude all 96 operand and result values from both training and the original fraction diagnostic. Report source credit, exact requested representation and signed rational equality separately. Count unparseable values separately. A formatting gain alone cannot establish improved arithmetic.
* Prepare two unseen simulated workflows with 16 episodes each. Include read-only outcomes and require both correct final state and answer. Track first-turn boundary failures separately. Freeze all cases, state transitions and graders before either model sees the panel.
* Run the fresh release control first. Match sampling, budgets, prompts, tool schemas, scorer and token accounting. Require complete replay and clean boundaries before proceeding. Retain failures in the totals. Report paired gains and losses by family and costs on joint successes. No second draw or checkpoint selection on this panel.
* Advance only if source accuracy and successful episode counts each hold or improve, with no invalid boundaries, empty replies or cutoffs and at least threefold reductions in both token totals across the panel. Report the two workflow scores separately. This screen is exploratory and gives no estimate of the blog aggregate.

The existing 256-question practice gate, broader regression checks and matched 23-task confirmation still apply. Prefmem stays on hold. The workflow panel, sampler check and launch configuration are pending. No model ran.

### 2027-01-02 Offline checks for the two development workflows

The [development generator](../../experiments/post_training/capabilities172/transfer_state.py) creates 16 asset audits and 16 parcel redirects. The prompts and function names are distinct from the original monitor and synthetic supervision. Both workflows use the same eight-turn limit and strict argument validation as the monitor.

* All audits include extra scans. Eight require reporting one missing asset. Eight require leaving the record unchanged. Reporting an asset that was present fails even if the final answer is correct.
* Four parcel quotes exceed the spending limit, four eligible redirects are declined and eight are approved. Four quotes equal the limit and require consultation. A redirect requires the correct destination and explicit consent.

[Scripted tests](../../experiments/post_training/capabilities172/test_transfer_workflows.py) exercised all 32 cases, including incorrect writes, premature actions and attempts to redirect without approval. These checks validate the simulator. No model scores are available. Preserve the original monitor separately and verify the new collector, replay and sampler before launching the pilot.

### 2027-01-02 One-pass sampler and tokenizer export check

The [local reader check](../../experiments/post_training/capabilities172/transfer_reader.py) now calls the Levanter training sampler with the launcher's seed and batch schedule. It compares each sampled pair of padded token IDs and shifted loss weights to the verified records. The ten batches of 32 produced the following coverage.

| Mixture block | Distinct records | Repeat draws | Omitted records |
| --- | ---: | ---: | ---: |
| Launcher default of 2,048 | 214 | 106 | 106 |
| Pilot block of 320 | 320 | 0 | 0 |

The sampler permutes positions within a block and wraps finite-source indices modulo the source length. Taking just 320 positions from a larger block allowed repeated records. Use `pilot_sampler` in the pilot training config and check its resolved block size before submission. These counts apply to this pilot and seed.

The local Hugging Face tokenizer save and template embedding path preserved the pinned release template in both the standalone file and tokenizer configuration. Verify the eventual checkpoint separately. The [reader command](#2027-01-02-mixed-training-reader-and-template-parity) reproduces both checks without model weights. No training or evaluation jobs ran.

### 2027-01-02 Offline pilot collection and replay

The [collector](../../experiments/post_training/capabilities172/transfer_collect.py) and [replay](../../experiments/post_training/capabilities172/transfer_replay.py) now select separate input fingerprints and counter windows for the original 96 cases and the 64-case pilot. The pilot orders 32 numerical cases, 16 audits and 16 parcel requests. The collector verifies the request packet, tokenizer, rendered prompts, workflow states and initial tool schemas. Labels stay with the local grader.

A scripted local server exercised 140 claimed requests across all 64 cases. Replay reconstructed every state transition and reconciled the three simulated counter windows. The original diagnostic loaded separately and rejected the pilot packet. These are software checks. No model ran.

```bash
umask 077
uv run --no-sync python -m experiments.post_training.capabilities172.transfer_development "$TOKENIZER" "$PRIVATE_OUTPUT"
```

Stage only `requests.json` and the three pinned tokenizer files in the private input directory. Select `study_name="pilot"` for the collector. After a verified capture, replay locally with the expected model and coordinator identity.

```bash
uv run --no-sync python -m experiments.post_training.capabilities172.transfer_replay \
    "$INPUTS" "$PRIVATE_OUTPUT/panel.json" "$NUPA_SCORER" --study pilot \
    --release "$RELEASE_DIR" "$RELEASE_MODEL" "$RELEASE_JOB"
```

The [mixed pilot gates](#2027-01-02-mixed-pilot-design-and-fresh-arithmetic-cases) remain in force. Keep the original diagnostic closed.

### 2027-01-02 Mixed pilot control stops at the boundary gate

The [frozen pilot](https://github.com/marin-community/marin-logbooks/commit/3a906119fb171c7cb8f1d677dbc00a952c271ee3) ran once on Snowball v0.1. Both coordinator and inference worker used interactive priority. The coordinator succeeded. Iris recorded one worker preemption and a killed final worker state. [Replay](../../experiments/post_training/capabilities172/transfer_replay.py) reconciled all 194 files, 79 requests and three contiguous generation windows, including unsuccessful cases. The 71 requests without cutoffs or boundary errors all had nonempty visible output.

| Fresh practice cases | Correct | Requests | Generated | Generated on successes | Reasoning | Cutoffs | Malformed | Unclosed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fractions | 20/32 | 32 | 465,951 | 190,380 | 465,478 | 3 | 0 | 3 |
| Asset audit | 3/16 | 23 | 35,445 | 2,089 | unknown | 0 | 1 | 1 |
| Parcel redirect | 3/16 | 24 | 29,469 | 942 | unknown | 0 | 1 | 2 |

The three fraction cutoffs also left reasoning open. The numerical source scorer extracted 24 results and credited 20. Nine matched the requested literal target. The separate signed rational check could parse 12 bare answers, of which nine were correct. The remaining 20 could not be assessed by that check. The workflows had five invalid reasoning outcomes and two wrong or premature answers in addition to the invalid actions below.

**First-turn tool failures.** All 19 invalid actions (10 audit, nine parcel) occurred before any tool feedback. They used 48,579 of 64,914 workflow tokens. For each such episode, split the first response token IDs immediately after the last closing reasoning marker and count tool-call opening tags on either side. All 19 contained an opening tag in reasoning. Nine had none after reasoning, eight had one and two had multiple. The server returned no parsed calls for four cases and multiple calls for 15. The worker logged JSON decoding errors in the Hermes parser. This association warrants checking the release parser on synthetic inputs. It cannot establish how many actions would succeed with a different parser.

**Decision.** Keep the original grades and all 530,865 generated tokens. Malformed boundaries prevent a combined reasoning total. Hold training and paired inference under the existing clean-boundary gate. No repeat, no threefold claim and no full-suite launch. Any future parser test must preserve the release scoring path for the matched comparison.
