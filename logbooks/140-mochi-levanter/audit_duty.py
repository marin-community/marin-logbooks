# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare complete online Mochi qualification receipts with the 64+128 control."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from finestore.rl.run_records import read_attempt_metrics
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.s3_compat import configure_coreweave_s3

from .warm_steps import summarize

CONTROL_ATTEMPT = "a90adef5b8cf"
CONTROL_SHA256 = "ab9cc11eb78cc8962b644bce23acccbace398289a5c320cef532774daeffa3ad"
UPDATES = range(1, 21)
EVALUATIONS = (10, 20)
DRAIN = "timing/eval_drain"
FIELDS = """
policy/step policy/policy_update_steps policy/skipped_steps policy/dropped policy/final_loss policy/grad_norm
policy/nonpadding policy/loss_tokens policy/trained_tokens policy/replayed_tokens policy/router_replay/hit_fraction
policy/router_replay/sentinel_fraction policy/compile_seconds policy/update_seconds consumed/sequences
async/performance/configured_policy_gpus async/performance/configured_inference_gpus vllm/num_engines
async/performance/consumed_loss_tokens async/performance/consumed_response_tokens rollout/token_age_max
timing/step timing/step_wall/evaluation timing/train_critic_and_policy timing/wait_for_generation_buffer
timing/sync_weights timing/expert_block_sync/install_seconds timing/verify_seconds
""".split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_launch(attempt, uid, child, inference):
    """Bind the expected GPU job to a successful, fresh 20-update run."""
    receipt, cfg = attempt.result, attempt.config
    require(receipt and cfg and uid and child, "Missing receipt or identity")
    run = cfg["run"]
    require(uid == attempt.attempt_id == run["attempt_id"] == receipt.attempt_id, "Attempt mismatch")
    require(run["id"] == attempt.run_id == receipt.run_id, "Run mismatch")
    require(child == attempt.iris_job_id == receipt.iris_job_id, "GPU job mismatch")
    require(child.rpartition("/")[0] == run["coordinator_iris_job_id"], "Coordinator mismatch")
    require(receipt.state == receipt.iris_job_state == "succeeded", "Expected successful GPU receipt")
    require(attempt.parent is None and attempt.resumed_step in (None, 0), "Checkpoint ancestry")
    allocation = cfg["iris"]["allocation"]
    require(allocation["gpu_variant"] == "GB200" and allocation["gpus_per_node"] == 4, "Expected GB200x4")
    require(inference in (128, 192) and allocation["num_nodes"] * 4 == 64 + inference, "Wrong allocation")
    trainer, gen = cfg["skyrl"]["trainer"], cfg["skyrl"]["generator"]
    place = trainer["placement"]
    require(
        place["policy_num_nodes"] == 16 and place["policy_num_gpus_per_node"] == 4 and not place["colocate_all"],
        "Wrong learner placement",
    )
    require(trainer["strategy"] == "levanter" and trainer["max_steps"] == 20, "Wrong strategy or steps")
    require(trainer["seed"] == run["seed"] == 20261020, "Wrong seed")
    require(
        trainer["max_prompt_length"] == 245_760 and gen["sampling_params"]["max_generate_length"] == 16_384,
        "Wrong context limits",
    )
    require(trainer["train_batch_size"] == trainer["policy_mini_batch_size"] == 32, "Expected 32 groups")
    require(trainer["update_epochs_per_batch"] == 1 and gen["n_samples_per_prompt"] == 8, "Wrong batch")
    require(gen["backend"] == "vllm" and gen["enforce_eager"] is False, "Wrong backend")
    require(
        gen["weight_sync_transport"] == "expert_block" and gen["expert_block_sync"]["verify"] is True,
        "Missing expert verification",
    )
    require(gen["num_inference_engines"] * 16 == inference, "Wrong replica count")
    for axis, size in (("tensor", 1), ("pipeline", 1), ("data", 16), ("expert", 16)):
        require(gen[f"inference_engine_{axis}_parallel_size"] == size, f"Unexpected {axis} parallelism")


def metric_names(step):
    return [*FIELDS, DRAIN] if step in EVALUATIONS else FIELDS


def check_step(row, i, uid, inference, age_limit):
    """Reject joined metrics from other attempts and inconsistent learner acknowledgments."""

    def check(ok, why):
        require(ok, f"Step {i}: {why}")

    check(row["step"] == i and row["attempt_id"] == uid, "wrong metric row")
    for key in metric_names(i):
        check(row["metric_attempt_ids"].get(key) == uid, f"missing or foreign {key}")
        value = row.get(key)
        check(type(value) in (float, int) and math.isfinite(value), f"invalid {key}")
        check(key == "policy/final_loss" or value >= 0, f"negative {key}")
    check(row["async/performance/configured_policy_gpus"] == 64, "wrong learner count")
    check(
        row["vllm/num_engines"] == row["async/performance/configured_inference_gpus"] == inference,
        "wrong DP reporter count",
    )
    check(row["policy/step"] == i and row["policy/policy_update_steps"] == 1, "wrong step or update count")
    check(row["policy/skipped_steps"] == row["policy/dropped"] == 0 and row["policy/grad_norm"] > 0, "invalid update")
    check(row["consumed/sequences"] == 256 and row["rollout/token_age_max"] <= age_limit, "wrong batch or age")
    trained, inputs = row["policy/trained_tokens"], row["policy/nonpadding"]
    check(0 < trained <= inputs and trained == int(trained) and inputs == int(inputs), "invalid token count")
    check(trained == row["policy/loss_tokens"] == row["async/performance/consumed_loss_tokens"], "loss count mismatch")
    check(
        row["policy/router_replay/hit_fraction"] == 1 and row["policy/router_replay/sentinel_fraction"] == 0,
        "incomplete route coverage",
    )
    check(
        row["policy/replayed_tokens"] == row["async/performance/consumed_response_tokens"] == trained,
        "expected unmasked, fully replayed responses",
    )
    evaluation = row["timing/step_wall/evaluation"]
    if i in EVALUATIONS:
        check(evaluation > 0 and row[DRAIN] <= evaluation, "rollout drain outside evaluation")
    else:
        check(evaluation == 0 and DRAIN not in row, "unexpected evaluation or drain")
    sync, train = row["timing/sync_weights"], row["timing/train_critic_and_policy"]
    install, verify = row["timing/expert_block_sync/install_seconds"], row["timing/verify_seconds"]
    check(min(install, verify) > 0 and sync >= install + verify, "invalid synchronization")
    check(
        row["policy/update_seconds"] > 0 and train >= row["policy/update_seconds"] + row["policy/compile_seconds"],
        "invalid learner timers",
    )
    check(
        row["timing/step"] >= evaluation + train + sync + row["timing/wait_for_generation_buffer"],
        "invalid step timers",
    )


def gap_seconds(path, child, steps):
    """Estimate 18 internal gaps from Finelog rollout-wait start times in one execution."""
    events = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in events if r["job_id"] == child and r["phase"] == "rollout_wait"]
    require(
        len(rows) == 20 and len({r["execution_uid"] for r in rows}) == 1 and rows[0]["execution_uid"],
        "Incomplete or mixed execution",
    )
    starts = {int(r["step"]): int(r["t0"]) for r in rows}
    require(set(starts) == set(UPDATES), "Expected one wait per update")
    gaps = [(starts[i + 1] - starts[i]) / 1000 - steps[i]["timing/step"] for i in range(2, 20)]
    require(min(gaps) >= -0.02, "Overlapping step windows beyond event timestamp uncertainty")
    return sum(gaps)


def analyze(attempt, steps, uid, child, inference, windows=None):
    check_launch(attempt, uid, child, inference)
    require(set(steps) == set(range(21)) and "policy/step" not in steps[0], "Expected steps 0 to 20")
    buffer = attempt.config["skyrl"]["trainer"]["rollout_buffer"]
    for i in UPDATES:
        check_step(steps[i], i, uid, inference, buffer["max_staleness_steps"])
    # Normalize every selected metric before checking the same control after retention or copying.
    selected = [{key: float(steps[i][key]) for key in metric_names(i)} for i in UPDATES]
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report = summarize({str(i): row for i, row in steps.items()})

    def total(key):
        return sum(steps[i][key] for i in range(2, 21))

    inputs = int(total("policy/nonpadding"))
    wall, incl = report["excluding_evaluation"], report["including_evaluation"]
    drain = sum(steps[i][DRAIN] for i in EVALUATIONS)
    with_drain = wall + drain
    update, compile_time = total("policy/update_seconds"), total("policy/compile_seconds")
    train = total("timing/train_critic_and_policy")
    install, verify = total("timing/expert_block_sync/install_seconds"), total("timing/verify_seconds")
    sync = total("timing/sync_weights")
    provenance = attempt.result.provenance or {}
    report.update(
        attempt=uid,
        metric_sha256=digest,
        learner_gpus=64,
        inference_gpus=inference,
        replica_count=inference // 16,
        source_commit=provenance.get("base_commit") or None,
        source_tree=provenance.get("tree_hash") or None,
        score_top_k=attempt.config["skyrl"]["generator"]["sampling_params"]["logprobs"],
        max_in_flight=buffer["max_in_flight"],
        batch_policy=buffer["batch_policy"],
        max_age_allowed=buffer["max_staleness_steps"],
        max_age_observed=max(steps[i]["rollout/token_age_max"] for i in range(2, 21)),
        nonpadding=inputs,
        learner_input_rate=inputs / update,
        update=update,
        compile=compile_time,
        train=train,
        other_train=train - update - compile_time,
        sync=sync,
        install=install,
        verify=verify,
        other_sync=sync - install - verify,
        other_step=wall - train - sync - report["buffer_wait"],
        evaluation=incl - wall,
        rollout_drain=drain,
        including_drain=with_drain,
        duty_percent=100 * update / wall,
        duty_including_drain_percent=100 * update / with_drain,
        tokens_per_second_including_drain=report["loss_tokens"] / with_drain,
        tokens_per_gpu_hour_including_drain=report["loss_tokens"] * 3600 / (report["gpus"] * with_drain),
        margin_to_half_including_drain_seconds=2 * update - with_drain,
        train_percent=100 * train / wall,
        duty_including_evaluation_percent=100 * update / incl,
        tokens_per_gpu_hour_including_evaluation=report["loss_tokens"] * 3600 / (report["gpus"] * incl),
        margin_to_half_seconds=2 * update - wall,
        gaps=None,
    )
    if windows:
        gap = gap_seconds(windows, child, steps)
        report.update(
            gaps=gap,
            duty_with_gaps_percent=100 * update / (wall + gap),
            duty_with_drain_and_gaps_percent=100 * update / (with_drain + gap),
            duty_with_eval_and_gaps_percent=100 * update / (incl + gap),
        )
    return report


def read(spec, inference, windows):
    root, uid, child = spec
    attempt = read_stored_skyrl_attempt(root)
    require(attempt and attempt.config and attempt.attempt_id == uid, "Missing or different attempt")
    inputs = attempt.config["inputs"]
    identities = [inputs["model"]["identity"], *(row["identity"] for row in inputs["train_data"])]
    require(len(identities) > 1 and all(identities), "Missing model or train identity")
    steps = read_attempt_metrics(attempt.config["artifacts"]["export_root"], uid)
    return analyze(attempt, steps, uid, child, inference, windows), identities


def compare(control, candidate):
    changes = {
        "duty_points": candidate["duty_percent"] - control["duty_percent"],
        "duty_including_drain_points": (
            candidate["duty_including_drain_percent"] - control["duty_including_drain_percent"]
        ),
    }
    for key in (
        "learner_input_rate",
        "tokens_per_gpu_hour_excluding_evaluation",
        "tokens_per_second_excluding_evaluation",
        "tokens_per_gpu_hour_including_drain",
        "tokens_per_second_including_drain",
        "including_drain",
        "loss_tokens",
        "nonpadding",
        "excluding_evaluation",
        "sync",
    ):
        changes[key + "_change_percent"] = 100 * (candidate[key] / control[key] - 1)
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", nargs=3, metavar=("ROOT", "ATTEMPT", "CHILD"), required=True)
    parser.add_argument("--candidate", nargs=3, metavar=("ROOT", "ATTEMPT", "CHILD"))
    parser.add_argument("--windows", type=Path, help="Optional combined event JSONL for both GPU jobs")
    args = parser.parse_args()
    configure_coreweave_s3()
    require(args.control[1] == CONTROL_ATTEMPT, "Use the archived 64+128 control")
    control, reference = read(args.control, 128, args.windows)
    require(control["metric_sha256"] == CONTROL_SHA256, "Control differs from archived metrics")
    report = {"control": control}
    if args.candidate:
        candidate, identities = read(args.candidate, 192, args.windows)
        require(reference == identities, "Different model or training inputs")
        report.update(candidate=candidate, change=compare(control, candidate))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
