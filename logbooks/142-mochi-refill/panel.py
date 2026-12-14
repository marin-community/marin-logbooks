# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Equal-family Eval Lite changes with paired task resampling and complete missing-score bounds."""

import argparse
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from finestore.rl.run_records import LaunchState, read_attempt_metrics
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.mochi_levanter.learning_curves import _task_families, panel_scores
from experiments.post_training.mochi_rl import _EVALUATION
from experiments.post_training.rl_measurements import (
    evaluation_protocol,
    read_answers,
    read_recorded_launch,
    read_recorded_task_set,
)

DRAWS = 10_000
SEED = 20261020
FAMILIES = {"scientific_reasoning": 35, "structural": 19, "competitive_coding": 18, "general": 17, "agents": 11}


@dataclass
class Panel:
    attempt: str
    protocol: dict
    families: dict[str, str]
    steps: list[int]
    tokens: list[int]
    scores: np.ndarray
    gpu_hours: float
    timers: dict
    settings: dict


def matched_recipe(config):
    """Require identical learning, sampling, dispatch and tools within each panel contrast."""
    recipe = deepcopy(config["skyrl"])
    # Native attempts add four runtime IDs after the resolved launch is saved.
    runtime = recipe.get("runtime", {})
    if "attempt_id" in runtime:
        run = config["run"]
        assert runtime.pop("run_id") == run["id"]
        assert runtime.pop("attempt_id") == run["attempt_id"]
        assert runtime.pop("coordinator_iris_job_id") == run["coordinator_iris_job_id"]
        assert runtime.pop("iris_job_id").startswith(run["coordinator_iris_job_id"] + "/")
    if runtime.get("run_index") is None:
        runtime.pop("run_index", None)
    trainer = recipe["trainer"]
    for key in ("run_name", "ckpt_path", "export_path", "grader_report_dir"):
        trainer.pop(key, None)
    del trainer["rollout_buffer"]["max_staleness_steps"]
    generator = recipe["generator"]
    del generator["sampling_params"]["logprobs"]
    for key in ("output_path", "run_id"):
        generator.get("trajectory_retention", {}).pop(key, None)
    return hashlib.sha256(json.dumps(recipe, allow_nan=False, sort_keys=True).encode()).hexdigest()


def read(root: str, gpu_hours: float) -> Panel:
    attempt = read_stored_skyrl_attempt(root)
    assert attempt and attempt.result and attempt.result.state == LaunchState.SUCCEEDED and attempt.config
    launch = read_recorded_launch(attempt)
    assert launch.max_steps and launch.max_steps % 2 == 0 and launch.seed == SEED
    assert launch.model_identity.endswith("step-400407@2026.11.24:57fb15e9")
    assert [s.identity for s in launch.validation_data] == ["rl-data/task-selection/eval-lite@2026.11.25.1:ff9ba244"]
    assert math.isfinite(gpu_hours) and gpu_hours > 0
    steps = [0, launch.max_steps // 2, launch.max_steps]
    tasks = read_recorded_task_set(launch, _EVALUATION.name)
    assert len(set(tasks.task_ids)) == len(tasks.task_ids) == 100
    config = evaluation_protocol(launch, _EVALUATION.name)
    sample = config["sampling_params"]
    assert sample["temperature"] == 0.7 and sample["top_p"] == config["n_samples_per_prompt"] == 1
    rows = read_answers(_EVALUATION, root, launch=launch, attempt=attempt).to_pylist()
    verified = panel_scores(rows, tasks.task_ids, set(steps))
    families = _task_families(rows, tasks.task_ids)
    assert Counter(families.values()) == FAMILIES
    scores = np.array([[verified[step].get(t, np.nan) for t in sorted(families)] for step in steps])
    metrics = read_attempt_metrics(launch.export_root, attempt.attempt_id)
    tokens = [0]
    for step in range(1, launch.max_steps + 1):
        stats = metrics[step]
        n = int(stats["policy/trained_tokens"])
        assert n > 0 and n == stats["async/performance/consumed_loss_tokens"]
        assert stats["policy/policy_update_steps"] == 1 and stats["trainer/global_step"] == step
        assert stats["timing/expert_block_sync/verified_version"] == step
        assert stats["timing/expert_block_sync/verified_receivers"] == launch.gpus_per_node * launch.num_nodes - 64
        assert stats["timing/expert_block_sync/verified_trainers"] == 64
        tokens.append(tokens[-1] + n)
    protocol = dict(
        task_sha256=tasks.task_set_sha256,
        recipe_sha256=matched_recipe(attempt.config),
        model=launch.model_identity,
        seed=launch.seed,
        eval_sampling=sample,
        context=config["context_budget"],
        template=config["chat_template"],
        training=[s.identity for s in launch.train_data],
        steps=steps,
    )
    recipe = attempt.config["skyrl"]
    buf = recipe["trainer"]["rollout_buffer"]
    settings = dict(
        refill=buf["refill"],
        limit=buf["max_staleness_steps"],
        top_k=recipe["generator"]["sampling_params"]["logprobs"],
        dispatch=buf["dispatch_batches"],
        batch=recipe["trainer"]["train_batch_size"],
        concurrent=buf["max_in_flight"],
    )
    timers = {
        step: {
            k: v
            for k, v in metrics[step].items()
            if k
            in (
                "startup/eval_before_train",
                "timing/eval",
                "timing/step_wall/evaluation",
                "timing/step_wall/checkpoint_work",
                "timing/eval_drain",
                "timing/save_checkpoints",
                "timing/checkpoint_upload_blocking",
                "timing/checkpoint_upload",
            )
        }
        for step in steps
    }
    return Panel(
        launch.attempt_id, protocol, families, steps, [tokens[s] for s in steps], scores, gpu_hours, timers, settings
    )


def contrast(scores, families, weights, *, draws=DRAWS):
    """One task is the unit across arms and times. Intervals condition on these training seeds."""
    rng = np.random.default_rng(SEED)
    weight = np.asarray(weights, dtype=float).ravel()
    active = weight != 0
    values = scores.reshape((-1, scores.shape[-1]))[active, :]
    weight = weight[active, None]
    missing = np.isnan(values)
    observed = np.nansum(values * weight, axis=0)
    valid = ~missing.any(axis=0)
    lower = observed + (missing * np.minimum(0, weight)).sum(axis=0)
    upper = observed + (missing * np.maximum(0, weight)).sum(axis=0)
    assert len(families) == values.shape[-1] and active.any()
    labels = np.asarray([families[k] for k in sorted(families)])
    parts = {}
    boot = []
    for family in sorted(set(labels)):
        mask = labels == family
        good = observed[mask & valid]
        assert len(good), f"No matched verified scores for {family}"
        sample = rng.choice(good, (draws, len(good)), replace=True).mean(axis=1)
        boot.append(sample)
        parts[family] = dict(
            matched=len(good),
            total=int(mask.sum()),
            mean=float(good.mean()),
            ci95=np.quantile(sample, [0.025, 0.975]).tolist(),
            bounds=[float(lower[mask].mean()), float(upper[mask].mean())],
        )
    return dict(
        matched=int(valid.sum()),
        mean=float(np.mean([r["mean"] for r in parts.values()])),
        ci95=np.quantile(np.mean(boot, axis=0), [0.025, 0.975]).tolist(),
        bounds=np.mean([r["bounds"] for r in parts.values()], axis=0).tolist(),
        families=parts,
    )


def coordinates(tokens: list[int], target: int):
    """Linear interpolation at a training exposure between recorded panels, never extrapolation."""
    assert len(tokens) == 3 and 0 == tokens[0] < tokens[1] < tokens[2] and 0 <= target <= tokens[-1]
    i = int(target > tokens[1])
    alpha = (target - tokens[i]) / (tokens[i + 1] - tokens[i])
    weights = np.zeros(3)
    weights[i : i + 2] = (1 - alpha, alpha)
    return weights


def summaries(panels: list[Panel], *, draws=DRAWS):
    """One run, a low/high pair, or that pair plus one or both matched centered runs."""
    first = panels[0]
    n = len(panels)
    assert n in (1, 2, 3, 4)
    assert len({p.attempt for p in panels}) == n
    assert all(p.protocol == first.protocol and p.families == first.families for p in panels)
    assert all(p.steps == first.steps and p.scores.shape == (3, len(first.families)) for p in panels)
    if n > 1:
        assert all(
            {k: v for k, v in p.settings.items() if k not in ("limit", "top_k")}
            == {k: v for k, v in first.settings.items() if k not in ("limit", "top_k")}
            for p in panels
        )
        low, high = (p.settings["limit"] for p in panels[:2])
        assert low < high
        assert panels[0].settings["top_k"] == panels[1].settings["top_k"]
        if n >= 3:
            assert [p.settings["limit"] for p in panels] == [low, high, low, high][:n]
            assert [p.settings["top_k"] for p in panels] == [0, 0, 8, 8][:n]

    data = np.stack([p.scores for p in panels])

    def compute(weights):
        return contrast(data, first.families, np.asarray(weights) * 100, draws=draws)

    baseline = np.array([1, 0, 0])
    end = np.array([0, 0, 1])
    exposures = [min(p.tokens[i] for p in panels) for i in (1, 2)]
    middle, last = [np.stack([coordinates(p.tokens, level) for p in panels]) for level in exposures]
    effects = {
        "midpoint_equal_tokens": middle - baseline,
        "final_equal_tokens": last - baseline,
        "final_observed": np.tile(end - baseline, (n, 1)),
        "per_1000_gb200h": np.stack([(end - baseline) * 1000 / p.gpu_hours for p in panels]),
    }

    def compare(coefficients):
        c = np.array(coefficients)[:, None]
        return {kind: compute(c * weights) for kind, weights in effects.items()}

    def levels_contrast(coefficients):
        # Separate a chance difference at SFT from a difference after training.
        c = np.array(coefficients)[:, None]
        return {
            "before_training": compute(c * baseline),
            "final_equal_tokens": compute(c * last),
            "final_observed": compute(c * end),
        }

    result = {
        "bootstrap": dict(seed=SEED, draws=draws, strata="family", unit="task"),
        "protocol": first.protocol,
        "target_tokens": exposures,
        "arms": [],
    }
    identity = np.eye(n)
    for i, p in enumerate(panels):
        levels = {}
        for j, step in enumerate(p.steps):
            weights = np.zeros((n, 3))
            weights[i, j] = 1
            levels[step] = compute(weights)
        result["arms"].append(
            dict(
                attempt=p.attempt,
                settings=p.settings,
                tokens=p.tokens,
                interpolation=[middle[i].tolist(), last[i].tolist()],
                gb200h=p.gpu_hours,
                timers=p.timers,
                score_points=levels,
                gains=compare(identity[i]),
            )
        )
    if n >= 2:
        result["high_minus_low"] = compare(identity[1] - identity[0])
        result["score_gap_high_minus_low"] = levels_contrast(identity[1] - identity[0])
    if n >= 3:
        result["centered_minus_plain_low"] = compare(identity[2] - identity[0])
        result["score_gap_centered_minus_plain_low"] = levels_contrast(identity[2] - identity[0])
    if n == 4:
        result["high_minus_low_centered"] = compare(identity[3] - identity[2])
        result["score_gap_high_minus_low_centered"] = levels_contrast(identity[3] - identity[2])
        result["centered_minus_plain_high"] = compare(identity[3] - identity[1])
        result["score_gap_centered_minus_plain_high"] = levels_contrast(identity[3] - identity[1])
        result["interaction"] = compare([1, -1, -1, 1])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", required=True, metavar=("ROOT", "GB200_HOURS"))
    configure_coreweave_s3()
    inputs = [read(root, float(hours)) for root, hours in parser.parse_args().arm]
    print(json.dumps(summaries(inputs), allow_nan=False, sort_keys=True, indent=2))
