# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the effective optimizer and shared operational settings on every recorded update."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_levanter.optimizer import learner_optimizer

from .panel import matched_recipe


def audit(arm: Path):
    launch = json.loads((arm / "resolved.yaml").read_bytes())["config"]
    skyrl = launch["skyrl"]
    trainer = skyrl["trainer"]
    generator = skyrl["generator"]
    sampling = generator["sampling_params"]
    algo = trainer["algorithm"]
    opt = learner_optimizer(trainer["policy"]["optimizer_config"])
    assert opt.learning_rate == 1e-5 and opt.adam_lr == 2.307692307692308e-6 and opt.momentum == 0.95
    assert opt.offload_momentum and opt.nesterov
    assert sampling["temperature"] == 0.7 and sampling["top_p"] == 1
    assert algo["off_policy_correction"] == "tis" and algo["eps_clip_high"] == algo["eps_clip_low"] == 0.2
    assert algo["loss_reduction"] == "token_mean" and algo["advantage_estimator"] == "rloo_n"
    assert not generator["speculative_decoding"] and generator["engine_init_kwargs"]["compilation_config"]["mode"] == 3
    assert generator["engine_init_kwargs"]["enable_return_routed_experts"]
    assert launch["run"]["seed"] == 20261020
    condition = dict(
        refill=trainer["rollout_buffer"].pop("refill"),
        limit=trainer["rollout_buffer"]["max_staleness_steps"],
        top_k=sampling["logprobs"],
    )
    common = dict(
        recipe_sha256=matched_recipe(launch),
        inputs_sha256=digest(launch["inputs"]),
        seed=launch["run"]["seed"],
        optimizer=asdict(opt),
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        loss=algo["loss_reduction"],
        advantage=algo["advantage_estimator"],
        correction=algo["off_policy_correction"],
        clip=[algo["eps_clip_low"], algo["eps_clip_high"]],
        compiled=generator["engine_init_kwargs"]["compilation_config"]["mode"],
        speculative=False,
    )
    totals = dict(replayed=0, loss_tokens=0, correction_truncated=0, clipped=0)
    rejected_top_k = 0
    for step in range(1, trainer["max_steps"] + 1):
        r = json.loads((arm / "trace" / f"metrics-train-{step}.json").read_bytes())["metrics"]
        assert r["policy/step"] == r["trainer/global_step"] == step
        assert r["policy/policy_lr"] == opt.learning_rate and r["policy/adam_lr"] == opt.adam_lr
        assert r["policy/router_replay/hit_fraction"] == r["policy/policy_update_steps"] == 1
        assert r["policy/dropped"] == r["policy/skipped_steps"] == 0
        n = int(r["policy/trained_tokens"])
        assert n == r["async/performance/consumed_loss_tokens"]
        rejected_top_k += int(r["async/rejected_count/missing_behavior_topk"])
        totals["loss_tokens"] += n
        totals["replayed"] += int(r["policy/replayed_tokens"])
        totals["correction_truncated"] += round(n * r["policy/correction/truncated_fraction"])
        totals["clipped"] += round(n * r["policy/ppo_clip_ratio"])
    return common, dict(
        attempt=launch["run"]["attempt_id"],
        updates=trainer["max_steps"],
        condition=condition,
        totals=totals,
        rejected_missing_behavior_topk=rejected_top_k,
    )


def compare(arms):
    reports = [audit(arm) for arm in arms]
    assert all(settings == reports[0][0] for settings, _ in reports)
    assert len({r["attempt"] for _, r in reports}) == len(reports)
    return dict(common=reports[0][0], arms=[r for _, r in reports])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", type=Path)
    print(json.dumps(compare(parser.parse_args().arms), sort_keys=True, indent=2))
