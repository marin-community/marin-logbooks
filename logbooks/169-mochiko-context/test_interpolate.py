# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import save_checkpoint
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.expert_placement import ExpertPlacement
from experiments.grug.moe_hero_ep.model import Transformer, apply_qb_betas

from .analysis import read_scores
from .corpus import TOKENIZER_REVISION, Example
from .interpolate import Endpoint, Interpolation, Scope, _score_rows, parse_args
from .long_agents import write_panel
from .measure import Trial
from .native import BATCH_AXES, COMPUTE_POLICY, _restore, target_logprobs
from .policy_comparison import compare
from .testing_native import TinyScorer, small_model
from .testing_policy import conditional_panel


def _save_pair(tmp_path, config):
    # The endpoint norm weights 1.002 and 1.007 straddle a BF16 rounding boundary.
    # Blending the rounded inputs at 0.5 would round down instead of up.
    base = Transformer.init(config, key=jax.random.key(171))
    sources = []
    references = []
    for step, delta in ((1, 0.002), (2, 0.007)):
        model = jax.tree.map(lambda x, offset=delta: x + offset, base)
        pending = jnp.asarray([[1, 2, 5, 0], [-2, 6, 1, 3]], dtype=jnp.float32) * step
        state = dict(
            master_params=model,
            params=jax.tree.map(lambda x: jnp.zeros_like(x, dtype=jnp.bfloat16), model),
            pending_qb_betas=pending,
        )
        path = str(tmp_path / f"step-{step}")
        save_checkpoint(state, step=step, checkpoint_path=path, is_temporary=False)
        sources.append(Endpoint.open(path))
        references.append(apply_qb_betas(model, pending))
    return (sources[0], sources[1]), references


def _attention_branch(model):
    block = model.stacked_blocks.stacked
    return block.attn, block.rms_attn, block.attn_gated_norm, block.sconv_attn


@pytest.mark.timeout(180)
def test_interpolation_uses_masters_and_pending_bias_and_casts_once(tmp_path):
    config = dataclasses.replace(small_model(), log_scaling_n_floor=4, log_scaling_alpha=0.2, log_scaling_power=1.0)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        sources, (parent, child) = _save_pair(tmp_path, config)
        average = jax.tree.map(lambda x, y: (x + y) * 0.5, parent, child)
        selective = eqx.tree_at(_attention_branch, parent, _attention_branch(average))
        for fraction, scope, expected in (
            (0.0, Scope.ALL, parent),
            (1.0, Scope.ALL, child),
            (0.5, Scope.ALL, average),
            (0.5, Scope.ATTENTION, selective),
            (1.0, Scope.ATTENTION, eqx.tree_at(_attention_branch, parent, _attention_branch(child))),
        ):
            blend = Interpolation(*sources, fraction, scope)
            actual, _ = _restore(sources[1].path, config, expert_shards=1, load_weights=blend.load)
            expected = COMPUTE_POLICY.cast_to_compute(expected)
            jax.tree.map(np.testing.assert_array_equal, actual, expected)
            if fraction == 0.5:
                assert actual.stacked_blocks.stacked.rms_attn.weight[0, 0].item() == 1.0078125
        # A selective restore also checks shapes outside its selected branch.
        wrong = dataclasses.replace(config, vocab_size=config.vocab_size * 2)
        with pytest.raises(ValueError, match="token_embed"):
            _restore(sources[1].path, wrong, expert_shards=1, load_weights=blend.load)
        # Equal shapes alone do not imply the expert rows line up.
        order = ExpertPlacement(sources[0].path, 1, 1, ((1, 0, 2, 3), (0, 2, 1, 3)), "fixture")
        path = str(tmp_path / "step-3")
        save_checkpoint(
            {"master_params": child, "pending_qb_betas": jnp.zeros((2, 4))},
            step=3,
            checkpoint_path=path,
            is_temporary=False,
            metadata=order.checkpoint_metadata(),
        )
        with pytest.raises(ValueError, match="expert orders"):
            Interpolation(sources[0], Endpoint.open(path), 0.5, Scope.ALL)


@pytest.mark.multidevice
@pytest.mark.timeout(180)
def test_streamed_interpolation_keeps_experts_sharded_and_matches_reference_predictions(tmp_path):
    config = small_model()
    with use_cpu_devices(4):
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=4, replica_axis_size=1)):
            sources, (parent, child) = _save_pair(tmp_path, config)
            expected = jax.tree.map(lambda a, b: np.asarray(((a + b) / 2).astype(jnp.bfloat16)), parent, child)
        blend = Interpolation(*sources, 0.5, Scope.ALL)
        model, mesh = _restore(sources[1].path, config, expert_shards=4, load_weights=blend.load)
        with jax.set_mesh(mesh):
            for weight in jax.tree.leaves(model.stacked_blocks.stacked.mlp.expert_mlp):
                assert sum(shard.data.nbytes for shard in weight.addressable_shards) == weight.nbytes
            layout = NamedSharding(mesh, P(BATCH_AXES, None))
            ids = np.random.default_rng(172).integers(config.vocab_size, size=(4, 16), dtype=np.int32)
            positions = np.tile(np.array([3, 10, 14], dtype=np.int32), (4, 1))
            targets = np.take_along_axis(ids, positions + 1, axis=1)
            inputs = [jax.device_put(v, layout) for v in (ids, positions, targets)]
            actual = target_logprobs(model, *inputs)
            reference = target_logprobs(jax.tree.map(jnp.asarray, expected), *inputs)
            np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("size", "start"), [("d512", 5267), ("d768", 15303), ("d1024", 40941), ("d1536", 121631)])
def test_pilot_resolves_the_correct_65k_parent_and_fixed_attention(size, start):
    run = f"cg169-{size}-262k-x4-32-growing-c36838b6"
    child = f"root/grug/{run}/2026.12.23/checkpoints/step-{start + 32}"
    args = parse_args(
        f"--stage ctx262k --corpus data --out out --size {size} --checkpoint {child} "
        "--fraction 0.5 --log-scale 65536 0.2 1".split()
    )
    assert args.parent_checkpoint.endswith(f"/grug/mochiko-{size}-ctx65k/2026.12.11/checkpoints/step-{start}")
    assert args.log_scale.n_floor == 65_536
    with pytest.raises(SystemExit):
        parse_args(f"--stage ctx262k --corpus data --out out --size d2048 --checkpoint {child} --fraction 1".split())


def test_staged_d2048_needs_its_own_parent_not_the_same_step_direct_arm():
    child = "root/grug/cg169-d2048-262k-x16-32-s224884-inherit-gb200-e06c562e/2026.12.23/checkpoints/step-224916"
    staged = "cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148"
    parent = f"root/grug/{staged}/2026.12.23/checkpoints/step-224884"
    direct = parent.replace(staged, "cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4")
    args = f"--stage ctx262k --corpus data --out out --size d2048 --checkpoint {child} --fraction .5".split()
    with pytest.raises(SystemExit):
        parse_args(args)
    with pytest.raises(SystemExit):
        parse_args([*args, "--parent-checkpoint", direct])
    parsed = parse_args([*args, "--parent-checkpoint", parent, "--scope", "attention"])
    assert parsed.parent_checkpoint == parent
    assert parsed.scope == Scope.ATTENTION


def test_direct_262k_interpolation_keeps_the_registered_handoff_and_segment():
    child = "root/grug/cg169-d2048-262k-x16-128-direct65-inherit-gb200-c0005085/2026.12.23/checkpoints/step-225012"
    parent = (
        "root/grug/cg169-d2048-65k-x16-4096-direct4k-growing-gb200-from2048-8d8ebbf4/2026.12.23/checkpoints/step-224884"
    )
    staged = _long_args()[_long_args().index("--parent-checkpoint") + 1]
    args = "--stage ctx262k --corpus data --out out --size d2048 --fraction .62".split()
    parsed = parse_args([*args, "--checkpoint", child, "--parent-checkpoint", parent])
    assert (parsed.parent_checkpoint, parsed.checkpoint) == (parent, child)
    for invalid, base in (
        (child, staged),
        (child, parent.replace("224884", "224883")),
        (child.replace("225012", "225013"), parent),
        (child.replace("225012", "224884"), parent),
        (child.replace("2026.12.23", "2026.12.22"), parent),
        (child.replace("c0005085", "cccccccc"), parent),
    ):
        with pytest.raises(SystemExit):
            parse_args([*args, "--checkpoint", invalid, "--parent-checkpoint", base])


def test_peer_interpolation_requires_the_same_step_and_width():
    base = "root/grug/cg169-d768-65k-x16-128-direct4k-growing-relabelweight-75a69cd1/2026.12.23/checkpoints/step-11548"
    donor = base.replace("relabelweight-75a69cd1", "relabelswap-e688949b")
    args = (
        f"--stage ctx65k --size d768 --corpus data --out out --checkpoint {donor} "
        "--scope attention --fraction 1 --qk 1.48 --log-scale 16384 .20 1"
    ).split()
    parsed = parse_args([*args, "--parent-checkpoint", base])
    assert (parsed.parent_checkpoint, parsed.checkpoint) == (base, donor)
    assert parsed.log_scale.n_floor == 16384
    for invalid in (base.replace("11548", "11547"), base.replace("d768", "d1024"), base.replace("65k", "262k")):
        with pytest.raises(SystemExit):
            parse_args([*args, "--parent-checkpoint", invalid])


def test_temporal_average_of_two_saves_stays_within_one_training_run():
    run = "root/grug/cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f/2026.12.23/checkpoints"
    args = "--stage ctx65k --size d2048 --corpus data --out out --fraction .5".split()
    early, late = (f"{run}/step-{220788 + u}" for u in (1850, 2048))
    parsed = parse_args([*args, "--checkpoint", late, "--parent-checkpoint", early])
    assert (parsed.parent_checkpoint, parsed.checkpoint, parsed.scope) == (early, late, Scope.ALL)
    for parent, child in ((early.replace("2026.12.23", "2026.12.22"), late), (late, early)):
        with pytest.raises(SystemExit):
            parse_args([*args, "--checkpoint", child, "--parent-checkpoint", parent])


def test_analysis_rejects_mixed_interpolations_on_same_pilot(tmp_path):
    a = Endpoint("parent", "aaaa", "master_params")
    b = Endpoint("child", "bbbb", "master_params")
    trial = Interpolation(a, b, 0.5, Scope.ALL)
    row = dict(
        source="book",
        uid="one",
        bits=1.0,
        n_bytes=1,
        n_tokens=1,
        dataset_hash="dataset",
        target_hash="target",
        prompt_hash="prompt",
        distance=None,
        needles=None,
        greedy_exact=None,
    )
    path = tmp_path / "scores.jsonl"
    for other in (trial, dataclasses.replace(trial, fraction=0.25), dataclasses.replace(trial, scope=Scope.ATTENTION)):
        path.write_text(
            json.dumps(dict(**row, **trial.metadata(), condition="4k"))
            + "\n"
            + json.dumps(dict(**row, **other.metadata(), condition="full"))
            + "\n"
        )
        if other == trial:
            assert len(read_scores(path)) == 2
        else:
            with pytest.raises(ValueError, match="Mixed checkpoint"):
                read_scores(path)


def _long_args():
    child = "cg169-d2048-262k-x16-128-s224884-inherit-gb200-e06c562e"
    parent = "cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148"
    return (
        f"--stage ctx262k --size d2048 --corpus data --out out --fraction .62 "
        f"--checkpoint root/grug/{child}/2026.12.23/checkpoints/step-225012 "
        f"--parent-checkpoint root/grug/{parent}/2026.12.23/checkpoints/step-224884 "
        "--qk 1.48 --log-scale 16384 .2 1 --token-losses"
    ).split()


def test_count_policy_requires_all_caps_fixed_controls_and_native_losses():
    base = _long_args()
    policy = "--history-guard 0 --similarity-scale 16".split()
    caps = "--conditions 4k 16k 32k 64k 128k full".split()
    assert parse_args([*base, *caps]).counts is None
    assert parse_args([*base, *policy]).conditions == caps[1:]
    for invalid in (
        [*base[:-1], *policy],
        [*base, *policy[:-1], "8"],
        [*base, *policy, *caps[:-1]],
        [*base, *policy, "--sources", "lookup"],
    ):
        with pytest.raises(SystemExit):
            parse_args(invalid)


class _SmallTrial(Trial):
    @property
    def shape(self):
        return 16, 8


@pytest.mark.timeout(240)
def test_conditional_interpolation_preserves_every_native_token_and_supports_paired_comparison(tmp_path):
    args = parse_args([*_long_args(), "--history-guard", "0", "--similarity-scale", "16", "--batch-tokens", "16"])
    scorer = TinyScorer()
    with jax.set_mesh(scorer.mesh):
        sources, _ = _save_pair(tmp_path, small_model())
    blend = Interpolation(*sources, args.fraction, args.scope)
    scorer.model, _ = _restore(sources[1].path, small_model(), expert_shards=1, load_weights=blend.load)
    prompts = {cap: list(range(1, i + 5)) for i, cap in enumerate(args.conditions)}
    example = Example("book", "doc", {cap: str(ids) for cap, ids in prompts.items()}, "abc")
    groups = {(16, 8): [_SmallTrial(example, cap, ids, [1, 2, 3]) for cap, ids in prompts.items()]}
    native = _score_rows(scorer, groups, args, None)
    calibrated = _score_rows(scorer, groups, args, args.counts)
    corpus = tmp_path / "panel.gz"
    dataset_hash = write_panel(corpus, [example])
    path = tmp_path / "joint.jsonl"
    with path.open("w") as output:
        for raw, row in zip(native, calibrated, strict=True):
            assert {k: row[k] for k in raw} == raw
            assert row["tokenizer_revision"] == TOKENIZER_REVISION
            assert row["conditional"]["bank"] == row["prompt_tokens"] - 1
            row.update(blend.metadata(), stage=args.stage, size=args.size, dataset_hash=dataset_hash)
            output.write(json.dumps(row) + "\n")
    results = compare([(corpus, path, path)], 0.125, stage="ctx262k")
    levels = {r.candidate: r for r in results if r.reference is None}
    assert levels["joint_native"].bpb_full.value == pytest.approx(native[-1]["bits"] / 3)
    assert levels["joint_both"].g64 is not None
    assert levels["joint_bias"].bpb_full != levels["joint_native"].bpb_full


def test_weight_identity_checks_each_document_and_both_panels(tmp_path):
    panels = [conditional_panel(tmp_path, source, stage="ctx262k") for source in ("book", "code")]
    pair = Endpoint("parent", "aa", "master_params"), Endpoint("child", "bb", "master_params")

    def assign(path, fraction):
        metadata = Interpolation(*pair, fraction, Scope.ALL).metadata()
        rows = [dict(r, **metadata) for r in map(json.loads, path.read_text().splitlines())]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    for _, _, path in panels:
        assign(path, 0.62)
    compare(panels, 0.125, stage="ctx262k")
    code = panels[1][-1]
    assign(code, 0.75)
    with pytest.raises(ValueError, match="inconsistent ordered checkpoints"):
        compare(panels, 0.125, stage="ctx262k")
    assign(code, 0.62)
    original = code.read_text()
    code.write_text(original.replace('"fraction": 0.62', '"fraction": 0.75', 1))
    with pytest.raises(ValueError, match="Inconsistent interpolation"):
        compare(panels, 0.125, stage="ctx262k")
    code.write_text(original.replace('"temperature": 16', '"temperature": 8', 1))
    with pytest.raises(ValueError, match="Different conditional settings"):
        compare(panels, 0.125, stage="ctx262k")
