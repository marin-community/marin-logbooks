# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.3.5", "pydantic==2.14.0"]
# ///

"""Exercise the archived Marin planners on CPU. No devices, model weights or live jobs."""

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from itertools import chain

import numpy as np
from skyrl_train.weight_sync.expert_block.schedule import (
    ExpertEntry,
    ReceiverRank,
    TrainerRank,
    build_schedule,
)
from skyrlrecipe.locality import plan_locality_groups, plan_nvlink_roles

from experiments.post_training.mochi_levanter.replay_online import (
    CONTEXT_LENGTH,
    OnlineBatch,
    ReplayRow,
    split_online,
)

HOST_GPUS = 4
DOMAIN_HOSTS = 16
EXPERTS = 384
LAYERS = 48
LATENT = 3072
INTERMEDIATE = 3072
BF16_BYTES = 2
FC2_BYTES = LATENT * INTERMEDIATE * BF16_BYTES
GIB = 1 << 30


class Sources(StrEnum):
    PARTITIONED = "partitioned"
    COPIES = "copies"
    ALTERNATE = "alternate"


@dataclass(frozen=True)
class Layout:
    learners: int
    storage_shards: int
    serving: int
    width: int
    sources: Sources = Sources.PARTITIONED

    @property
    def engines(self) -> int:
        return self.serving // self.width


def check_locality() -> None:
    """Compare one policy role with hypothetical domain-sized placement claims."""
    for learner in (64, 128, 256):
        engines = (640 - learner) // 16
        try:
            plan = plan_nvlink_roles(
                policy_gpus=learner,
                num_inference_engines=engines,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=16,
                expert_parallel_size=16,
                inference_backend="vllm",
                colocate_all=False,
                colocate_policy_ref=True,
                gpus_per_node=HOST_GPUS,
                max_nodes_per_domain=DOMAIN_HOSTS,
            )
            result = str(plan.group_sizes)
        except ValueError as exc:
            if "one domain holds" not in str(exc):
                raise
            result = str(exc)
        blocks = [64] * (learner // 64)
        grouped = plan_locality_groups(
            [*blocks, *([16] * engines)], gpus_per_node=HOST_GPUS, max_nodes_per_domain=DOMAIN_HOSTS
        )
        print(
            f"{learner}: policy={result}, hypothetical blocks={grouped.role_groups[:len(blocks)]}, "
            f"nodes={grouped.num_nodes}, domains={len(grouped.group_sizes)}"
        )


def expert_inventory(layout: Layout) -> dict[int, list[ExpertEntry]]:
    """Construct BF16 expert-only inventories. Repeated copies are hypothetical."""
    copies, remainder = divmod(layout.learners, layout.storage_shards)
    per_shard, ragged = divmod(EXPERTS, layout.storage_shards)
    if remainder or ragged or layout.serving % layout.width or EXPERTS % layout.width:
        raise ValueError("This experiment needs whole banks, experts and engines")
    if (copies == 1) != (layout.sources == Sources.PARTITIONED):
        raise ValueError("Pick a publication policy appropriate for the number of copies")
    entries: dict[int, list[ExpertEntry]] = {rank: [] for rank in range(layout.learners)}
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            for name, size in (("fc1", 2 * FC2_BYTES), ("fc2", FC2_BYTES)):
                key = f"model.layers.{layer}.mlp.experts.{name}.expert{expert}"
                entry = ExpertEntry(key, layer, 0, expert, name, size)
                for replica in range(copies):
                    if layout.sources == Sources.ALTERNATE and replica != layer % copies:
                        continue
                    rank = replica * layout.storage_shards + expert // per_shard
                    entries[rank].append(entry)
    return entries


def show_plan(layout: Layout) -> None:
    """Verify each destination and count logical bytes rather than transport traffic."""
    ranks = [TrainerRank(i, i // layout.storage_shards, 0, i % layout.storage_shards) for i in range(layout.learners)]
    receivers = [ReceiverRank(i, i // layout.width, i % layout.width) for i in range(layout.serving)]
    plan = build_schedule(
        ranks,
        receivers,
        expert_inventory(layout),
        {rank.rank: [] for rank in ranks},
        receiver_ep=layout.width,
        num_experts=EXPERTS,
        receiver_layers_by_pp=[range(LAYERS)],
        dense_holders={},
        dense_numel={},
    )
    logical = LAYERS * EXPERTS * 3 * FC2_BYTES
    sent = Counter()
    for event in plan.experts:
        block = event.entry.expert // (EXPERTS // layout.width)
        expected = tuple(range(layout.learners + block, layout.learners + layout.serving, layout.width))
        assert event.destinations == expected
        assert event.root % layout.storage_shards == event.entry.expert // (EXPERTS // layout.storage_shards)
        sent[event.root] += event.entry.nbytes
    assert sum(sent.values()) == logical
    assert len(plan.receiver_bytes) == layout.serving
    assert all(size == logical // layout.width for _, size in plan.receiver_bytes)
    assert all(n == 2 * LAYERS * EXPERTS // layout.width for _, n in plan.receiver_experts)
    memberships = Counter(rank for group in plan.groups for rank in group.members if rank >= layout.learners)
    print(
        f"{layout.learners}/{layout.storage_shards} {layout.sources} {layout.engines}x{layout.width} "
        f"{len(sent)} {max(sent.values())/GIB:.4f} {max(memberships.values())} "
        f"{logical/layout.width/GIB:.4f} {sum(dict(plan.receiver_bytes).values())/GIB:.0f}"
    )


def replay_fixture(packs: int) -> OnlineBatch:
    """Two documents per full pack, irregular boundaries, tool gaps and masked actions."""
    rows = []
    ages = []
    captured = 0
    for pack in range(packs):
        first = 32_770 + 17 * pack
        for length in (first, CONTEXT_LENGTH - first):
            prompt = 113 + len(rows)
            index = np.arange(length - prompt, dtype=np.int32)
            mask = np.ones(len(index), dtype=np.float32)
            mask[1::13] = 0.5
            mask[4::31] = 0
            tool = index % 4096 >= 4064
            mask[tool] = 0
            # A single miniature route channel exercises gaps and boundary indexing.
            routes = (1 + index % (EXPERTS - 1)).astype(np.uint16)[:, None, None]
            routes[tool] = 0
            captured += int(np.count_nonzero(routes))
            rows.append(
                ReplayRow(
                    tokens=np.full(length, len(rows), dtype=np.int32),
                    loss_mask=mask,
                    advantages=(index % 5 - 2).astype(np.float32),
                    rollout_logprobs=-index.astype(np.float32),
                    replay_experts=routes,
                )
            )
            ages.append((index % 17).astype(np.int32))
    return OnlineBatch(tuple(rows), tuple(ages), captured)


def check_packs(batch: OnlineBatch, learner: int, cp: int) -> None:
    """Recover every response slice from its predictor location, including masked tokens."""
    hosts = split_online(
        batch, host_count=learner // HOST_GPUS, gpus_per_host=HOST_GPUS, context_size=cp, sequence_length=CONTEXT_LENGTH
    )
    lanes = learner // cp
    consumed = [0] * len(batch.rows)
    weight = actions = routes = padding = 0
    passes = len(hosts[0][0].packs)
    for rank, part in enumerate(chain.from_iterable(hosts)):
        lane, context = divmod(rank, cp)
        assert part.context_rank == context and len(part.packs) == passes
        for iteration, pack in enumerate(part.packs):
            if not pack and context == 0:
                padding += 1
            for piece in pack:
                row = piece.expanded()
                if not len(row.loss_mask):
                    continue
                doc = int(row.tokens[0])
                assert doc // 2 == iteration * lanes + lane
                original = batch.rows[doc]
                base = 0 if doc % 2 == 0 else len(batch.rows[doc - 1].tokens)
                first = base + len(original.tokens) - len(original.loss_mask) - 1
                start = context * (CONTEXT_LENGTH // cp) + piece.predictor_start - first
                assert start == consumed[doc]
                end = start + len(row.loss_mask)
                for key in ("loss_mask", "advantages", "rollout_logprobs", "replay_experts"):
                    np.testing.assert_array_equal(getattr(row, key), getattr(original, key)[start:end])
                consumed[doc] = end
                actions += np.count_nonzero(row.loss_mask)
                weight += float(row.loss_mask.sum(dtype=np.float64))
                routes += np.count_nonzero(row.replay_experts)
    assert consumed == [len(row.loss_mask) for row in batch.rows]
    assert routes == batch.captured_tokens
    assert weight == sum(float(row.loss_mask.sum(dtype=np.float64)) for row in batch.rows)
    print(f"{len(batch.rows)//2} {learner} {cp} {lanes} {passes} {padding} {actions} {weight} {routes}")


if __name__ == "__main__":
    check_locality()
    print("learner/shards sources engines roots peak_GiB_per_source max_groups_per_receiver GiB_per_receiver total_GiB")
    for width in (8, 16, 32, 64):
        show_plan(Layout(64, 64, 576, width))
    for learners in (128, 256):
        if learners == 128:
            show_plan(Layout(128, 128, 512, 16))
        for sources in (Sources.COPIES, Sources.ALTERNATE):
            show_plan(Layout(learners, 64, 640 - learners, 16, sources))
    print("packs learner cp lanes passes empty_slots positive_actions mask_weight captured")
    for n in (4, 5, 9, 17):
        fixture = replay_fixture(n)
        for size, context in ((64, 4), (64, 8), (64, 16), (128, 16), (256, 16)):
            check_packs(fixture, size, context)
