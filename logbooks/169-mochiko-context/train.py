# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Train equal-token Mochiko extensions on the d2048 Harrier sample.

Run on the US-EAST-02A Marin prefix. Omit --run for a plan. From the repository root

    uv run python -m logbooks.169-mochiko-context.train --version 2026.12.23 \
        --size d512 --phase 16k --updates 256 --at-update 32 --at-update 128 \
        --long-weight 16 --wandb-mode offline

The 16K arms start from published 4K checkpoints. At 65K, use a published 16K parent, a pilot or
--direct-from-4k. To match total tokens, give the direct arm the sum of both staged update counts.
At 262K, d512 through d1536 start from published 65K checkpoints on the published 262K meshes. Compare
--long-weight 1 and 16 with identical schedules, stream construction, data seed and token budgets.
At d2048 use --phase 262k --from-65k-16g --accelerator GB200 to start at the staged 65K pilot's
step 224884 on 16 four-GPU tasks with CP4. Use --attention inherit to retain its 1.48 QK and
global scaling above 16,384 keys. The partial handoff keeps the actual optimizer clock and
limits the pilot to the original 1,833 updates of 262K training.
Alternatively, --phase 262k --from-direct-65k selects a fixed direct 16x growing save
at d768 update 256, d1024 update 512, d1536 update 1664 or d2048 update 4096.
Use --attention inherit and --long-weight 16 to retain that recipe across widths.
On that direct-parent recipe, add --history chunks65k to reset each training row's
history at inputs 65536, 131072 and 196608 as well as the normal document starts.
Keep the 262K packing, labels, weights and schedule. Evaluate both arms with full history.
For paired direct repeats use --data-seed 262145 or 262146 with --updates 64
and --at-update 8 --at-update 16 --at-update 32. At each seed run both
--history document and --history chunks65k. The data seed is part of the pilot hash.
For the paired verbatim test, use --replay-span far or near with document history,
the same four saves and --data-seed 262145 at d768 and d1024 or 262144 at d1536
and d2048. Run replay_audit on the chosen width first.
For 64 updates with saves at 8, 16, 32 and 64, use --full-history-period 2 or 4
to keep full document histories every second or fourth 16-row batch, starting
at update 2 or 4 respectively. All intervening batches use the 65K boundaries.
Use --cut-history-period 4 instead for 65K boundaries on updates 1, 5, ...,
61 and full history on the other 48 updates, including the saved steps.
For longer runs, start again at the direct 65K parent with --cut-history-period
k from 4 through 10. Cut on update 1 and every kth update thereafter. Use every
offset in chunk_boundary.long_cut_saves(size), ending at 95, 254, 754 or 256
updates at d768, d1024, d1536 or d2048 respectively.
Add --cut-history-width 131072 with period 4 to keep the same cut batches
and split each row only at its midpoint. For a standalone d2048 run to
1833 use every offset in chunk_boundary.TERMINAL_CUT_SAVES with that
midpoint rule or the original 65K boundaries at periods 5 through 10.
For paired 254-update d1024 repeats, use --data-seed 262145 or 262146
with that full save grid. Run each seed with and without --cut-history-period 7.
Alternatively add --long-pool-min 262144 to fill eligible long slots with documents
over 262,144 tokens. The mixture still splits at 65,536. Add --pool-report to check
the supply of complete training rows before launching.
For the matched 64-update pilot use --return-density return or --return-density
placebo with --at-update 8 --at-update 16 --at-update 32. Both redistribute
half a matched block's loss within the same document. The return arm favors
dense cues and the placebo uses the preflight's deterministic coin.
After a passing displacement_audit --near-window recent64, use --move-mention
far or near on the same 64-update pilot. Use --data-seed 262145 at d1024
for both arms and the full-history control. Keep the original seed elsewhere.
After a passing tile_audit, use --tile far or near at d1536 (H100) or
d2048 (GB200). Both arms use seed 262144 and saves at 8, 16, 32 and 64.
For --evidence-loss audit, --teacher-loss audit, --cue-loss audit or
--delta-gradient audit use d1024 --data-seed 262147 --updates 8 with
no intermediate saves. It runs the ordinary optimizer with auxiliary diagnostics.
For current or delayed, or --teacher-loss aligned or randomized, use saves 8,
16, 32 and 64 with --data-seed 262145 at d1024 and 262144 at d1536 or d2048.
Use --cue-loss aligned or shifted to supervise one query head per global KV group at the selected layer.
Use --delta-gradient differential or late on the same paired streams to
amplify the full minus recent attention gradient or the late-query gradient.
Both use native forward attention and retain the ordinary checkpoint format.
Use --history-view far or near with the same 64-update settings. For a
training smoke test of either view, use d1024 --updates 8 --data-seed 262147
without intermediate saves. Both smoke and pilot modify one global layer
only during training. Evaluate all saves with ordinary inherited attention.
Repeat --from-direct-65k on continuations. Keep the published 262K budget at each width.
Phase handoffs restart the shuffled cooldown stream. To compare with staying at 65K, use
--phase 65k --direct-from-4k --long-weight 16 --attention growing --resume-control.
This restores the same direct 65K save selected above without resetting its data stream or
optimizer. Supply three or four --at-update saves and a final --updates, all measured from
that save. Use --mesh 4 4 for d1536 and --accelerator GB200 for d2048. The artifact name
records cumulative 65K progress so temporal means can check the full trajectory.
For a delayed handoff use --phase 262k --from-matched-65k 32 --attention inherit
--long-weight 16 --updates 32 --at-update 4 --at-update 8 --at-update 16.
The first 32 units of 262K work were spent at 65K, rounded to the nearest whole
update by analytic FLOPs. Count all 262K saves from this later restore and start
the same 262K shuffle there. The optimizer keeps its actual update count.
Use fractional_split to print the 65K and 262K commands for a half switch at
128/754 of each width's nominal budget. The additional --from-fractional-65k
route selects the matched 65K save for that width at d768, d1024 and d2048.
Add --history chunks65k to the printed 262K leg to restrict training history
after the switch. This keeps the original 65K handoff and the same 262K rows.
Reverse the split with --phase 65k --direct-from-4k --long-weight 16 --attention growing
--from-direct-262k 32. Restore the direct 262K save and resume the matched 65K data
stream where it left off. Count the four 65K saves from this restore. Each leg uses
its own native decay schedule at the restored optimizer step.
To lengthen a pilot, repeat its recipe and all intermediate saves. List each completed endpoint
in order, e.g. --continue-after 128 --continue-after 384. Give --updates and all --at-update
positions relative to the handoff. Segment endpoints already have final saves.
The d2048 16K arm defaults to 64 H100s across eight nodes and the published GB200 run's logical mesh.
Use --accelerator GB200 for 16 four-GPU nodes on the same logical mesh as the published d2048 run.
For example, use --from-16k 4 2048 to branch from a standard 16K pilot with long weight 4 after 2048 updates.
Repeat its intermediate saves with --from-16k-at-update and any prior endpoints with --from-16k-continue-after.
Use --from-16k-restore-update to branch at a saved update in the final 16K segment. Keep the
source's full update count and save list so the original artifact remains identifiable.
The two experimental 65K arms start the same shuffle at their own handoff and retain the joint learning-rate decay.
To branch a direct 65K run, repeat the original flags including --updates and all --at-update
saves. Add --cooldown 512 64 .0155 to restore update 512, replay up to the final 64 updates
and linearly cool each rate from its ordinary value to 1.55% of its peak on the final update.
For a shorter comparison, use --cooldown 64 16 .0155 --cool-to-update 128 with the full
parent recipe. Only saves strictly between restore and stop remain intermediate checkpoints.
Alternatively, add --curriculum long-first 128 256 to the full direct 16x growing recipe.
This restores update 128, moves ten percentage points of long examples from the second
half of the 128-update interval to the first, and stops at update 256. Use short-first
for the reverse control. Both reorder the same rows within their cluster and quality cell.
Restore at a saved update in the last segment or at its --continue-after boundary.
Use --lr-multiplier to scale all rates for this phase. Then --expert-bank-lr-multiplier
scales the MuonH step on routed expert matrices and --adam-lr-multiplier scales ordinary Adam
on embeddings, router weights, attention gates, norm gains and short convolutions. Grug sets
router biases separately. Use --router-bias frozen to retain the handoff's quantile-balancing
biases throughout the extension. The AdamH output head shares the main MuonH schedule.
Use --expert-capacity 1.5 to increase the pooled-wave receiver factor from 1.15
while retaining the sender transport pool. The plan prices the extra padded
expert matrix multiplies separately from Grug's active-token FLOP estimate.
Repeat this option when extending the pilot with --continue-after.
Repeat the multipliers on --continue-after. The --from-16k parent always uses the original rates.
Use --replay-fraction 0.02 to replace about 2% of eligible long-document tokens with
64-token copies from the same document, separated by at least 4,608 positions.
With --phase 65k --direct-from-4k --attention growing, use --relabel swap to exchange
matched word tokens within a document. Both swap and the --relabel weight control
move first-mention loss to distant repeats for at most 2% of supervised tokens.
At 65K, --tail-factor 3 redistributes loss above 16K toward predictions past 48K.
Alternatively, --prefix-factor 4 upweights a prediction if its four-token prefix last appeared
over 16,384 tokens back in this document, for both matching and conflicting successors.
Eligibility excludes the successor. The weight normalization still uses the entire training row.
For a CP1 65K run use --distill ce, constant or adaptive. All three supervise the last
64 predictions of one late 4K crop per eligible row. The last two also teach the full
view to back off toward the short view with a constant or history-dependent weight.
At 65K use --distant-choice restricted to train on the identity of tokens last seen
at least 16,384 positions ago. Use unrestricted for the same sample with ordinary
vocabulary normalization. Both use a detached readout and retain the main loss.
Add --audit-tail-rows 128 on a US-EAST-02A CPU worker to inspect the first two
batches of this phase. This mode prints aggregate weights and exits before training.
Use --mesh 8 2 to split sequences across pairs of GPUs and keep eight sequences per batch shard.
Pass --attention growing to use QK 1.30 at 16K, 1.48 at 65K or 1.66 at 262K and scale global queries by visible
document length. The plan prints the matching --qk and --log-scale options for measure.py.
At 262K, standard uses the published 65,536-key floor, alpha 0.1 and power 2. Growing uses alpha 0.2 and power 1.
Use --attention early at 65K to reach global QK 1.66 near 16K while matching growing at 65K.
For direct 4K to 65K runs, --attention anchored retains the 4K parent's scale for all local
queries and the first 4,608 visible keys globally. It matches growing at the end of a full row.
At 65K, --history-gradient aligned adds up to twice the gradient component along each
head's full vs 4096-key XSA difference. Use rotated for a quarter-turn control with the
same increment norm at fixed inputs. Omit the option for native gradients.
"""

import dataclasses
import json
import math
from enum import StrEnum

import click
from fray.cluster import ResourceConfig
from levanter.data.text.datasets import LengthSkewDatasetComponent, LmDataConfig
from levanter.tracker.wandb import WandbConfig
from marin.execution.build_context import resolve_version
from marin.execution.fingerprint import canonical_json, fingerprint_hash
from marin.execution.lazy import ArtifactStep, StepContext, materialized_config
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe.launch_datakit_moe_mix import _MIXTURE_BLOCK_SIZE, _simulated_epoching_budgets
from experiments.grug.moe_hero_ep.harrier_length_stats import LENGTH_THRESHOLDS
from experiments.grug.moe_hero_ep.harrier_long_context_mix import (
    _COOLDOWN_WEIGHTS,
    harrier_long_context_data_config,
    read_length_tokens,
)
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import TOTAL_TOKENS
from experiments.grug.moe_hero_ep.hero_recipe import DEFAULT_WANDB_PROJECT, HERO_MAX_GRAD_NORM, HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import (
    LCE_16K,
    LCE_65K,
    LCE_262K,
    LCEPhase,
    LogScaling,
    lce_continuation,
    lce_model,
)
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    H100_LADDER_SIZES,
    H100LadderRung,
    InitialCheckpoint,
    LadderLayout,
    LadderSchedule,
    LadderStage,
    build_ladder_stage_run,
    final_checkpoint_path,
    ladder_layout,
    ladder_schedule,
)
from experiments.grug.moe_hero_ep.mochiko import (
    CONTEXT_STAGE_VERSION,
    MOCHIKO_LAYOUTS,
    MOCHIKO_MIXTURE_SWITCH_FRACTION,
    Layout,
)
from experiments.grug.moe_hero_ep.model import GrugModelConfig, HistoryDirection, HistoryGradient, QueryGate
from experiments.grug.moe_hero_ep.small_scale_abl_launch import SMALL_SHAPES
from experiments.grug.moe_hero_ep.train import HERO_TERMINATION_GRACE_SECONDS, GrugRunConfig, RouterBiasMode, WatchMode

from .chunk_boundary import (
    CUT_PATTERNS,
    CUT_PERIODS,
    HALF_HISTORY_WIDTH,
    LONG_CUT_PILOTS,
    PERIODIC_BATCH,
    TERMINAL_CUT_SAVES,
    long_cut_saves,
    with_chunk_boundaries,
)
from .cooldown import Cooldown
from .cue_training import Cue, CueTraining
from .curriculum import SWAP_FRACTION, SWAP_SEED, Curriculum, Order, with_curriculum
from .delta_gradient import DeltaGradient, DeltaMode
from .displacement import MOVE_PILOTS, NearWindow, with_displacement
from .displacement import Arm as MoveArm
from .distant import PREFIX, DistantMatch, audit_prefix_mixture, with_distant_loss
from .distant_choice import Choice, ChoiceObjective
from .distill import Distill, DistillObjective
from .evidence_loss import Evidence, EvidenceObjective
from .history_view import HISTORY_SEEDS, HistoryView, View, run_attention_training
from .intact import Archive, IntactRows, with_intact_rows
from .kv_expansion import GlobalKVExpansion
from .long_pool import LongPoolDataConfig, long_pool_report, with_long_pool
from .matched_continuation import D2048_65K_VERSION, DIRECT_65K, MATCHED_PILOTS, handoff_step
from .passage_return import DENSITY_RECIPE, with_passage_return
from .passage_return import Arm as ReturnArm
from .passage_return import Match as ReturnMatch
from .relabel import RECIPE as RELABEL_RECIPE
from .relabel import Relabel, audit_relabel_mixture, with_relabel
from .replay import BLOCK_SIZE, MIN_GAP, with_replay
from .replay_span import REPLAY_RECIPE, with_replay_spans
from .replay_span import Arm as ReplayArm
from .retrieval_teacher import Teacher, TeacherObjective
from .split_plan import FRACTIONAL_MATCHED, FRACTIONAL_TARGETS, REVERSE_HANDOFF, fractional_steps, reverse_offsets
from .tail import PREFIX_KEYS, TAIL_KEYS, audit_mixture, with_tail_loss
from .tile import RECIPE as TILE_RECIPE
from .tile import Arm as TileArm
from .tile import with_tiles

PUBLISHED_PREFIX = "s3://marin-us-east-02a/marin"
# The d2048 recipe at f37fbcfec5 selects 20 evenly spaced shards per Harrier cell.
SAMPLE_FRACTION = 20 / 384
SAMPLE = ArtifactStep.adopt(
    "grug/mochiko/harrier-d2048-sample",
    "2026.12.15",
    source=f"{PUBLISHED_PREFIX}/grug/mochiko/harrier-d2048-sample/2026.12.15",
    read_only=True,
)
# Dominant cluster topics in docs/reports/hero-mixture-log.md. These buckets contain mixed sources.
CODE_CLUSTERS = ("c14", "c28", "c32")
AGENT_CLUSTER = "c13"
PHASES = {"16k": LCE_16K, "65k": LCE_65K, "262k": LCE_262K}
SHORT_KEYS = 4_096 + 512
GROWING_ALPHA = 0.20
# Harrier shuffles fixed-size token blocks across context lengths. Reusing the 16K shuffle at
# the beginning of a fresh mixture would systematically replay its early blocks.
HANDOFF_DATA_SEED = 65_536
DIRECT_262_SEED = LCE_262K.seq_len
REPEAT_SEEDS = (DIRECT_262_SEED + 1, DIRECT_262_SEED + 2)
EVIDENCE_AUDIT_SEED = DIRECT_262_SEED + 3
EVIDENCE_SEEDS = HISTORY_SEEDS
DELTA_AUDIT = "cg169-d1024-262k-x16-8-direct65-inherit-delta-audit-19e44bb0"
DELTA_PILOTS = {
    ("d1024", "differential"): "cg169-d1024-262k-x16-64-direct65-inherit-delta-differential-ed598381",
    ("d1024", "late"): "cg169-d1024-262k-x16-64-direct65-inherit-delta-late-0a395c79",
    ("d1536", "differential"): "cg169-d1536-262k-x16-64-direct65-inherit-delta-differential-5489dbd9",
    ("d1536", "late"): "cg169-d1536-262k-x16-64-direct65-inherit-delta-late-4b2f01b6",
    ("d2048", "differential"): "cg169-d2048-262k-x16-64-direct65-inherit-delta-differential-gb200-b59ce50e",
    ("d2048", "late"): "cg169-d2048-262k-x16-64-direct65-inherit-delta-late-gb200-9b534302",
}
# A held-out anchor touches two query windows in the original d1024 stream.
MOVE_SEEDS = {size: REPEAT_SEEDS[0] if size == "d1024" else DIRECT_262_SEED for size in DIRECT_65K}
REPLAY_SEEDS = {size: REPEAT_SEEDS[0] if size in ("d768", "d1024") else DIRECT_262_SEED for size in DIRECT_65K}
REPLAY_PILOTS = {
    ("d768", "near"): "cg169-d768-262k-x16-64-direct65-inherit-replay-span-near-a5d2cacc",
    ("d768", "far"): "cg169-d768-262k-x16-64-direct65-inherit-replay-span-far-96718372",
    ("d1024", "near"): "cg169-d1024-262k-x16-64-direct65-inherit-replay-span-near-478ae2f2",
    ("d1024", "far"): "cg169-d1024-262k-x16-64-direct65-inherit-replay-span-far-0230bcf6",
    ("d1536", "near"): "cg169-d1536-262k-x16-64-direct65-inherit-replay-span-near-364c16ba",
    ("d1536", "far"): "cg169-d1536-262k-x16-64-direct65-inherit-replay-span-far-7f9ed418",
    ("d2048", "near"): "cg169-d2048-262k-x16-64-direct65-inherit-replay-span-near-gb200-dc26006a",
    ("d2048", "far"): "cg169-d2048-262k-x16-64-direct65-inherit-replay-span-far-gb200-bb926df6",
}
TILE_PILOTS = {
    ("d1536", "far"): "cg169-d1536-262k-x16-64-direct65-inherit-tile-far-9d388015",
    ("d1536", "near"): "cg169-d1536-262k-x16-64-direct65-inherit-tile-near-9e342fee",
    ("d2048", "far"): "cg169-d2048-262k-x16-64-direct65-inherit-tile-far-gb200-b3036f50",
    ("d2048", "near"): "cg169-d2048-262k-x16-64-direct65-inherit-tile-near-gb200-f7976ebf",
}
PILOT_WINDOW = (8, 16, 32, 64)
# This staged run and the direct 4K → 65K control have the same final step.
D2048_65K_NAME = "grug/cg169-d2048-65k-x16-2048-p2048-growing-gb200-from512-6cf90148"
D2048_65K_STEP = 224_884


class Accelerator(StrEnum):
    H100 = "H100"
    GB200 = "GB200"


class History(StrEnum):
    DOCUMENT = "document"
    ROW = "row"
    CHUNKS_65K = "chunks65k"


class GramProduct(StrEnum):
    SYRK = "syrk"
    DENSE = "dense"


class Attention(StrEnum):
    STANDARD = "standard"
    GROWING = "growing"
    EARLY = "early"
    INHERIT = "inherit"
    ANCHORED = "anchored"


def _extension_layout(size: str, phase: LCEPhase, override: Layout | None) -> LadderLayout:
    if size == "d2048":
        # f37fbcfec5 uses 16 four-GPU tasks, grouped into eight logical replicas.
        layout = override or Layout(8, 4 if phase == LCE_262K else 1)
        rung = H100LadderRung(SMALL_SHAPES[size], gpus_per_task=8, task_count=layout.nodes)
        cp = layout.context_axis_size
        if cp <= 0 or rung.gpus_per_task % cp:
            raise ValueError("Context parallelism must divide the eight GPUs on a node")
        return LadderLayout(rung, expert_axis_size=rung.gpus_per_task // cp, batch_shards=rung.global_device_count // cp)
    layouts = MOCHIKO_LAYOUTS[size]
    layout = override or {LCE_16K: layouts.ctx16k, LCE_65K: layouts.ctx65k, LCE_262K: layouts.ctx262k}[phase]
    return ladder_layout(size, nodes=layout.nodes, context_axis_size=layout.context_axis_size)


@dataclasses.dataclass(frozen=True)
class LongMix:
    long_weight: float
    code_weight: float = 1.0
    agent_weight: float = 1.0

    def __post_init__(self):
        for weight in (self.long_weight, self.code_weight, self.agent_weight):
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Sampling multipliers must be finite and positive")

    def cell_weight(self, cell: str, weight: float) -> float:
        if cell.startswith(CODE_CLUSTERS):
            return weight * self.code_weight
        if cell.startswith(AGENT_CLUSTER):
            return weight * self.agent_weight
        return weight


@dataclasses.dataclass(frozen=True)
class Handoff16K:
    """Saved update of a standard-attention pilot on the default mesh and training seed."""

    long_weight: float
    updates: int
    at_update: tuple[int, ...] = ()
    continue_after: tuple[int, ...] = ()
    restore_update: int | None = None


@dataclasses.dataclass(frozen=True)
class _PilotRun:
    run_id: str
    version: str
    stop_update: int
    saves: list[int]
    previous: ArtifactStep[HeroThroughputResult] | None

    def read_only_source(self) -> ArtifactStep[HeroThroughputResult]:
        name = user_namespaced_name(f"grug/{self.run_id}", self.version)
        return ArtifactStep.adopt(
            name, self.version, f"{name}/{self.version}", kind=HeroThroughputResult, read_only=True
        )


def _pilot_run(
    size: str,
    *,
    phase: str,
    mix: LongMix,
    updates: int,
    at_update: tuple[int, ...],
    continue_after: tuple[int, ...],
    accelerator: Accelerator,
    wandb_mode: str,
    version: str | None,
    data_seed: int | None = None,
    suffix: str = "",
    variant: tuple[object, ...] = (),
    cooldown: Cooldown | None = None,
    cool_to_update: int | None = None,
    curriculum: Curriculum | None = None,
    resume_offset: int = 0,
) -> _PilotRun:
    """Reconstruct each completed segment's identity before binding the final restore point."""
    saves = sorted(set(at_update))
    if any(n <= 0 or n >= updates for n in saves):
        raise ValueError("Intermediate saves must fall strictly between the handoff and the final update")
    if cool_to_update is not None and (cooldown is None or not cooldown.restore_update < cool_to_update < updates):
        raise ValueError("--cool-to-update requires --cooldown and a stop strictly between restore and --updates")
    if accelerator == Accelerator.GB200:
        suffix += "-gb200"
        variant = (*variant, accelerator)
    if resume_offset:
        if len(saves) != len(at_update) or len(saves) not in (3, 4):
            raise ValueError("--resume-control requires three or four distinct intermediate --at-update saves")
        # From here on all saves and the endpoint are relative to the original 4K handoff.
        saves = [resume_offset + n for n in saves]
        updates += resume_offset
        suffix += f"-matched-from{resume_offset}"
        variant = (*variant, "resume_control", resume_offset)

    def identify(start: int, count: int, previous: ArtifactStep[HeroThroughputResult] | None) -> _PilotRun:
        offsets = [n for n in saves if start < n < count]
        name = f"cg169-{size}-{phase}-x{mix.long_weight:g}-{count}{suffix}"
        if previous is not None:
            name += f"-from{start}"
        resolved = resolve_version(f"grug/{name}", version)
        recipe = (resolved, CONTEXT_STAGE_VERSION, SAMPLE.version, mix, data_seed, offsets, wandb_mode, *variant)
        identity = fingerprint_hash(canonical_json(recipe if previous is None else (*recipe, previous.adopt_source)))
        return _PilotRun(f"{name}-{identity}", resolved, count, offsets, previous)

    previous = None
    start = 0
    for end in continue_after:
        if not start < end < updates:
            raise ValueError("Continuation endpoints must increase strictly between zero and total updates")
        previous = identify(start, end, previous).read_only_source()
        start = end
    parent = identify(start, updates, previous)
    if curriculum is not None:
        restore = curriculum.restore_update
        if curriculum.stop_update > updates or (restore != start and restore not in parent.saves):
            raise ValueError("--curriculum must restore a saved update and stay in the last control segment")
        source = previous if restore == start else parent.read_only_source()
        suffix += f"-{curriculum.order}"
        variant = (*variant, "curriculum", curriculum, SWAP_FRACTION, SWAP_SEED)
        return identify(restore, curriculum.stop_update, source)
    if cooldown is None:
        return parent
    if cooldown.restore_update not in parent.saves:
        raise ValueError("--cooldown must select an interior --at-update in the final parent segment")
    suffix += f"-cool{cooldown.duration}"
    variant = (*variant, "cooldown", cooldown)
    if cool_to_update is not None:
        variant = (*variant, "cool_to_update", cool_to_update)
    return identify(cooldown.restore_update, cool_to_update or updates, parent.read_only_source())


def sampled_data(
    ctx: StepContext, *, schedule: LadderSchedule, phase: LCEPhase, start: int, mix: LongMix
) -> LmDataConfig:
    """Preserve the simulated epoch budget and adjust length sampling within each cooldown cell."""
    store = ctx.artifact_path(SAMPLE)
    stats_path = prefix_join(store, "length-stats")
    base = harrier_long_context_data_config(
        ctx=ctx,
        start_step=start,
        max_seq_len=phase.seq_len,
        validation=(),
        stats_path=stats_path,
        store=store,
    )
    lengths = None if ctx.is_fingerprint else read_length_tokens(stats_path)
    return weight_sample(base, schedule, phase, mix, lengths)


def weight_sample(
    base: LmDataConfig,
    schedule: LadderSchedule,
    phase: LCEPhase,
    mix: LongMix,
    lengths: dict[str, tuple[int, int]] | None,
) -> LmDataConfig:
    """Apply simulated epoch slicing and the tiny-stream guard for both training and metadata audits."""
    # Scale the reference corpus, keeping the full rung budget even for a short prefix of the phase.
    target, experiment = _simulated_epoching_budgets(
        total_steps=schedule.steps,
        batch_size=schedule.tokens_per_step // phase.seq_len,
        max_seq_len=phase.seq_len,
        target_budget=round(TOTAL_TOKENS * SAMPLE_FRACTION),
        enable_simulated_epoching=schedule.simulated_epoching,
    )
    min_sequences = math.ceil(target / experiment) if target is not None and experiment is not None else 1
    components = dict(base.components)
    weights = {cell: mix.cell_weight(cell, weight) for cell, weight in _COOLDOWN_WEIGHTS.items()}
    for cell in weights:
        component = components[cell]
        assert isinstance(component, LengthSkewDatasetComponent)
        # Epoch slicing rounds each virtual stream down. Keep tiny cells intact in both arms so their
        # token budget survives even when one of their two streams would have zero sequences.
        if lengths is not None and min(lengths[cell]) // phase.seq_len < min_sequences:
            components[cell] = component.child
        else:
            components[cell] = dataclasses.replace(component, long_weight=mix.long_weight)
    total = sum(weights.values())
    return dataclasses.replace(
        base,
        components=components,
        train_weights=[(0, {cell: w / total for cell, w in weights.items()})],
        target_budget=target,
        experiment_budget=experiment,
    )


def _receiver_slots(model: GrugModelConfig, layout: LadderLayout, tokens: int) -> int:
    """Physical padded expert assignments per GPU per layer, summed over transport waves."""
    if model.moe_implementation != "fixed_pooled_wave_all_to_all" or layout.expert_axis_size == 1:
        raise ValueError("--expert-capacity requires pooled-wave routing with expert parallelism")
    assert model.capacity_factor is not None
    # Match _moe_mlp_ep_fixed_pooled_wave_a2a_local. Padding reduces logical
    # capacity, but the expert GEMMs run at this static shape in every wave.
    assignments = (tokens // layout.rung.global_device_count) * model.num_experts_per_token
    buffers = (model.num_experts // layout.expert_axis_size) * model.num_expert_waves
    return buffers * max(1, math.ceil(model.capacity_factor * assignments / buffers))


def pilot(
    size: str,
    *,
    phase: str,
    updates: int,
    mix: LongMix,
    attention: Attention = Attention.STANDARD,
    query_gate_scale: float = 0.0,
    history_gradient: HistoryGradient | None = None,
    expand_global_kv: bool = False,
    router_bias: RouterBiasMode = RouterBiasMode.UPDATE,
    expert_capacity: float | None = None,
    distill: DistillObjective | None = None,
    choice: ChoiceObjective | None = None,
    evidence_loss: EvidenceObjective | None = None,
    teacher_loss: TeacherObjective | None = None,
    history_view: View | None = None,
    cue_loss: Cue | None = None,
    delta_gradient: DeltaMode | None = None,
    step_diagnostic: bool = False,
    gram_product: GramProduct = GramProduct.SYRK,
    accelerator: Accelerator = Accelerator.H100,
    distant_factor: float = 1.0,
    prefix_factor: float | None = None,
    replay_fraction: float = 0.0,
    relabel: Relabel | None = None,
    tail_factor: float = 1.0,
    long_pool_min: int | None = None,
    return_density: ReturnArm | None = None,
    move_mention: MoveArm | None = None,
    tile: TileArm | None = None,
    replay_span: ReplayArm | None = None,
    intact: IntactRows | None = None,
    history: History = History.DOCUMENT,
    full_history_period: int | None = None,
    cut_history_period: int | None = None,
    cut_history_width: int | None = None,
    lr_multiplier: float = 1.0,
    expert_bank_lr_multiplier: float = 1.0,
    global_attention_lr_multiplier: float = 1.0,
    adam_lr_multiplier: float = 1.0,
    mesh: Layout | None = None,
    at_update: tuple[int, ...] = (),
    continue_after: tuple[int, ...] = (),
    cooldown: Cooldown | None = None,
    cool_to_update: int | None = None,
    curriculum: Curriculum | None = None,
    from_16k: Handoff16K | None = None,
    from_65k_16g: bool = False,
    from_direct_65k: bool = False,
    from_matched_65k: int | None = None,
    from_fractional_65k: bool = False,
    from_direct_262k: int | None = None,
    direct_from_4k: bool = False,
    resume_control: bool = False,
    data_seed: int | None = None,
    wandb_mode: str = "online",
    version: str | None = None,
) -> ArtifactStep[HeroThroughputResult]:
    """Bind the published model, optimizer and layout to a read-only subset of Harrier."""
    rates = (
        ("lr", lr_multiplier),
        ("bank", expert_bank_lr_multiplier),
        ("gattn", global_attention_lr_multiplier),
        ("adam", adam_lr_multiplier),
    )
    if any(not math.isfinite(value) or value <= 0 for _, value in rates):
        raise ValueError("Learning rate multipliers must be finite and positive")
    if not 0 <= replay_fraction <= 0.5:
        raise ValueError("Disjoint source and replay blocks require a fraction between 0 and 0.5")
    if replay_fraction and distant_factor != 1:
        raise ValueError("--replay-fraction and --distant-factor are mutually exclusive")
    resume_65k = resume_control or from_direct_262k is not None
    if (relabel is not None or curriculum is not None or resume_65k) and (
        phase != "65k"
        or not direct_from_4k
        or attention != Attention.GROWING
        or history != History.DOCUMENT
        or distant_factor != 1
        or prefix_factor is not None
        or replay_fraction
        or tail_factor != 1
        or long_pool_min is not None
        or intact is not None
        or distill is not None
        or choice is not None
    ):
        raise ValueError(
            "--relabel, --curriculum, --resume-control or --from-direct-262k requires --phase 65k --direct-from-4k "
            "--attention growing with document masks and no other row or loss edits"
        )
    if (curriculum is not None or resume_65k) and (
        mix != LongMix(16.0)
        or data_seed not in (None, HANDOFF_DATA_SEED)
        or relabel is not None
        or cooldown is not None
        or any(multiplier != 1 for _, multiplier in rates)
        or router_bias != RouterBiasMode.UPDATE
        or query_gate_scale
        or history_gradient is not None
        or expand_global_kv
        or expert_capacity is not None
        or gram_product != GramProduct.SYRK
        or step_diagnostic
    ):
        raise ValueError(
            "--curriculum, --resume-control or --from-direct-262k requires the unmodified direct 16x growing baseline"
        )
    if resume_65k:
        flag = "--resume-control" if resume_control else "--from-direct-262k"
        if size not in DIRECT_65K or continue_after or curriculum is not None:
            raise ValueError(f"{flag} requires a registered save and excludes --continue-after and --curriculum")
        expected_mesh = Layout(4, 4) if size == "d1536" else None
        expected_gpu = Accelerator.GB200 if size == "d2048" else Accelerator.H100
        if mesh != expected_mesh or accelerator != expected_gpu:
            raise ValueError(f"{flag} uses --mesh 4 4 at d1536, --accelerator GB200 at d2048 and defaults elsewhere")
        if from_direct_262k is not None:
            saves = reverse_offsets(size)
            if resume_control or from_direct_262k != REVERSE_HANDOFF or (*sorted(at_update), updates) != saves:
                raise ValueError(
                    f"Use --from-direct-262k {REVERSE_HANDOFF} without --resume-control and with relative "
                    f"--at-update saves {saves[:-1]} and --updates {saves[-1]} for {size}"
                )
    if prefix_factor is not None:
        if not math.isfinite(prefix_factor) or prefix_factor <= 1:
            raise ValueError("--prefix-factor must be finite and greater than one")
        if (
            phase != "65k"
            or distant_factor != 1
            or replay_fraction
            or tail_factor != 1
            or long_pool_min is not None
            or intact is not None
            or history != History.DOCUMENT
        ):
            raise ValueError("--prefix-factor requires regular 65K document sampling without other loss or row edits")
    if not math.isfinite(tail_factor) or tail_factor <= 0:
        raise ValueError("Tail factor must be finite and positive")
    if tail_factor != 1 and (phase != "65k" or replay_fraction or distant_factor != 1):
        raise ValueError("--tail-factor requires 65k without --replay-fraction or --distant-factor")
    target_phase = PHASES[phase]
    if direct_from_4k and (target_phase != LCE_65K or from_16k is not None):
        raise ValueError("--direct-from-4k requires --phase 65k and excludes --from-16k")
    if cooldown is not None and not direct_from_4k:
        raise ValueError("--cooldown requires --phase 65k --direct-from-4k")
    if from_65k_16g and (size != "d2048" or target_phase != LCE_262K or from_16k is not None):
        raise ValueError("--from-65k-16g requires --size d2048 --phase 262k and excludes --from-16k")
    if from_direct_65k and (size not in DIRECT_65K or target_phase != LCE_262K or from_16k is not None or from_65k_16g):
        raise ValueError("--from-direct-65k requires d768 through d2048, --phase 262k and no other parent")
    if from_fractional_65k:
        expected_gpu = Accelerator.GB200 if size == "d2048" else Accelerator.H100
        if (
            size not in FRACTIONAL_TARGETS
            or size == "d1536"
            or from_matched_65k is not None
            or updates != FRACTIONAL_TARGETS[size] // 2
            or accelerator != expected_gpu
            or at_update
            or continue_after
        ):
            raise ValueError(
                "--from-fractional-65k requires the registered second leg printed by fractional_split. "
                "Reuse the existing d1536 --from-matched-65k 64 run."
            )
    delayed = from_matched_65k is not None or from_fractional_65k
    # The width-scaled d1536 reference reuses its older 64-update handoff.
    fractional_cut = history == History.CHUNKS_65K and (
        from_fractional_65k
        or (
            size == "d1536"
            and from_matched_65k == updates == FRACTIONAL_TARGETS[size] // 2
            and tuple(sorted(at_update)) == (8, 16, 32)
            and not continue_after
            and accelerator == Accelerator.H100
        )
    )
    if delayed and (
        target_phase != LCE_262K
        or from_16k is not None
        or from_65k_16g
        or from_direct_65k
        or (history != History.DOCUMENT and not fractional_cut)
    ):
        raise ValueError(
            "--from-matched-65k or --from-fractional-65k requires --phase 262k and no other parent. "
            "Use --history chunks65k only on the registered fractional split."
        )
    pilot_65k = from_65k_16g or from_direct_65k or delayed
    if size == "d2048" and target_phase == LCE_262K and not pilot_65k:
        raise ValueError(
            "d2048 has no published 65K parent. Select --from-65k-16g, --from-direct-65k or --from-matched-65k"
        )
    if attention == Attention.INHERIT and not pilot_65k:
        raise ValueError("--attention inherit requires --from-65k-16g, --from-direct-65k or --from-matched-65k")
    if attention == Attention.ANCHORED and not direct_from_4k:
        raise ValueError("--attention anchored requires --direct-from-4k")
    layout = _extension_layout(size, target_phase, mesh)
    schedule = ladder_schedule(layout.rung)
    rows = schedule.tokens_per_step // target_phase.seq_len
    continuation = lce_continuation(schedule.steps, target_phase)
    start = continuation.start_step
    resume_offset = 0
    suffix = ""
    variant: tuple[object, ...] = ()
    if pilot_65k or resume_65k:
        if from_direct_262k is not None:
            from .direct_262 import PILOTS  # noqa: PLC0415 - direct_262 imports train.

            source_name = f"grug/{PILOTS[size]}"
            restore_step = DIRECT_65K[size][1] + from_direct_262k
        elif from_fractional_65k:
            restore_step = fractional_steps(size, split=False)[-2]
            source_name = f"grug/{FRACTIONAL_MATCHED[size]}"
        elif from_matched_65k is not None:
            restore_step = handoff_step(size, from_matched_65k)
            source_name = f"grug/{MATCHED_PILOTS[size]}"
        else:
            source_name, restore_step = (D2048_65K_NAME, D2048_65K_STEP) if from_65k_16g else DIRECT_65K[size]
        source = ArtifactStep.adopt(
            source_name,
            D2048_65K_VERSION,
            f"{PUBLISHED_PREFIX}/{source_name}/{D2048_65K_VERSION}",
            kind=HeroThroughputResult,
            read_only=True,
        )
        if resume_control:
            start = schedule.steps
            resume_offset = restore_step - start
            suffix = "-direct4k"
        elif from_direct_262k is not None:
            start = restore_step
            suffix = f"-direct262u{from_direct_262k}"
        else:
            start = restore_step
            if from_fractional_65k:
                suffix = f"-fraction65u{updates}"
            elif from_matched_65k is not None:
                suffix = f"-matched65u{from_matched_65k}"
            else:
                suffix = "-direct65" if from_direct_65k else f"-s{start}"
    elif from_16k is not None:
        if target_phase != LCE_65K:
            raise ValueError("--from-16k selects the 16K pilot for a 65K run")
        first_phase = lce_continuation(schedule.steps, LCE_16K)
        if not 0 < from_16k.updates <= first_phase.stop_step - first_phase.start_step:
            raise ValueError("The requested handoff falls outside the 16K schedule")
        parent_run = _pilot_run(
            size,
            phase="16k",
            mix=LongMix(from_16k.long_weight),
            updates=from_16k.updates,
            at_update=from_16k.at_update,
            continue_after=from_16k.continue_after,
            accelerator=accelerator,
            wandb_mode=wandb_mode,
            version=version,
        )
        source = parent_run.read_only_source()
        restore = from_16k.updates if from_16k.restore_update is None else from_16k.restore_update
        if restore != from_16k.updates and restore not in parent_run.saves:
            raise ValueError("--from-16k-restore-update must select a saved update in the final 16K segment")
        start = first_phase.start_step + restore
        suffix = f"-p{restore}"
    else:
        if direct_from_4k:
            start = schedule.steps
            suffix = "-direct4k"
        elif size == "d2048" and target_phase == LCE_65K:
            raise ValueError("d2048 65K requires --from-16k LONG_WEIGHT UPDATES or --direct-from-4k")
        parent = "ctx4k" if direct_from_4k else {LCE_16K: "ctx4k", LCE_65K: "ctx16k", LCE_262K: "ctx65k"}[target_phase]
        source_name = f"grug/mochiko-{size}-{parent}"
        source = ArtifactStep.adopt(
            source_name,
            CONTEXT_STAGE_VERSION,
            f"{PUBLISHED_PREFIX}/{source_name}/{CONTEXT_STAGE_VERSION}",
            kind=HeroThroughputResult,
            read_only=True,
        )
    # The optimizer counts every 262K update. The 65K mixture advances only
    # on its own draws, so translate its origin by the intervening updates.
    mixture_start = schedule.steps + from_direct_262k if from_direct_262k is not None else start
    if from_16k is not None or direct_from_4k or pilot_65k:
        if data_seed is None:
            data_seed = DIRECT_262_SEED if pilot_65k else HANDOFF_DATA_SEED
        variant = (source.name, source.version, start)
        if from_fractional_65k:
            variant = (*variant, "from_fractional_65k", updates)
        if from_matched_65k is not None:
            variant = (*variant, "from_matched_65k", from_matched_65k)
        if from_direct_262k is not None:
            variant = (*variant, "from_direct_262k", from_direct_262k, mixture_start)
        click.echo(f"{phase.upper()} data seed {data_seed}, mixture starts at step {mixture_start}")
    # Keep the selected parent's optimizer count. Skipped 16K and 65K updates
    # do not become additional 262K budget.
    budget = continuation.stop_step - (continuation.start_step if pilot_65k else start)
    if not 0 < updates <= budget - resume_offset:
        raise ValueError(f"{size} supports 1 to {budget - resume_offset} updates at {phase}")

    model_phase = target_phase
    if attention == Attention.EARLY and target_phase != LCE_65K:
        raise ValueError("The early ramp is defined for the 65K extension")
    if attention != Attention.STANDARD:
        qk, floor = {
            LCE_16K: (schedule.model.qk_mult, SHORT_KEYS),
            LCE_65K: (LCE_16K.qk_mult, LCE_16K.seq_len),
            LCE_262K: (LCE_65K.qk_mult, LCE_65K.seq_len),
        }[LCE_65K if attention == Attention.INHERIT else target_phase]
        if attention == Attention.EARLY:
            # Match the two global scales while keeping short inputs at the 16K QK.
            scaling = LogScaling(n_floor=5_632, alpha=0.113, power=1.0)
        elif attention == Attention.ANCHORED:
            # A single log ramp connects the pretrained scale to the growing recipe's endpoint.
            end = qk * (1 + GROWING_ALPHA * math.log(target_phase.seq_len / floor))
            qk = schedule.model.qk_mult
            floor = SHORT_KEYS
            alpha = (end / qk - 1) / math.log(target_phase.seq_len / floor)
            scaling = LogScaling(n_floor=floor, alpha=alpha, power=1.0)
        else:
            scaling = LogScaling(n_floor=floor, alpha=GROWING_ALPHA, power=1.0)
        model_phase = dataclasses.replace(target_phase, qk_mult=qk, log_scaling=scaling)
        suffix += f"-{attention}"
        variant = (*variant, attention, qk, scaling)
        click.echo(
            f"Evaluate with --stage ctx{phase} --qk {qk:g} "
            f"--log-scale {scaling.n_floor} {scaling.alpha} {scaling.power:g}"
        )
    if gram_product == GramProduct.DENSE:
        suffix += "-dense"
        variant = (*variant, gram_product)
    if router_bias == RouterBiasMode.FROZEN:
        suffix += "-frozenqb"
        variant = (*variant, router_bias)
    model = lce_model(schedule.model, model_phase)
    if query_gate_scale:
        if target_phase != LCE_65K:
            raise ValueError("--query-gate-scale requires --phase 65k")
        gate = QueryGate(query_gate_scale)
        model = dataclasses.replace(model, query_gate=gate)
        suffix += "-qgate" + f"{gate.scale:g}".replace("-", "m").replace(".", "p")
        variant = (*variant, "query_gate", gate)
        click.echo(f"Score with --query-gate-scale {gate.scale:g}")
    if history_gradient is not None:
        if target_phase != LCE_65K:
            raise ValueError("--history-gradient requires --phase 65k")
        model = dataclasses.replace(model, history_gradient=history_gradient)
        suffix += f"-hgrad{history_gradient.direction}"
        variant = (*variant, "history_gradient", history_gradient)
    kv_parent = source
    expansion = None
    if expand_global_kv:
        expansion = GlobalKVExpansion.for_model(final_checkpoint_path(source.name, start), start, size, model)
        model = dataclasses.replace(model, global_kv_heads=expansion.target_heads)
        suffix += f"-kv{expansion.source_heads}to{expansion.target_heads}"
        variant = (*variant, source.version, expansion.checkpoint_metadata())
        click.echo(
            f"Global KV heads {expansion.source_heads} -> {expansion.target_heads}. Score with --global-kv expanded"
        )
    if expert_capacity is not None and expert_capacity != model.capacity_factor:
        if not math.isfinite(expert_capacity) or expert_capacity <= 0:
            raise ValueError("--expert-capacity must be finite and positive")
        adjusted = dataclasses.replace(model, capacity_factor=float(expert_capacity))
        views = [schedule.tokens_per_step]
        if distill is not None:
            views.append(rows * distill.crop)
        before = sum(_receiver_slots(model, layout, tokens) for tokens in views)
        after = sum(_receiver_slots(adjusted, layout, tokens) for tokens in views)
        # Three routed projections, two FLOPs per multiply-add and 3x for forward plus backward.
        per_slot = 18 * (model.latent_dim or model.hidden_dim) * model.intermediate_dim
        delta = (after - before) * per_slot * model.num_layers * layout.rung.global_device_count
        click.echo(
            f"Receiver factor {model.capacity_factor} -> {expert_capacity:g}, "
            f"transport {model.pooled_transport_capacity_factor}. "
            f"Slots/GPU/layer {before:,} -> {after:,} ({after / before - 1:+.2%}). "
            f"Routed training matmul FLOPs/update {delta:+.4e} vs control, excluding rematerialization."
        )
        model = adjusted
        suffix += f"-cap{expert_capacity:g}".replace(".", "p")
        variant = (*variant, "expert_capacity", float(expert_capacity))
    if sum(x is not None for x in (teacher_loss, evidence_loss, history_view, cue_loss, delta_gradient)) > 1:
        raise ValueError(
            "--teacher-loss, --evidence-loss, --history-view, --cue-loss and --delta-gradient are mutually exclusive"
        )
    view = HistoryView.for_model(size, history_view, model) if history_view is not None else None
    cue = CueTraining.for_model(size, cue_loss, model) if cue_loss is not None else None
    delta = DeltaGradient.for_model(size, delta_gradient, model) if delta_gradient is not None else None
    attention_hook = view or cue or delta
    paired = attention_hook or teacher_loss or evidence_loss
    if paired is not None:
        if view is not None:
            name, flag = "view", "history-view"
        elif delta is not None:
            name, flag = "delta", "delta-gradient"
        elif cue is not None:
            name, flag = "cue", "cue-loss"
        elif teacher_loss is not None:
            name, flag = "teacher", "teacher-loss"
        else:
            name, flag = "evidence", "evidence-loss"
        audit = updates == 8 if view is not None else paired.mode.value == "audit"
        streams = {"d1024": EVIDENCE_AUDIT_SEED} if audit else EVIDENCE_SEEDS
        if (
            not from_direct_65k
            or data_seed != streams.get(size)
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or rows != PERIODIC_BATCH
            or history != History.DOCUMENT
            or not model.report_capacity_overflow
            or long_pool_min is not None
            or return_density is not None
            or move_mention is not None
            or tile is not None
            or replay_span is not None
            or full_history_period is not None
            or cut_history_period is not None
            or choice is not None
            or distill is not None
            or continue_after
            or (*sorted(at_update), updates) != ((8,) if audit else PILOT_WINDOW)
        ):
            raise ValueError(
                f"--{flag} requires the direct 65K parent with ordinary rows and no other treatment. "
                "Audit or smoke at d1024 for 8 updates with --data-seed 262147. For pilots, save at 8, 16, 32 "
                "and 64 with seed 262145 at d1024 or 262144 at d1536 and d2048. Use GB200 only at d2048."
            )
        suffix += f"-{name}-{paired.mode}"
        variant = (*variant, flag.replace("-", "_"), paired)
    if distill is not None:
        if phase != "65k" or history != History.DOCUMENT or layout.rung.global_device_count != layout.batch_shards:
            raise ValueError("Paired distillation requires the 65K phase with document masks and CP1")
        suffix += f"-distill{distill.mode}"
        variant = (*variant, distill)
    if choice is not None:
        if phase != "65k" or history != History.DOCUMENT or distill is not None:
            raise ValueError("Distant choice requires a 65K document mask and its own auxiliary loss")
        suffix += f"-choice{choice.mode}"
        variant = (*variant, "choice", choice)
    if step_diagnostic:
        suffix += "-diag"
        variant = (*variant, "diagnostic")
    if mesh is not None:
        suffix += f"-n{mesh.nodes}cp{mesh.context_axis_size}"
        variant = (*variant, mesh)
    if distant_factor != 1:
        suffix += f"-distant{distant_factor:g}"
        variant = (*variant, "distant", distant_factor)
    if prefix_factor is not None:
        suffix += f"-prefix{prefix_factor:g}".replace(".", "p")
        variant = (*variant, "prefix", float(prefix_factor), PREFIX, PREFIX_KEYS)
    if replay_fraction:
        suffix += f"-replay{replay_fraction:g}".replace(".", "p")
        variant = (*variant, "replay", float(replay_fraction), BLOCK_SIZE, MIN_GAP)
    if relabel is not None:
        suffix += f"-relabel{relabel}"
        variant = (*variant, "relabel", relabel, RELABEL_RECIPE)
    if tail_factor != 1:
        suffix += f"-tail{tail_factor:g}".replace(".", "p")
        variant = (*variant, "tail", float(tail_factor), PREFIX_KEYS, TAIL_KEYS)
    pool_262k = long_pool_min is not None and target_phase == LCE_262K
    if long_pool_min is not None:
        if phase not in ("65k", "262k") or replay_fraction or distant_factor != 1 or tail_factor != 1:
            raise ValueError("A restricted long pool requires 65K or 262K with unmodified rows and loss weights")
        if pool_262k and (not from_direct_65k or history != History.DOCUMENT or long_pool_min not in LENGTH_THRESHOLDS):
            raise ValueError("At 262K use --from-direct-65k with document history and --long-pool-min 131072 or 262144")
        blocks = math.ceil(updates * rows / _MIXTURE_BLOCK_SIZE)
        if any(math.ceil(end * rows / _MIXTURE_BLOCK_SIZE) != blocks for end in continue_after):
            raise ValueError("The extended long pool would require a different supply guard")
        suffix += f"-pool{long_pool_min}"
        variant = (*variant, "long_pool", long_pool_min, blocks, _MIXTURE_BLOCK_SIZE)
    if return_density is not None:
        if (
            not isinstance(return_density, ReturnArm)
            or not from_direct_65k
            or size not in ("d1024", "d1536", "d2048")
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or history != History.DOCUMENT
            or long_pool_min is not None
            or continue_after
            or (*sorted(at_update), updates) != PILOT_WINDOW
        ):
            raise ValueError(
                "--return-density requires the direct 65K parent at d1024, d1536 or d2048 (GB200), "
                "standard document sampling and saves at 8, 16, 32 and 64"
            )
        suffix += f"-density-{return_density}"
        variant = (*variant, "return_density", return_density, DENSITY_RECIPE)
    if cut_history_width is not None and (
        cut_history_width != HALF_HISTORY_WIDTH or cut_history_period != 4 or updates <= PILOT_WINDOW[-1]
    ):
        raise ValueError("--cut-history-width 131072 requires --cut-history-period 4 on the long save grid")
    history_width = LCE_65K.seq_len if cut_history_width is None else cut_history_width
    periodic = full_history_period is not None or cut_history_period is not None
    if periodic:
        long_cut = (
            cut_history_period is not None
            and size in LONG_CUT_PILOTS
            and (cut_history_period != 4 or updates > PILOT_WINDOW[-1])
        )
        expected_saves = long_cut_saves(size) if long_cut else PILOT_WINDOW
        if long_cut and size == "d2048" and updates == TERMINAL_CUT_SAVES[-1]:
            if cut_history_period == 4 and cut_history_width is None:
                raise ValueError("At 1833 updates --cut-history-period 4 requires --cut-history-width 131072")
            expected_saves = TERMINAL_CUT_SAVES
        if (
            (full_history_period, cut_history_period) not in CUT_PATTERNS
            or not from_direct_65k
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or rows != PERIODIC_BATCH
            or history != History.DOCUMENT
            or return_density is not None
            or long_pool_min is not None
            or continue_after
            or (*sorted(at_update), updates) != expected_saves
        ):
            raise ValueError(
                "Choose --full-history-period 2 or 4 or --cut-history-period 4 through 10 with the direct 65K parent, "
                f"standard document sampling, 16 rows per update and standalone saves at {expected_saves}. "
                "Use GB200 at d2048 and H100 elsewhere."
            )
        if cut_history_period is not None:
            suffix += f"-cutperiod{cut_history_period}"
            if cut_history_width is not None:
                suffix += f"-w{history_width}"
            cuts = CUT_PATTERNS[None, cut_history_period]
            variant = (*variant, "cut_history_period", cut_history_period, rows, history_width, cuts)
        else:
            suffix += f"-period{full_history_period}"
            variant = (*variant, "full_history_period", full_history_period, rows, LCE_65K.seq_len)
    if move_mention is not None:
        if (
            not isinstance(move_mention, MoveArm)
            or not from_direct_65k
            or data_seed != MOVE_SEEDS[size]
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or history != History.DOCUMENT
            or long_pool_min is not None
            or return_density is not None
            or periodic
            or continue_after
            or (*sorted(at_update), updates) != PILOT_WINDOW
        ):
            raise ValueError(
                "--move-mention requires the direct 65K parent, document history, no other row edits, "
                "saves at 8, 16, 32 and 64, --data-seed 262145 at d1024 only, and GB200 at d2048 only"
            )
        suffix += f"-move-{move_mention}"
        variant = (*variant, "move_mention", move_mention, NearWindow.RECENT64.recipe)
    if tile is not None:
        if (
            not isinstance(tile, TileArm)
            or (size, tile) not in TILE_PILOTS
            or not from_direct_65k
            or data_seed != DIRECT_262_SEED
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or rows != PERIODIC_BATCH
            or history != History.DOCUMENT
            or long_pool_min is not None
            or return_density is not None
            or move_mention is not None
            or periodic
            or continue_after
            or (*sorted(at_update), updates) != PILOT_WINDOW
        ):
            raise ValueError(
                "--tile requires d1536 (H100) or d2048 (GB200), the direct 65K parent, "
                "unmodified document history, seed 262144 and saves at 8, 16, 32 and 64"
            )
        suffix += f"-tile-{tile}"
        variant = (*variant, "tile", tile, TILE_RECIPE)
    if replay_span is not None:
        if (
            not isinstance(replay_span, ReplayArm)
            or not from_direct_65k
            or data_seed != REPLAY_SEEDS[size]
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or rows != PERIODIC_BATCH
            or history != History.DOCUMENT
            or long_pool_min is not None
            or return_density is not None
            or move_mention is not None
            or tile is not None
            or periodic
            or continue_after
            or (*sorted(at_update), updates) != PILOT_WINDOW
        ):
            raise ValueError(
                "--replay-span requires the audited direct 65K stream, no other row edits, document history, "
                "saves at 8, 16, 32 and 64, seed 262145 at d768 and d1024 or 262144 at d1536 and d2048, "
                "and GB200 at d2048 only"
            )
        suffix += f"-replay-span-{replay_span}"
        variant = (*variant, "replay_span", replay_span, REPLAY_RECIPE)
    repeat = from_direct_65k and data_seed in REPEAT_SEEDS
    if repeat:
        offsets = (*sorted(at_update), updates)
        short_pair = not periodic and history in (History.DOCUMENT, History.CHUNKS_65K) and offsets == PILOT_WINDOW
        long_pair = (
            size == "d1024"
            and history == History.DOCUMENT
            and full_history_period is None
            and cut_history_period in (None, 7)
            and offsets == long_cut_saves(size)
        )
        if (
            not (short_pair or long_pair)
            or accelerator != (Accelerator.GB200 if size == "d2048" else Accelerator.H100)
            or long_pool_min is not None
            or return_density is not None
            or continue_after
        ):
            raise ValueError(
                "Paired --data-seed repeats require standalone document or chunks65k runs with saves at "
                "8, 16, 32 and 64, or the full d1024 grid with document history and optional --cut-history-period 7. "
                "Use GB200 at d2048 and H100 elsewhere."
            )
    if history == History.ROW:
        if (
            phase != "65k"
            or intact
            or long_pool_min is not None
            or replay_fraction
            or distant_factor != 1
            or tail_factor != 1
        ):
            raise ValueError("Whole-row history requires regular 65K sampling and loss")
        suffix += "-row"
        variant = (*variant, "history", history)
    elif (
        history == History.CHUNKS_65K
        or repeat
        or delayed
        or pool_262k
        or paired is not None
        or move_mention is not None
        or tile is not None
        or replay_span is not None
        or return_density is not None
        or periodic
    ):
        if (
            (not from_direct_65k and not delayed)
            or attention != Attention.INHERIT
            or mix != LongMix(16.0)
            or (data_seed != DIRECT_262_SEED and not repeat and paired is None)
            or mesh is not None
            or replay_fraction
            or distant_factor != 1
            or any(multiplier != 1 for _, multiplier in rates)
            or router_bias != RouterBiasMode.UPDATE
            or expand_global_kv
            or expert_capacity is not None
            or gram_product != GramProduct.SYRK
            or step_diagnostic
        ):
            raise ValueError(
                "Paired --data-seed repeats, --history chunks65k, --full-history-period, --cut-history-period, "
                "--long-pool-min at 262K, --evidence-loss, --teacher-loss, --history-view, --cue-loss, "
                "--delta-gradient, --move-mention, --tile, --replay-span, --return-density, "
                "--from-matched-65k and --from-fractional-65k "
                "require "
                "--phase 262k --attention inherit --long-weight 16 with the unmodified recipe"
            )
        if history == History.CHUNKS_65K:
            suffix += f"-{history}"
            variant = (*variant, "history", history, LCE_65K.seq_len)
    if intact is not None:
        if phase != "65k" or long_pool_min is not None or replay_fraction or distant_factor != 1 or tail_factor != 1:
            raise ValueError("Intact windows require the regular 65K sampling pool and loss")
        suffix += "-intact" if intact.replacement is None else "-natural"
        variant = (*variant, "intact", intact)
    for label, multiplier in rates:
        if multiplier != 1:
            suffix += f"-{label}{multiplier:g}".replace(".", "p")
            variant = (*variant, label, float(multiplier))
    run = _pilot_run(
        size,
        phase=phase,
        mix=mix,
        updates=updates,
        at_update=at_update,
        continue_after=continue_after,
        accelerator=accelerator,
        wandb_mode=wandb_mode,
        version=version,
        data_seed=data_seed,
        suffix=suffix,
        variant=variant,
        cooldown=cooldown,
        cool_to_update=cool_to_update,
        curriculum=curriculum,
        resume_offset=resume_offset,
    )
    if move_mention is not None and run.run_id != MOVE_PILOTS[size, move_mention]:
        raise ValueError("--move-mention requires the registered pilot with --version 2026.12.23 --wandb-mode offline")
    if tile is not None and run.run_id != TILE_PILOTS[size, tile]:
        raise ValueError("--tile requires the registered pilot with --version 2026.12.23 --wandb-mode offline")
    if replay_span is not None and run.run_id != REPLAY_PILOTS[size, replay_span]:
        raise ValueError("--replay-span requires the registered pilot with --version 2026.12.23 --wandb-mode offline")

    # Only the restore point advances. The optimizer and shuffled mixture keep their original phase origin.
    source_step = start + resume_offset
    stop_step = start + run.stop_update
    if run.previous is not None:
        source = run.previous
        branch = curriculum or cooldown
        source_step += branch.restore_update if branch is not None else continue_after[-1]
    optimizer = dataclasses.replace(
        schedule.optimizer,
        schedule_extension=continuation.schedule_extension,
        use_syrk=gram_product == GramProduct.SYRK,
        learning_rate=schedule.optimizer.learning_rate * lr_multiplier,
        expert_bank_lr_multiplier=expert_bank_lr_multiplier,
        global_attention_lr_multiplier=global_attention_lr_multiplier,
        adam_lr=schedule.optimizer.adam_lr * lr_multiplier * adam_lr_multiplier,
    )
    if cooldown is not None:
        optimizer = cooldown.optimizer(optimizer, run.stop_update)
        click.echo(
            f"Cooldown on counts {stop_step - cooldown.duration} through {stop_step - 1}, "
            f"ending at {cooldown.terminal_ratio:g} of each peak rate"
        )
    # Bind the same LCE recipe to the extra rung without changing Grug's published H100 ladder.
    stage = build_ladder_stage_run(
        run_id=run.run_id,
        size=size,
        layout=layout,
        context_axis_size=layout.rung.global_device_count // layout.batch_shards,
        schedule=schedule,
        stage=LadderStage(
            model=model,
            optimizer=optimizer,
            train_batch_size=rows,
            stop_step=start + budget,
            steps_per_eval=max(1, round(budget / 4)),
            max_grad_norm=HERO_MAX_GRAD_NORM,
            initialize_from=InitialCheckpoint(source, source_step),
            long_context_start_step=None,
        ),
        seed=0,
        mixture_switch_fraction=MOCHIKO_MIXTURE_SWITCH_FRACTION,
        checkpoint_every=None,
        wandb_project=DEFAULT_WANDB_PROJECT,
        version=run.version,
    )
    resources = stage.runtime_args["train_resources"]
    if accelerator == Accelerator.GB200:
        # Each physical GB200 node hosts half of one eight-GPU replica (production d2048 at f37fbcfec5).
        resources = ResourceConfig.with_gpu(
            "GB200", count=4, cpu=32, ram="600g", disk="900g", replicas=layout.rung.global_device_count // 4
        )
    elif size == "d2048":
        # The four-GPU production tasks peaked at 314 GiB of host RAM with pinned masters and optimizer.
        resources = dataclasses.replace(resources, ram="1t")
    stage = dataclasses.replace(stage, runtime_args={**stage.runtime_args, "train_resources": resources})
    # Read just the ladder recipe. This avoids resolving its retired store and validation artifacts.
    template: GrugRunConfig = stage.build_config(StepContext.for_fingerprint(stage.runtime_args.keys(), stage.deps))

    def build_config(ctx: StepContext) -> GrugRunConfig:
        # Levanter saves at absolute multiples. Each interval ends on its one requested checkpoint.
        keep = [{"every": start + offset, "until": start + offset} for offset in run.saves]
        execution = template.trainer
        if paired is not None and execution.balance_attention_rows:
            raise ValueError("Paired auxiliary losses require the original batch ordering")
        trainer = execution.trainer
        if step_diagnostic:
            # Force one standalone loss/gradient computation on the real phase handoff batch.
            # This separates stalls in the model from those requiring the complete optimizer step.
            watch = dataclasses.replace(
                trainer.watch,
                interval=start,
                watch_targets=["grads"],
                include_per_parameter_norms=False,
                split_scan_layers=False,
            )
            trainer = dataclasses.replace(trainer, watch=watch)
            execution = dataclasses.replace(execution, watch_mode=WatchMode.DIAGNOSTIC)
        assert isinstance(trainer.tracker, WandbConfig)
        tracker = dataclasses.replace(
            trainer.tracker, mode=wandb_mode, group="mochiko-context-169", replicate_path=ctx.output_path
        )
        checkpointer = dataclasses.replace(
            trainer.checkpointer,
            base_path=prefix_join(ctx.output_path, "checkpoints"),
            temporary_base_path=temporary_checkpoint_base_path(ctx.output_path),
            keep=keep,
        )
        resume_paths = checkpoint_resume_paths(ctx.output_path)
        resume_paths.append(final_checkpoint_path(ctx.artifact_path(source), source_step))
        handoff = None
        if expansion is not None:
            handoff = dataclasses.replace(
                expansion, source_checkpoint=final_checkpoint_path(ctx.artifact_path(kv_parent), start)
            )
        trainer = dataclasses.replace(
            trainer, tracker=tracker, checkpointer=checkpointer, load_checkpoint_path=resume_paths
        )
        data = sampled_data(ctx, schedule=schedule, phase=target_phase, start=mixture_start, mix=mix)
        if curriculum is not None:
            data = with_curriculum(data, curriculum)
        elif history == History.ROW:
            data = dataclasses.replace(data, block_cross_document_attention=False)
        elif history == History.CHUNKS_65K or periodic:
            if execution.balance_attention_rows:
                raise ValueError("Attention-based row balancing would change the order of masked rows")
            data = with_chunk_boundaries(
                data,
                width=history_width,
                full_history_period=full_history_period,
                cut_history_period=cut_history_period,
            )
        elif intact is not None:
            data = with_intact_rows(data, intact)
        elif long_pool_min is not None:
            data = with_long_pool(
                data, min_tokens=long_pool_min, pilot_rows=updates * rows, seq_len=target_phase.seq_len
            )
        elif return_density is not None:
            data = with_passage_return(data, arm=return_density, match=ReturnMatch.DENSITY)
        elif move_mention is not None:
            data = with_displacement(data, arm=move_mention, near_window=NearWindow.RECENT64)
        elif tile is not None:
            if execution.balance_attention_rows:
                raise ValueError("--tile requires the audited optimizer batch ordering")
            data = with_tiles(data, arm=tile)
        elif replay_span is not None:
            data = with_replay_spans(data, arm=replay_span)
        elif replay_fraction:
            data = with_replay(data, fraction=replay_fraction)
        elif relabel is not None:
            data = with_relabel(data, mode=relabel)
        elif tail_factor != 1:
            data = with_tail_loss(data, factor=tail_factor)
        elif prefix_factor is not None:
            data = with_distant_loss(data, factor=prefix_factor, match=DistantMatch.PREFIX)
        else:
            data = with_distant_loss(data, factor=distant_factor)
        return dataclasses.replace(
            template,
            trainer=dataclasses.replace(
                execution,
                trainer=trainer,
                data_seed=data_seed,
                router_bias_mode=router_bias,
                auxiliary_loss=paired or choice or distill,
                checkpoint_handoff=handoff,
            ),
            data=data,
            resources=ctx.runtime_arg("train_resources"),
            processes_per_task=resources.device.count,
            termination_grace_seconds=None if ctx.is_fingerprint else HERO_TERMINATION_GRACE_SECONDS,
            stop_after_steps=stop_step,
            eval=None,
        )

    deps = (source, SAMPLE, kv_parent) if expansion is not None and run.previous is not None else (source, SAMPLE)
    handle = dataclasses.replace(stage, deps=deps, build_config=build_config)
    if attention_hook is not None:
        handle = dataclasses.replace(handle, run=run_attention_training)
    click.echo(f"Start at {final_checkpoint_path(source.path(PUBLISHED_PREFIX), source_step)}")
    new_tokens = (stop_step - source_step) * schedule.tokens_per_step
    click.echo(f"Train {new_tokens:,} tokens and save under {handle.name}/{run.version}")
    click.echo(f"Permanent steps {[start + offset for offset in [*run.saves, run.stop_update]]}")
    return handle


@click.command()
@click.option("--size", type=click.Choice((*H100_LADDER_SIZES, "d2048")), required=True)
@click.option(
    "--accelerator",
    type=click.Choice([gpu.value for gpu in Accelerator]),
    default=Accelerator.H100.value,
    show_default=True,
)
@click.option("--phase", type=click.Choice(tuple(PHASES)), default="16k", show_default=True)
@click.option(
    "--history-gradient",
    type=click.Choice([direction.value for direction in HistoryDirection]),
    help="Adjust global attention gradients at 65K using full vs recent outputs. Omit for native gradients.",
)
@click.option(
    "--query-gate-scale",
    type=float,
    default=0.0,
    help="Modulate global query scale by the learned head gate above 4608 visible keys at 65K.",
)
@click.option("--expand-global-kv", is_flag=True, help="Untie repeated global KV heads once at the phase handoff.")
@click.option(
    "--gram-product",
    type=click.Choice([option.value for option in GramProduct]),
    default=GramProduct.SYRK.value,
    help="Compute Newton-Schulz Gram products with the specialized kernel or dense products.",
)
@click.option("--step-diagnostic", is_flag=True, help="Run a separate loss and gradient probe on the handoff step.")
@click.option(
    "--attention",
    type=click.Choice([mode.value for mode in Attention]),
    default=Attention.STANDARD.value,
    show_default=True,
    help="Growing scales global queries over QK 1.30, 1.48 or 1.66. Early is 65K only. "
    "Inherit keeps the selected 65K pilot's scaling. Anchored starts at the direct 4K parent's scale.",
)
@click.option(
    "--mesh",
    nargs=2,
    type=click.IntRange(min=1),
    metavar="EIGHT_GPU_GROUPS CONTEXT_SHARDS",
    help="Set the number of eight-GPU replicas and context shards. Keep the global batch and schedule.",
)
@click.option(
    "--updates", type=click.IntRange(min=1), required=True, help="Updates since the handoff or --resume-control save."
)
@click.option(
    "--curriculum",
    type=(click.Choice([order.value for order in Order]), click.IntRange(min=1), click.IntRange(min=1)),
    metavar="ORDER RESTORE_UPDATE STOP_UPDATE",
    help="Branch the original direct 16x growing pilot with long-first or short-first ordering.",
)
@click.option(
    "--cooldown",
    type=(click.IntRange(min=1), click.IntRange(min=2), click.FloatRange(min=0, min_open=True)),
    metavar="RESTORE_UPDATE DURATION TERMINAL_RATIO",
    help="Branch a direct 65K pilot at an interior --at-update and cool each rate to a fraction of its peak.",
)
@click.option(
    "--cool-to-update",
    type=click.IntRange(min=1),
    help="End --cooldown earlier at this phase update. Keep the original --updates and --at-update flags.",
)
@click.option(
    "--lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Scale MuonH, AdamH and Adam rates for this phase while retaining the absolute decay schedule.",
)
@click.option(
    "--expert-capacity",
    type=click.FloatRange(min=0, min_open=True),
    help="Absolute pooled-wave expert receiver factor. Omit to retain the recipe. Sender capacity stays fixed.",
)
@click.option(
    "--expert-bank-lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Additional MuonH multiplier for routed expert gate, up and down matrices only.",
)
@click.option(
    "--global-attention-lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Additional MuonH multiplier for Q, K, V and output projections in global layers only.",
)
@click.option(
    "--adam-lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Additional ordinary Adam multiplier. The AdamH output head uses the main MuonH rate.",
)
@click.option(
    "--continue-after",
    type=click.IntRange(min=1),
    multiple=True,
    help="Repeat for each prior endpoint in increasing order. Repeat all earlier --at-update saves.",
)
@click.option(
    "--distill",
    type=click.Choice([mode.value for mode in Distill]),
    help="Add a short crop with CE alone or a constant or adaptive teacher weight.",
)
@click.option(
    "--distant-choice",
    type=click.Choice([mode.value for mode in Choice]),
    help="Supervise distant repeats with distant-only or full vocabulary normalization.",
)
@click.option(
    "--evidence-loss",
    type=click.Choice([mode.value for mode in Evidence]),
    help="Direct 262K only. Audit with zero auxiliary gradient or apply current or delayed evidence weights.",
)
@click.option(
    "--teacher-loss",
    type=click.Choice([mode.value for mode in Teacher]),
    help="Direct 262K only. Audit or distill an aligned or randomized distant-passage contrast.",
)
@click.option(
    "--cue-loss",
    type=click.Choice([mode.value for mode in Cue]),
    help="Direct 262K only. Supervise the attention to distant continuations or the matched adjacent keys.",
)
@click.option(
    "--delta-gradient",
    type=click.Choice([mode.value for mode in DeltaMode]),
    help="Direct 262K only. Audit or amplify full minus recent attention gradients or late-query gradients.",
)
@click.option(
    "--history-view",
    type=click.Choice([mode.value for mode in View]),
    help="Direct 262K only. Match attention span in one global layer while changing which keys it reads.",
)
@click.option(
    "--router-bias",
    type=click.Choice([mode.value for mode in RouterBiasMode]),
    default=RouterBiasMode.UPDATE.value,
    help="Update router balancing biases or retain the restored checkpoint's biases throughout this phase.",
)
@click.option(
    "--direct-from-4k",
    is_flag=True,
    help="Start 65K at the published 4K checkpoint with the same fresh shuffle as --from-16k.",
)
@click.option(
    "--resume-control",
    is_flag=True,
    help="Continue the direct 16x growing 65K parent. Count --updates and --at-update from this restore.",
)
@click.option(
    "--from-65k-16g",
    is_flag=True,
    help="Start d2048 262K from the staged 16x growing 65K pilot at step 224884.",
)
@click.option(
    "--from-direct-65k",
    is_flag=True,
    help="Start 262K from the selected direct 16x growing checkpoint for d768 through d2048.",
)
@click.option(
    "--from-matched-65k",
    type=int,
    metavar="N",
    help="Start 262K after 8, 16, 32 or 64 equivalent updates of 65K training, rounded by analytic FLOPs.",
)
@click.option(
    "--from-fractional-65k",
    is_flag=True,
    help="Restore the width-scaled 65K half-budget save. Use fractional_split to print the exact commands.",
)
@click.option(
    "--from-direct-262k",
    type=int,
    metavar="N",
    help="Restore direct 262K update 32, then resume the interrupted 65K mixture for the reverse split.",
)
@click.option(
    "--from-16k",
    type=(click.FloatRange(min=0, min_open=True), click.IntRange(min=1)),
    metavar="LONG_WEIGHT UPDATES",
    help="Identify a standard 16K pilot by its full update count. Defaults to its final checkpoint.",
)
@click.option(
    "--from-16k-restore-update",
    type=click.IntRange(min=1),
    help="Select an earlier permanent save in the source's final 16K segment, relative to the start of 16K.",
)
@click.option(
    "--from-16k-at-update", type=click.IntRange(min=1), multiple=True, help="Repeat each 16K --at-update save."
)
@click.option(
    "--from-16k-continue-after",
    type=click.IntRange(min=1),
    multiple=True,
    help="Repeat the 16K pilot's --continue-after endpoints in increasing order.",
)
@click.option("--at-update", type=int, multiple=True, help="Save after N extension updates. Repeatable.")
@click.option("--data-seed", type=click.IntRange(min=0), help="Override the training data shuffle seed.")
@click.option(
    "--long-weight", type=float, required=True, help="Weight tokens in documents over 65,536 within each cell."
)
@click.option(
    "--distant-factor",
    type=click.FloatRange(min=1.0),
    default=1.0,
    help="Relative loss weight for token repeats with a matching four-token prefix only beyond 4096 tokens.",
)
@click.option(
    "--prefix-factor",
    type=click.FloatRange(min=1.0, min_open=True),
    help="65K only. Upweight all successors of four-token prefixes last seen over 16,384 tokens ago.",
)
@click.option(
    "--replay-fraction",
    type=click.FloatRange(0, 0.5),
    default=0.0,
    show_default=True,
    help="Target fraction of eligible document tokens replaced by distant copies. Exclusive with --distant-factor.",
)
@click.option(
    "--relabel",
    type=click.Choice([mode.value for mode in Relabel]),
    help="On direct growing 65K runs, move first-mention loss to distant repeats, optionally swapping matched words.",
)
@click.option(
    "--long-pool-min",
    type=click.IntRange(min=65_537),
    help="Restrict sufficiently supplied long streams to documents above this token count.",
)
@click.option("--pool-report", is_flag=True, help="Report expected long-stream supply from length metadata, then exit.")
@click.option(
    "--return-density",
    type=click.Choice([arm.value for arm in ReturnArm]),
    help="Direct 262K only. Move half a block's loss toward dense distant cues or the matched placebo.",
)
@click.option(
    "--move-mention",
    type=click.Choice([arm.value for arm in MoveArm]),
    help="Direct 262K only. Rotate prior mentions into the far or near band after recent64 preflight.",
)
@click.option(
    "--tile",
    type=click.Choice([arm.value for arm in TileArm]),
    help="Direct 262K only. Place the matched distractor after or before the true passage following tile_audit.",
)
@click.option(
    "--replay-span",
    type=click.Choice([arm.value for arm in ReplayArm]),
    help="Direct 262K only. Put a verbatim training passage in the far or near slot after replay_audit.",
)
@click.option(
    "--tail-factor",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="65K only. Relative loss weight above 48K vs 16K to 48K, preserving document totals.",
)
@click.option(
    "--audit-tail-rows",
    type=click.IntRange(min=1),
    help="Audit N initial mixture rows on CPU with --tail-factor, --prefix-factor or --relabel, then exit.",
)
@click.option("--history", type=click.Choice([h.value for h in History]), default=History.DOCUMENT.value)
@click.option(
    "--full-history-period",
    type=click.Choice((2, 4)),
    help="Use full history every kth 16-row update and fixed 65K chunks otherwise. Direct 262K pilots only.",
)
@click.option(
    "--cut-history-period",
    type=click.Choice(CUT_PERIODS),
    help="Cut history on the first batch of every k. Direct 262K only, k=4 for the shorter 64-update pilot.",
)
@click.option(
    "--cut-history-width",
    type=click.Choice((HALF_HISTORY_WIDTH,)),
    help="Split cut batches into two 131072-token blocks instead of four 65K blocks. Long period-4 runs only.",
)
@click.option("--intact-plan", nargs=2, help="Private slot archive URI and SHA-256 for same-cell intact replacements.")
@click.option("--intact-source", nargs=2, help="Alternate intact source URI and SHA-256 for the same planned slots.")
@click.option("--code-weight", type=float, default=1.0, help="Relative weight of code and software clusters.")
@click.option("--agent-weight", type=float, default=1.0, help="Relative weight of the agent transcript cluster.")
@click.option("--wandb-mode", type=click.Choice(("online", "offline")), default="online", show_default=True)
@build_options
def main(
    size: str,
    phase: str,
    attention: str,
    query_gate_scale: float,
    history_gradient: str | None,
    expand_global_kv: bool,
    router_bias: str,
    expert_capacity: float | None,
    distill: str | None,
    distant_choice: str | None,
    evidence_loss: str | None,
    teacher_loss: str | None,
    history_view: str | None,
    cue_loss: str | None,
    delta_gradient: str | None,
    step_diagnostic: bool,
    gram_product: str,
    accelerator: str,
    mesh: tuple[int, int] | None,
    distant_factor: float,
    prefix_factor: float | None,
    replay_fraction: float,
    relabel: str | None,
    tail_factor: float,
    long_pool_min: int | None,
    return_density: str | None,
    move_mention: str | None,
    tile: str | None,
    replay_span: str | None,
    history: str,
    full_history_period: int | None,
    cut_history_period: int | None,
    cut_history_width: int | None,
    intact_plan: tuple[str, str] | None,
    intact_source: tuple[str, str] | None,
    pool_report: bool,
    audit_tail_rows: int | None,
    lr_multiplier: float,
    expert_bank_lr_multiplier: float,
    global_attention_lr_multiplier: float,
    adam_lr_multiplier: float,
    updates: int,
    cooldown: tuple[int, int, float] | None,
    cool_to_update: int | None,
    curriculum: tuple[str, int, int] | None,
    continue_after: tuple[int, ...],
    direct_from_4k: bool,
    resume_control: bool,
    from_65k_16g: bool,
    from_direct_65k: bool,
    from_matched_65k: int | None,
    from_fractional_65k: bool,
    from_direct_262k: int | None,
    from_16k: tuple[float, int] | None,
    from_16k_restore_update: int | None,
    from_16k_at_update: tuple[int, ...],
    from_16k_continue_after: tuple[int, ...],
    at_update: tuple[int, ...],
    data_seed: int | None,
    long_weight: float,
    code_weight: float,
    agent_weight: float,
    wandb_mode: str,
) -> ArtifactStep[HeroThroughputResult]:
    if from_16k is None and (from_16k_at_update or from_16k_continue_after or from_16k_restore_update is not None):
        raise click.UsageError("16K source saves require --from-16k LONG_WEIGHT UPDATES")
    if intact_source and not intact_plan:
        raise click.UsageError("--intact-source requires --intact-plan")
    intact = None
    if intact_plan:
        intact = IntactRows(Archive(*intact_plan), Archive(*intact_source) if intact_source else None)
    handoff = None
    if from_16k is not None:
        handoff = Handoff16K(
            *from_16k,
            at_update=from_16k_at_update,
            continue_after=from_16k_continue_after,
            restore_update=from_16k_restore_update,
        )
    if audit_tail_rows and (
        (tail_factor == 1 and prefix_factor is None and relabel is None) or click.get_current_context().params["do_run"]
    ):
        raise click.UsageError(
            "--audit-tail-rows requires --tail-factor, --prefix-factor or --relabel and excludes --run"
        )
    if pool_report and (long_pool_min is None or click.get_current_context().params["do_run"]):
        raise click.UsageError("--pool-report requires --long-pool-min and excludes --run")
    handle = pilot(
        size,
        phase=phase,
        attention=Attention(attention),
        query_gate_scale=query_gate_scale,
        history_gradient=HistoryGradient(HistoryDirection(history_gradient)) if history_gradient else None,
        expand_global_kv=expand_global_kv,
        router_bias=RouterBiasMode(router_bias),
        expert_capacity=expert_capacity,
        distill=DistillObjective(Distill(distill)) if distill else None,
        choice=ChoiceObjective(Choice(distant_choice)) if distant_choice else None,
        evidence_loss=EvidenceObjective(Evidence(evidence_loss)) if evidence_loss else None,
        teacher_loss=TeacherObjective(Teacher(teacher_loss)) if teacher_loss else None,
        history_view=View(history_view) if history_view else None,
        cue_loss=Cue(cue_loss) if cue_loss else None,
        delta_gradient=DeltaMode(delta_gradient) if delta_gradient else None,
        step_diagnostic=step_diagnostic,
        gram_product=GramProduct(gram_product),
        accelerator=Accelerator(accelerator),
        mesh=Layout(*mesh) if mesh else None,
        distant_factor=distant_factor,
        prefix_factor=prefix_factor,
        replay_fraction=replay_fraction,
        relabel=Relabel(relabel) if relabel else None,
        tail_factor=tail_factor,
        long_pool_min=long_pool_min,
        return_density=ReturnArm(return_density) if return_density else None,
        move_mention=MoveArm(move_mention) if move_mention else None,
        tile=TileArm(tile) if tile else None,
        replay_span=ReplayArm(replay_span) if replay_span else None,
        intact=intact,
        history=History(history),
        full_history_period=full_history_period,
        cut_history_period=cut_history_period,
        cut_history_width=cut_history_width,
        lr_multiplier=lr_multiplier,
        expert_bank_lr_multiplier=expert_bank_lr_multiplier,
        global_attention_lr_multiplier=global_attention_lr_multiplier,
        adam_lr_multiplier=adam_lr_multiplier,
        updates=updates,
        cooldown=Cooldown(*cooldown) if cooldown is not None else None,
        cool_to_update=cool_to_update,
        curriculum=Curriculum(Order(curriculum[0]), *curriculum[1:]) if curriculum else None,
        continue_after=continue_after,
        direct_from_4k=direct_from_4k,
        resume_control=resume_control,
        from_65k_16g=from_65k_16g,
        from_direct_65k=from_direct_65k,
        from_matched_65k=from_matched_65k,
        from_fractional_65k=from_fractional_65k,
        from_direct_262k=from_direct_262k,
        from_16k=handoff,
        mix=LongMix(long_weight, code_weight, agent_weight),
        at_update=at_update,
        data_seed=data_seed,
        wandb_mode=wandb_mode,
    )
    if pool_report:
        configure_coreweave_s3()
        data = materialized_config(handle, PUBLISHED_PREFIX).data
        assert isinstance(data, LongPoolDataConfig)
        click.echo(json.dumps(dataclasses.asdict(long_pool_report(data)), allow_nan=False))
        click.get_current_context().exit()
    if audit_tail_rows:
        configure_coreweave_s3()
        config = materialized_config(handle, PUBLISHED_PREFIX)
        if relabel is not None:
            audit = audit_relabel_mixture
        else:
            audit = audit_prefix_mixture if prefix_factor is not None else audit_mixture
        report = audit(config, rows=audit_tail_rows)
        click.echo(json.dumps(dataclasses.asdict(report), allow_nan=False))
        click.get_current_context().exit()
    return handle


if __name__ == "__main__":
    main()
