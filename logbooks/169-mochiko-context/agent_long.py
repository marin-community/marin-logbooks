# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AgenticBPB on sessions containing calls after 65,536 tokens in both tokenizations.

Use --stage qwen --size 2B or --stage ctx262k --size d2048 --qk 1.48
--log-scale 16384 .20 1 --checkpoint PATH. Add --steps S1 S2 S3 S4 for a
registered four-save mean, ending at PATH. Both require --corpus and --out.

Score every call in each retained session to preserve the original denominator
and permit direct checks of the 65K view. Eligibility for the long-call analysis
is common_history >= min_common_history. Both views share one bounded suffix
probe at 65K. The 262K window starts at zero and covers the whole session.
"""

import argparse
from dataclasses import replace

import numpy as np
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from . import agent_score, measure
from .agent_causality import check_causality
from .agent_score import Session
from .mrcr_replication import QWEN as QWEN_REPO
from .mrcr_replication import QWEN_REVISION

QWEN = f"{QWEN_REPO}@{QWEN_REVISION}"
MIN_HISTORY = agent_score.CAPS["65k"]
CAPS = {"65k": MIN_HISTORY, "262k": 262144}
COHORT = (43, 20, 1173, 849557)
BRANCHES = {"direct": (128, 256, 512, 1024, 1833), "staged": (128, 1833)}


def parent_path(branch: str = "direct") -> str:
    """Resolve a 65K handoff. Keep the JAX training stack out of the Qwen worker."""
    from .repeat_262 import _checkpoint  # noqa: PLC0415
    from .train import D2048_65K_NAME, D2048_65K_STEP, DIRECT_65K  # noqa: PLC0415

    parents = {"direct": DIRECT_65K["d2048"], "staged": (D2048_65K_NAME, D2048_65K_STEP)}
    return _checkpoint(*parents[branch])


def mean_paths(branch: str, target: int) -> tuple[str, ...]:
    """Resolve the exact component paths across the direct and staged restarts."""
    from .direct_262 import DIRECT_END, PILOTS, STAGED_END  # noqa: PLC0415
    from .matched_exposure import CONTINUATION  # noqa: PLC0415
    from .mean_262 import WINDOWS  # noqa: PLC0415
    from .repeat_262 import _checkpoint  # noqa: PLC0415
    from .temporal_mean import _source_paths  # noqa: PLC0415
    from .train import D2048_65K_STEP, DIRECT_65K  # noqa: PLC0415

    if target not in BRANCHES.get(branch, ()):
        raise ValueError("Unregistered D2048 mean")
    if branch == "direct":
        start = DIRECT_65K["d2048"][1]
        run = PILOTS["d2048"] if target == 128 else DIRECT_END
        window = WINDOWS["d2048", target]
    else:
        start = D2048_65K_STEP
        run = CONTINUATION if target == 128 else STAGED_END
        window = WINDOWS["staged", target]
    return _source_paths(_checkpoint(f"grug/{run}", start + target), [start + t for t in window])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--steps", nargs=4, type=int)
    args = measure.parse_args(argv, parser=parser)
    if (
        args.conditions not in (None, list(CAPS))
        or args.sources
        or args.per_source
        or args.token_losses
        or args.continuous_cache
        or args.query_adapter
        or args.context_scales
        or args.depth_ramp
        or args.uniform_ramp
        or not 0 < args.batch_tokens <= CAPS["262k"] // 2
    ):
        parser.error("Use both 65k and 262k on complete long sessions, with batch tokens in [1,131072]")
    args.source_paths = ()
    if args.stage == "qwen":
        if args.size != "2B" or args.steps is not None:
            parser.error("Use --stage qwen --size 2B without checkpoint steps")
        return args

    from .temporal_mean import GROWING  # noqa: PLC0415

    if args.stage != "ctx262k" or args.size != "d2048" or args.qk != 1.48 or args.log_scale != GROWING:
        parser.error("Use --stage ctx262k --size d2048 --qk 1.48 --log-scale 16384 .20 1")
    args.checkpoint = (args.checkpoint or "").rstrip("/")
    if args.steps is None:
        if args.checkpoint not in {parent_path(branch) for branch in BRANCHES}:
            parser.error("Expected a registered 65K parent or --steps for a 262K mean")
        return args
    for branch, targets in BRANCHES.items():
        for target in targets:
            paths = mean_paths(branch, target)
            if paths[-1] == args.checkpoint and args.steps == [int(p.rsplit("-", 1)[1]) for p in paths]:
                args.source_paths = paths
    if not args.source_paths:
        parser.error("Expected a registered direct or staged four-save 262K window")
    return args


def long_sessions(inputs: list[Session]) -> list[Session]:
    """Select by paired call history alone. Leave token positions and call arrays unchanged."""
    kept = []
    for index, s in enumerate(inputs):
        if index != s.index or len(s.sizes) != len(s.histories):
            raise ValueError("Misaligned session or common history")
        if not np.any(s.histories >= MIN_HISTORY):
            continue
        if (
            not MIN_HISTORY < len(s.ids) <= CAPS["262k"]
            or len(s.targets) != len(s.calls)
            or np.any(np.diff(s.targets) <= 0)
            or np.any((s.targets < 1) | (s.targets >= len(s.ids)))
            or np.any((s.calls < 0) | (s.calls >= len(s.sizes)))
            or np.any(s.targets < s.histories[s.calls])
        ):
            raise ValueError(f"Invalid long session or argument positions for {index}")
        kept.append(s)
    return kept


def cohort(inputs: list[Session]) -> tuple[int, int, int, int]:
    """Count sessions, repositories, eligible calls and eligible bytes."""
    eligible = [s.sizes[s.histories >= MIN_HISTORY] for s in inputs]
    return len(inputs), len({s.repo for s in inputs}), sum(map(len, eligible)), sum(int(a.sum()) for a in eligible)


class TiledHead:
    """One native forward per batch with bounded FP32 vocabulary projections."""

    def __init__(self, scorer, chunk: int = agent_score.MIN_TARGETS):
        self.scorer = scorer
        self.chunk = chunk

    def score(self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        import jax  # noqa: PLC0415

        from .native import _project, target_states  # noqa: PLC0415

        model = self.scorer.scoring_model
        with jax.set_mesh(self.scorer.mesh):
            ids, indices, labels = self.scorer._inputs(tokens, positions, targets)
            hidden = target_states(model, ids, indices)
            project = jax.jit(_project)
            result = np.empty_like(positions, dtype=np.float32)
            for start in range(0, positions.shape[1], self.chunk):
                block = slice(start, start + self.chunk)
                # Materialize each small result before dispatching the next projection.
                result[:, block] = np.asarray(project(hidden[:, block], model.output_proj, labels[:, block]))
        return result


def score_long(args, inputs: list[Session], scorer, config, devices: int, provenance: dict) -> list[dict]:
    """Score both caps with one causal check, preserving the original sparse session IDs."""
    longest = max(inputs, key=lambda s: len(s.ids))
    check = check_causality(scorer, longest.ids, MIN_HISTORY, devices)
    print("causal", check, flush=True)
    if not check["ok"]:
        raise ValueError("Argument scorer failed the suffix perturbation check")
    # score_calls uses dense indices into this list. Serialize the original records.
    dense = [replace(s, index=i) for i, s in enumerate(inputs)]
    rows = []
    for condition, cap in CAPS.items():
        worker = TiledHead(scorer) if cap > MIN_HISTORY and args.stage == "ctx262k" else scorer
        results = agent_score.score_calls(worker, dense, cap, args.batch_tokens, devices)
        metadata = dict(**provenance, min_common_history=MIN_HISTORY, causal_probe_cap=MIN_HISTORY, stride=cap // 2)
        rows.extend(agent_score.session_rows(args, inputs, results, config, metadata, condition, check["max_diff"]))
    return rows


def _load(args):
    if not args.source_paths:
        scorer, config, devices = measure.load_scorer(args)
        if scorer.checkpoint != (QWEN if args.stage == "qwen" else args.checkpoint):
            raise ValueError("Unexpected loaded checkpoint")
        return scorer, config, devices, dict(checkpoint=scorer.checkpoint, adapter_sha256=None)

    from .interpolate import Endpoint, _scorer  # noqa: PLC0415
    from .temporal_mean import TemporalMean  # noqa: PLC0415

    mean = TemporalMean(tuple(Endpoint.open(path) for path in args.source_paths))
    scorer = _scorer(args, mean.load)
    return scorer, scorer.model.config, scorer.mesh.size, dict(**mean.metadata(), adapter_sha256=None)


def main():
    args = parse_args()
    configure_coreweave_s3()
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    inputs = long_sessions(agent_score.sessions(args.corpus, "qwen" if args.stage == "qwen" else "mochiko"))
    counts = cohort(inputs)
    if counts != COHORT:
        raise ValueError(f"Wrong long-call cohort {counts}")
    rows = score_long(args, inputs, *_load(args))
    agent_score.write_rows(args.out, rows)


if __name__ == "__main__":
    main()
