# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run paired BPB measurements. A single output file describes one checkpoint and one frozen cohort."""

import argparse
import gzip
import hashlib
import json
import math
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import batched

import numpy as np
from rigging.filesystem.buckets import filesystem_for

from . import adjacent
from .corpus import Example, encode
from .prefix_swap import in_memory_swap


@dataclass(frozen=True)
class Trial:
    example: Example
    condition: str
    prompt_ids: list[int]
    target_ids: list[int]

    @property
    def max_visible_keys(self) -> int:
        """The last prediction sees the prompt and all preceding target tokens."""
        return len(self.prompt_ids) + len(self.target_ids) - 1

    @property
    def shape(self) -> tuple[int, int]:
        width = 1 << max(12, (self.max_visible_keys - 1).bit_length())
        if self.example.source == "lookup":
            return width, 16
        return width, 1 << max(9, (len(self.target_ids) - 1).bit_length())


def pack(trials: tuple[Trial, ...], batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-pad sequences, causal predictor positions and targets for a static shape."""
    seq_len = max(trial.shape[0] for trial in trials)
    n_targets = trials[0].shape[1]
    tokens = np.zeros((batch_size, seq_len), dtype=np.int32)
    positions = np.zeros((batch_size, n_targets), dtype=np.int32)
    targets = np.zeros_like(positions)
    for i, trial in enumerate(trials):
        prompt, target = trial.prompt_ids, trial.target_ids
        end = trial.max_visible_keys
        tokens[i, :end] = prompt + target[:-1]
        positions[i, : len(target)] = np.arange(len(prompt) - 1, end)
        targets[i, : len(target)] = target
    return tokens, positions, targets


def read_examples(path: str, limit: int, sources: list[str] | None) -> tuple[str, list[Example]]:
    fs, key = filesystem_for(path)
    digest = hashlib.sha256()
    counts = Counter()
    examples = []
    with fs.open(key, "rb") as raw, gzip.GzipFile(fileobj=raw) as stream:
        for line in stream:
            digest.update(line)
            ex = Example(**json.loads(line))
            if sources and ex.source not in sources:
                continue
            if limit and counts[ex.source] >= limit:
                continue
            examples.append(ex)
            counts[ex.source] += 1
    if not examples or (sources and set(counts) != set(sources)):
        raise ValueError(f"Missing requested examples: {counts}")
    print("cohort", counts, digest.hexdigest(), flush=True)
    return digest.hexdigest(), examples


def grouped_trials(tokenizer, examples: list[Example], conditions: list[str] | None):
    groups = defaultdict(list)
    for ex in examples:
        target = encode(tokenizer, ex.target)
        if not target or tokenizer.decode(target, clean_up_tokenization_spaces=False) != ex.target:
            raise ValueError(f"Non-reversible target {ex.source}/{ex.uid}")
        for condition, prompt in ex.prompts.items():
            if conditions and condition not in conditions:
                continue
            ids = encode(tokenizer, prompt)
            if not ids or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != prompt:
                raise ValueError(f"Non-reversible prompt {ex.source}/{ex.uid}/{condition}")
            trial = Trial(ex, condition, ids, target)
            groups[trial.shape].append(trial)
    if not groups:
        raise ValueError("No conditions matched")
    return groups


def scoring_trials(args: argparse.Namespace, tokenizer, digest: str, examples: list[Example]):
    """Prepare the scored conditions and their exact dataset identity."""
    if args.length_matched_swap:
        digest, examples = in_memory_swap(examples, tokenizer, marin=None if args.stage == "qwen" else tokenizer)
    if args.adjacent_target:
        digest, examples = adjacent.adjacent_examples(examples)
    groups = grouped_trials(tokenizer, examples, args.conditions)
    if args.adjacent_target:
        # The new prompt/target boundary can change tokenization. Check each
        # view without trimming it differently for the two vocabularies.
        for trials in groups.values():
            for trial in trials:
                cap = 262_144 if trial.condition == "full" else int(trial.condition[:-1]) * 1024
                if trial.max_visible_keys + 1 > cap:
                    raise ValueError(f"Adjacent continuation exceeds the {trial.condition} token budget")
        print("adjacent cohort", len(examples), digest, flush=True)
    return digest, groups


def warn_if_short_scaled(groups, floor: int) -> None:
    """Flag controls whose teacher-forced continuation enters the scaled region."""
    short = [trial.max_visible_keys for trials in groups.values() for trial in trials if trial.condition == "4k"]
    affected = sum(length > floor for length in short)
    if affected:
        warnings.warn(
            f"Log scaling affects {affected}/{len(short)} 4k controls. Use a floor of at least {max(short)} "
            "to cover every prompt and its teacher-forced continuation.",
            stacklevel=2,
        )


def _record(trial: Trial, logps: np.ndarray, predicted: np.ndarray | None, token_losses: bool) -> dict:
    ex = trial.example
    n = len(trial.target_ids)
    scores = -logps[:n].astype(np.float64) / math.log(2)
    raw = ex.target.encode()
    # A greedy continuation is exact iff every next token along the reference path is its argmax.
    exact = None if predicted is None else bool(np.array_equal(predicted[:n], trial.target_ids))
    result = dict(
        source=ex.source,
        uid=ex.uid,
        condition=trial.condition,
        distance=ex.distance,
        needles=ex.needles,
        prompt_hash=hashlib.sha256(ex.prompts[trial.condition].encode()).hexdigest(),
        target_hash=hashlib.sha256(raw).hexdigest(),
        prompt_tokens=len(trial.prompt_ids),
        n_bytes=len(raw),
        n_tokens=n,
        bits=float(scores.sum()),
        first_bits=float(scores[0]),
        greedy_exact=exact,
    )
    if token_losses:
        result["token_bits"] = scores.tolist()
    return result


def measure(
    scorer,
    groups,
    batch_tokens: int,
    *,
    num_devices: int = 1,
    token_losses: bool = False,
    context_scales: tuple[float, ...] = (),
    continuous_cache: bool = False,
) -> list[dict]:
    if continuous_cache:
        from .cache_grid import GUARDS, TEMPERATURES, cache_record  # noqa: PLC0415 - native scoring only.
        from .continuous_cache import cache_scores  # noqa: PLC0415 - JAX only.

    results = []
    controls = {}
    if context_scales:
        controls = {
            (t.example.source, t.example.uid): t for trials in groups.values() for t in trials if t.condition == "4k"
        }
        # Score both endpoints and all interpolations in one paired batch.
        groups = {shape: [t for t in trials if t.condition == "full"] for shape, trials in groups.items()}
    for (width, n_targets), trials in sorted(groups.items()):
        start = time.monotonic()
        batch_size = max(1, batch_tokens // width) * num_devices
        print("start", len(trials), (batch_size, width, n_targets), flush=True)
        for index, chunk in enumerate(batched(trials, batch_size)):
            tokens, positions, targets = pack(chunk, batch_size)
            if context_scales:
                recent = tuple(controls[t.example.source, t.example.uid] for t in chunk)
                logps = scorer.score_scales(pack(recent, batch_size), (tokens, positions, targets), context_scales)
                if (
                    logps.shape != (len(context_scales), *targets.shape)
                    or not np.isfinite(logps).all()
                    or logps.max() > 1e-4
                ):
                    raise ValueError(f"Invalid paired probabilities at batch {index}")
                for i, trial in enumerate(chunk):
                    a = _record(recent[i], logps[context_scales.index(0), i], None, token_losses)
                    b = _record(trial, logps[context_scales.index(1), i], None, token_losses)
                    values = -logps[:, i, : len(trial.target_ids)].astype(np.float64).sum(axis=1) / math.log(2)
                    b["context_scale_bits"] = list(zip(context_scales, values.tolist(), strict=True))
                    results.extend((a, b))
                continue
            predicted = None
            if continuous_cache:
                logps, masses = cache_scores(scorer, tokens, positions, targets, TEMPERATURES, GUARDS)
            elif chunk[0].example.source == "lookup":
                logps, predicted = scorer.score_greedy(tokens, positions, targets)
            else:
                logps = scorer.score(tokens, positions, targets)
            if logps.shape != targets.shape or not np.isfinite(logps).all() or logps.max() > 1e-4:
                raise ValueError(f"Invalid log probabilities at batch {index}")
            for i, trial in enumerate(chunk):
                result = _record(trial, logps[i], None if predicted is None else predicted[i], token_losses)
                if continuous_cache:
                    n = len(trial.target_ids)
                    result["continuous_cache"] = cache_record(logps[i, :n], masses[i, :n], positions[i, :n])
                results.append(result)
            if index % 25 == 0:
                print("batch", index, "elapsed", round(time.monotonic() - start, 2), flush=True)
        print("finished", width, n_targets, "elapsed", round(time.monotonic() - start, 2), flush=True)
    return results


def scoring_parser(description: str) -> argparse.ArgumentParser:
    """Expose tail scaling only in workers that apply it and save its identity."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--tail-slope",
        type=float,
        metavar="B",
        help="Above 65536 visible keys, use the global Q multiplier at 65536 plus B * ln(keys / 65536).",
    )
    return parser


def add_global_kv(parser: argparse.ArgumentParser) -> None:
    """Enable native KV handoffs for workers that preserve their provenance."""
    parser.add_argument(
        "--global-kv",
        choices=("clone", "expanded"),
        help="Clone a tied parent for a parity check or load an expanded training checkpoint.",
    )


def add_length_matched_swap(parser: argparse.ArgumentParser) -> None:
    """Enable in-memory panel transforms only in workers using scoring_trials."""
    transforms = parser.add_mutually_exclusive_group()
    transforms.add_argument(
        "--length-matched-swap",
        action="store_true",
        help="Use an original 262K panel. Match documents by Marin length and exchange prefixes beyond 64K in memory.",
    )
    transforms.add_argument(
        "--adjacent-target",
        action="store_true",
        help="Score up to 4096 common final prompt bytes in place of the original 262K book or code target.",
    )


def parse_args(argv: list[str] | None = None, *, parser: argparse.ArgumentParser | None = None) -> argparse.Namespace:
    """Read the common scoring options, with optional caller-specific arguments."""
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.set_defaults(
        tail_slope=None, global_kv=None, query_gate_scale=0.0, length_matched_swap=False, adjacent_target=False
    )
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", required=True)
    parser.add_argument("--stage", required=True, choices=("ctx4k", "ctx16k", "ctx65k", "ctx262k", "qwen"))
    parser.add_argument("--checkpoint")
    parser.add_argument("--query-adapter", help="Last-layer query weights fitted on this exact checkpoint.")
    parser.add_argument("--qk", type=float)
    parser.add_argument(
        "--log-scale",
        nargs=3,
        type=float,
        metavar=("FLOOR", "ALPHA", "POWER"),
        help="Override Mochiko global query scaling above FLOOR visible keys, including prior target tokens.",
    )
    parser.add_argument(
        "--depth-ramp",
        type=float,
        default=0.0,
        metavar="D",
        help="Ramp global Q from 16K to 65K visible keys. At 65K add -D to +D in log scale across global layers.",
    )
    parser.add_argument(
        "--uniform-ramp",
        type=float,
        default=0.0,
        metavar="A",
        help="Add the same 16K to 65K log-scale ramp to all global layers, reaching a factor of exp(A).",
    )
    parser.add_argument("--batch-tokens", type=int, default=16384)
    parser.add_argument("--token-losses", action="store_true", help="Include each teacher-forced target loss in bits.")
    parser.add_argument("--continuous-cache", action="store_true", help="Score normalized hidden-state cache mixtures.")
    parser.add_argument(
        "--context-scales",
        nargs="+",
        type=float,
        default=[],
        help="Scale the logit difference between full and recent histories. Include 0 and 1.",
    )
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--sources", nargs="+")
    args = parser.parse_args(argv)
    if args.adjacent_target:
        if args.stage not in ("ctx262k", "qwen") or set(args.sources or ()) - set(adjacent.SOURCES):
            parser.error("--adjacent-target requires ctx262k or Qwen and book or code sources")
        conditions = args.conditions or adjacent.HISTORY_GRID
        if set(conditions) - set(adjacent.HISTORY_GRID) or len(set(conditions)) != len(conditions):
            parser.error("--adjacent-target requires distinct 4k, 16k, 32k, 64k, 128k or full conditions")
        if (
            args.continuous_cache
            or args.context_scales
            or vars(args).get("history_guard") is not None
            or vars(args).get("similarity_scale") is not None
        ):
            parser.error("--adjacent-target requires ordinary scoring without count, cache or logit policies")
    if args.length_matched_swap:
        if args.stage == "ctx262k":
            from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import H100_LADDER_SIZES  # noqa: PLC0415

            if args.size not in (*H100_LADDER_SIZES, "d2048"):
                parser.error("--length-matched-swap requires a Mochiko ladder size at ctx262k")
        elif args.stage != "qwen" or args.size != "2B":
            parser.error("--length-matched-swap requires ctx262k or Qwen 2B")
        if (
            args.sources not in (["book"], ["code"])
            or args.per_source != 0
            or args.conditions != ["swapped"]
            or args.continuous_cache
            or args.context_scales
        ):
            parser.error("Use one complete book or code source and --conditions swapped without caches or logit scales")
    if args.global_kv is not None and (args.stage == "qwen" or args.query_adapter or args.tail_slope is not None):
        parser.error("--global-kv requires native weights without tail or fitted query adapters")
    if args.tail_slope is not None and (
        not math.isfinite(args.tail_slope) or args.stage == "qwen" or args.query_adapter
    ):
        parser.error("--tail-slope requires a finite slope and native attention without a fitted query adapter")
    if not all(map(math.isfinite, (args.depth_ramp, args.uniform_ramp))):
        parser.error("Query ramps require finite log multipliers")
    if args.stage == "qwen" and (
        any(x is not None for x in (args.checkpoint, args.qk, args.log_scale)) or args.depth_ramp or args.uniform_ramp
    ):
        parser.error("Qwen uses the pinned checkpoint and native attention settings")
    if args.query_adapter and (args.stage != "ctx65k" or args.depth_ramp or args.uniform_ramp):
        parser.error("Query adapters require native ctx65k scoring with the original attention layers")
    if args.continuous_cache and (
        args.stage == "qwen" or args.context_scales or not args.sources or "lookup" in args.sources
    ):
        parser.error("Cache scores require native models, explicit non-lookup sources and unscaled logits")
    if args.context_scales:
        scales = args.context_scales
        if not {0, 1} <= set(scales) or len(set(scales)) != len(scales) or not all(map(math.isfinite, scales)):
            parser.error("Use distinct finite context scales including 0 and 1")
        if (
            args.stage == "qwen"
            or set(args.conditions or ()) != {"4k", "full"}
            or not args.sources
            or "lookup" in args.sources
        ):
            parser.error("Context scales require native models, --conditions 4k full and explicit non-lookup sources")
    if args.log_scale is not None:
        from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LogScaling  # noqa: PLC0415 - JAX only.

        floor, alpha, power = args.log_scale
        if not floor.is_integer() or not all(math.isfinite(x) and x > 0 for x in args.log_scale):
            parser.error("--log-scale requires a positive integer floor and positive finite alpha and power")
        args.log_scale = LogScaling(int(floor), alpha, power)
    return args


def load_scorer(args: argparse.Namespace):
    """Load a pinned scorer, native configuration and required batch divisor."""
    args.adapter_sha256 = None
    if args.stage == "qwen":
        from .qwen import QwenScorer  # noqa: PLC0415 - PyTorch is optional on JAX workers.

        scorer = QwenScorer(args.size)
        config = None
        devices = 1
    else:
        from .native import NativeScorer  # noqa: PLC0415 - jax-triton clears the PyTorch kernel cache directory.

        scorer = NativeScorer(
            args.size,
            args.stage,
            args.checkpoint,
            qk_mult=args.qk,
            log_scale=args.log_scale,
            query_gate_scale=args.query_gate_scale,
            depth_ramp=args.depth_ramp,
            uniform_ramp=args.uniform_ramp,
            tail_slope=args.tail_slope,
            global_kv=args.global_kv,
        )
        if args.query_adapter:
            from .fit_adapter import load_adapter  # noqa: PLC0415 - JAX only.

            scorer.query_params, args.adapter_sha256 = load_adapter(args.query_adapter, scorer.checkpoint, scorer.mesh)
        config = scorer.model.config
        devices = scorer.mesh.size
    print("loaded", scorer.checkpoint, flush=True)
    return scorer, config, devices


def parse_measure_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = scoring_parser(__doc__)
    add_global_kv(parser)
    add_length_matched_swap(parser)
    parser.add_argument(
        "--query-gate-scale",
        type=float,
        help="Modulate global query scale by the learned head gate above 4608 visible keys at 65K.",
    )
    parser.add_argument(
        "--recent-beta",
        type=float,
        default=0.0,
        help="Mix 4096-key NoPE attention into each global branch above 16K (ctx65k) or 64K (ctx262k).",
    )
    parser.add_argument(
        "--induction-lag",
        type=int,
        choices=(1, 2),
        help="Read successors at lag 1 or use the lag 2 control above 64K with inherited ctx262k attention.",
    )
    args = parse_args(argv, parser=parser)
    if args.query_gate_scale and (
        not abs(args.query_gate_scale) < 0.5
        or args.stage != "ctx65k"
        or args.query_adapter
        or args.global_kv
        or args.tail_slope is not None
        or args.recent_beta
    ):
        parser.error("--query-gate-scale requires |scale| < 0.5 and native ctx65k without another attention adapter")
    if (args.recent_beta or args.induction_lag) and (
        not math.isfinite(args.recent_beta)
        or args.stage not in ("ctx65k", "ctx262k")
        or args.query_adapter
        or args.global_kv
        or args.tail_slope is not None
        or args.depth_ramp
        or args.uniform_ramp
        or args.context_scales
        or args.continuous_cache
    ):
        parser.error("--recent-beta and --induction-lag require ordinary native attention without other overrides")
    if args.induction_lag and (
        args.stage != "ctx262k"
        or args.recent_beta
        or args.query_gate_scale
        or args.qk != 1.48
        or args.log_scale is None
        or (args.log_scale.n_floor, args.log_scale.alpha, args.log_scale.power) != (16384, 0.2, 1.0)
    ):
        parser.error("--induction-lag requires native --stage ctx262k --qk 1.48 --log-scale 16384 .2 1")
    return args


def _attention_override(args: argparse.Namespace):
    if args.recent_beta:
        from .recent_attention import FLOORS, RecentBlend  # noqa: PLC0415 - JAX only.

        return RecentBlend(args.recent_beta, FLOORS[args.stage])
    if args.induction_lag:
        from .induction_read import InductionRead  # noqa: PLC0415 - JAX only.

        return InductionRead(args.induction_lag)
    return None


def main():
    args = parse_measure_args()
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    digest, examples = read_examples(args.corpus, args.per_source, args.sources)
    scorer, config, devices = load_scorer(args)
    override = _attention_override(args)
    attention_metadata = {}
    if override is not None:
        scorer.model = override.apply(scorer.model)
        attention_metadata = override.metadata()
    digest, groups = scoring_trials(args, scorer.tokenizer, digest, examples)
    del examples
    floor = config.log_scaling_n_floor if config is not None else None
    if floor is not None:
        warn_if_short_scaled(groups, floor)
    results = measure(
        scorer,
        groups,
        args.batch_tokens,
        num_devices=devices,
        token_losses=args.token_losses,
        context_scales=tuple(args.context_scales),
        continuous_cache=args.continuous_cache,
    )
    with fs.open(key, "wt") as output:
        for row in results:
            row.update(
                dataset_hash=digest,
                checkpoint=scorer.checkpoint,
                stage=args.stage,
                qk=args.qk,
                depth_ramp=args.depth_ramp,
                uniform_ramp=args.uniform_ramp,
                query_adapter=args.query_adapter,
                adapter_sha256=args.adapter_sha256,
                size=args.size,
                log_scaling_n_floor=floor,
                log_scaling_alpha=config.log_scaling_alpha if config is not None else None,
                log_scaling_power=config.log_scaling_power if config is not None else None,
            )
            if args.tail_slope is not None:
                row.update(scorer.tail_metadata)
            if args.global_kv is not None:
                row.update(scorer.kv_metadata)
            if args.query_gate_scale:
                row.update(scorer.gate_metadata)
            row.update(attention_metadata)
            output.write(json.dumps(row, allow_nan=False) + "\n")
    print("wrote", len(results), args.out, flush=True)


if __name__ == "__main__":
    main()
