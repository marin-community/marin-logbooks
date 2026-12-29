# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize paired 10-benchmark eval records for Mochi LCE redo (logbooks#202).

Run inside a cw-us-east-08a Iris CPU job so all FineStore archive reads stay in-region.
Computes per-benchmark scores, 95% confidence intervals (Wilson / Imbens-Manski via
evalrecords.eval_stats), paired item-level difference 95% CIs on matched items,
coverage, stop_reason=length rates, mean completion tokens, and RULER length-bucket
breakdowns.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from urllib.parse import quote

from evalrecords.eval_stats import (
    Coverage,
    Interval,
    Measurement,
    difference_interval,
    measurement_interval,
)
from evalrecords.records import EvalRunRecord, MetricKind, RunStatus, read_record, record_path
from evalrecords.rollout_attempts import RUN_OBJECT
from evalrecords.rollout_results import (
    SCORED_OUTCOMES,
    logical_samples,
    metric_trial_reduction,
    summarize_trials,
    terminal_attempts,
    upgraded_protocol,
)
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from taskcompendium.evaluation.selection import SELECTIONS_TABLE, SelectionStatus
from taskcompendium.evaluation.spec import EvaluationProtocol, SummaryKind

BENCHMARK_ORDER: tuple[str, ...] = (
    "mrcr-32k",
    "mrcr-65k",
    "mrcr-128k",
    "mrcr-256k",
    "ruler-202k",
    "ruler-256k",
    "longbench-v2",
    "aa-lcr",
    "gpqa-diamond",
    "imo-answerbench",
)
DEFAULT_RECORDS_PREFIX = "s3://marin-us-east-08a/marin/evals"
FILER_BASE = "https://filer.marina.oa.dev/#"
Z_95 = 1.959963984540054


@dataclass(frozen=True)
class CheckpointSummary:
    label: str
    run_id: str
    record_uri: str
    results_uri: str
    status: str
    created_at: str
    benchmark_name: str
    primary_metric: str
    score: float
    ci_low: float
    ci_high: float
    interval_kind: str
    stderr: float | None
    n_scored: int
    n_attempted: int | None
    n_benchmark: int | None
    n_correct: int | None
    errors: dict[str, int]
    length_stop_count: int | None
    length_stop_fraction: float | None
    stop_reason_counts: dict[str, int]
    mean_completion_tokens: float | None
    median_completion_tokens: float | None
    mean_prompt_tokens: float | None
    group_metrics: dict[str, float]


@dataclass(frozen=True)
class PairedDelta:
    label: str
    delta: float
    im_ci_low: float | None
    im_ci_high: float | None
    paired_n: int
    paired_delta: float | None
    paired_se: float | None
    paired_ci_low: float | None
    paired_ci_high: float | None


def _filer_link(uri: str) -> str:
    return f"{FILER_BASE}{quote(uri, safe='')}"


def _eval_label_from_record(record: EvalRunRecord) -> str | None:
    curated = record.evaluation.curated
    if curated is not None and curated.selection is not None:
        sel = curated.selection
        if sel.benchmark == "mrcr" and sel.protocol in ("32k", "65k", "128k", "256k"):
            return f"mrcr-{sel.protocol}"
        if sel.benchmark == "ruler" and sel.protocol in ("202k", "256k"):
            return f"ruler-{sel.protocol}"
        if sel.benchmark == "longbench-v2":
            return "longbench-v2"
        if sel.benchmark in ("aa-lcr", "gpqa-diamond", "imo-answerbench"):
            return sel.benchmark
    # Fallback: match against run_id substring in canonical order (longest first).
    for label in sorted(BENCHMARK_ORDER, key=len, reverse=True):
        if f"-{label}-" in record.run_id:
            return label
    return None


def _discover_records(
    records_prefix: str, group_prefix: str, *, only_succeeded: bool = True
) -> dict[str, tuple[EvalRunRecord, str]]:
    """Find the newest record per benchmark label under records_prefix matching group_prefix."""
    root = StoragePath(records_prefix)
    prefix_token = f"{group_prefix}-"
    candidates: dict[str, list[tuple[EvalRunRecord, str]]] = defaultdict(list)
    for child in root.ls():
        name = child.name.rstrip("/")
        if not name.startswith(prefix_token):
            continue
        rpath = record_path(records_prefix, name)
        if not StoragePath(rpath).exists():
            continue
        record = read_record(rpath)
        if only_succeeded and record.status != RunStatus.SUCCEEDED:
            continue
        label = _eval_label_from_record(record)
        if label is None:
            continue
        candidates[label].append((record, rpath))

    chosen: dict[str, tuple[EvalRunRecord, str]] = {}
    for label, entries in candidates.items():
        # Prefer succeeded records; within status prefer newest created_at.
        entries.sort(key=lambda item: (item[0].status == RunStatus.SUCCEEDED, item[0].created_at))
        chosen[label] = entries[-1]
    return chosen


def _summarize_one(
    label: str, record: EvalRunRecord, rpath: str
) -> tuple[CheckpointSummary, Measurement | None, dict[tuple[str, str], float]]:
    # Stream FineStore archive directly (never materializing full prompt/response rows in RAM).
    reader = ReadView(record.results_path)
    run_blob = reader.read_blob(RUN_OBJECT)
    if run_blob is None:
        raise ValueError(f"Archive {record.results_path} missing {RUN_OBJECT}")
    run_obj = json.loads(run_blob)
    entries = [
        (entry, EvaluationProtocol.model_validate(upgraded_protocol(entry["protocol"])))
        for entry in run_obj["datasets"]
    ]
    if not entries:
        raise ValueError(f"Archive {record.results_path} has no datasets in {RUN_OBJECT}")
    protocol = entries[0][1]
    bench_name = protocol.benchmark
    primary = protocol.primary_metric
    primary_spec = next(m for m in protocol.metrics if m.name == primary)
    metric_kind = MetricKind(primary_spec.kind)
    reduction_summary, best_of = metric_trial_reduction(protocol, primary)

    selected: dict[str, set[str]] = defaultdict(set)
    for sel_row in reader.iter_rows(SELECTIONS_TABLE, columns=("dataset", "source_row", "status")):
        if sel_row["status"] == SelectionStatus.SELECTED:
            selected[sel_row["dataset"]].add(sel_row["source_row"])
    n_benchmark = sum(entry["manifest"]["rows"] * prot.trials.count for entry, prot in entries)
    n_attempted = sum(len(selected[entry["dataset"]]) * prot.trials.count for entry, prot in entries)

    attempts = terminal_attempts(
        reader,
        columns=(
            "dataset",
            "source_row",
            "task_id",
            "trial",
            "retry",
            "phase",
            "outcome",
            "stop_reason",
            "prompt_tokens",
            "completion_tokens",
        ),
    )
    errors: Counter[str] = Counter()
    stop_counts: Counter[str] = Counter()
    completion_tokens: list[int] = []
    prompt_tokens: list[int] = []
    trial_to_attempt: dict[tuple[str, str], dict] = {}
    for row in attempts.values():
        if row["outcome"] not in SCORED_OUTCOMES:
            errors[row["outcome"] or "unfinished"] += 1
            continue
        trial_key = (f"{row['dataset']}/{row['trial']}/{row['retry']}", row["task_id"])
        trial_to_attempt[trial_key] = row

    unfinished = max(0, n_attempted - len(attempts))
    if unfinished:
        errors["unfinished"] += unfinished

    observations: list[tuple[str, float, float]] = []
    group_obs: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    group_stops: dict[str, list[str | None]] = defaultdict(list)
    by_item: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    n_scored = 0
    n_correct = 0

    for sample in logical_samples(reader, columns=("trial_id", "doc_id", "metrics", "grading", "doc")):
        attempt = trial_to_attempt.get((sample["trial_id"], sample["doc_id"]))
        if attempt is None:
            continue
        observed = dict(sample["metrics"] or {})
        val = observed.get(primary)
        if val is None:
            val = (sample["grading"] or {}).get("score")
        if val is None or not math.isfinite(float(val)):
            errors["ungraded"] += 1
            continue
        val_f = float(val)
        weight = 1.0
        if protocol.summary is SummaryKind.WEIGHTED_MEAN:
            detail_raw = (sample["grading"] or {}).get("detail")
            if detail_raw:
                detail = json.loads(detail_raw) if isinstance(detail_raw, str) else detail_raw
                weight = float(detail.get("detail", {}).get("metric_weights", {}).get(primary, 1.0))

        n_scored += 1
        if metric_kind is MetricKind.BINARY and val_f == 1.0:
            n_correct += 1

        reason = attempt.get("stop_reason")
        stop_counts[reason or "unknown"] += 1
        ct = attempt.get("completion_tokens")
        if isinstance(ct, (int, float)) and not isinstance(ct, bool):
            completion_tokens.append(int(ct))
        pt = attempt.get("prompt_tokens")
        if isinstance(pt, (int, float)) and not isinstance(pt, bool):
            prompt_tokens.append(int(pt))

        source_key = f"{attempt['dataset']}:{attempt['source_row']}"
        datum = (source_key, val_f, weight)
        observations.append(datum)
        by_item[(attempt["dataset"], attempt["source_row"])].append((val_f, weight))

        doc_raw = sample.get("doc")
        if doc_raw:
            sample_groups = (json.loads(doc_raw) if isinstance(doc_raw, str) else doc_raw).get("groups", {})
            for gname, glabel in sample_groups.items():
                gkey = f"{gname}={glabel}"
                group_obs[gkey].append(datum)
                group_stops[gkey].append(reason)

    reduced = summarize_trials(observations, reduction_summary, best_of)
    if reduced is None:
        raise ValueError(f"No scored observations for {bench_name} in {record.results_path}")
    score_val, stderr_val = reduced

    item_scores: dict[tuple[str, str], float] = {}
    for item_key, vals in by_item.items():
        if best_of is not None:
            if len(vals) == best_of:
                item_scores[item_key] = max(v for v, _ in vals)
        else:
            total_w = sum(w for _, w in vals)
            item_scores[item_key] = sum(v * w for v, w in vals) / total_w

    cov_stats = Coverage(
        n_scored=n_scored,
        n_benchmark=n_benchmark,
        n_attempted=n_attempted,
        n_correct=n_correct if metric_kind is MetricKind.BINARY else None,
        errors={k: v for k, v in errors.items() if v},
    )
    measurement = Measurement(
        benchmark=bench_name,
        metric=primary,
        kind=metric_kind,
        value=score_val,
        coverage=cov_stats,
        n_correct=n_correct if (metric_kind is MetricKind.BINARY and best_of is None) else None,
        recorded_stderr=stderr_val,
        run_id=record.run_id,
        created_at=record.created_at,
        status=record.status,
        declared=True,
        protocol_metric=primary,
        protocol_kind=metric_kind,
    )
    interval = measurement_interval(measurement)
    ci_low, ci_high, interval_kind = interval.low, interval.high, interval.kind.value

    length_stop_count = stop_counts.get("length", 0)
    total_scored_attempts = sum(stop_counts.values())
    length_stop_fraction = length_stop_count / total_scored_attempts if total_scored_attempts > 0 else None

    group_metrics: dict[str, float] = {}
    for gkey, gvals in sorted(group_obs.items()):
        g_red = summarize_trials(gvals, reduction_summary, best_of)
        if g_red is not None:
            group_metrics[f"{gkey}/{primary}"] = g_red[0]
        reasons = group_stops.get(gkey, [])
        if reasons and None not in reasons:
            group_metrics[f"{gkey}/length_stop_fraction"] = reasons.count("length") / len(reasons)

    summary = CheckpointSummary(
        label=label,
        run_id=record.run_id,
        record_uri=rpath,
        results_uri=record.results_path,
        status=record.status.value,
        created_at=record.created_at,
        benchmark_name=bench_name,
        primary_metric=primary,
        score=score_val,
        ci_low=ci_low,
        ci_high=ci_high,
        interval_kind=interval_kind,
        stderr=stderr_val,
        n_scored=n_scored,
        n_attempted=n_attempted,
        n_benchmark=n_benchmark,
        n_correct=n_correct if metric_kind is MetricKind.BINARY else None,
        errors={k: v for k, v in errors.items() if v},
        length_stop_count=length_stop_count,
        length_stop_fraction=length_stop_fraction,
        stop_reason_counts=dict(stop_counts),
        mean_completion_tokens=statistics.fmean(completion_tokens) if completion_tokens else None,
        median_completion_tokens=float(statistics.median(completion_tokens)) if completion_tokens else None,
        mean_prompt_tokens=statistics.fmean(prompt_tokens) if prompt_tokens else None,
        group_metrics=group_metrics,
    )
    return summary, measurement, item_scores


def _paired_delta(
    label: str,
    pre_sum: CheckpointSummary,
    pre_meas: Measurement | None,
    pre_items: dict[tuple[str, str], float],
    post_sum: CheckpointSummary,
    post_meas: Measurement | None,
    post_items: dict[tuple[str, str], float],
) -> PairedDelta:
    im_interval: Interval | None = None
    if pre_meas is not None and post_meas is not None:
        im_interval = difference_interval(post_meas, pre_meas)

    shared = sorted(pre_items.keys() & post_items.keys())
    diffs = [post_items[k] - pre_items[k] for k in shared]
    n = len(diffs)
    if n > 1:
        mean_d = statistics.fmean(diffs)
        var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se_d = math.sqrt(var_d / n)
        ci_low = mean_d - Z_95 * se_d
        ci_high = mean_d + Z_95 * se_d
    elif n == 1:
        mean_d, se_d, ci_low, ci_high = diffs[0], None, None, None
    else:
        mean_d, se_d, ci_low, ci_high = None, None, None, None

    return PairedDelta(
        label=label,
        delta=post_sum.score - pre_sum.score,
        im_ci_low=im_interval.low if im_interval is not None else None,
        im_ci_high=im_interval.high if im_interval is not None else None,
        paired_n=n,
        paired_delta=mean_d,
        paired_se=se_d,
        paired_ci_low=ci_low,
        paired_ci_high=ci_high,
    )


def _fmt_pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{100.0 * value:.{digits}f}%"


def _fmt_ci(score: float, low: float, high: float) -> str:
    return f"{100.0 * score:.1f}% [{100.0 * low:.1f}, {100.0 * high:.1f}]"


def _fmt_delta(delta: PairedDelta) -> str:
    sign = "+" if delta.delta >= 0 else ""
    base = f"{sign}{100.0 * delta.delta:.1f} pp"
    if delta.paired_ci_low is not None and delta.paired_ci_high is not None:
        return f"{base} ([{100.0 * delta.paired_ci_low:+.1f}, {100.0 * delta.paired_ci_high:+.1f}])"
    return base


def _render_markdown(
    pre_label: str,
    post_label: str,
    pre: dict[str, CheckpointSummary],
    post: dict[str, CheckpointSummary],
    deltas: dict[str, PairedDelta],
) -> str:
    lines: list[str] = [
        f"| Benchmark | {pre_label} (95% CI) | {post_label} (95% CI) | Paired Δ (95% CI) | Scored (pre / post) | `length` stop (pre / post) | Mean compl. tok (pre / post) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label in BENCHMARK_ORDER:
        a = pre.get(label)
        b = post.get(label)
        d = deltas.get(label)
        a_str = _fmt_ci(a.score, a.ci_low, a.ci_high) if a else "missing"
        b_str = _fmt_ci(b.score, b.ci_low, b.ci_high) if b else "missing"
        d_str = _fmt_delta(d) if d else "—"
        cov_a = f"{a.n_scored}/{a.n_attempted}" if a else "—"
        cov_b = f"{b.n_scored}/{b.n_attempted}" if b else "—"
        len_a = _fmt_pct(a.length_stop_fraction) if a else "—"
        len_b = _fmt_pct(b.length_stop_fraction) if b else "—"
        tok_a = f"{a.mean_completion_tokens:.0f}" if (a and a.mean_completion_tokens is not None) else "—"
        tok_b = f"{b.mean_completion_tokens:.0f}" if (b and b.mean_completion_tokens is not None) else "—"
        lines.append(f"| `{label}` | {a_str} | {b_str} | {d_str} | {cov_a} / {cov_b} | {len_a} / {len_b} | {tok_a} / {tok_b} |")

    # RULER length-bucket breakdown
    ruler_labels = [lbl for lbl in ("ruler-202k", "ruler-256k") if lbl in pre or lbl in post]
    if ruler_labels:
        lines.extend(["", "### RULER length-bucket breakdown", ""])
        lines.append(f"| Benchmark | Length bucket | {pre_label} | {post_label} | Δ |")
        lines.append("| --- | --- | --- | --- | --- |")
        for lbl in ruler_labels:
            a = pre.get(lbl)
            b = post.get(lbl)
            primary = (a or b).primary_metric  # type: ignore[union-attr]
            keys = sorted(
                {
                    k
                    for s in (a, b)
                    if s is not None
                    for k in s.group_metrics
                    if k.startswith("length=") and k.endswith(f"/{primary}")
                },
                key=lambda k: int(k.split("=")[1].split("/")[0]),
            )
            for key in keys:
                bucket = key.split("/")[0]
                va = a.group_metrics.get(key) if a else None
                vb = b.group_metrics.get(key) if b else None
                dv = f"{100.0 * (vb - va):+.1f} pp" if (va is not None and vb is not None) else "—"
                lines.append(f"| `{lbl}` | `{bucket}` | {_fmt_pct(va)} | {_fmt_pct(vb)} | {dv} |")

    # Record links
    lines.extend(["", "### Eval record locations", ""])
    lines.append("| Benchmark | Checkpoint | Record URI | Filer |")
    lines.append("| --- | --- | --- | --- |")
    for label in BENCHMARK_ORDER:
        for tag, mapping in ((pre_label, pre), (post_label, post)):
            s = mapping.get(label)
            if s is None:
                continue
            lines.append(f"| `{label}` | {tag} | `{s.record_uri}` | [Filer]({_filer_link(s.record_uri)}) |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-prefix", default=DEFAULT_RECORDS_PREFIX)
    parser.add_argument("--pre-group", default="mochilce-mochi-base-step390251-merged")
    parser.add_argument("--post-group", default="mochilce-mochi-base-step393491")
    parser.add_argument("--pre-label", default="Pre-LCE (`step-390251` merged)")
    parser.add_argument("--post-label", default="Post-LCE (`step-393491`)")
    parser.add_argument("--output-prefix", default="", help="Optional S3/local directory to write summary.json and summary.md")
    args = parser.parse_args()

    configure_coreweave_s3()
    pre_found = _discover_records(args.records_prefix, args.pre_group)
    post_found = _discover_records(args.records_prefix, args.post_group)

    pre_sum: dict[str, CheckpointSummary] = {}
    pre_meas: dict[str, Measurement | None] = {}
    pre_items: dict[str, dict[tuple[str, str], float]] = {}
    for label, (rec, rpath) in sorted(pre_found.items()):
        s, m, items = _summarize_one(label, rec, rpath)
        pre_sum[label], pre_meas[label], pre_items[label] = s, m, items

    post_sum: dict[str, CheckpointSummary] = {}
    post_meas: dict[str, Measurement | None] = {}
    post_items: dict[str, dict[tuple[str, str], float]] = {}
    for label, (rec, rpath) in sorted(post_found.items()):
        s, m, items = _summarize_one(label, rec, rpath)
        post_sum[label], post_meas[label], post_items[label] = s, m, items

    deltas: dict[str, PairedDelta] = {}
    for label in BENCHMARK_ORDER:
        if label in pre_sum and label in post_sum:
            deltas[label] = _paired_delta(
                label,
                pre_sum[label],
                pre_meas[label],
                pre_items[label],
                post_sum[label],
                post_meas[label],
                post_items[label],
            )

    markdown = _render_markdown(args.pre_label, args.post_label, pre_sum, post_sum, deltas)
    payload = {
        "records_prefix": args.records_prefix,
        "pre_group": args.pre_group,
        "post_group": args.post_group,
        "pre": {k: asdict(v) for k, v in pre_sum.items()},
        "post": {k: asdict(v) for k, v in post_sum.items()},
        "deltas": {k: asdict(v) for k, v in deltas.items()},
    }
    print(markdown)
    print("\n--- JSON_PAYLOAD_START ---")
    print(json.dumps(payload, indent=2, sort_keys=True))
    print("--- JSON_PAYLOAD_END ---")

    if args.output_prefix:
        StoragePath(args.output_prefix).mkdirs()
        StoragePath(prefix_join(args.output_prefix, "summary.md")).write_text(markdown + "\n")
        StoragePath(prefix_join(args.output_prefix, "summary.json")).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
