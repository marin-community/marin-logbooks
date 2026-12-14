# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Output-counter windows from a closed-loop standalone serving diagnostic."""

import math
import re
import statistics
from dataclasses import dataclass
from itertools import pairwise

from prometheus_client.parser import text_string_to_metric_families

from .capacity_plan import ARMS

ENGINE_COUNT = 16
OUTPUT = 684645
BLOCKS = 4
COUNTERS = {
    "generation_tokens_total": "generated",
    "prompt_tokens_total": "prefill",
    "num_preemptions_total": "preemptions",
    "spec_decode_num_drafts_total": "drafts",
    "spec_decode_num_draft_tokens_total": "proposed",
    "spec_decode_num_accepted_tokens_total": "accepted",
}
DRAFT_KEYS = frozenset(("drafts", "proposed", "accepted"))
GAUGES = {"num_requests_running": "running", "num_requests_waiting": "waiting", "kv_cache_usage_perc": "kv"}
METRICS = {"vllm:" + k: v for k, v in (COUNTERS | GAUGES).items()}


@dataclass(frozen=True)
class Snapshot:
    ts: float
    scrape: float
    http_sent: int
    http_done: int
    http_output: int
    values: dict[str, tuple]
    active_bins: tuple[int, ...]
    carry_in: int

    def total(self, key):
        return sum(self.values[key])


class MetricsSchemaError(ValueError):
    """A sanitized failure with no samples or label values."""


def parse(text, *, arm, counters_only=False):
    """Require per-rank counters even before the first scheduler gauges have been set."""
    if arm not in ARMS:
        raise ValueError("Unexpected serving arm")
    names = {"vllm:" + name: key for name, key in COUNTERS.items()} if counters_only else METRICS
    rows = {key: {} for key in names.values() if arm == "tp1ds2" or key not in DRAFT_KEYS}
    lines = [line for line in text.splitlines() if line.startswith("vllm:") and line.partition("{")[0] in names]

    def fail(reason):
        # Include possible renamed metrics without any sample values, Help strings or labels.
        available = sorted(set(re.findall(r"^vllm:[A-Za-z_:][A-Za-z0-9_:]*(?=[{ ])", text, re.M)))
        nearby = [
            n
            for n in available
            if any(k in n for k in ("running", "waiting", "kv_cache", "generation", "draft", "preempt"))
        ]
        sizes = {key: len(series) for key, series in rows.items()}
        raise MetricsSchemaError(f"{reason}. Series by metric {sizes}. Related names {nearby[:24]}") from None

    try:
        samples = [s for f in text_string_to_metric_families("\n".join(lines) + "\n") for s in f.samples]
    except (ValueError, KeyError, TypeError, IndexError):
        fail("Malformed Prometheus sample")
    engines = set(range(ENGINE_COUNT))
    for sample in samples:
        if sample.name not in names:
            fail("Unexpected metric name")
        key = names[sample.name]
        engine = sample.labels.get("engine", "")
        if not re.fullmatch(r"[0-9]{1,3}", engine) or int(engine) not in engines:
            fail(f"Missing or invalid engine label for {key}")
        rank = int(engine)
        if sample.labels.get("model_name") != "mochi":
            fail(f"Missing or unexpected model_name label for {key}")
        if key not in rows:
            if sample.value != 0:
                fail("Speculation unexpectedly active in plain arm")
            continue
        if rank in rows[key]:
            fail(f"Duplicate engine series for {key}")
        value = sample.value
        if not math.isfinite(value) or value < 0:
            fail(f"Invalid numeric sample for {key}")
        if key == "kv":
            if value > 1:
                fail("KV fraction above one")
        else:
            if not value.is_integer():
                fail(f"Fractional count for {key}")
            value = int(value)
        rows[key][rank] = value
    for name, series in rows.items():
        if set(series) != engines:
            fail(f"Expected {ENGINE_COUNT} engine series for {name}, found {len(series)}")
    return {k: tuple(series[i] for i in range(ENGINE_COUNT)) for k, series in rows.items()}


def counter_keys(snapshot):
    return [name for name in COUNTERS.values() if name in snapshot.values]


def check_step(before, after):
    if after.ts <= before.ts:
        raise ValueError("Invalid scrape timestamps")
    if counter_keys(before) != counter_keys(after):
        raise ValueError("Counter schema changed")
    for key in counter_keys(before):
        if any(a < b for a, b in zip(after.values[key], before.values[key], strict=True)):
            raise ValueError(f"Per-engine counter reset for {key}")


def window(start, end):
    delta = {k: end.total(k) - start.total(k) for k in counter_keys(start)}
    seconds = end.ts - start.ts
    if seconds <= 0 or delta["generated"] <= 0:
        raise ValueError("Empty decode window")
    if "drafts" in delta:
        delta["accepted_per_round"] = delta["accepted"] / delta["drafts"] if delta["drafts"] else None
    return dict(
        **delta,
        seconds=seconds,
        output_per_second=delta["generated"] / seconds,
        http_completions=end.http_done - start.http_done,
        starts=end.http_sent - start.http_sent,
        http_tokens_from_completions=end.http_output - start.http_output,
    )


def gauge_stats(samples, read):
    dt = [b.ts - a.ts for a, b in pairwise(samples)]
    values = [read(s) for s in samples]
    avg = sum(t * (x + y) / 2 for t, x, y in zip(dt, values[:-1], values[1:], strict=True)) / sum(dt)
    return dict(mean=avg, min=min(values), max=max(values))


def summarize_arm(concurrency, baseline, phase_start, samples, edges):
    """Summarize only the sustained interval, excluding the lead-in."""
    if len(edges) != BLOCKS + 1:
        raise ValueError("Incomplete sustained capacity windows")
    for a, b in zip([phase_start, *samples[:-1]], samples, strict=True):
        check_step(a, b)
    if (
        samples[0].http_sent - phase_start.http_sent < 128
        or samples[0].total("generated") - phase_start.total("generated") < OUTPUT
    ):
        raise ValueError("Insufficient lead-in")
    sustained = window(samples[0], samples[-1])
    if sustained["generated"] < OUTPUT:
        raise ValueError("Incomplete generation window")
    if "drafts" in sustained and (sustained["drafts"] <= 0 or sustained["proposed"] <= 0):
        raise ValueError("Incomplete DSpark work")
    if any(s.http_sent - s.http_done != concurrency or sum(s.active_bins) != concurrency for s in samples):
        raise ValueError("Client failed to maintain concurrency")
    # The generation count includes unreturned partial requests. The HTTP count only advances at completion.
    partial = [s.total("generated") - baseline.total("generated") - s.http_output for s in samples]
    if max(partial) <= 0:
        raise ValueError("No witness of partial-response accounting")
    blocks = [window(samples[a], samples[b]) for a, b in pairwise(edges)]
    rates = [s["output_per_second"] for s in blocks]
    gauge = {key: gauge_stats(samples, lambda s, key=key: s.total(key)) for key in ("running", "waiting")}
    gauge["engines_running"] = gauge_stats(samples, lambda s: sum(x > 0 for x in s.values["running"]))
    gauge["kv_engine_mean"] = gauge_stats(samples, lambda s: statistics.mean(s.values["kv"]))
    gauge["kv_busiest"] = gauge_stats(samples, lambda s: max(s.values["kv"]))
    gauge["carry_in"] = gauge_stats(samples, lambda s: s.carry_in)
    gauge["response_length_bins"] = [gauge_stats(samples, lambda s, j=j: s.active_bins[j]) for j in range(4)]
    by_engine = [
        dict(
            generated=samples[-1].values["generated"][i] - samples[0].values["generated"][i],
            running=gauge_stats(samples, lambda s, i=i: s.values["running"][i]),
            kv_peak=max(s.values["kv"][i] for s in samples),
        )
        for i in range(ENGINE_COUNT)
    ]
    if any(engine["generated"] <= 0 for engine in by_engine):
        raise ValueError("Missing sustained traffic on an engine")
    # Save only numerical aggregates so denominator and nonstationarity can be checked independently.
    timeline = [
        dict(
            elapsed=s.ts - samples[0].ts,
            scrape=s.scrape,
            running=s.total("running"),
            waiting=s.total("waiting"),
            kv_peak=max(s.values["kv"]),
            issued=s.http_sent,
            completed=s.http_done,
            active_bins=s.active_bins,
            carry_in=s.carry_in,
            generated=s.total("generated") - baseline.total("generated"),
            http_output=s.http_output,
            preemptions=s.total("preemptions") - baseline.total("preemptions"),
        )
        for s in samples
    ]
    return dict(
        concurrency=concurrency,
        errors=0,
        warm=window(phase_start, samples[0]),
        sustained=sustained,
        blocks=blocks,
        gauges=gauge,
        block_cv=statistics.stdev(rates) / statistics.mean(rates),
        second_over_first_half=window(samples[edges[2]], samples[-1])["output_per_second"]
        / window(samples[0], samples[edges[2]])["output_per_second"],
        unreturned_tokens_at_edges=[partial[0], partial[-1]],
        max_scrape=max(s.scrape for s in samples),
        per_engine=by_engine,
        timeline=timeline,
        boundaries=edges,
    )


def check_ds2_drain(baseline, final):
    # Check width after the drain. Individual scrapes can race counter increments.
    for rank in range(ENGINE_COUNT):
        rounds, proposed, accepted = (
            final.values[k][rank] - baseline.values[k][rank] for k in ("drafts", "proposed", "accepted")
        )
        if rounds <= 0 or proposed != 2 * rounds or not 0 <= accepted <= proposed:
            raise ValueError(f"Inconsistent DS2 totals on engine {rank}")


def comparison(reports, baseline, last, final, prompt_sum, order):
    check_step(last, final)
    fixed = window(baseline, final)
    if final.http_sent != final.http_done or fixed["generated"] != final.http_output:
        raise ValueError("Engine counters disagree with completed HTTP usage")
    if not fixed["preemptions"] and fixed["prefill"] != prompt_sum:
        raise ValueError("Prompt accounting mismatch")
    if tuple(r["concurrency"] for r in reports) != order:
        raise ValueError("Missing requested sustained window")
    if "drafts" in fixed:
        check_ds2_drain(baseline, final)

    def read(key):
        return [r["sustained"][key] for r in reports]

    rates = read("output_per_second")
    return dict(
        output_per_second=rates,
        concurrency=list(order),
        output_tokens=read("generated"),
        sustained_seconds=read("seconds"),
        ratio_128_over_85=rates[1] / rates[0] if order == (85, 128) else None,
        mean_running=[r["gauges"]["running"]["mean"] for r in reports],
        max_kv=[r["gauges"]["kv_busiest"]["max"] for r in reports],
        preemptions=read("preemptions"),
        complete_run=fixed,
        drain_seconds=final.ts - last.ts,
        drain_tokens=final.total("generated") - last.total("generated"),
        errors=sum(r["errors"] for r in reports),
        block_cv=[r["block_cv"] for r in reports],
    )
