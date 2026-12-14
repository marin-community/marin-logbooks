# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone synthetic HTTP and counter checks. No Iris, object-store or GPU operations."""

import asyncio
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from prometheus_client import CollectorRegistry, Gauge, generate_latest, multiprocess
from prometheus_client import Counter as PrometheusCounter

from .capacity_metrics import (
    COUNTERS,
    GAUGES,
    METRICS,
    OUTPUT,
    MetricsSchemaError,
    Snapshot,
    check_ds2_drain,
    check_step,
    comparison,
    window,
)
from .capacity_metrics import (
    parse as parse_arm,
)
from .capacity_plan import WINDOWS, Schedule
from .capacity_worker import Load, measure, request, tape
from .decode_worker import command
from .diagnostic_submit import model_paths


def parse(text, *, counters_only=False):
    return parse_arm(text, arm="tp1ds2", counters_only=counters_only)


class FakeEndpoint:
    def __init__(self, arm="tp1ds2"):
        self.arm = arm
        self.counts = [Counter() for _ in range(16)]
        self.ordinals = {}
        self.maximum = 0

    def text(self):
        lines = []
        for i, counts in enumerate(self.counts):
            for name, key in METRICS.items():
                if self.arm == "tp1" and "spec_decode" in name:
                    continue
                value = counts["running"] * 0.01 if key == "kv" else counts[key]
                lines.append(f'{name}{{engine="{i}",model_name="mochi"}} {value:.9e}')
        return "\n".join(lines) + "\n"

    async def health(self, _):
        return web.Response(text="ok")

    async def metrics(self, _):
        text = self.text()
        # No scheduler gauge until real workload. Counters remain present throughout warm-up.
        if not self.ordinals:
            text = "\n".join(
                line for line in text.splitlines() if line.partition("{")[0].removeprefix("vllm:") not in GAUGES
            )
        return web.Response(text=text)

    async def complete(self, req):
        params = await req.json()
        seed = params["seed"]
        if seed == 123:
            raise web.HTTPBadRequest()
        n = params["max_tokens"]
        counts = self.counts[seed % 16]
        counts["running"] += 1
        counts["prefill"] += len(params["prompt"])
        if seed >= 3000:
            self.ordinals[seed - 3000] = n
            self.maximum = max(self.maximum, sum(c["running"] for c in self.counts))
        # Update counters many times per response. No client output is sent until the entire request is done.
        for first in range(0, n, 96):
            await asyncio.sleep(0.002)
            block = min(n - first, 96)
            counts["generated"] += block
            counts["drafts"] += block // 2
            counts["proposed"] += 2 * (block // 2)
            counts["accepted"] += block // 3
        counts["running"] -= 1
        usage = dict(prompt_tokens=len(params["prompt"]), completion_tokens=n)
        choice = dict(finish_reason="length", logprobs=dict(top_logprobs=[{"dummy": -1.0}]))
        return web.json_response(dict(usage=usage, choices=[choice]))


def expect_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("Expected rejection")


def real_collector():
    """Exercise actual Prometheus multiprocess timestamp semantics in a fresh interpreter."""
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)
    labels = ["engine", "model_name"]
    gauges = [Gauge("vllm:" + name, "test", labels, multiprocess_mode="mostrecent") for name in GAUGES]
    counters = [PrometheusCounter("vllm:" + name, "test", labels) for name in COUNTERS]
    for metric in gauges + counters:
        for rank in range(16):
            metric.labels(str(rank), "mochi")
    cold = generate_latest(registry).decode()
    assert "vllm:num_requests_running{" not in cold
    values = parse(cold, counters_only=True)
    assert set(values) == set(COUNTERS.values()) and values["generated"] == (0,) * 16
    assert set(parse_arm(cold, arm="tp1", counters_only=True)) == {"generated", "prefill", "preemptions"}
    expect_value_error(parse, cold)
    for g in gauges:
        for rank in range(15):
            g.labels(str(rank), "mochi").set(0)
    partial = generate_latest(registry).decode()
    expect_value_error(parse, partial)
    for g in gauges:
        g.labels("15", "mochi").set(0)
    warm = generate_latest(registry).decode()
    assert parse_arm(warm, arm="tp1")["running"] == (0,) * 16
    assert parse(warm)["running"] == (0,) * 16
    assert parse(warm)["waiting"] == (0,) * 16 and parse(warm)["kv"] == (0.0,) * 16
    print("Real multiprocess registry: no unset gauges, 15 ranks rejected, explicit zeros accepted")


def checks():
    with tempfile.TemporaryDirectory() as tmp:
        # Multiprocess mode must be configured before the first prometheus_client import.
        env = dict(os.environ, PROMETHEUS_MULTIPROC_DIR=tmp)
        argv = ["-m", __spec__.name] if __spec__ else [str(Path(__file__).resolve())]
        subprocess.run([sys.executable, "-B", *argv, "collector"], env=env, check=True)

    fixture = FakeEndpoint()
    text = fixture.text()
    expect_value_error(parse, text.split("\n", 1)[1])
    missing = text.replace("vllm:generation_tokens_total{", "vllm:alternate_generation_count{", 1)
    try:
        parse(missing, counters_only=True)
    except MetricsSchemaError as e:
        assert "found 15" in str(e) and "vllm:alternate_generation_count" in str(e)
    else:
        raise AssertionError("Counter-only bootstrap accepted missing counters")
    for invalid in [
        text.replace("mochi", "private-value", 1),
        text.replace('engine="0"', 'engine="private-value"', 1),
        text.replace("0.000000000e+00", "private-value", 1),
    ]:
        try:
            parse(invalid)
        except MetricsSchemaError as e:
            assert "Series by metric" in str(e) and "private-value" not in str(e)
        else:
            raise AssertionError("Schema violation accepted")

    expect_value_error(parse, text + text.splitlines()[0] + "\n")
    initial = Snapshot(1.0, 0.1, 85, 0, 0, parse(text), (85, 0, 0, 0), 0)
    ds2 = FakeEndpoint()
    for counts in ds2.counts:
        counts.update(drafts=8, proposed=16, accepted=5)
    check_ds2_drain(initial, replace(initial, values=parse(ds2.text())))
    ds2.counts[12]["proposed"] -= 1
    expect_value_error(check_ds2_drain, initial, replace(initial, values=parse(ds2.text())))
    ds2.counts[12].update(proposed=1, accepted=12)
    expect_value_error(check_ds2_drain, initial, replace(initial, values=parse(ds2.text())))
    fixture.counts[0]["generated"] = 600
    fixture.counts[1]["generated"] = 400
    end = replace(initial, ts=1.5, values=parse(fixture.text()))
    assert window(initial, end)["output_per_second"] == 2000
    assert window(initial, end)["http_completions"] == 0
    fixture.counts[0]["generated"] = 599
    fixture.counts[1]["generated"] = 500
    expect_value_error(check_step, end, replace(end, ts=2.0, values=parse(fixture.text())))
    expect_value_error(comparison, [], initial, end, replace(end, ts=2.0, http_done=85, http_output=999), 0, (85, 128))
    plain_text = FakeEndpoint("tp1").text()
    plain_values = parse_arm(plain_text, arm="tp1")
    assert set(plain_values) == {"generated", "prefill", "preemptions", "running", "waiting", "kv"}
    expect_value_error(parse, plain_text)
    for name in (
        "generation_tokens_total",
        "prompt_tokens_total",
        "num_preemptions_total",
        "num_requests_running",
        "num_requests_waiting",
        "kv_cache_usage_perc",
    ):
        expect_value_error(
            lambda data: parse_arm(data, arm="tp1"), plain_text.replace("vllm:" + name + "{", "vllm:bad{", 1)
        )
    expect_value_error(
        lambda data: parse_arm(data, arm="tp1"),
        plain_text + 'vllm:spec_decode_num_drafts_total{engine="0",model_name="mochi"} 1.0\n',
    )
    targets = ("plain-model", "draft-model")
    assert model_paths("tp1", *targets) == targets[:1] and model_paths("tp1ds2", *targets) == targets
    expect_value_error(lambda arm: model_paths(arm, *targets), "tp1ds4")
    plain_args = command("tp1", SimpleNamespace(extra_cli_args=[]), *targets)
    assert "--speculative-config" not in plain_args and targets[1] not in str(plain_args)
    args = command("tp1ds2", SimpleNamespace(extra_cli_args=[]), *targets)
    assert plain_args == args[: args.index("--speculative-config")]
    assert Schedule.from_remaining(350, 1200).stop_admissions == 1095
    try:
        Schedule.from_remaining(950, 455)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Insufficient budget admitted")

    config = json.loads(args[args.index("--speculative-config") + 1])
    assert config["num_speculative_tokens"] == 2 and config["method"] == "dspark"
    assert "--enforce-eager" not in args and "--enable-expert-parallel" in args
    assert json.loads(args[args.index("--compilation-config") + 1])["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    print("Counter increments on unreturned requests, reset, missing and duplicate series, DS2 serving settings passed")


async def integration(model, window):
    endpoint = FakeEndpoint(model)
    app = web.Application()
    app.router.add_get("/health", endpoint.health)
    app.router.add_get("/metrics", endpoint.metrics)
    app.router.add_post("/v1/completions", endpoint.complete)
    lengths = [16384] * 28 + [3200] * 68 + [253] * 31
    lengths.append(OUTPUT - sum(lengths))
    assert 0 < lengths[-1] < 16384
    work = [dict(prompt=[i + 1] * 3, lengths=lengths[i * 8 : i * 8 + 8]) for i in range(16)]
    saved = random.getstate()
    ordered, digest = tape(work)
    assert random.getstate() == saved
    assert sorted(n for _, n in ordered) == sorted(lengths) and tape(work) == (ordered, digest)
    load = Load(ordered, model)
    async with (
        TestServer(app, host="127.0.0.1") as server,
        aiohttp.ClientSession(base_url=str(server.make_url("/")), connector=aiohttp.TCPConnector(limit=160)) as client,
    ):
        async with asyncio.timeout(45):
            report = await measure(
                client,
                lambda: None,
                work,
                load,
                digest,
                [{"dummy": -1.0}] * 32,
                "synthetic",
                cadence=0.01,
                min_lead=0.02,
                window=window,
                schedule=Schedule.from_remaining(asyncio.get_running_loop().time(), 510),
            )
        try:
            await request(client, [1], 1, 123)
        except aiohttp.ClientResponseError as e:
            assert e.status == 400
        else:
            raise AssertionError("Expected HTTP failure")
    assert (
        endpoint.maximum == max(WINDOWS[window]) and load.sent == load.done == len(endpoint.ordinals) and not load.active
    )
    assert all(n == ordered[i % 128][1] for i, n in endpoint.ordinals.items())
    summary = report["summary"]
    assert report["arm"] == model and report["window"] == window
    assert summary["concurrency"] == list(WINDOWS[window])
    assert (summary["ratio_128_over_85"] is None) == (window != "both")
    if window != "both":
        assert all(t["carry_in"] == 0 for t in report["phases"][0]["timeline"])
    if model == "tp1":
        assert not any(key in json.dumps(report) for key in ("drafts", "proposed", "accepted_per_round"))
    else:
        assert summary["complete_run"]["accepted_per_round"] > 0
    assert summary["complete_run"]["generated"] == sum(endpoint.ordinals.values()) == load.output
    assert summary["drain_tokens"] > 0 and summary["drain_seconds"] > 0
    full = summary["drain_tokens"]
    for arm in report["phases"]:
        sustained = arm["sustained"]
        assert len(arm["blocks"]) == 4 and sustained["generated"] >= OUTPUT
        assert sustained["generated"] == sum(x["generated"] for x in arm["blocks"])
        assert sustained["generated"] == sum(x["generated"] for x in arm["per_engine"])
        assert arm["gauges"]["response_length_bins"][-1]["mean"] > 0
        assert all(x["issued"] - x["completed"] == arm["concurrency"] for x in arm["timeline"])
        full += arm["warm"]["generated"] + sustained["generated"]
    assert full == load.output
    assert "dummy" not in json.dumps(report, allow_nan=False)
    print(
        "Loopback serving passed",
        model,
        window,
        "one drain, four blocks each and exact accounting for",
        load.done,
        "HTTP requests",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["collector"]:
        real_collector()
    else:
        checks()
        for model in ("tp1", "tp1ds2"):
            for window in WINDOWS:
                asyncio.run(integration(model, window))
