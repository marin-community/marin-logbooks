# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone single-server load test on a deterministic cyclic request tape."""

import asyncio
import bisect
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field

import aiohttp
from rigging.filesystem.storage_path import StoragePath

from .capacity_metrics import (
    BLOCKS,
    OUTPUT,
    MetricsSchemaError,
    Snapshot,
    check_step,
    comparison,
    parse,
    summarize_arm,
)
from .capacity_plan import ARMS, WINDOWS, Schedule
from .decode_worker import ENDPOINT, compare, save

ORDER_SEED = 20261214
HTTP_SEED = 3000
CADENCE = 2.0
MIN_LEAD = 120
MAX_ADMISSIONS = 1024
LENGTH_BOUNDS = (2048, 8192, 16384)


def tape(work):
    items = [(g["prompt"], n) for g in work for n in g["lengths"]]
    if len(items) != 128 or sum(n for _, n in items) != OUTPUT or max(n for _, n in items) != 16384:
        raise ValueError("Wrong panel")
    order = list(range(len(items)))
    random.Random(ORDER_SEED).shuffle(order)
    return [items[i] for i in order], hashlib.sha256(bytes(order)).hexdigest()


async def request(client, prompt, length, seed, probe=False):
    params = dict(
        model="mochi",
        prompt=prompt,
        max_tokens=length,
        temperature=0 if probe else 0.7,
        top_p=1.0,
        ignore_eos=True,
        seed=seed,
    )
    if probe:
        params.update(logprobs=5, return_tokens_as_token_ids=True)
    async with client.post("/v1/completions", json=params) as response:
        response.raise_for_status()
        row = await response.json()
    usage = row["usage"]
    if (
        usage["completion_tokens"] != length
        or usage["prompt_tokens"] != len(prompt)
        or len(row["choices"]) != 1
        or row["choices"][0]["finish_reason"] != "length"
    ):
        raise ValueError("Unexpected output length or stop")
    if probe:
        return row["choices"][0]["logprobs"]["top_logprobs"][0]
    return usage["completion_tokens"]


@dataclass
class Load:
    work: list
    arm: str
    sent: int = 0
    done: int = 0
    output: int = 0
    prompts: int = 0
    errors: int = 0
    active: dict = field(default_factory=dict)
    draining: bool = False
    metric_error: str | None = None

    def __post_init__(self):
        if self.arm not in ARMS:
            raise ValueError("Expected TP1 or DS2")

    async def slot(self, client):
        while not self.draining:
            if self.sent >= MAX_ADMISSIONS:
                raise RuntimeError("Admission budget exhausted")
            i = self.sent
            self.sent += 1
            prompt, n = self.work[i % len(self.work)]
            self.active[i] = bisect.bisect_right(LENGTH_BOUNDS, n)
            self.prompts += len(prompt)
            try:
                received = await request(client, prompt, n, HTTP_SEED + i)
            except Exception:
                self.errors += 1
                raise
            del self.active[i]
            self.done += 1
            self.output += received

    async def snapshot(self, client, arm_start=0, *, counters_only=False):
        start = time.monotonic()
        async with client.get("/metrics", timeout=aiohttp.ClientTimeout(total=10)) as response:
            response.raise_for_status()
            text = await response.text()
        end = time.monotonic()
        try:
            values = parse(text, arm=self.arm, counters_only=counters_only)
        except MetricsSchemaError as exc:
            self.metric_error = str(exc)
            raise
        counts = Counter(self.active.values())
        return Snapshot(
            (start + end) / 2,
            end - start,
            self.sent,
            self.done,
            self.output,
            values,
            tuple(counts[i] for i in range(4)),
            sum(i < arm_start for i in self.active),
        )


async def settle(client, load, initial, expected, *, counters_only=False):
    async with asyncio.timeout(35):
        while True:
            snapshot = await load.snapshot(client, counters_only=counters_only)
            check_step(initial, snapshot)
            if snapshot.total("generated") - initial.total("generated") == expected:
                return snapshot
            await asyncio.sleep(1)


async def warmup(client, work, load, alive, reference):
    async with asyncio.timeout(850):
        while True:
            alive()
            try:
                async with client.get("/health", timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.status == 200:
                        break
            except (aiohttp.ClientConnectionError, TimeoutError):
                pass
            await asyncio.sleep(3)
    # The multiprocess mostrecent collector omits a gauge until scheduler stats first set it.
    # These two scrapes only reconcile warm-up counters. The load uses the full schema.
    initial = await load.snapshot(client, counters_only=True)
    prompts = [p for g in work for p in (g["prompt"], g["prompt"][: max(1, len(g["prompt"]) // 2)])]
    probes = await asyncio.gather(*(request(client, p, 1, 500 + i, True) for i, p in enumerate(prompts)))
    audit = compare(reference, probes)
    await asyncio.gather(*(request(client, g["prompt"], 32, 2000 + i) for i, g in enumerate(work) for _ in range(4)))
    expected = len(probes) + len(work) * 4 * 32
    baseline = await settle(client, load, initial, expected, counters_only=True)
    print("WARMUP_COUNTERS_VERIFIED", expected, flush=True)
    return audit, baseline


async def plateau(client, load, start, concurrency, alive, cadence, min_lead):
    samples = []
    edges = []
    previous = start
    while True:
        await asyncio.sleep(max(0.0, previous.ts + cadence - time.monotonic()))
        alive()
        current = await load.snapshot(client, start.http_sent)
        check_step(previous, current)
        previous = current
        if not samples:
            # Each phase sees at least one full shuffled cycle of new admissions before measurement.
            if (
                current.ts - start.ts < min_lead
                or current.total("generated") - start.total("generated") < OUTPUT
                or current.http_sent - start.http_sent < len(load.work)
            ):
                continue
            samples.append(current)
            edges.append(0)
            print("SUSTAINED_START", concurrency, current.http_sent, current.carry_in, flush=True)
            continue
        samples.append(current)
        generated = current.total("generated") - samples[0].total("generated")
        if generated * BLOCKS >= len(edges) * OUTPUT:
            edges.append(len(samples) - 1)
            print("BLOCK", concurrency, len(edges) - 1, generated, current.ts - samples[0].ts, flush=True)
            if len(edges) == BLOCKS + 1:
                return samples, edges


async def measure(
    client, alive, work, load, digest, reference, fingerprint, *, window, schedule, cadence=CADENCE, min_lead=MIN_LEAD
):
    order = WINDOWS[window]
    phases = []
    previous = 0
    async with asyncio.timeout_at(schedule.finish_drain), asyncio.TaskGroup() as tasks:
        async with asyncio.timeout_at(schedule.stop_admissions):
            audit, baseline = await warmup(client, work, load, alive, reference)
            start = baseline
            for concurrency in order:
                for _ in range(concurrency - previous):
                    tasks.create_task(load.slot(client))
                samples, edges = await plateau(client, load, start, concurrency, alive, cadence, min_lead)
                phases.append((concurrency, start, samples, edges))
                start = samples[-1]
                previous = concurrency
            load.draining = True
            print("DRAIN", load.sent, load.done, round(schedule.finish_drain - time.monotonic()), flush=True)
    final = await settle(client, load, baseline, load.output)
    reports = [summarize_arm(n, baseline, stage, samples, edges) for n, stage, samples, edges in phases]
    summary = comparison(reports, baseline, start, final, load.prompts, order)
    return dict(
        panel=fingerprint,
        arm=load.arm,
        window=window,
        check=audit,
        order_seed=ORDER_SEED,
        order_sha256=digest,
        http_seed=HTTP_SEED,
        length_bounds=LENGTH_BOUNDS,
        panel_length_bins=[sum(bisect.bisect_right(LENGTH_BOUNDS, n) == i for _, n in load.work) for i in range(4)],
        summary=summary,
        phases=reports,
    )


async def run(run_id, arm, window, deadline, alive, output, fingerprint):
    blob = StoragePath(output + "/panel.json").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == fingerprint
    work = json.loads(blob)
    ordered, digest = tape(work)
    load = Load(ordered, arm)
    ref = json.loads(StoragePath(output + "/baseline.json").read_bytes())
    assert ref["panel"] == fingerprint
    name = f"capacity-{arm}-{run_id}"
    try:
        schedule = Schedule.from_remaining(time.monotonic(), deadline - time.time())
        print("ADMISSION_BUDGET", round(schedule.stop_admissions - time.monotonic()), flush=True)
        async with (
            aiohttp.ClientSession(
                base_url=ENDPOINT, connector=aiohttp.TCPConnector(limit=160), timeout=aiohttp.ClientTimeout(total=850)
            ) as client,
            asyncio.timeout_at(schedule.finish_measurement),
        ):
            report = await measure(
                client, alive, work, load, digest, ref["probes"], fingerprint, window=window, schedule=schedule
            )
    except Exception as exc:
        save(
            output,
            name + "-failed",
            dict(
                error_type=type(exc).__name__,
                metric_error=load.metric_error,
                sent=load.sent,
                complete=load.done,
                window=window,
                arm=arm,
                request_errors=load.errors,
                http_tokens=load.output,
            ),
        )
        raise
    report["deadline_margin"] = schedule.finish_measurement - time.monotonic()
    print("CAPACITY", json.dumps(report["summary"]), flush=True)
    save(output, name, report)
