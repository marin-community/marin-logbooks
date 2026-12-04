# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Dispatch fresh native controls concurrently within one cumulative sandbox-hour allowance."""

import argparse
import asyncio
import contextvars
import fcntl
import json
import logging
import re
import time
import tomllib
from datetime import datetime

import toml
from fetch_exact_a import PANEL
from prepare_control import prepare
from replay_panel import complete
from run_control import TEARDOWN_RESERVE, run

BUDGET = 48 * 3600
ATTEMPT_LIMIT = 4 * 3600
# Leave time for Harbor to collect the verifier report and delete the worker.
SANDBOX_TTL_MINUTES = (ATTEMPT_LIMIT + TEARDOWN_RESERVE) // 60
RESERVATION = (SANDBOX_TTL_MINUTES + 1) * 60
ACTIVE_DIRECTORY = contextvars.ContextVar("active_directory", default=None)
ROOT = PANEL / "replay"


def jobs(one_cpu_audit=False):
    manifest = json.loads((PANEL / "manifest.json").read_bytes())
    packaged = {
        (r["instance_id"], r["profile"])
        for r in json.loads((PANEL / "packaging.json").read_bytes())
        if r["state"] == "packaged"
    }
    profiles = [("one", 1)] if one_cpu_audit else [("standard", 1), ("standard", 2), ("small", 1)]
    for profile, repeat in profiles:
        for i, item in enumerate(manifest["sample"]):
            key = item["instance_id"]
            source_profile = "small" if one_cpu_audit else profile
            if (key, source_profile) not in packaged or (
                (repeat == 2 or one_cpu_audit) and key not in manifest["audit_and_resource_subset"]
            ):
                continue
            for agent in ("nop", "oracle"):
                yield item, profile, repeat, agent, f"a{i:03}{profile[0:2]}"


def outcome(cfg, item, agent):
    directory = cfg.parent
    result_dir = directory / "results" / directory.name
    result_file = result_dir / "result.json"
    result = json.loads(result_file.read_bytes()) if result_file.is_file() else {}
    reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    exception = (result.get("exception_info") or {}).get("exception_type")
    verifier = result_dir / "verifier"
    report_file = verifier / "report.json"
    report = json.loads(report_file.read_bytes()) if report_file.exists() else {}
    raw_file = verifier / "test_results.json"
    statuses = json.loads(raw_file.read_bytes()) if raw_file.exists() else {}
    # Use source-normalized per-ID pass flags. Positive evidence of an actual test
    # failure is stricter: count exact matches and leave uncertain aliases for review.
    f2p = report.get("fail_to_pass", {})
    p2p = report.get("pass_to_pass", {})
    failed = len(set(f2p).intersection(statuses.get("FAILED", [])))
    command_exit = None
    log_file = verifier / "test_output.log"
    if log_file.exists():
        with log_file.open("rb") as stream:
            stream.seek(max(0, log_file.stat().st_size - 16384))
            matches = re.findall(rb"^test_cmd exit code: (\d+)\s*$", stream.read(), re.M)
            if matches:
                command_exit = int(matches[-1])
    observed = bool(report) and bool(f2p) and not exception and all(p2p.values())
    passed = observed and (
        reward == 1 and all(f2p.values()) and command_exit == 0 if agent == "oracle" else reward == 0 and failed > 0
    )
    return dict(
        instance_id=item["instance_id"],
        reward=reward,
        exception=exception,
        graded=reward is not None,
        reported=bool(report),
        command_exit=command_exit,
        named_failures=failed,
        f2p=[sum(f2p.values()), len(f2p)],
        p2p=[sum(p2p.values()), len(p2p)],
        passed=passed,
    )


async def execute(job, *, root=ROOT, specs=PANEL / "specs"):
    item, profile, repeat, agent, suffix = job
    cfg = prepare(root, item, agent, repeat, spec_dir=specs / profile, suffix=suffix)
    # Frozen pilot packages predate the gate's post-hardening setup extension.
    manifest = cfg.parent / "task" / "task.toml"
    task = tomllib.loads(manifest.read_text())
    assert task["verifier"]["timeout_sec"] == 2400
    task["environment"]["setup"]["timeout_sec"] = 3600.0
    rendered = toml.dumps(task)
    assert tomllib.loads(rendered) == task
    manifest.write_text(rendered)
    directory = cfg.parent
    start = time.time()
    (directory / "start.json").write_text(json.dumps(start))
    active = ACTIVE_DIRECTORY.set(directory)
    logger = logging.getLogger("shellbox.backends.daytona.lifecycle")
    handler = logging.FileHandler(directory / "lifecycle.log")
    handler.addFilter(lambda record: ACTIVE_DIRECTORY.get() == directory)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    timed_out = False
    try:
        await run(cfg, start + RESERVATION, sandbox_ttl_minutes=SANDBOX_TTL_MINUTES, attempt_limit=ATTEMPT_LIMIT)
    except TimeoutError:
        timed_out = True
    finally:
        logger.removeHandler(handler)
        handler.close()
        ACTIVE_DIRECTORY.reset(active)
    return finish(cfg, item, agent, profile, repeat, time.time() - start, timed_out)


def finish(cfg, item, agent, profile, repeat, elapsed, timed_out):
    directory = cfg.parent
    if not complete(directory):
        raise RuntimeError(f"Unconfirmed sandbox teardown or pre-allocation error for {directory.name}")
    result = outcome(cfg, item, agent)
    if timed_out:
        result.update(passed=False, dispatcher_timeout=True)
        result["exception"] = result["exception"] or "TimeoutError"
    result.update(profile=profile, agent=agent, repeat=repeat, reserved_elapsed_seconds=elapsed)
    tmp = directory / "record.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(directory / "record.json")
    print(directory.name, result["reward"], result["exception"], result["command_exit"], flush=True)
    return result


async def dispatch(concurrency, *, one_cpu_audit=False):
    # Charge archived interrupted attempts as well as completed trials. Only
    # dated provider usage periods can supersede a local timing record.
    used = 0.0
    for directory in [*ROOT.glob("p*"), *(PANEL / "interrupted").glob("*/*")]:
        receipt = directory / "provider-usage.json"
        record = directory / "record.json"
        if not record.exists():
            confirmation = directory / "provider-reconciliation.json"
            if not (confirmation.exists() and receipt.exists()):
                raise RuntimeError(f"Reconcile interrupted trial before resuming: {directory}")
            if not json.loads(confirmation.read_bytes()).get("confirmed_absent_at"):
                raise RuntimeError(f"Missing provider absence confirmation: {directory}")
        if receipt.exists():
            periods = json.loads(receipt.read_bytes())
            if not periods:
                raise ValueError(f"Missing provider usage periods: {directory}")
            for period in periods:
                billed = datetime.fromisoformat(period["endAt"]) - datetime.fromisoformat(period["startAt"])
                if billed.total_seconds() <= 0:
                    raise ValueError(f"Invalid provider usage interval: {directory}")
                used += billed.total_seconds()
        else:
            used += json.loads(record.read_bytes())["reserved_elapsed_seconds"]
        if not record.exists() and directory.parent == ROOT:
            archive = PANEL / "interrupted" / str(time.time_ns())
            archive.mkdir(parents=True)
            directory.rename(archive / directory.name)
    queue = []
    for job in jobs(one_cpu_audit):
        item, _profile, repeat, agent, suffix = job
        name = f"p12757{suffix}-{item['instance_id'].rsplit('-', 1)[1]}-{agent}-{repeat}"
        if not (ROOT / name / "record.json").exists():
            queue.append(job)
    print(f"Resuming with {used/3600:.4f} hours charged and {len(queue)} controls queued", flush=True)
    pending = set()
    error = None
    while pending or queue:
        while not error and queue and len(pending) < concurrency and used + (len(pending) + 1) * RESERVATION <= BUDGET:
            pending.add(asyncio.create_task(execute(queue.pop(0))))
        if not pending:
            break
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            try:
                result = task.result()
            except Exception as exc:
                error = exc
            else:
                used += result["reserved_elapsed_seconds"]
    if error:
        raise error
    print(f"Charged upper bound {used/3600:.2f} h, pending jobs {len(queue)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", required=True, type=int, choices=range(1, 9))
    parser.add_argument("--one-cpu-audit", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    life = logging.getLogger("shellbox.backends.daytona.lifecycle")
    life.setLevel(logging.INFO)
    life.propagate = False
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(dispatch(args.concurrency, one_cpu_audit=args.one_cpu_audit))
