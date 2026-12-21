# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run only the finite, prepackaged Data preflight. Reenter to resume."""

import argparse
import asyncio
import fcntl
import os
import resource
import signal
import time

import native
from common import CONCURRENCY, RESERVE, ROOT, admission, read, save
from schedule import FATAL, Schedule, cleanup_sandbox


async def reconcile(provider, waits=(0, 5, 20, 45)):
    for wait in waits:
        await asyncio.sleep(wait)
        try:
            if not await provider.live():
                return True
        except Exception as exc:
            print("inventory unavailable", type(exc).__name__)
    return False


async def verify_deletions(provider):
    # A hard exit may leave only the opened sandbox ID, with no final receipt.
    for start in (ROOT / "attempts").glob("*/*/start.json"):
        receipt = start.with_name("receipt.json")
        opened = start.with_name("opened.json")
        if receipt.exists():
            sandbox = cleanup_sandbox(read(receipt))
            if not sandbox:
                continue
        elif opened.exists():
            sandbox = read(opened)["sandbox"]
        else:
            continue
        proof = start.with_name("deletion.json")
        if not await provider.absent(sandbox):
            raise SystemExit("Sandbox still visible by ID, no dispatch")
        if not proof.exists():
            save(proof, dict(at=time.time(), absent=sandbox))


async def grading_recovered(provider, results):
    """Require a later offline grade and proof that each interrupted sandbox is gone."""
    failed = [r for r in results if r["status"] == "provider_error"]
    if not failed or not all(
        r.get("phase") == "grade"
        and r.get("exception") == "ConnectionError"
        and r.get("cutoff")
        and r.get("sandbox")
        and "reward" not in r
        for r in failed
    ):
        return False
    last_error = max(r["finished"] for r in failed)
    if not any(
        r["finished"] > last_error and r.get("closed") and r.get("cutoff") and r.get("reward") is not None
        for r in results
    ):
        return False
    for rec in failed:
        if not await provider.absent(rec["sandbox"]):
            return False
    return True


async def slots(provider):
    for wait in (0, 10, 30, 90):
        await asyncio.sleep(wait)
        try:
            return max(0, int(await provider.capacity()))
        except Exception as exc:
            print("capacity unavailable", type(exc).__name__)
    return None


def check(s, session, limit, available):
    stats = s.status()
    stats.update(
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limit=limit,
        session=session,
        remaining_slots=available,
        held_keys=s.held,
    )
    save(ROOT / "progress.json", stats)
    save(ROOT / f"session-{session}.json", stats)
    return stats


def preflight_budget():
    stages = [read(f) for f in ROOT.glob("stage-*.json")]
    assert stages and all(r["deleted"] and r["seconds"] > 0 for r in stages)
    return admission(), sum(r["seconds"] for r in stages)


async def run(workers, stop_after, provider, budget, stop_reason):
    rows = provider.catalog()
    limits, stage_charge = budget()
    assert 1 <= workers <= limits["workers"] <= CONCURRENCY
    # After a hard exit, wait out the provider TTL before considering a new dispatch.
    if not await reconcile(provider, (0, 5, 20, 45) + (180,) * 10):
        raise SystemExit("cannot confirm empty run inventory, no dispatch")
    await verify_deletions(provider)
    s = Schedule(ROOT, rows, limits, stage_charge)
    s.recover()
    session = time.time_ns()
    previous = ROOT / "progress.json"
    if previous.is_file():
        state = read(previous)
        if state.get("inventory_empty") and state["workers"] == 0:
            assert s.status()["charged_hours"] == state["charged_hours"]
            assert len(s.results) == state["attempts"]
            assert len(s.done) == state["finished"]
    save(ROOT / f"resume-{session}.json", dict(at=time.time(), status=s.status(), limits=limits, inventory_empty=True))
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, setattr, s, "stop", "pause")
    running = {}
    available = 0
    refill_count = 0
    refreshed = 0
    next_quota = 0
    limit = 0
    print("resume", len(s.results), "completed controls", round(s.charged_ms / 3_600_000, 3), "hours charged")
    while True:
        s.protect()
        if stop_reason is not None:
            s.stop = s.stop or stop_reason()
        assert len(s.active) == len(running)
        now = time.time()
        if now + RESERVE + 5 > limits["deadline"]:
            s.stop = s.stop or "time limit"
        if (ROOT / "pause").exists():
            s.stop = s.stop or "pause"
        if stop_after and s.issued >= stop_after:
            s.stop = s.stop or "planned drain"
        if s.stop and not running:
            break
        if len(s.done) + len(s.held) == len(rows) and not running:
            break
        n = len(s.results)
        limit = min(workers, 4 if n < 4 else 8 if n < 12 else 16 if n < 28 else 24)
        if not s.stop and now >= s.delayed and len(running) < limit:
            if now >= next_quota and (available <= 0 or now >= refreshed + 180 or s.issued - refill_count >= 24):
                free = await slots(provider)
                if free is None:
                    s.stop = "capacity unknown"
                else:
                    available = free
                    refreshed = time.time()
                    refill_count = s.issued
                    next_quota = refreshed + (180 if free == 0 else 0)
                    save(ROOT / f"quota-{time.time_ns()}.json", dict(at=refreshed, free=free, busy=len(running)))
            for job in s.pending(time.time()):
                if available <= 0 or len(running) >= limit or s.stop:
                    break
                if stop_after and s.issued >= stop_after:
                    s.stop = "planned drain"
                    break
                payload = s.reserve(job, time.time())
                if not payload:
                    break
                running[asyncio.create_task(provider.execute(*payload))] = payload[2]
                available -= 1
        check(s, session, limit, available)
        if not running:
            if s.stop:
                break
            await asyncio.sleep(max(1, max(s.delayed, next_quota) - time.time()))
            continue
        # Resume dispatch when throttling lifts, even if a long control is still in flight.
        ready_at = max(s.delayed, next_quota)
        delay = ready_at - time.time()
        done, _ = await asyncio.wait(
            running, timeout=delay if not s.stop and delay > 0 else None, return_when=asyncio.FIRST_COMPLETED
        )
        for handle in done:
            out = running.pop(handle)
            try:
                result = handle.result()
            except Exception as exc:
                print("controller failure", type(exc).__name__)
                result = read(out / "start.json")
                result.update(status="controller_error", seconds=RESERVE, finished=time.time())
                s.stop = "controller_error"
                save(out / "receipt.json", result)
            s.record(out, result)
            if len(s.results) % 25 == 0:
                print(
                    "controls",
                    len(s.results),
                    "PRs finished",
                    len(s.done),
                    "qualified",
                    s.status()["qualified"],
                    "hours",
                    round(s.charged_ms / 3_600_000, 3),
                )
    clean = await reconcile(provider)
    if not clean:
        s.stop = "cleanup uncertain"
    stats = check(s, session, limit, available)
    stats.update(inventory_empty=clean, controls_submitted=s.issued)
    save(ROOT / f"session-{session}.json", stats)
    save(ROOT / "progress.json", stats)
    print(stats)
    fatal = [r for r in s.results if r["status"] in FATAL]
    if clean and s.stop in ("cleanup_uncertain", "isolation_error") and fatal and all(map(cleanup_sandbox, fatal)):
        return os.EX_TEMPFAIL
    # A draining worker can demonstrate that grading resumed. Never retry a stop from replay alone.
    if clean and s.stop == "provider failures" and not fatal and s.issued:
        if await grading_recovered(provider, s.results[-s.issued :]):
            print("Grading recovered and interrupted sandboxes are absent. Requesting a bounded restart.")
            return os.EX_TEMPFAIL
    return 0 if clean and s.stop in ("", "planned drain") else 2


def control(workers, stop_after, provider, *, budget=preflight_budget, stop_reason=None):
    with (ROOT / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return asyncio.run(run(workers, stop_after, provider, budget, stop_reason))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=CONCURRENCY)
    parser.add_argument("--stop-after", type=int, default=0)
    args = parser.parse_args()
    raise SystemExit(control(args.workers, args.stop_after, native))
