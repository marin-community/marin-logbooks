# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise actual temporary ledgers and cleanup failure paths, without sandboxes."""

import tempfile
import time
from pathlib import Path

from common import RESERVE, ROOT, save
from native import diagnose
from queue_plan import FAILED_KEY, HELD_IMAGE, REMAINING_IMAGES, digest, hold_image
from schedule import Schedule


def run():
    now = time.time()
    bounds = dict(deadline=now + 8000, workers=24, seconds=360000)
    rows = {str(i): dict(order_key=f"{i:016}", spec_sha=str(i), repo=str(i), group=str(i), image="i") for i in range(28)}
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:

        def new(path="normal", **changes):
            root = Path(tmp) / path
            root.mkdir(exist_ok=True)
            s = Schedule(root, rows, {**bounds, **changes}, 100)
            s.recover()
            return s

        def reserve(s, t=now):
            return s.reserve(next(s.pending(t)), t)

        def finish(s, status, t=now):
            _, _, out, _, r = reserve(s, t)
            r.update(status=status, seconds=10, finished=t + 10)
            save(out / "receipt.json", r)
            s.record(out, r)

        # Completion order and replay order can differ at a five-decimal hour boundary.
        s = new("rounding")
        jobs = [reserve(s) for _ in range(3)]
        for (_, _, out, _, r), duration in zip(reversed(jobs), (10.001, 8.681, 9.112), strict=True):
            r.update(status="reference_named_failure", seconds=duration, finished=now + duration)
            save(out / "receipt.json", r)
            s.record(out, r)
        replay = new("rounding", seconds=2247.793)
        assert replay.status()["charged_hours"] == s.status()["charged_hours"]
        assert reserve(replay) is None and replay.stop == "budget"
        assert reserve(new("rounding", seconds=2247.794)) is not None

        s = new()
        finish(s, "reference_clean")
        s = new()
        assert s.charged_ms == 115_000 and next(s.pending(now))[:2] == ("0", "unchanged")
        finish(s, "qualified_clean")
        _, _, out, _, r = reserve(s)
        save(out / "evidence.json", {**r, "status": "reference_clean", "reward": 1})
        _, _, out, _, r = reserve(s)
        save(out / "grade.json", {**r, "reward": 0})
        reserve(s)
        s = new()
        assert s.charged_ms == 1000 * (130 + 3 * (RESERVE + 5))
        assert s.done == {"0": "qualified_clean", "2": "missing_report"}
        assert next(s.pending(now))[:2] == ("1", "unchanged")
        assert new().charged_ms == s.charged_ms
        s = new("budget", seconds=100 + RESERVE + 5)
        assert reserve(s) and reserve(s) is None
        assert new("budget", seconds=100 + RESERVE + 5).charged_ms == 1000 * (100 + RESERVE + 5)
        s = new("budget", seconds=100 + RESERVE + 5)
        assert reserve(s) is None and s.stop == "budget"
        s = new("concurrency")
        for _ in range(24):
            assert reserve(s)
        assert not reserve(s)
        assert not reserve(new("deadline", deadline=now + RESERVE))
        assert diagnose(TimeoutError(), "grade")["status"] == "timeout"
        status = diagnose(Exception("429 rate limit"), "open")["status"]
        assert status == "provider_error"
        s = new("429")
        for i in range(3):
            finish(s, status, now + 100 * i)
        assert s.done == {"0": "provider_error"} and s.charged_ms == 145_000
        s = new("timeout")
        finish(s, "timeout")
        assert next(s.pending(now))[0] == "1"
        s = new("cleanup")
        finish(s, diagnose(Exception(), "close")["status"])
        assert s.stop and not reserve(s)
        s = new("isolation")
        _, _, out, _, r = reserve(s)
        r.update(status="isolation_error", phase="open", seconds=10, finished=now + 10)
        save(out / "receipt.json", r)
        assert new("isolation").stop == "isolation_error"
        probes = [
            dict(sandbox=str(i), image=image, before="OPEN", after="CLOSED", deleted=True)
            for i, image in enumerate(sorted(REMAINING_IMAGES))
        ]
        proof = dict(
            at=now + 100,
            inventory_empty=True,
            probes=probes,
            receipt_sha=digest(out / "receipt.json"),
            held_image=HELD_IMAGE,
        )
        for changes in (
            {"receipt_sha": "other"},
            {"probes": probes[:3]},
            {"inventory_empty": False},
            {"probes": [*probes[:3], {**probes[3], "after": "OPEN"}]},
            {"probes": [*probes[:3], {**probes[3], "before": "CLOSED"}]},
            {"probes": [*probes[:3], {**probes[3], "deleted": False}]},
            {"probes": [*probes[:3], {**probes[3], "image": HELD_IMAGE}]},
            {"probes": [*probes[:3], {**probes[3], "sandbox": "0"}]},
        ):
            save(out / "quarantine.json", {**proof, **changes})
            try:
                new("isolation")
            except AssertionError:
                continue
            raise AssertionError("Invalid isolation proof accepted")
        save(out / "quarantine.json", proof)
        s = new("isolation")
        assert not s.stop and s.done == {"0": "quarantined_isolation_error"} and s.charged_ms == 115_000
        assert next(s.pending(now))[0] == "1"
        finish(s, "isolation_error")
        assert s.stop == new("isolation").stop == "isolation_error" and not reserve(s)
        s = new("checkout")
        _, _, out, _, r = reserve(s)
        r.update(status="isolation_error", phase="checkout", cutoff=True, sandbox="other", seconds=10, finished=now + 10)
        save(out / "receipt.json", r)
        assert new("checkout").stop == "isolation_error"
        # A new failure cannot be acknowledged even with valid cleanup evidence for that sandbox.
        save(
            out / "quarantine.json",
            dict(receipt_sha=digest(out / "receipt.json"), at=now + 20, absent="other", inventory_empty=True),
        )
        try:
            new("checkout")
        except AssertionError:
            pass
        else:
            raise AssertionError("Unrelated checkout failure was skipped")
        cohort = {key: dict(image=HELD_IMAGE) for key in (FAILED_KEY, "unstarted")}
        cohort["safe"] = dict(image=probes[0]["image"])
        holds = []
        hold_image(cohort, holds)
        assert set(cohort) == {FAILED_KEY, "safe"}
        assert holds == [dict(key="unstarted", reason="quarantined_image")]
        s = new("uncertain")
        _, _, out, _, r = reserve(s)
        r.update(
            status="cleanup_uncertain",
            phase="grade",
            exception="TimeoutError",
            sandbox="own",
            seconds=1700,
            finished=now + 1700,
        )
        save(out / "receipt.json", r)
        assert new("uncertain").stop == "cleanup_uncertain"
        save(out / "deletion.json", dict(at=now + 1800, absent="own"))
        s = new("uncertain", seconds=4200)
        assert not s.stop and s.done == {"0": "timeout"} and s.cleanup_buffer_ms == 400_000
        assert next(s.pending(now))[0] == "1"
        assert reserve(s) is None and s.stop == "budget"
        s = new("lost")
        for _ in range(3):
            finish(s, "missing_report")
        s.protect()
        assert s.stop and not reserve(s)
        s = new("image")
        for _ in range(2):
            finish(s, "image_unavailable")
        s.protect()
        assert len(s.held) == 26 and not list(s.pending(now))
        s = new("tool")
        (s.root / "rows").mkdir()
        for k, row in rows.items():
            row.update(recipe="rust_1.84", parser="parse_log_cargo")
            save(
                s.root / "rows" / (k + ".json"),
                dict(
                    install_config=dict(
                        install="build" if k == "3" else "provision", test_cmd="other" if k == "4" else "cargo test"
                    )
                ),
            )
        for _ in range(2):
            _, _, out, _, r = reserve(s)
            r.update(status="no_test_evidence", seconds=15, finished=now + 15, tools=[])
            (out / "test_output.log").write_text("bash: cargo: command not found")
            save(out / "receipt.json", r)
            s.record(out, r)
        s.protect()
        assert s.held["2"] == "missing_cargo" and "3" not in s.held and "4" not in s.held
        assert len(s.held) == 24
        s2 = new("tool")
        s2.protect()
        assert s.held == s2.held
        print(
            "Passed ledger restart, incomplete controls, cap, time limit, 24-worker limit, 429 retries, "
            "timeout, cleanup stop, missing evidence and image hold."
        )


if __name__ == "__main__":
    run()
