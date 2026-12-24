# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run actual controller subprocesses against a local provider. No credentials or sandboxes."""

import asyncio
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

from batch import control, grading_recovered
from common import CONTROL_SECONDS, DRAW_SHA, RESERVE, ROOT, read, save
from supervise import supervise

SETUP_ID = "01234567-89ab-4cde-8f01-23456789abcd"


class LocalProvider:
    """Only simulate the provider boundary. Keep the real controller, ledger, stop rules and backoff."""

    def __init__(self, case):
        self.case = case
        self.visible = ROOT / "live"

    def catalog(self):
        return {
            key: dict(order_key=key, spec_sha=key, repo=key, group=key, image="image")
            for key in ("pair", "slow", "next")
        }

    async def capacity(self):
        return 1

    async def live(self):
        if self.visible.exists():
            self.visible.unlink()
            (ROOT / "saw-live").touch()
            return ["in-flight"]
        return []

    async def absent(self, sandbox):
        if self.case in ("unconfirmed", "setup-visible", "checkout-visible", "proxy-visible", "output-visible"):
            return False
        (ROOT / ("absent-" + sandbox)).touch()
        return True

    async def execute(self, row, kind, out, ref, rec):
        assert rec["control_seconds"] == 900
        key = rec["key"]
        name = f"{key}-{kind}-{rec['number']}"
        with (ROOT / "submitted").open("a") as stream:
            stream.write(name + "\n")
        if key == "slow" and self.case.startswith("setup-"):
            sandbox = "unknown" if self.case == "setup-unknown" else SETUP_ID
            if self.case == "setup-proxy-ambiguous":
                sandbox = "502" + SETUP_ID[3:]
            detail = f"Daytona cannot reach sandbox {sandbox}: Failed to execute command: "
            if self.case.startswith("setup-proxy"):
                rec["markers"] = ["502"]
                if self.case == "setup-proxy-egress":
                    rec["markers"].append("egress")
            else:
                detail += (
                    "bad request: failed to resolve container IP after 3 attempts: "
                    "no IP address found. Is the Sandbox started?"
                )
            rec.update(
                status="cleanup_uncertain",
                phase="open",
                exception="ConnectionError",
                detail=detail,
                finished=time.time(),
                seconds=81,
            )
            save(out / "receipt.json", rec)
            return rec
        rec.update(cutoff=True, sandbox=name)
        save(out / "opened.json", rec)
        if self.case == "isolation":
            status = "isolation_error"
        elif key == "slow" and self.case.startswith("checkout-"):
            status = "isolation_error"
            rec.update(phase="checkout")
            if self.case == "checkout-mismatch":
                rec.update(exception="ValueError", checkout_reason="exited", checkout_exit=0)
            elif self.case in ("checkout-disconnected", "checkout-egress"):
                rec.update(exception="ConnectionError", markers=["egress"] if self.case == "checkout-egress" else [])
            elif self.case.startswith("checkout-terminated"):
                rec.update(exception="MachineTerminated", markers=["timeout"])
                if self.case == "checkout-terminated-result":
                    rec.update(checkout_exit=1, checkout_reason="exited")
                elif self.case == "checkout-terminated-egress":
                    rec["markers"].append("egress")
            else:
                rec.update(exception="ValueError", checkout_reason="timed_out", checkout_exit=None)
        elif name == "pair-unchanged-1" and self.case in ("resume", "budget", "saved-grade"):
            assert ref.name == "reference-1"
            if self.case == "saved-grade":
                save(out / "grade.json", {**rec, "reward": 0})
            if self.case == "resume":
                self.visible.touch()
            os.kill(os.getpid(), signal.SIGKILL)
        elif key == "slow" and kind == "reference" and self.case.startswith("output-"):
            status = "reference_clean"
            rec.update(reward=1)
        elif key == "slow":
            status = "cleanup_uncertain"
            if self.case.startswith(("proxy-", "output-")):
                lost_output = self.case.startswith("output-")
                rec.update(
                    phase="grade",
                    exception="DaytonaOutputUnavailable" if lost_output else "ConnectionError",
                    markers=["timeout"] if lost_output else ["502"],
                    checkout_exit=0,
                    checkout_reason="exited",
                    head="base",
                    ancestry_size=1,
                )
                if self.case.endswith("-egress"):
                    rec["markers"].append("egress")
            else:
                rec.update(phase="grade", exception="TimeoutError")
        elif key == "next":
            deleted = SETUP_ID if self.case.startswith("setup-") else "slow-reference-1"
            if self.case.startswith("output-"):
                deleted = "slow-unchanged-1"
            assert (ROOT / ("absent-" + deleted)).is_file()
            status = "reference_named_failure"
        elif kind == "reference":
            status = "reference_clean"
            rec.update(reward=1)
        else:
            if rec["number"] == 2:
                assert (ROOT / "saw-live").exists() and (ROOT / "absent-pair-unchanged-1").exists()
            status = "qualified_clean"
            rec.update(reward=0)
        rec.update(status=status, finished=time.time(), seconds=900 if key == "slow" else 10)
        save(out / "receipt.json", rec)
        return rec


def rehearse(case):
    with tempfile.TemporaryDirectory(prefix="preflight-restart-") as tmp:
        root = Path(tmp)
        start = time.time()
        allowance = 1 + 15 + RESERVE + 5 if case == "budget" else 18000
        limits = dict(
            sha=DRAW_SHA,
            created=start,
            deadline=start + 7200,
            seconds=allowance,
            workers=1,
            control_seconds=CONTROL_SECONDS,
        )
        save(root / "limits.json", limits)
        save(root / "stage-1.json", dict(deleted=True, seconds=1))
        command = [sys.executable, "-B", str(Path(__file__).resolve()), case]
        result = supervise(root, command, delays=(0, 0))
        state = read(root / "progress.json")
        issued = (root / "submitted").read_text().splitlines()
        restarts = [r["exit_code"] for r in read(root / "supervision.json")["restarts"]]
        assert read(root / "limits.json") == limits
        assert len(issued) == len(set(issued))
        prefix = ["pair-reference-1", "pair-unchanged-1"]
        if case == "resume":
            assert result == 0 and restarts == [-signal.SIGKILL, os.EX_TEMPFAIL]
            assert issued == [*prefix, "pair-unchanged-2", "slow-reference-1", "next-reference-1"]
            assert state["inventory_empty"] and not state["workers"] and state["finished"] == 3
            assert state["outcomes"] == {"qualified_clean": 1, "timeout": 1, "reference_named_failure": 1}
            assert state["charged_hours"] == round((1 + 3 * 15 + RESERVE + 5 + 905) / 3600, 5)
            assert state["cleanup_buffer_hours"] == round((RESERVE - 900) / 3600, 5)
            proof = root / "attempts/slow/reference-1/deletion.json"
            assert read(proof)["absent"] == "slow-reference-1"
        elif case == "saved-grade":
            assert result == 0 and issued == [*prefix, "slow-reference-1", "next-reference-1"]
            assert state["outcomes"]["missing_report"] == 1 and state["qualified"] == 0
        elif case == "budget":
            assert result == 2 and issued == prefix and state["stop"] == "budget"
            assert state["charged_hours"] == round(allowance / 3600, 5)
        elif case in ("setup-absent", "setup-proxy"):
            assert result == 0 and issued == [*prefix, "slow-reference-1", "next-reference-1"]
            assert restarts == [os.EX_TEMPFAIL] and state["inventory_empty"]
            assert state["outcomes"] == {"qualified_clean": 1, "setup_interrupted": 1, "reference_named_failure": 1}
            assert state["cleanup_buffer_hours"] == round((RESERVE - 81) / 3600, 5)
            assert read(root / "attempts/slow/reference-1/deletion.json")["absent"] == SETUP_ID
        elif case == "proxy-absent":
            assert result == 0 and issued == [*prefix, "slow-reference-1", "next-reference-1"]
            assert restarts == [os.EX_TEMPFAIL] and state["inventory_empty"]
            assert state["outcomes"] == {"qualified_clean": 1, "no_grade": 1, "reference_named_failure": 1}
            assert state["cleanup_buffer_hours"] == round((RESERVE - 900) / 3600, 5)
            assert read(root / "attempts/slow/reference-1/receipt.json")["status"] == "cleanup_uncertain"
        elif case.startswith("output-"):
            pair = [*prefix, "slow-reference-1", "slow-unchanged-1"]
            assert read(root / "attempts/slow/reference-1/receipt.json")["reward"] == 1
            if case == "output-absent":
                assert result == 0 and issued == [*pair, "next-reference-1"]
                assert restarts == [os.EX_TEMPFAIL] and state["inventory_empty"]
                assert state["outcomes"] == {"qualified_clean": 1, "no_grade": 1, "reference_named_failure": 1}
                assert state["cleanup_buffer_hours"] == round((RESERVE - 900) / 3600, 5)
            else:
                assert result != 0 and issued == pair and state["stop"] == "cleanup_uncertain"
                assert restarts == ([os.EX_TEMPFAIL] if case == "output-visible" else [])
        elif case in ("setup-unknown", "setup-proxy-egress", "setup-proxy-ambiguous", "proxy-egress"):
            assert result == 2 and issued == [*prefix, "slow-reference-1"]
            assert state["stop"] == "cleanup_uncertain" and not restarts
        elif case in ("checkout-timeout", "checkout-disconnected", "checkout-terminated"):
            assert result == 0 and issued == [*prefix, "slow-reference-1", "next-reference-1"]
            assert restarts == [os.EX_TEMPFAIL] and state["inventory_empty"]
            assert state["outcomes"] == {"qualified_clean": 1, "unverified_checkout": 1, "reference_named_failure": 1}
            assert state["cleanup_buffer_hours"] == round((RESERVE - 900) / 3600, 5)
        elif case in (
            "checkout-visible",
            "checkout-mismatch",
            "checkout-egress",
            "checkout-terminated-result",
            "checkout-terminated-egress",
        ):
            assert result != 0 and issued == [*prefix, "slow-reference-1"]
            assert state["stop"] == "isolation_error"
            assert restarts == ([os.EX_TEMPFAIL] if case == "checkout-visible" else [])
        elif case in ("unconfirmed", "setup-visible", "proxy-visible"):
            assert result != 0 and issued == [*prefix, "slow-reference-1"]
            assert state["stop"] == "cleanup_uncertain" and restarts == [os.EX_TEMPFAIL]
        elif case == "isolation":
            assert result == 2 and issued == prefix[:1] and state["stop"] == "isolation_error" and not restarts
        print("PASS", case, "restarts", restarts, "dispatch", issued, "stop", state["stop"] or "complete")


async def check_grading_recovery():
    class Inventory:
        def __init__(self):
            self.remaining = {"box-3"}

        async def absent(self, sandbox):
            return sandbox not in self.remaining

    provider = Inventory()
    failed = [
        dict(
            status="provider_error",
            phase="grade",
            exception="ConnectionError",
            cutoff=True,
            sandbox=f"box-{i}",
            finished=i,
        )
        for i in range(5)
    ]
    grade = dict(status="qualified_clean", cutoff=True, closed=True, reward=0, finished=5)
    assert not await grading_recovered(provider, [*failed, grade])
    provider.remaining.clear()
    assert await grading_recovered(provider, [*failed, grade])
    assert not await grading_recovered(provider, [*failed, {**grade, "finished": 3}])
    assert not await grading_recovered(provider, [*failed, {**grade, "closed": False}])
    for mismatch in (dict(cutoff=False), dict(phase="open"), dict(reward=0), dict(sandbox=None)):
        assert not await grading_recovered(provider, [*failed[:-1], {**failed[-1], **mismatch}, grade])
    print("PASS interrupted grading requires a later closed grade and every sandbox absent")


def check_restart_budget():
    with tempfile.TemporaryDirectory(prefix="preflight-restarts-") as tmp:
        root = Path(tmp)
        start = time.time()
        limits = dict(
            sha=DRAW_SHA, created=start, deadline=start + 7200, seconds=18000, workers=1, control_seconds=CONTROL_SECONDS
        )
        save(root / "limits.json", limits)
        command = [sys.executable, "-c", "import os; raise SystemExit(os.EX_TEMPFAIL)"]
        assert supervise(root, command, delays=(0, 0)) == 2
        assert len(read(root / "supervision.json")["restarts"]) == 2
        (root / "pause").touch()
        assert supervise(root, ["must-not-run"]) == 2
        print("PASS bounded restarts and pause")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        if not ROOT.name.startswith("preflight-restart-"):
            raise ValueError("Expected an isolated rehearsal directory")
        raise SystemExit(control(1, 0, LocalProvider(sys.argv[1])))
    asyncio.run(check_grading_recovery())
    check_restart_budget()
    for scenario in ("resume", "saved-grade", "budget", "unconfirmed", "isolation"):
        rehearse(scenario)
    for scenario in (
        "setup-absent",
        "setup-visible",
        "setup-unknown",
        "setup-proxy",
        "setup-proxy-egress",
        "setup-proxy-ambiguous",
    ):
        rehearse(scenario)
    for scenario in ("proxy-absent", "proxy-visible", "proxy-egress"):
        rehearse(scenario)
    for scenario in ("output-absent", "output-visible", "output-egress"):
        rehearse(scenario)
    for scenario in (
        "checkout-timeout",
        "checkout-visible",
        "checkout-mismatch",
        "checkout-disconnected",
        "checkout-egress",
        "checkout-terminated",
        "checkout-terminated-result",
        "checkout-terminated-egress",
    ):
        rehearse(scenario)
