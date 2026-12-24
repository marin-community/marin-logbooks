# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Crash-resumable reservations for the 213-PR preflight. Count each attempt once."""

import hashlib
import re
import time
from collections import Counter, defaultdict

from common import CONCURRENCY, CONTROL_SECONDS, RESERVE, read, save
from decision import NEXT, QUALIFIED
from queue_plan import CHECKOUT_RECEIPT_SHA, check_probes

MAX_RETRIES = 2
FATAL = {"isolation_error", "cleanup_uncertain", "controller_error"}
RETRY = {"provider_error", "interrupted", "disconnected"}
PROXY_MARKERS = (["502"], ["503"], ["504"])
SETUP_COMMAND_FAILURE = re.compile(
    r"Daytona cannot reach sandbox ([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}): Failed to execute command: (.*)"
)
MISSING_IP = re.compile(
    r"bad request: failed to resolve container IP after \d+ attempts: no IP address found\. Is the Sandbox started\?"
)
TOOL_ERROR = re.compile(
    r"(?:^|\s)(go|cargo|node|npm|mvn|java|sbt|mix|julia|php|Rscript|R|swift|dart|opam|nvim|lein)"
    r": (?:command )?not found",
    re.M,
)


def milliseconds(seconds):
    # Receipts record millisecond precision. Sum integers so replay order cannot change the debit.
    return round(seconds * 1000)


def hours_for_display(total_ms):
    return round(total_ms / 3_600_000, 5)


def cleanup_sandbox(rec):
    """Return the sandbox to verify before setting aside an ungraded attempt."""
    if "reward" in rec:
        return None
    if rec["status"] == "isolation_error" and rec.get("phase") == "checkout" and rec.get("cutoff") is True:
        if (
            rec.get("exception") == "ValueError"
            and rec.get("checkout_reason") == "timed_out"
            and "checkout_exit" in rec
            and rec["checkout_exit"] is None
        ):
            return rec.get("sandbox")
        # A sandbox can terminate before Shellbox returns the Git result. Never
        # interpret a partial result, mismatch or egress warning as a lost probe.
        if not {"checkout_exit", "checkout_reason", "head", "ancestry_size"}.isdisjoint(rec):
            return None
        if (rec.get("exception"), rec.get("markers")) in (
            ("ConnectionError", []),
            ("MachineTerminated", ["timeout"]),
        ):
            return rec.get("sandbox")
    if rec["status"] != "cleanup_uncertain":
        return None
    if rec.get("phase") == "grade" and rec.get("exception") == "TimeoutError":
        return rec.get("sandbox")
    # A proxy failure or lost command output leaves the reward unknown.
    # Only a verified offline checkout with one recognized marker can resume.
    if (
        rec.get("phase") == "grade"
        and rec.get("cutoff") is True
        and rec.get("checkout_exit") == 0
        and rec.get("head")
        and rec.get("ancestry_size", 0) > 0
    ):
        if rec.get("exception") == "ConnectionError" and rec.get("markers") in PROXY_MARKERS:
            return rec.get("sandbox")
        if (
            rec.get("exception") == "DaytonaOutputUnavailable"
            and rec.get("markers") == ["timeout"]
            and rec.get("checkout_reason") == "exited"
        ):
            return rec.get("sandbox")
    if (
        rec.get("phase") == "open"
        and rec.get("exception") == "ConnectionError"
        and rec.get("cutoff") is False
        and "sandbox" not in rec
    ):
        # Before opened.json the provider error is the only source of the sandbox ID.
        match = SETUP_COMMAND_FAILURE.fullmatch(rec.get("detail", ""))
        if not match:
            return None
        sandbox, detail = match.groups()
        markers = rec.get("markers", [])
        if "egress" in markers or "network is blocked" in markers:
            return None
        if MISSING_IP.fullmatch(detail):
            return sandbox
        # A proxy can return an empty body. The marker scan also sees the UUID itself.
        if not detail and markers in PROXY_MARKERS and markers[0] not in sandbox:
            return sandbox
    return None


def effective_receipt(path):
    rec = read(path)
    quarantine = path.with_name("quarantine.json")
    if rec["status"] == "isolation_error" and quarantine.exists():
        # Only replay can acknowledge a particular ungraded failure. New failures always stop dispatch.
        proof = read(quarantine)
        assert "reward" not in rec
        assert proof["receipt_sha"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert proof["at"] > rec["finished"]
        if rec["phase"] == "checkout":
            assert proof["receipt_sha"] == CHECKOUT_RECEIPT_SHA and rec["cutoff"]
            assert proof["inventory_empty"] and proof["absent"] == rec["sandbox"]
            return {**rec, "status": "unverified_checkout"}
        assert rec["phase"] == "open" and not rec["cutoff"]
        check_probes(proof)
        return {**rec, "status": "quarantined_isolation_error"}
    proof = path.with_name("deletion.json")
    sandbox = cleanup_sandbox(rec)
    if sandbox and proof.exists():
        check = read(proof)
        assert check["absent"] == sandbox and check["at"] >= rec["finished"]
        if rec["phase"] == "grade":
            status = "timeout" if rec["exception"] == "TimeoutError" else "no_grade"
        else:
            status = {"open": "setup_interrupted", "checkout": "unverified_checkout"}[rec["phase"]]
        return {**rec, "status": status, "cleanup_buffer": max(0, RESERVE - rec["seconds"])}
    return rec


class Schedule:
    def __init__(self, root, rows, bounds, stage_charge):
        self.root = root
        self.rows = rows
        self.bounds = bounds
        self.charged_ms = milliseconds(stage_charge)
        self.cleanup_buffer_ms = 0
        self.history = defaultdict(list)
        self.active = {}
        self.done = {}
        self.held = {}
        self.stop = ""
        self.results = []
        self.issued = 0
        self.delayed = 0
        self.problems = defaultdict(set)
        self.recipes = {}
        self.successful = set()
        self.path = root / "attempts"
        self.path.mkdir(exist_ok=True)

    def recover(self):
        # Call only after confirming the provider has no live sandboxes for this run.
        # Filesystem timestamps can tie. The attempt path puts the reference before its unchanged control.
        starts = ((read(path), path.parent) for path in self.path.glob("*/*/start.json"))
        for rec, out in sorted(starts, key=lambda item: (item[0]["start"], item[1])):
            if rec["control_seconds"] != CONTROL_SECONDS:
                raise ValueError("Different control deadline")
            if not (out / "receipt.json").exists():
                if (out / "evidence.json").exists():
                    rec = read(out / "evidence.json")
                elif (out / "grade.json").exists():
                    rec = read(out / "grade.json")
                    rec["status"] = "missing_report"
                else:
                    rec["status"] = "interrupted"
                rec.update(seconds=RESERVE, finished=time.time(), reconciled=True)
                save(out / "receipt.json", rec)
            self.record(out, effective_receipt(out / "receipt.json"))

    def recipe(self, key):
        if key not in self.recipes:
            row = self.rows[key]
            conf = read(self.root / "rows" / (key + ".json"))["install_config"]
            digest = hashlib.sha256(str(conf["install"]).encode()).hexdigest()
            self.recipes[key] = (row["image"], row["recipe"], row["parser"], digest)
        return self.recipes[key]

    def observe(self, out, rec):
        key = rec["key"]
        row = self.rows[key]
        status = rec["status"]
        if rec["control"] != "reference" or not row.get("recipe"):
            return
        if status in NEXT:
            self.successful.add(self.recipe(key))
        if status in ("invalid_report", "missing_report"):
            self.problems[self.recipe(key), status].add(row["repo"])
        path = out / "test_output.log"
        if status == "setup_failed":
            error = rec.get("detail", "")
        elif status == "no_test_evidence" and path.is_file():
            error = path.read_text(errors="replace")
        else:
            return
        for tool in TOOL_ERROR.findall(error):
            if tool not in rec.get("tools", []):
                self.problems[self.recipe(key), "missing_" + tool].add(row["repo"])

    def record(self, out, rec):
        key, kind = rec["key"], rec["control"]
        row = self.rows[key]
        assert row["spec_sha"] == rec["spec_sha"]
        if (key, kind) in self.active:
            assert self.active.pop((key, kind)) == out
        history = self.history[key, kind]
        assert rec["number"] == len(history) + 1 and key not in self.done
        history.append((out, rec))
        self.results.append(rec)
        self.charged_ms += milliseconds(rec["seconds"] + 5)
        self.cleanup_buffer_ms += milliseconds(rec.get("cleanup_buffer", 0))
        self.observe(out, rec)
        status = rec["status"]
        if status in FATAL or rec["seconds"] > RESERVE:
            self.stop = status
        if status in RETRY and len(history) <= MAX_RETRIES and "reward" not in rec:
            self.delayed = max(self.delayed, rec["finished"] + 20 * len(history))
            return
        if kind == "reference" and status in NEXT:
            return
        self.done[key] = status

    def protect(self):
        # A later success for this exact recipe can clear a provisional hold.
        self.held.clear()
        recent = self.results[-10:]
        if (
            len(
                {
                    self.rows[r["key"]]["group"]
                    for r in recent
                    if r["status"] in ("missing_report", "invalid_report", "no_grade", "error")
                }
            )
            >= 3
        ):
            self.stop = "check grading evidence across runtimes"
        if sum(r["status"] == "provider_error" for r in recent) >= 5:
            self.stop = "provider failures"
        broken = defaultdict(set)
        blocked = {
            recipe: problem
            for (recipe, problem), repos in self.problems.items()
            if len(repos) >= 2 and recipe not in self.successful
        }
        for rec in self.results:
            item = self.rows[rec["key"]]
            if rec["status"] == "image_unavailable":
                broken[item["image"]].add(item["repo"])
        for key, row in self.rows.items():
            if key in self.done or self.history.get((key, "reference")) or (key, "reference") in self.active:
                continue
            if len(broken.get(row["image"], ())) >= 2:
                self.held[key] = "image_unavailable"
            elif blocked and self.recipe(key) in blocked:
                reason = blocked[self.recipe(key)]
                if reason.startswith("missing_") and reason != "missing_report":
                    conf = read(self.root / "rows" / (key + ".json"))["install_config"]
                    tool = reason.removeprefix("missing_")
                    if not re.search(r"\b" + tool + r"\b", str(conf["test_cmd"]) + " " + str(conf["install"])):
                        continue
                self.held[key] = reason

    def pending(self, now):
        for key in self.rows:
            if key in self.done or key in self.held:
                continue
            history = self.history.get((key, "reference"))
            ref = None
            if history and history[-1][1]["status"] in NEXT:
                ref = history[-1][0]
            kind = "unchanged" if ref else "reference"
            if (key, kind) in self.active:
                continue
            past = self.history.get((key, kind), ())
            if past and now < past[-1][1]["finished"] + 20 * len(past):
                continue
            yield key, kind, ref

    def reserve(self, job, now):
        if self.stop:
            return None
        if len(self.active) >= min(self.bounds["workers"], CONCURRENCY):
            return None
        if now + RESERVE + 5 > self.bounds["deadline"]:
            self.stop = "time limit"
            return None
        reserved_ms = (len(self.active) + 1) * milliseconds(RESERVE + 5)
        if self.charged_ms + self.cleanup_buffer_ms + reserved_ms > milliseconds(self.bounds["seconds"]):
            if not self.active:
                self.stop = "budget"
            return None
        key, kind, ref = job
        assert key not in self.done and key not in self.held and (key, kind) not in self.active
        row = self.rows[key]
        n = len(self.history.get((key, kind), ())) + 1
        assert n <= MAX_RETRIES + 1
        out = self.path / row["order_key"][:16] / (kind + "-" + str(n))
        out.mkdir(parents=True, exist_ok=False)
        rec = dict(
            key=key,
            spec_sha=row["spec_sha"],
            number=n,
            control=kind,
            start=now,
            closed=False,
            cutoff=False,
            control_seconds=CONTROL_SECONDS,
        )
        save(out / "start.json", rec)
        self.active[key, kind] = out
        self.issued += 1
        return row, kind, out, ref, rec

    def status(self):
        return dict(
            at=time.time(),
            charged_hours=hours_for_display(self.charged_ms),
            cleanup_buffer_hours=hours_for_display(self.cleanup_buffer_ms),
            reserved_hours=len(self.active) * (RESERVE + 5) / 3600,
            attempts=len(self.results),
            workers=len(self.active),
            finished=len(self.done),
            held=len(self.held),
            qualified=sum(x in QUALIFIED for x in self.done.values()),
            outcomes=Counter(self.done.values()),
            busy=[k for k, c in self.active],
            stop=self.stop,
        )
