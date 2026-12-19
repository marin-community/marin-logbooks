# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One isolated native control, using the pilot's common grading path."""

import asyncio
import hashlib
import json
import re
import time

from common import LABEL, ROOT, save
from daytona import DaytonaNotFoundError, ListSandboxesQuery
from decision import classify
from rigging.secrets import require_secret
from shellbox.backends.daytona.connection import Account, DaytonaConnection
from shellbox.backends.daytona.machine import DaytonaImageBuild, DaytonaMachineFactory
from shellbox.backends.daytona.usage import SandboxProfile, account_usage, usage_report
from shellbox.backends.daytona.usage_cli import ACCOUNT_LIMITS
from shellbox.context import ShellboxContext
from shellbox.machine import Command, MachineCapability
from taskcompendium.models import TaskSpec, grades_in_agent_machine
from taskcompendium.pipeline.controls import _grade_with_task_machine, _open_task_machine, _run_oracle_on_machine
from taskcompendium.pipeline.models import OracleCommand

GIT_CHECK = """set -eo pipefail
cd /testbed
test -w /testbed
test -z "$(git remote)"
export LC_ALL=C
tmp=$(mktemp -d /tmp/check-ancestry.XXXXXXXX)
trap 'rm -f "$tmp"/all "$tmp"/base; rmdir "$tmp"' EXIT
git --no-replace-objects rev-list --all | sort -u > "$tmp"/all
git --no-replace-objects rev-list HEAD | sort -u > "$tmp"/base
cmp "$tmp"/base "$tmp"/all
git rev-parse HEAD
wc -l < "$tmp"/base
"""
TOOL_CHECK = """setpriv --reuid=10002 --regid=10002 --clear-groups env HOME=/home/taskcompendium-grade bash -lc '
for tool in go cargo npm node pytest mvn java sbt mix julia php phpunit R Rscript swift dart nvim opam make; do
  if command -v "$tool" >/dev/null; then echo "$tool"; fi
done'"""
CATALOG_SHA = "19c0cc424e0e39aebbf97686f50a857e776b9a1b808a0089797cb5e306f3e97d"


def connection():
    return DaytonaConnection(require_secret("DAYTONA_DATA_API_KEY"))


async def capacity():
    result = usage_report(await account_usage(connection(), ACCOUNT_LIMITS[Account.DATA]), SandboxProfile(1, 4, 10))
    return result["regions"]["us"]["max_concurrency"]["limit"]


async def live(label=LABEL):
    async with connection().client_factory()() as client:
        query = ListSandboxesQuery(labels={"marin-task": label})
        return [
            s.id async for s in client.list(query, request_timeout=30) if (s.labels or {}).get("marin-task") == label
        ]


async def absent(sandbox):
    async with connection().client_factory()() as client:
        try:
            await client.get(sandbox)
        except DaytonaNotFoundError:
            return True
    return False


def catalog():
    data = (ROOT / "converted.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == CATALOG_SHA
    rows = {r["key"]: r for r in json.loads(data)}
    assert len(rows) == 207
    return rows


def checked_task(row):
    encoded = (ROOT / "converted" / (row["key"] + ".json")).read_bytes()
    return decode_task(row, encoded)


def decode_task(row, encoded):
    assert hashlib.sha256(encoded).hexdigest() == row["spec_sha"]
    task = TaskSpec.model_validate_json(encoded)
    env = task.environment_requirements
    assert task.id == row["task_id"] and env.offline_after_setup and env.network == "allow"
    assert env.environment_variables == {"HOME": "/home/taskcompendium-agent"}
    assert env.cpus == 1 and env.memory_mb == 4096 and env.storage_mb == 10240
    assert grades_in_agent_machine(task.grader)
    return task


async def cmd(machine, script, user=None, limit=16384):
    return await machine.run(Command(("bash", "-c", script), user=user, timeout=35, output_limit_bytes=limit, cwd="/"))


async def logs(machine, out, rec):
    for name in ("report.json", "test_results.json", "test_output.log"):
        reader = "tail -c 32768" if name.endswith(".log") else "cat"
        response = await cmd(
            machine, "test -f /logs/verifier/" + name + " && " + reader + " /logs/verifier/" + name, limit=4194304
        )
        if response.stdout_truncated:
            rec["truncated"] = True
        elif response.exit_code == 0:
            (out / name).write_bytes(response.stdout)
        del response


def diagnose(error, phase):
    chain = []
    exc = error
    cleanup = False
    for _ in range(8):
        if exc is None:
            break
        chain.append(type(exc).__name__ + " " + str(exc))
        cleanup |= any("cleanup" in n.lower() for n in getattr(exc, "__notes__", []))
        exc = exc.__cause__ or exc.__context__
    text = " ".join(chain).lower()
    flags = [
        t
        for t in (
            "unauthorized",
            "insufficient_scope",
            "forbidden",
            "network is blocked",
            "egress",
            "quota",
            "too many requests",
            "rate limit",
            "429",
            "503",
            "502",
            "504",
            "not found",
            "command not found",
            "timeout",
            "timed out",
            "connection reset",
            "connection refused",
            "failed to pull",
            "no such",
            "image",
            "setup exited",
            "invalid",
            "registry",
            "not allowed",
            "startup",
        )
        if t in text
    ]
    if cleanup or phase == "close":
        status = "cleanup_uncertain"
    elif phase == "checkout" or "egress" in flags or "network is blocked" in flags:
        status = "isolation_error"
    elif phase == "open" and "setup timed out" in text:
        status = "timeout"
    elif phase == "open" and "setup exited" in text:
        status = "setup_failed"
    elif phase == "solution" and type(error).__name__ == "OracleFailed":
        status = "patch_failed"
    elif phase == "log" and isinstance(error, (json.JSONDecodeError, UnicodeError)):
        status = "invalid_report"
    elif isinstance(error, TimeoutError):
        status = "timeout"
    elif phase == "open" and any(
        t in flags for t in ("insufficient_scope", "registry", "failed to pull", "not allowed")
    ):
        status = "image_unavailable"
    elif any(
        t in flags
        for t in (
            "quota",
            "too many requests",
            "rate limit",
            "429",
            "503",
            "502",
            "504",
            "connection reset",
            "timeout",
            "timed out",
        )
    ) or isinstance(error, ConnectionError):
        status = "provider_error"
    else:
        status = "error"
    return dict(phase=phase, exception=type(error).__name__, markers=flags, status=status)


async def execute(row, control, out, ref, rec, *, label=LABEL, tool_check=TOOL_CHECK, load_task=checked_task):
    clock = asyncio.get_running_loop().time
    started = clock()
    task = load_task(row)
    factory = DaytonaMachineFactory(
        connection().client_factory(),
        ttl_minutes=30,
        auto_stop_interval=30,
        create_timeout=600,
        labels={"marin-task": label, "preflight-id": out.parent.name},
        image_build=DaytonaImageBuild.DECLARATIVE,
    )
    phase = "open"
    try:
        async with asyncio.timeout_at(started + rec["control_seconds"]), ShellboxContext([factory]) as machines:
            stage = (
                task.resources.all + task.resources.worker + (task.resources.oracle if control == "reference" else ())
            )
            async with _open_task_machine(task, machines, 4096, resources=stage) as tm:
                phase = "checkout"
                machine = tm.machine
                assert tm.request.offline_after_setup and MachineCapability.NETWORK_CUTOFF in tm.request.capabilities
                rec.update(sandbox=machine.sandbox.id, cutoff=True, setup_elapsed=round(clock() - started, 3))
                save(out / "opened.json", rec)
                probe = await cmd(machine, GIT_CHECK, tm.environment.execution_user)
                rec.update(checkout_exit=probe.exit_code, checkout_reason=probe.reason.value)
                lines = probe.stdout.decode(errors="replace").splitlines()
                if probe.exit_code != 0 or len(lines) != 2 or lines[0] != row["base"] or int(lines[1]) < 1:
                    raise ValueError("base or ancestry mismatch")
                rec.update(ancestry_size=int(lines[1]), head=lines[0])
                phase = "tools"
                if control == "reference":
                    tools = await cmd(machine, tool_check)
                    rec["tools"] = tools.stdout.decode(errors="replace").splitlines() if tools.exit_code == 0 else []
                phase = "solution"
                attempt = None
                if control == "reference":
                    attempt = await _run_oracle_on_machine(task, OracleCommand("bash /solution/solve.sh"), tm)
                phase = "grade"
                grade = await _grade_with_task_machine(task, attempt, machines, 4096, None, machine)
                rec.update(reward=grade.reward, outcome=grade.status.value)
                save(out / "grade.json", rec)
                phase = "log"
                await logs(machine, out, rec)
                rec["status"] = classify(out, rec, ref)
                save(out / "evidence.json", rec)
                phase = "close"
            rec["closed"] = True
    except Exception as e:
        rec.update(diagnose(e, phase))
        if phase == "open":
            # Save a short diagnostic with URLs and credential-like identifiers elided.
            message = str(e).replace(require_secret("DAYTONA_DATA_API_KEY"), "[redacted]")
            rec["detail"] = re.sub(r"https?://\S+|[a-zA-Z0-9_=/-]{45,}", "<redacted>", message)[-450:]
    rec.update(seconds=round(clock() - started, 3), finished=time.time())
    save(out / "receipt.json", rec)
    return rec
