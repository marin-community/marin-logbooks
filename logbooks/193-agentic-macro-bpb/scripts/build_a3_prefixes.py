# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and live-verify Part 3 (A3) turn-budgeted real-harness gold-prefix tasks (#193 Round 2).

Downloads pinned `ot-tblite` and `terminal-bench-2.0` Harbor packages, splits each task's oracle
`solution/solve.sh` into top-level executable shell blocks (respecting heredocs, loops, and
continuations), and live-verifies each candidate in a real Daytona container:
  - after k=50% prefix: real verifier reward < 0.99 (not yet solved)
  - after k=75% prefix: real verifier reward < 0.99 (not yet solved)
  - after k=100% full oracle: real verifier reward >= 0.99 (oracle passes)

Writes verified task specs (prefix scripts + metadata) to S3 for real-harness Terminus-2 scoring.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
from typing import Any

from huggingface_hub import snapshot_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from shellbox.deployment import ShellboxConfig
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import Backend, Command
from shellbox.requirements import MachineRuntimeSpec, machine_spec
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, lower_package
from taskcompendium.models import AgentMachine, ScriptGrader, Source
from taskcompendium.runtime.environment import setup_commands
from taskcompendium.runtime.grading import _script_reward

from experiments.evaluation.benchmarks.agentic import OT_TBLITE, TERMINAL_BENCH_2
from experiments.evaluation.benchmarks.harbor import edit_package, image_lock

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("amb193.build_a3_prefixes")

SEED = 20261231
HEREDOC_RE = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")


def split_shell_blocks(script_text: str) -> tuple[list[str], list[str]]:
    """Split a bash script into (header_lines, executable_blocks) without breaking heredocs/loops."""
    lines = script_text.splitlines()
    header: list[str] = []
    blocks: list[str] = []
    cur: list[str] = []
    heredoc_end: str | None = None
    depth = 0
    in_header = True

    for raw in lines:
        s = raw.strip()
        if heredoc_end is not None:
            cur.append(raw)
            if s == heredoc_end:
                heredoc_end = None
                if depth == 0 and not raw.rstrip().endswith("\\"):
                    blocks.append("\n".join(cur))
                    cur = []
            continue

        if in_header:
            if not s or s.startswith("#") or re.match(r"^set\s+-[a-zA-Z]+", s):
                header.append(raw)
                continue
            in_header = False

        if not s or s.startswith("#"):
            if cur:
                cur.append(raw)
            continue

        cur.append(raw)
        # Track heredoc start
        hm = HEREDOC_RE.search(raw)
        if hm:
            heredoc_end = hm.group(1)

        # Track compound command depth conservatively
        tokens = re.findall(r"\b(?:if|fi|for|while|until|case|esac|do|done)\b|[{}]", raw)
        for tok in tokens:
            if tok in ("if", "case", "do", "{"):
                depth += 1
            elif tok in ("fi", "esac", "done", "}"):
                depth = max(0, depth - 1)

        if heredoc_end is None and depth == 0 and not raw.rstrip().endswith("\\"):
            blocks.append("\n".join(cur))
            cur = []

    if cur:
        blocks.append("\n".join(cur))
    return header, [b for b in blocks if b.strip()]


def build_prefix_scripts(script_text: str) -> dict[str, Any] | None:
    """Return k50, k75, and delta scripts for a multi-block oracle script, or None if <4 blocks."""
    header, blocks = split_shell_blocks(script_text)
    n = len(blocks)
    if n < 4:
        return None
    n50 = max(1, round(0.50 * n))
    n75 = min(n - 1, max(n50 + 1, round(0.75 * n)))
    if not (1 <= n50 < n75 < n):
        return None
    hdr = "\n".join(header) if header else "#!/usr/bin/env bash\nset -e"
    if not hdr.startswith("#!"):
        hdr = "#!/usr/bin/env bash\n" + hdr

    def join_blocks(bs: list[str]) -> str:
        return hdr + "\n\n" + "\n\n".join(bs) + "\n"

    return {
        "n_blocks": n,
        "n_k50": n50,
        "n_k75": n75,
        "k50_script": join_blocks(blocks[:n50]),
        "k75_script": join_blocks(blocks[:n75]),
        "delta_50_to_75": join_blocks(blocks[n50:n75]),
        "delta_75_to_100": join_blocks(blocks[n75:]),
        "k50_display": "\n\n".join(blocks[:n50]),
        "k75_display": "\n\n".join(blocks[:n75]),
    }


def _parse_reward(stdout: bytes | str) -> float:
    s = (stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else stdout).strip()
    if not s:
        return 0.0
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return float(obj.get("reward", 0.0))
        return float(obj)
    except Exception:
        try:
            return float(s.splitlines()[-1].strip())
        except Exception:
            return 0.0


async def verify_candidate_in_daytona(
    machines: Any,
    dataset_name: str,
    task_dir: Path,
    image_digests: dict[str, str],
    edits: tuple[Any, ...],
    pref: dict[str, Any],
) -> dict[str, Any] | None:
    """Live-verify k50 -> reward<0.99, k75 -> reward<0.99, k100 -> reward>=0.99 in one Daytona container."""
    task_name = task_dir.name
    with TemporaryDirectory(prefix=f"a3-v-{task_name[:24]}-") as tmp:
        work = Path(tmp) / task_name
        # Copy package tree
        import shutil
        shutil.copytree(task_dir, work)
        if edits:
            edit_package(work, edits)
        try:
            lowered = lower_package(
                work,
                task_id=f"{dataset_name}:{task_name}",
                source=Source(dataset=dataset_name, revision="pinned", row=task_name, importer_revision="amb193-r2"),
                rule=PackageTests(),
                image_digests=image_digests,
                job=JobSettings(),
            )
        except Exception as exc:
            logger.info("SKIP %s/%s (lower failed: %s)", dataset_name, task_name, str(exc)[:100])
            return None

    task = lowered.task
    if not isinstance(task.grader, ScriptGrader) or not isinstance(task.grader.placement, AgentMachine):
        logger.info("SKIP %s/%s (non-shared verifier)", dataset_name, task_name)
        return None
    if task.environment_requirements.services:
        logger.info("SKIP %s/%s (compose sidecars)", dataset_name, task_name)
        return None

    runtime = MachineRuntimeSpec(
        network=task.environment_requirements.network,
        cpus=task.environment_requirements.cpus or 2,
        memory_mb=task.environment_requirements.memory_mb or 4096,
        storage_mb=task.environment_requirements.storage_mb or 10240,
        gpus=0,
        startup_timeout=240,
        cleanup_timeout=60,
    )
    spec = machine_spec(task.environment_requirements, runtime, resources=task.resources.worker)

    async def run_verifier(machine: Any) -> float:
        await machine.run(Command(("bash", "-lc", "rm -rf /logs/verifier && mkdir -p /logs/verifier"), timeout=30))
        gr = await _script_reward(machine, task.grader, timeout=180.0, env={})
        if gr.reward is None:
            return 0.0
        return float(gr.reward)

    try:
        async with machines.allocate_machine(spec) as machine:
            # Upload worker + verifier resources (verifier resources live under /tests per ScriptGrader contract)
            for r in (*task.resources.all, *task.resources.worker):
                await machine.upload_resource(r)
            for r in task.resources.verifier:
                vpath = r.path if r.path.startswith("tests/") else f"tests/{r.path}"
                await machine.upload_resource(r.model_copy(update={"path": vpath}))
            for cmd in setup_commands(task.environment_requirements, spec, timeout=180):
                res = await machine.run(cmd)
                if res.exit_code != 0:
                    logger.info("SKIP %s/%s (setup failed exit=%s)", dataset_name, task_name, res.exit_code)
                    return None

            # Stage 1: k=50%
            await machine.upload_resource(
                TaskResource(
                    path="tmp/_p50.sh",
                    source=InlineFile(content_base64=base64.b64encode(pref["k50_script"].encode("utf-8")).decode("ascii")),
                    mode="0755",
                )
            )
            r50 = await machine.run(Command(("bash", "/tmp/_p50.sh"), cwd=task.environment_requirements.working_directory, timeout=180))
            if r50.exit_code != 0:
                logger.info("SKIP %s/%s (k50 exit=%s)", dataset_name, task_name, r50.exit_code)
                return None
            rew50 = await run_verifier(machine)
            if rew50 >= 0.99:
                logger.info("SKIP %s/%s (already solved at k50: %.2f)", dataset_name, task_name, rew50)
                return None

            # Stage 2: delta 50->75%
            await machine.upload_resource(
                TaskResource(
                    path="tmp/_p75.sh",
                    source=InlineFile(content_base64=base64.b64encode(pref["delta_50_to_75"].encode("utf-8")).decode("ascii")),
                    mode="0755",
                )
            )
            r75 = await machine.run(Command(("bash", "/tmp/_p75.sh"), cwd=task.environment_requirements.working_directory, timeout=180))
            if r75.exit_code != 0:
                logger.info("SKIP %s/%s (k75 exit=%s)", dataset_name, task_name, r75.exit_code)
                return None
            rew75 = await run_verifier(machine)
            if rew75 >= 0.99:
                logger.info("SKIP %s/%s (already solved at k75: %.2f)", dataset_name, task_name, rew75)
                return None

            # Stage 3: delta 75->100%
            await machine.upload_resource(
                TaskResource(
                    path="tmp/_p100.sh",
                    source=InlineFile(content_base64=base64.b64encode(pref["delta_75_to_100"].encode("utf-8")).decode("ascii")),
                    mode="0755",
                )
            )
            r100 = await machine.run(Command(("bash", "/tmp/_p100.sh"), cwd=task.environment_requirements.working_directory, timeout=180))
            rew100 = await run_verifier(machine)
            if rew100 < 0.99:
                logger.info("SKIP %s/%s (k100 did not pass: %.2f, exit=%s)", dataset_name, task_name, rew100, r100.exit_code)
                return None

            logger.info(
                "VERIFIED %s/%s | blocks=%d (k50=%d, k75=%d) | rewards=(%.2f, %.2f, %.2f)",
                dataset_name,
                task_name,
                pref["n_blocks"],
                pref["n_k50"],
                pref["n_k75"],
                rew50,
                rew75,
                rew100,
            )
            return {
                "task_id": f"{dataset_name}:{task_name}",
                "dataset": dataset_name,
                "task_name": task_name,
                "n_blocks": pref["n_blocks"],
                "n_k50": pref["n_k50"],
                "n_k75": pref["n_k75"],
                "k50_script": pref["k50_script"],
                "k75_script": pref["k75_script"],
                "k50_display": pref["k50_display"],
                "k75_display": pref["k75_display"],
                "verified_rewards": {"k50": rew50, "k75": rew75, "k100": rew100},
            }
    except Exception as exc:
        logger.info("SKIP %s/%s (daytona err: %s)", dataset_name, task_name, str(exc)[:140])
        return None


async def async_main(args: argparse.Namespace) -> None:
    configure_coreweave_s3()
    rng = random.Random(SEED)

    datasets = [
        ("ot-tblite", OT_TBLITE.source.repo, OT_TBLITE.source.revision, image_lock(OT_TBLITE.image_lock_name), OT_TBLITE.edits),
        ("terminal-bench-2.0", TERMINAL_BENCH_2.source.repo, TERMINAL_BENCH_2.source.revision, image_lock(TERMINAL_BENCH_2.image_lock_name), TERMINAL_BENCH_2.edits),
    ]

    candidates: list[tuple[str, Path, dict[str, str], tuple[Any, ...], dict[str, Any]]] = []
    tmp_dirs: list[TemporaryDirectory] = []

    for dname, repo, rev, lock, edits in datasets:
        td = TemporaryDirectory(prefix=f"hf-{dname}-")
        tmp_dirs.append(td)
        root = Path(snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=td.name))
        task_dirs = sorted(p.parent for p in root.rglob("task.toml"))
        rng.shuffle(task_dirs)
        found = 0
        for tdir in task_dirs:
            sol = tdir / "solution" / "solve.sh"
            if not sol.is_file():
                sol = tdir / "solution" / "solution.sh"
            if not sol.is_file():
                continue
            pref = build_prefix_scripts(sol.read_text(errors="replace"))
            if pref is None:
                continue
            candidates.append((dname, tdir, lock, edits, pref))
            found += 1
            if found >= args.max_candidates_per_dataset:
                break
        logger.info("Dataset %s: %d multi-block oracle candidates found (out of %d tasks)", dname, found, len(task_dirs))

    deployment = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={Backend.DAYTONA: {"api_key_env": "DAYTONA_EVAL_API_KEY", "image_build": "declarative"}},
    )
    verified: list[dict[str, Any]] = []
    sem = asyncio.Semaphore(args.concurrency)

    async with deployment.context(cleanup_timeout=60) as machines:
        async def run_one(c: tuple[str, Path, dict[str, str], tuple[Any, ...], dict[str, Any]]) -> dict[str, Any] | None:
            async with sem:
                return await verify_candidate_in_daytona(machines, *c)

        results = await asyncio.gather(*(run_one(c) for c in candidates))
        by_ds: dict[str, list[dict[str, Any]]] = {"ot-tblite": [], "terminal-bench-2.0": []}
        for r in results:
            if r is not None:
                by_ds[r["dataset"]].append(r)

        per_ds = args.target_tasks // 2
        for ds in ("ot-tblite", "terminal-bench-2.0"):
            verified.extend(by_ds[ds][:per_ds])
        # Top up from either dataset if one had fewer than per_ds
        if len(verified) < args.target_tasks:
            used = {v["task_id"] for v in verified}
            for ds in ("ot-tblite", "terminal-bench-2.0"):
                for r in by_ds[ds]:
                    if r["task_id"] not in used and len(verified) < args.target_tasks:
                        verified.append(r)
                        used.add(r["task_id"])

    for td in tmp_dirs:
        td.cleanup()

    payload = {
        "seed": SEED,
        "n_verified": len(verified),
        "by_dataset": {
            ds: sum(1 for v in verified if v["dataset"] == ds)
            for ds in ("ot-tblite", "terminal-bench-2.0")
        },
        "tasks": verified,
    }
    for root in args.out_roots:
        StoragePath(prefix_join(root, "a3_verified_tasks.json")).write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("Saved %d verified A3 gold-prefix tasks to %s", len(verified), args.out_roots)
    print(
        "A3_BUILD_SUMMARY:",
        json.dumps({"n_verified": len(verified), "by_dataset": payload["by_dataset"], "task_ids": [v["task_id"] for v in verified]}),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & live-verify Part 3 A3 gold-prefix tasks (#193 Round 2).")
    parser.add_argument("--out-roots", nargs="+", required=True)
    parser.add_argument("--target-tasks", type=int, default=20)
    parser.add_argument("--max-candidates-per-dataset", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
