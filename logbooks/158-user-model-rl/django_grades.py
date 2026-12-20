# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the regression modules for six SWE-bench Verified Django issues locally."""

import argparse
import asyncio
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_grades import IMAGE, Grade

# Avoid unrelated strip_tags parser differences on Python 3.12 and migration tests that write to the checkout.
SUITES = {
    "django__django-14089": ["utils_tests.test_datastructures"],
    "django__django-14539": [
        "utils_tests.test_html.TestUtilsHtml.test_urlize",
        "utils_tests.test_html.TestUtilsHtml.test_urlize_unchanged_inputs",
    ],
    "django__django-14559": ["queries.test_bulk_update"],
    "django__django-15103": [
        "template_tests.filter_tests.test_json_script",
        "utils_tests.test_html.TestUtilsHtml.test_json_script",
        "utils_tests.test_html.TestUtilsHtml.test_json_script_without_id",
    ],
    "django__django-16116": ["migrations.test_commands.MakeMigrationsTests.test_makemigrations_check"],
    "django__django-16877": ["template_tests.filter_tests.test_escapeseq"],
}


async def check(tree: Path, changes: dict[str, str]) -> Grade:
    """Overlay source edits read-only. Run only trusted, preselected test names in a fresh container."""
    with TemporaryDirectory() as directory:
        mounts = []
        for i, (name, content) in enumerate(changes.items()):
            source = Path(directory) / str(i)
            source.write_text(content)
            source.chmod(0o444)
            mounts.extend(["-v", f"{source}:/src/{name}:ro"])
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--user=65534:65534",
            "--pids-limit=48",
            "--memory=640m",
            "--cpus=1",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs=/tmp:rw,size=192m,mode=1777",
            "-v",
            f"{tree}/base:/src:ro",
            "-v",
            f"{tree.parent}/deps:/deps:ro",
            *mounts,
            "-e",
            "PYTHONPATH=/src:/deps",
            "-w",
            "/src",
            IMAGE,
            "timeout",
            "80",
            "python3",
            "-B",
            "tests/runtests.py",
            "--parallel=1",
            "--verbosity=1",
            *SUITES[tree.name],
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await proc.communicate()
    log = output.decode(errors="replace")
    if proc.returncode not in (0, 1, 124):
        raise RuntimeError(log[-1000:])
    ran = re.search(r"Ran (\d+) tests? in", log)
    count = int(ran[1]) if ran else 0
    return Grade(
        proc.returncode == 0 and count > 0 and bool(re.search(r"^OK\b", log, re.M)), {"tests": count, "log": log[-2400:]}
    )


async def validate(tree: Path) -> None:
    row = json.loads((tree / "row.json").read_text())
    baseline = await check(tree, {})
    with TemporaryDirectory() as temp:
        paths = re.findall(r"^\+\+\+ b/(django/.*\.py)$", row["patch"], re.M)
        for path in paths:
            dest = Path(temp) / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((tree / "base" / path).read_bytes())
        subprocess.run(["git", "apply", "--include=django/*"], cwd=temp, input=row["patch"], text=True, check=True)
        reference = await check(tree, {name: (Path(temp) / name).read_text() for name in paths})
    for kind, result in (("before", baseline), ("after", reference)):
        print(
            tree.name, kind, result.passed, result.observations["tests"], result.observations["log"][-450:], flush=True
        )
    if (
        baseline.passed
        or not baseline.observations["tests"]
        or not reference.passed
        or baseline.observations["tests"] != reference.observations["tests"]
    ):
        raise ValueError(f"Invalid control for {tree.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    for task in SUITES:
        asyncio.run(validate(root / task))
