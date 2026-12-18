# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise the new block boundaries without creating machines or changing original results."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from common import CODE, ROOT, read, save
from queue_plan import FIRST, FRESH, LAST, blocks, digest, length, limits
from queue_run import BUDGET, run


def test_resume(root):
    # Commit one block and pause before the next dispatch. The second run must start
    # at that next block, with the previous debit subtracted exactly once.
    root.mkdir()
    limits(root, initialize=True)
    (root / "staging").mkdir()
    save(root / "staging/prep-0001.json", dict(deleted=True, seconds=7))
    save(root / "inventory.json", dict(staging_seconds=7, packaged=LAST - FIRST + 1, deferred=0))
    (root / "packages").mkdir()
    for pos in [1, *blocks()[:2]]:
        path = root / "packages" / f"{pos}.zip"
        path.write_text(str(pos))
        save(path.with_suffix(".json"), dict(bundle="example", sha=digest(path), size=path.stat().st_size))
    submitted = []

    def dispatch(block, command, *, delays, admit):
        bounds = admit(block)
        pos = int(block.name)
        submitted.append((pos, bounds["seconds"]))
        if pos == FRESH:
            return 2
        (block / "outcomes.csv").write_text("example")
        (block / "evidence.zip").write_bytes(b"test")
        save(
            block / "sealed.json",
            dict(
                limits=bounds,
                drawn=length(pos),
                attempted=1,
                pending=0,
                controls=2,
                qualified=1,
                failed=0,
                deferred=length(pos) - 1,
                unresolved=0,
                retries=0,
                debit=490.5,
                archive_bytes=4,
                outcomes_sha=digest(block / "outcomes.csv"),
            ),
        )
        (root / "pause").touch()
        return 0

    assert run(root, dispatch) == 2
    first = read(root / "status.json")
    assert first["next_position"] == FRESH and first["sealed_counts"]["drawn"] == 157
    assert first["stop"] == "requested pause" and first["staging_seconds"] == 7
    (root / "pause").unlink()
    assert run(root, dispatch) == 2
    assert submitted == [(FIRST, BUDGET), (FRESH, BUDGET - 490.5)]
    assert read(root / "status.json")["sealed_control_debit"] == 490.5
    (root / "blocks" / str(FIRST) / "outcomes.csv").write_text("corrupt")
    try:
        run(root, dispatch)
    except AssertionError:
        assert len(submitted) == 2
    else:
        raise AssertionError("Changed results allowed dispatch")
    print("PASS preserved first debit and skipped sealed block")


def test_inputs(root):
    # Decode the first pending block in an isolated scratch directory.
    block = root / "blocks" / str(FIRST)
    block.mkdir(parents=True)
    for name in ("packages", "plans"):
        (root / name).symlink_to(ROOT / name, target_is_directory=True)
    env = {**os.environ, "ROOT": str(block)}
    subprocess.run([sys.executable, "-B", str(CODE / "queue_controls.py"), "check"], env=env, check=True)
    assert len(read(block / "converted.json")) + len(read(block / "holds.json")) == length(FIRST)
    expected = FIRST
    for pos in blocks():
        assert pos == expected
        part = read(root / "plans" / f"{pos}.json")["sample"]
        assert [i["queue_position"] for i in part] == list(range(pos, pos + length(pos)))
        expected += len(part)
    assert expected == LAST + 1
    print("PASS contiguous full queue and first block decoding")


def test_audit(root):
    live = ROOT.parent / "live-recovery-20261218"
    shutil.copytree(live / "attempts", root / "attempts")
    for name in ("progress.json", "converted.json", "holds.json", "limits.json"):
        shutil.copyfile(live / name, root / name)
    (root / "rows").mkdir()
    with zipfile.ZipFile(ROOT / "packages/1.zip") as archive:
        for row in json.loads(archive.read("converted.json")):
            path = f"rows/{row['key']}.json"
            (root / path).write_bytes(archive.read(path))
    plan = ROOT / "plans/1.json"
    script = "from queue_controls import ROOT,read,seal; from pathlib import Path; import sys; "
    script += 'seal(read(Path(sys.argv[1])),read(ROOT/"limits.json"))'
    env = {**os.environ, "ROOT": str(root)}
    subprocess.run([sys.executable, "-P", "-B", "-c", script, str(plan)], env=env, check=True)
    stats = read(root / "sealed.json")
    assert (stats["failed"], stats["qualified"], stats["debit"]) == (2, 0, 2380.769)
    assert not (root / "attempts").exists()
    with zipfile.ZipFile(root / "evidence.zip") as packed:
        for p in (live / "attempts").glob("*/*/*"):
            assert packed.read(str(p.relative_to(live))) == p.read_bytes()
    print("PASS replayed three real grades, retained the fourth reservation and verified all archived bytes")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        area = Path(directory)
        test_resume(area / ROOT.name)
        test_inputs(area / "inspect")
        test_audit(area / "audit")
