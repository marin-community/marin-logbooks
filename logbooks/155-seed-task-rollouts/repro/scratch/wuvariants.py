import collections
import hashlib
import json
import sys
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for

sys.path.insert(0, "/app/logbooks/155-seed-task-rollouts/repro")
import env_repair as repair

fs, path = filesystem_for(repair.POOL)
with fs.open(path, "rb") as handle:
    table = pq.read_table(handle, columns=["SOURCE", "ENVIRONMENT", "ENVIRONMENT_FILES"])
counts = collections.Counter()
examples = {}
script_example = None
runs = collections.Counter()
for source, environment, files_value in zip(
    table.column("SOURCE").to_pylist(), table.column("ENVIRONMENT").to_pylist(), table.column("ENVIRONMENT_FILES").to_pylist(), strict=True
):
    if source != repair.SOURCE_WEBUNIVERSE:
        continue
    dockerfile = str(repair.declared_environment(environment).get("dockerfile") or "")
    instructions = repair.docker_instructions(dockerfile)
    non_copy = [item for item in instructions if item.partition(" ")[0].upper() not in {"COPY", "ADD"}]
    variant = hashlib.sha256("\n".join(non_copy).encode()).hexdigest()[:10]
    copied = [item for item in instructions if item.partition(" ")[0].upper() in {"COPY", "ADD"}]
    run_after_copy = False
    seen_copy = False
    for item in instructions:
        head = item.partition(" ")[0].upper()
        if head in {"COPY", "ADD"}:
            seen_copy = True
        elif head == "RUN" and seen_copy:
            run_after_copy = True
    counts[(variant, bool(copied), run_after_copy)] += 1
    seen = False
    for item in instructions:
        head = item.partition(" ")[0].upper()
        if head in {"COPY", "ADD"}:
            seen = True
        elif head == "RUN" and seen:
            runs[item[:220]] += 1
    examples.setdefault((variant, run_after_copy), dockerfile)
    if run_after_copy and script_example is None:
        script_example = files_value
print("DISTINCT_RUNS")
for command, count in runs.most_common(30):
    print(count, "|", command)
print("var|has_copy|run_after_copy -> rows")
for key, count in counts.most_common():
    print(key, count)
print("EXAMPLE_DOCKERFILE")
print(examples.get(next((k for k in examples if k[1]), None), ""))
if script_example:
    reference = repair.parse_reference(script_example)
    archive = hf_hub_download(reference.repo, reference.archive, repo_type="dataset", revision=reference.revision, token=repair.token())
    with tarfile.open(archive, "r:*") as handle:
        for name in handle.getnames():
            if name.endswith("add_dev_script.py"):
                print("SCRIPT", name)
                print(handle.extractfile(name).read().decode("utf-8", errors="replace")[:3000])
                break
