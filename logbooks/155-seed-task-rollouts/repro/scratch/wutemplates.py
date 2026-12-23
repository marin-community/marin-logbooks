import hashlib
import sys
import tarfile

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for

sys.path.insert(0, "/app/logbooks/155-seed-task-rollouts/repro")
import env_repair as repair

fs, path = filesystem_for(repair.POOL)
with fs.open(path, "rb") as handle:
    table = pq.read_table(handle, columns=["SOURCE", "ENVIRONMENT", "ENVIRONMENT_FILES"])
for source, environment, files_value in zip(
    table.column("SOURCE").to_pylist(), table.column("ENVIRONMENT").to_pylist(), table.column("ENVIRONMENT_FILES").to_pylist(), strict=True
):
    if source != repair.SOURCE_WEBUNIVERSE:
        continue
    dockerfile = str(repair.declared_environment(environment).get("dockerfile") or "")
    instructions = repair.docker_instructions(dockerfile)
    seen = False
    pre = []
    for item in instructions:
        head = item.partition(" ")[0].upper()
        if head in {"COPY", "ADD"}:
            seen = True
            break
        pre.append(item)
    if hashlib.sha256("\n".join(pre).encode()).hexdigest().startswith("0ff3e56d46"):
        print("DOCKERFILE\n" + dockerfile)
        reference = repair.parse_reference(files_value)
        archive = hf_hub_download(reference.repo, reference.archive, repo_type="dataset", revision=reference.revision, token=repair.token())
        with tarfile.open(archive, "r:*") as handle:
            names = [name for name in handle.getnames() if name.startswith(reference.subpath)]
        print("MEMBERS", len(names))
        print("\n".join(names[:40]))
        print("TEMPLATES", [name for name in names if "templates/" in name][:10])
        break
