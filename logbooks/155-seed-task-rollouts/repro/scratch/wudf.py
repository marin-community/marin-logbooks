import hashlib
import json
import sys

import pyarrow.parquet as pq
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
    document = repair.declared_environment(environment)
    dockerfile = str(document.get("dockerfile") or "")
    instructions = repair.docker_instructions(dockerfile)
    non_copy = [item for item in instructions if item.partition(" ")[0].upper() not in {"COPY", "ADD"}]
    variant = hashlib.sha256("\n".join(non_copy).encode()).hexdigest()
    if variant.startswith("0727b7ad28"):
        print("FILES", files_value[:300])
        print("DOCKERFILE\n" + dockerfile)
        break
