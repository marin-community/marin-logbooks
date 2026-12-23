import base64
import json
import subprocess
from pathlib import Path

token_path = Path("/run/rigging/secrets/HF_TOKEN")
token = token_path.read_text(encoding="utf-8").strip() if token_path.is_file() else ""
auth = Path("/tmp/auth.json")
auth.write_text(
    json.dumps({"auths": {"cr.hf.co": {"auth": base64.b64encode(f"hf:{token}".encode()).decode()}}})
)
for repository in ("cr.hf.co/penfever/seedtasks-envs-probe", "cr.hf.co/open-athena/seedtasks-envs-probe"):
    result = subprocess.run(
        [
            "skopeo",
            "--insecure-policy",
            "copy",
            "--dest-authfile",
            str(auth),
            "docker://docker.io/library/hello-world:latest",
            f"docker://{repository}:probe",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    print(repository, "rc", result.returncode)
    if result.returncode:
        print(result.stderr[-600:])
