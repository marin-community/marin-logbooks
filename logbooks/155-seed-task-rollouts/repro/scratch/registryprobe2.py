import base64
import json
import subprocess
from pathlib import Path

token = Path("/run/rigging/secrets/HF_TOKEN").read_text(encoding="utf-8").strip()
for username in ("hf", "penfever"):
    auth = Path(f"/tmp/auth-{username}.json")
    auth.write_text(
        json.dumps({"auths": {"cr.hf.co": {"auth": base64.b64encode(f"{username}:{token}".encode()).decode()}}})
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
                f"docker://{repository}:{username}",
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        print(username, repository, "rc", result.returncode)
        if result.returncode:
            print(result.stderr[-300:].replace(token, "<redacted>"))
