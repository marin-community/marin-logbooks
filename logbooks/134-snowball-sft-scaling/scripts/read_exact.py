from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

directory = Path(__file__).parent
requests = json.load(sys.stdin)
with tempfile.TemporaryDirectory(dir=directory) as temp:
    reply = subprocess.run(
        ["uv", "run", "iris", "--cluster=marin", "auth", "cw-s3-creds", "--duration", "3600"],
        check=True, stdout=subprocess.PIPE,
    )
    credentials = json.loads(reply.stdout)
    filename = Path(temp) / "credentials"
    lines = ["[coreweave]", f"aws_access_key_id={credentials['AccessKeyId']}",
             f"aws_secret_access_key={credentials['SecretAccessKey']}"]
    if credentials.get("SessionToken"):
        lines.append(f"aws_session_token={credentials['SessionToken']}")
    filename.touch(mode=0o600)
    filename.write_text("\n".join(lines) + "\n")
    env = {**os.environ, "AWS_SHARED_CREDENTIALS_FILE": str(filename), "AWS_PROFILE": "coreweave"}

    def read(request):
        name, url = request
        with (directory / name).open("wb") as output:
            result = subprocess.run(["uv", "run", "fsutil", "cat", "--raw", url], env=env,
                                    stdout=output, stderr=subprocess.PIPE)
        if result.returncode:
            return name, "failed", result.stderr.decode().splitlines()[-1:]
        return name, (directory / name).stat().st_size

    with ThreadPoolExecutor(max_workers=8) as pool:
        for outcome in pool.map(read, requests.items()):
            print(outcome, flush=True)
