import base64
import json
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

token_path = Path("/run/rigging/secrets/HF_TOKEN")
token = token_path.read_text(encoding="utf-8").strip() if token_path.is_file() else ""
api = HfApi(token=token)
info = api.whoami(token=token)
print("user", info.get("name"), "type", info.get("type"))
auth = info.get("auth") or {}
print("auth", json.dumps({k: v for k, v in auth.items() if k != "accessToken"}, sort_keys=True)[:800])
access = (auth.get("accessToken") or {})
print("token role", access.get("role"), "displayName", access.get("displayName"))
print("orgs", [org.get("name") for org in info.get("orgs") or []])

for scope in ("repository:open-athena/seedtasks-envs:pull", "repository:open-athena/seedtasks-envs:push"):
    url = f"https://huggingface.co/api/registry/token?service=https://cr.hf.co&scope={scope}"
    credential = base64.b64encode(f"hf:{token}".encode()).decode()
    request = urllib.request.Request(url, headers={"Authorization": f"Basic {credential}"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode())
        print(scope, response.status, "keys", sorted(payload))
    except Exception as error:
        print(scope, "error", repr(error)[:200])
