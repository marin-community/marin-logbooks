# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Resume a frozen PR draw through the revision-checked single-row viewer."""
import json
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path("artifacts/issue-12757/atlas-sample")
FIELDS = (
    "base_commit",
    "instance_id",
    "repo",
    "problem_statement",
    "patch",
    "test_patch",
    "install_config",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)


def main():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    failures = {}
    with requests.Session() as client:
        client.mount(
            "https://",
            HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])),
        )
        for item in manifest["sample"]:
            key = item["instance_id"]
            dest = ROOT / "rows" / (key + ".json")
            if dest.exists():
                continue
            args = dict(dataset=manifest["dataset"], config="default", split="train", offset=item["split_row"], length=1)
            try:
                with client.get(
                    "https://datasets-server.huggingface.co/rows", params=args, timeout=45, stream=True
                ) as resp:
                    resp.raise_for_status()
                    if resp.headers.get("x-revision") != manifest["revision"]:
                        raise ValueError("revision mismatch")
                    payload = bytearray()
                    for chunk in resp.iter_content(65536):
                        if len(payload) + len(chunk) > 8 * 1024 * 1024:
                            raise ValueError("row exceeds single-response bound")
                        payload.extend(chunk)
                (entry,) = json.loads(payload)["rows"]
                if entry["row_idx"] != item["split_row"] or set(entry["truncated_cells"]).intersection(
                    (*FIELDS, "meta")
                ):
                    raise ValueError("incomplete viewer row")
                row = entry["row"]
                if (
                    any(row[k] != item[k] for k in ("instance_id", "base_commit", "repo"))
                    or row["meta"]["llm_metadata"]["code"] != "A"
                ):
                    raise ValueError("row identity mismatch")
                if any(row["install_config"][k] != item[k] for k in ("base_image_name", "log_parser")):
                    raise ValueError("recipe mismatch")
                out = {k: row[k] for k in FIELDS}
                out["meta"] = {"llm_metadata": {"code": "A"}}
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(out, ensure_ascii=False, sort_keys=True))
                tmp.replace(dest)
            except (requests.RequestException, ValueError) as exc:
                failures[key] = str(exc)[:240]
    (ROOT / "viewer-holds.json").write_text(json.dumps(failures, indent=2) + "\n")
    print("Staged", len(list((ROOT / "rows").glob("*.json"))), "viewer holds", len(failures), flush=True)


if __name__ == "__main__":
    main()
