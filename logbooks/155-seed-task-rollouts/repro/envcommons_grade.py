#!/usr/bin/env python3
"""EnvCommons ADME and BioActive: materialise TDC ground truth in-region, then grade with the source's own reward.

Both environments score a model prediction against a table value the repository never commits: ADME with
1/cosh(3 * relative error) from its README, and BioActive with an activity match. This job pulls the same
Harvard Dataverse tables the build used, joins them to the shipped task text by SMILES, asks GLM-5.3-Flash
for a prediction, and scores it.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import math
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("envcommons")

MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
SECRET_DIR = Path("/run/rigging/secrets")
SHIPPED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/seed_tasks.parquet"
ADME_TABLES = {
    "Lipophilicity_AstraZeneca": 4259595,
    "Solubility_AqSolDB": 4259610,
    "PPBR_AZ": 6413140,
    "Caco2_Wang": 4259569,
    "Clearance_Hepatocyte_AZ": 4266187,
    "Clearance_Microsome_AZ": 4266186,
    "VDss_Lombardo": 4267387,
    "Half_Life_Obach": 4266799,
}
HIV_TABLE = 4259593
PER_SOURCE = 3


def secret(name: str) -> str:
    path = SECRET_DIR / name
    if path.is_file():
        text = path.read_text().strip()
        return text.split("=", 1)[1].strip() if text.startswith(f"{name}=") else text
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"missing secret {name}")
    return value


def fetch_table(dv_id: int) -> list[dict[str, str]]:
    req = urllib.request.Request(
        f"https://dataverse.harvard.edu/api/access/datafile/{dv_id}", headers={"User-Agent": "seedpartner"}
    )
    text = urllib.request.urlopen(req, timeout=180).read().decode("utf-8", errors="replace")
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def chat(prompt: str) -> str:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 4096,
            "reasoning_effort": "low",
        }
    ).encode()
    last: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                TOGETHER_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {secret('TOGETHER_API_KEY')}",
                    "Content-Type": "application/json",
                    "User-Agent": "curl/8.0",
                },
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode())["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"model call failed: {last}")


def final_number(reply: str) -> float | None:
    m = re.findall(r"(?:FINAL ANSWER|ANSWER)\s*[:：]\s*(.+)", reply, flags=re.I)
    text = m[-1] if m else (reply.strip().splitlines()[-1] if reply.strip() else "")
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text.replace(",", ""))
    return float(nums[-1]) if nums else None


def main() -> None:
    import fsspec
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    log.info("fetching %d ADME tables and the HIV table from Dataverse", len(ADME_TABLES))
    adme: dict[str, dict[str, float]] = {}
    for name, dv_id in ADME_TABLES.items():
        rows = fetch_table(dv_id)
        table = {}
        for row in rows:
            smi = (row.get("Drug") or "").strip()
            try:
                table[smi] = float(row.get("Y"))
            except (TypeError, ValueError):
                continue
        adme[name] = table
        log.info("  %s: %d labelled molecules", name, len(table))
    hiv = {}
    for row in fetch_table(HIV_TABLE):
        smi = (row.get("Drug") or "").strip()
        try:
            hiv[smi] = float(row.get("Y"))
        except (TypeError, ValueError):
            continue
    log.info("  hiv: %d labelled molecules", len(hiv))

    fs, path = fsspec.core.url_to_fs(SHIPPED)
    tbl = pq.read_table(io.BytesIO(fs.cat_file(path)), columns=["TASK", "TASK_ID"])
    wanted = {"envcommons_adme": [], "envcommons_bioactive": []}
    for task, tid in zip(tbl["TASK"].to_pylist(), tbl["TASK_ID"].to_pylist()):
        slug = (tid or "").split(":", 1)[0]
        if slug in wanted and len(wanted[slug]) < PER_SOURCE:
            wanted[slug].append({"task": task or "", "task_id": tid or ""})

    results: dict[str, Any] = {}
    for slug, rows in wanted.items():
        traces = []
        for row in rows:
            smi = re.search(r"SMILES notation:\s*(\S+)", row["task"])
            trace: dict[str, Any] = {"task_id": row["task_id"]}
            if not smi:
                trace.update(status="task missing context", cause="no SMILES in the task text")
                traces.append(trace)
                continue
            smiles = smi.group(1).strip()
            if slug == "envcommons_adme":
                ds = next((name for name in ADME_TABLES if row["task_id"].startswith(f"envcommons_adme:{name}:")), None)
                if ds is None:
                    ds = next((name for name in ADME_TABLES if name in row["task"]), None)
                gold = adme.get(ds, {}).get(smiles) if ds else None
                trace["dataset"] = ds
            else:
                gold = hiv.get(smiles)
            if gold is None:
                trace.update(status="no_reference", cause=f"no ground-truth value for {smiles[:40]}")
                traces.append(trace)
                continue
            trace["reference"] = gold
            try:
                reply = chat(row["task"] + "\n\nReply with one line: FINAL ANSWER: <value>")
            except Exception as exc:  # noqa: BLE001 - reported per task
                trace.update(status="model_error", cause=f"{type(exc).__name__}: {exc}"[:200])
                traces.append(trace)
                continue
            pred = final_number(reply)
            if pred is None:
                trace.update(status="graded", score=0.0, cause=f"reply states no numeric prediction: {reply.strip()[:120]!r}")
                traces.append(trace)
                continue
            if slug == "envcommons_adme":
                rel = abs(pred - gold) / abs(gold) if gold else abs(pred)
                reward = 1.0 / math.cosh(rel * 3.0)
            else:
                reward = 1.0 if int(round(pred)) == int(round(gold)) else 0.0
            trace.update(status="graded", score=round(reward, 4), prediction=pred, cause=f"prediction {pred} vs ground truth {gold}")
            traces.append(trace)
            log.info("[%s] %s prediction=%s gold=%s reward=%.3f", slug, row["task_id"], pred, gold, reward)
        graded = [t for t in traces if t.get("score") is not None]
        results[slug] = {
            "status": "green" if traces and len(graded) == len(traces) else "not_green",
            "mean_score": (sum(t["score"] for t in graded) / len(graded)) if graded else None,
            "traces": traces,
        }

    fs_out, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    with fs_out.open(f"{root}/envcommons.json", "wb") as fh:
        fh.write(json.dumps(results, indent=2).encode())
    for slug, rec in results.items():
        print(slug, rec["status"], rec["mean_score"], [t.get("status") for t in rec["traces"]])


if __name__ == "__main__":
    sys.exit(main())
