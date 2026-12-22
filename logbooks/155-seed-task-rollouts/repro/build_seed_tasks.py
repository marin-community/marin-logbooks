#!/usr/bin/env python3
"""Unified seed-task parquet builder for frontier open-model rollouts.

Runs in-region on cw-rno2a, reads pinned HF/GitHub sources, renders full task
context without leaking answers/solutions, assigns seeded pi/opencode harnesses
for Daytona-backed agentic sources, caps large sources to 5,000 random tasks,
and writes per-source parquets + merged parquet + manifest to regional S3 (and
optionally uploads to a private open-athena HF dataset).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import logging
import os
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("seedtasks")

MASTER_SEED = 20261217
MAX_ROWS_PER_SOURCE = 5000
HARNESSES = ("pi", "opencode")

SCHEMA = pa.schema([
    ("TASK", pa.string()),
    ("SOURCE", pa.string()),
    ("MODEL", pa.string()),
    ("HARNESS", pa.string()),
    ("RESPONSE", pa.string()),
    ("GRADER", pa.string()),
    ("LICENSE", pa.string()),
    ("TASK_ID", pa.string()),
    ("BACKEND", pa.string()),
    ("REVISION", pa.string()),
    ("ENV_SPEC", pa.string()),
])

# Columns that must NEVER be included in TASK (answers, solutions, proofs, tests, images)
FORBIDDEN_COLS = {
    "answer", "answers", "solution", "solutions", "response", "responses",
    "completion", "completions", "output", "outputs", "ground_truth", "gold",
    "gold_answer", "expected", "expected_answer", "target", "label", "labels",
    "reference", "reference_answer", "reference_solution", "patch", "test_patch",
    "gold_patch", "proof", "formal_proof", "informal_proof", "lean_proof",
    "reasoning", "cot", "chain_of_thought", "thinking", "trajectory", "trajectories",
    "chosen", "rejected", "reward", "score", "verdict", "grader_output",
    "svg", "code_solution", "tikz", "tikz_code", "latex_solution", "html",
    "threejs_code", "js_code", "verilog_solution", "rtl_solution", "sql",
    "gold_sql", "query_sql", "canonical_solution", "test", "tests", "test_cases",
    "unit_tests", "oracle", "verifier", "image", "images", "screenshot",
    "screenshots", "video", "audio", "pdf", "figure", "chart", "png", "jpg",
}

SYSTEM_COLS = ("system", "system_prompt", "sys_prompt")
PROMPT_COLS = (
    "instruction", "prompt", "problem", "problem_statement", "question",
    "task", "task_description", "query", "user_prompt", "user", "input",
    "request", "description", "goal", "specification", "spec", "caption",
    "text", "content", "title", "english", "nl", "natural_language",
    "informal_statement", "informal_stmt", "informal_prefix",
)
CONTEXT_COLS = (
    "context", "document", "documents", "passage", "passages", "article",
    "background", "evidence", "table", "tables", "schema", "db_schema",
    "ddl", "code", "starter_code", "skeleton", "buggy_code", "repo_context",
    "files", "file_contents", "header", "imports", "formal_statement",
    "formal_stmt", "statement", "lean_statement", "theorem", "prefix",
    "problem_context", "metadata_context", "notes", "medical_note", "sentences",
    "clinical_note", "db_id", "repo", "repository", "base_commit",
)
OPTIONS_COLS = ("options", "choices", "candidates", "mc_options")
TOOLS_COLS = ("tools", "tool_definitions", "functions", "available_tools")
ENV_COLS = (
    "docker_image", "image_name", "base_image", "dockerfile", "environment",
    "env", "repo", "repository", "base_commit", "commit", "instance_id",
    "setup", "setup_script", "container_image", "sandbox", "db_id",
)


def source_rng(slug: str) -> random.Random:
    digest = hashlib.sha256(f"{MASTER_SEED}:{slug}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def get_hf_token() -> str | None:
    for env_key in ("HF_TOKEN", "HF_WRITE_TOKEN", "HF_READ_TOKEN"):
        val = os.environ.get(env_key)
        if val:
            return val.strip()
    token_path = os.environ.get("HF_TOKEN_PATH", "/run/rigging/secrets/HF_TOKEN")
    if token_path and Path(token_path).is_file():
        return Path(token_path).read_text(encoding="utf-8").strip()
    return None


def stringify(val: Any, max_chars: int = 120_000) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return ""
    if isinstance(val, str):
        s = val.strip()
    elif isinstance(val, (dict, list)):
        # Skip dict that looks like an image blob {'bytes': ..., 'path': ...}
        if isinstance(val, dict) and "bytes" in val and isinstance(val.get("bytes"), (bytes, bytearray)):
            return ""
        try:
            s = json.dumps(val, ensure_ascii=False, indent=2)
        except Exception:
            s = str(val)
    else:
        s = str(val).strip()
    if len(s) > max_chars:
        s = s[:max_chars] + "\n...[truncated]"
    return s


def render_messages(msgs: Any, tools: Any = None) -> str:
    """Render system + user messages up to (and excluding) the first assistant turn."""
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return msgs.strip()
    if not isinstance(msgs, list):
        return ""
    parts: list[str] = []
    if tools:
        t_str = stringify(tools)
        if t_str and t_str not in ("[]", "{}"):
            parts.append(f"## Available Tools\n```json\n{t_str}\n```")
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").lower().strip()
        if role in ("assistant", "gpt", "model", "bot"):
            # Stop before assistant response so we only keep the task prompt
            if any(p for p in parts):
                break
            continue
        content = m.get("content") if "content" in m else m.get("value")
        if isinstance(content, list):
            # Multimodal content blocks: keep text blocks only
            text_chunks = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and item.get("text"):
                        text_chunks.append(str(item["text"]))
                    elif item.get("type") in ("image", "image_url"):
                        text_chunks.append("[Image input in source dataset]")
                elif isinstance(item, str):
                    text_chunks.append(item)
            content_str = "\n".join(text_chunks).strip()
        else:
            content_str = stringify(content)
        if not content_str:
            continue
        if role == "system":
            parts.append(f"## System Instructions\n{content_str}")
        else:
            parts.append(content_str)
    return "\n\n".join(parts).strip()


def _decode_resource_bytes(file_obj: dict[str, Any]) -> str:
    """Decode text from a TaskCompendium resource entry (inline text or base64 content)."""
    if not isinstance(file_obj, dict):
        return ""
    if isinstance(file_obj.get("text"), str):
        return file_obj["text"]
    content = file_obj.get("content") or file_obj.get("data") or file_obj.get("bytes")
    if isinstance(content, str):
        # Try base64 first if it looks encoded, else treat as plain text
        try:
            raw = base64.b64decode(content, validate=True)
            decoded = raw.decode("utf-8")
            if decoded.strip():
                return decoded
        except Exception:
            pass
        return content
    return ""


def render_task_spec(raw_spec: Any) -> tuple[str, str, str]:
    """Extract (task_text, env_spec_json, task_id) from Marin TaskSpec JSON."""
    if isinstance(raw_spec, str):
        spec = json.loads(raw_spec)
    elif isinstance(raw_spec, dict):
        spec = raw_spec
    else:
        return "", "", ""
    tid = str(spec.get("id") or "")
    parts: list[str] = []

    if spec.get("system_prompt"):
        parts.append(f"## System Instructions\n{stringify(spec['system_prompt'])}")

    # TaskCompendium TaskSpec stores conversation/prompt in `context`
    ctx = spec.get("context")
    if isinstance(ctx, dict):
        if ctx.get("system"):
            parts.append(f"## System Instructions\n{stringify(ctx['system'])}")
        for key in ("messages", "turns", "items", "events"):
            if isinstance(ctx.get(key), list) and ctx[key]:
                rendered = render_messages(ctx[key], spec.get("interaction_tools") or spec.get("tools"))
                if rendered:
                    parts.append(rendered)
                    break
        if not parts and ctx.get("prompt"):
            parts.append(stringify(ctx["prompt"]))
    elif isinstance(ctx, list) and ctx:
        rendered = render_messages(ctx, spec.get("interaction_tools") or spec.get("tools"))
        if rendered:
            parts.append(rendered)
    elif isinstance(ctx, str) and ctx.strip():
        parts.append(ctx.strip())

    if not parts:
        if spec.get("prompt"):
            p = spec["prompt"]
            parts.append(render_messages(p) if isinstance(p, list) else stringify(p))
        elif spec.get("instruction"):
            parts.append(stringify(spec["instruction"]))
        elif spec.get("messages"):
            parts.append(render_messages(spec["messages"], spec.get("tools")))

    # Answer format submission instructions (if present)
    ans_fmt = spec.get("answer_format")
    if isinstance(ans_fmt, dict) and ans_fmt.get("instruction"):
        parts.append(stringify(ans_fmt["instruction"]))

    env_obj: dict[str, Any] = {}
    if spec.get("environment_requirements"):
        env_obj["environment_requirements"] = spec["environment_requirements"]
    if spec.get("environment"):
        env_obj["environment"] = spec["environment"]
    if spec.get("image"):
        env_obj["image"] = spec["image"]
    if spec.get("dockerfile"):
        env_obj["dockerfile"] = spec["dockerfile"]

    # Resources: include worker/all file list; for sealed Harbor wrappers (e.g. swe-rebench-v2.1),
    # instruction.md and Dockerfile/task.toml live in resources.verifier (NEVER read tests/ or solution/).
    resources = spec.get("resources") or {}
    if isinstance(resources, dict):
        for bucket in ("worker", "all"):
            files = resources.get(bucket) or []
            if isinstance(files, list) and files:
                file_notes = [f"- `{f['path']}`" for f in files[:20] if isinstance(f, dict) and f.get("path")]
                if file_notes:
                    parts.append("## Workspace Files\n" + "\n".join(file_notes))
        verifier_files = resources.get("verifier") or []
        if isinstance(verifier_files, list):
            for vf in verifier_files:
                if not isinstance(vf, dict):
                    continue
                vpath = str(vf.get("path") or "").lstrip("./")
                vlow = vpath.lower()
                if vlow in ("instruction.md", "task.yaml", "task.yml") and not parts:
                    txt = _decode_resource_bytes(vf).strip()
                    if txt:
                        parts.append(txt)
                elif vlow in ("dockerfile", "environment/dockerfile", "task.toml"):
                    txt = _decode_resource_bytes(vf).strip()
                    if txt:
                        env_obj[vpath] = txt[:8000]

    env_json = json.dumps(env_obj, ensure_ascii=False) if env_obj else ""
    return "\n\n".join(p for p in parts if p).strip(), env_json, tid


def render_task_binary(blob: bytes) -> tuple[str, str]:
    """Extract (task_text, env_spec_json) from a TaskTrove tar/gzip archive."""
    buf = io.BytesIO(blob)
    instruction = ""
    task_yaml_data: dict[str, Any] = {}
    dockerfile = ""
    try:
        with tarfile.open(fileobj=buf, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                lower = name.lower()
                # Never read solution/ or tests/
                if lower.startswith(("solution/", "tests/", "verifier/")) or "/solution/" in lower or "/tests/" in lower:
                    continue
                if lower.endswith("instruction.md") or lower == "instruction.md":
                    f = tf.extractfile(member)
                    if f:
                        instruction = f.read().decode("utf-8", errors="replace").strip()
                elif lower.endswith(("task.yaml", "task.yml")) and not task_yaml_data:
                    f = tf.extractfile(member)
                    if f:
                        try:
                            task_yaml_data = yaml.safe_load(f.read().decode("utf-8", errors="replace")) or {}
                        except Exception:
                            pass
                elif lower.endswith("dockerfile"):
                    f = tf.extractfile(member)
                    if f:
                        dockerfile = f.read().decode("utf-8", errors="replace").strip()[:8000]
    except Exception:
        return "", ""
    if not instruction and isinstance(task_yaml_data, dict):
        instruction = str(task_yaml_data.get("instruction") or task_yaml_data.get("prompt") or "").strip()
    env_obj: dict[str, Any] = {}
    if dockerfile:
        env_obj["dockerfile"] = dockerfile
    if isinstance(task_yaml_data, dict) and task_yaml_data.get("docker_image"):
        env_obj["docker_image"] = task_yaml_data["docker_image"]
    return instruction, json.dumps(env_obj, ensure_ascii=False) if env_obj else ""


def render_generic_row(row: dict[str, Any], src: dict[str, Any]) -> tuple[str, str, str]:
    """Render any tabular row into (task_text, env_spec_json, row_id)."""
    slug = src["slug"]
    # 1. Marin TaskSpec (`task_spec` or `document` containing JSON TaskSpec)
    if "task_spec" in row and row["task_spec"]:
        return render_task_spec(row["task_spec"])
    if "document" in row and isinstance(row["document"], str) and row["document"].lstrip().startswith("{") and ('"schema_version"' in row["document"] or '"context"' in row["document"] or '"resources"' in row["document"]):
        return render_task_spec(row["document"])

    # 2. TaskTrove binary archive
    if "task_binary" in row and isinstance(row["task_binary"], (bytes, bytearray)):
        text, env_json = render_task_binary(bytes(row["task_binary"]))
        rid = str(row.get("task_id") or row.get("id") or row.get("name") or "")
        return text, env_json, rid

    rid = str(
        row.get("task_id")
        or row.get("instance_id")
        or row.get("problem_id")
        or row.get("id")
        or row.get("name")
        or ""
    )

    # Extract env_spec for agentic sources
    env_obj: dict[str, Any] = {}
    if src["agentic"]:
        for k in ENV_COLS:
            if k in row and row[k] not in (None, "", [], {}):
                v = row[k]
                if not isinstance(v, (bytes, bytearray)):
                    env_obj[k] = v if isinstance(v, (str, int, float, bool)) else stringify(v, 4000)
    env_json = json.dumps(env_obj, ensure_ascii=False) if env_obj else ""

    # 3. Special case: ZINC-canonicalized (Formula2SMILES)
    if "zinc" in slug:
        smiles = row.get("smiles") or row.get("SMILES") or row.get("canonical_smiles") or ""
        formula = row.get("formula") or row.get("molecular_formula") or ""
        if formula:
            return f"Generate a valid canonical SMILES string for a molecule with molecular formula: {formula}", "", rid
        if smiles:
            # Compute formula from SMILES atom counts if needed, else prompt with properties
            props = {k: v for k, v in row.items() if k.lower() not in ("smiles", "canonical_smiles") and v is not None}
            if props:
                return f"Generate a valid canonical SMILES string matching these molecular properties:\n{stringify(props)}", "", rid
            # Simple atom count fallback from SMILES letters
            atoms = re.findall(r"Cl|Br|[BCNOPSFIbcnops]", str(smiles))
            counts: dict[str, int] = {}
            for a in atoms:
                el = a.upper() if len(a) == 1 else a
                counts[el] = counts.get(el, 0) + 1
            f_str = "".join(f"{k}{v if v > 1 else ''}" for k, v in sorted(counts.items()))
            return f"Generate a valid canonical SMILES string matching the heavy-atom composition: {f_str}", "", rid

    # 4. Special case: Lean 4 proof datasets
    if any(x in slug for x in ("goedel", "proofnet", "kimina")):
        parts: list[str] = []
        informal = row.get("informal_statement") or row.get("informal_stmt") or row.get("informal_prefix") or row.get("problem") or row.get("nl_problem")
        header = row.get("header") or row.get("imports") or row.get("lean_header")
        formal = (
            row.get("formal_statement")
            or row.get("formal_stmt")
            or row.get("lean4_code")
            or row.get("code")
            or row.get("statement")
            or row.get("prompt")
        )
        # For lean4_revision, there may be a previous attempt + compiler error
        error_msg = row.get("error") or row.get("compiler_output") or row.get("feedback")
        prev_code = row.get("previous_proof") or row.get("attempt") or row.get("wrong_proof")
        if informal:
            parts.append(f"## Informal Statement\n{stringify(informal)}")
        if header or formal:
            lean_block = "\n".join(x for x in (stringify(header), stringify(formal)) if x)
            parts.append(f"## Lean 4 Statement\n```lean4\n{lean_block}\n```")
        if prev_code:
            parts.append(f"## Previous Attempt\n```lean4\n{stringify(prev_code)}\n```")
        if error_msg:
            parts.append(f"## Compiler Feedback\n```\n{stringify(error_msg)}\n```")
        if parts:
            parts.insert(0, "Prove the following Lean 4 theorem without using `sorry` or non-standard axioms.")
            return "\n\n".join(parts), env_json, rid

    # 4b. OpenAI Responses API format (Nvidia Nemotron-RL datasets)
    if "responses_create_params" in row and isinstance(row["responses_create_params"], dict):
        rcp = row["responses_create_params"]
        parts_rcp: list[str] = []
        if rcp.get("instructions"):
            parts_rcp.append(f"## System Instructions\n{stringify(rcp['instructions'])}")
        rcp_tools = rcp.get("tools")
        inp = rcp.get("input")
        if isinstance(inp, list):
            rendered_inp = render_messages(inp, tools=rcp_tools)
            if rendered_inp:
                parts_rcp.append(rendered_inp)
        elif inp:
            if rcp_tools:
                parts_rcp.append(f"## Available Tools\n```json\n{stringify(rcp_tools)}\n```")
            parts_rcp.append(stringify(inp))
        text_fmt = rcp.get("text")
        if isinstance(text_fmt, dict) and text_fmt.get("format"):
            parts_rcp.append(f"## Required Output Format\n```json\n{stringify(text_fmt['format'])}\n```")
        if parts_rcp:
            return "\n\n".join(parts_rcp).strip(), env_json, rid

    # 5. Chat / messages format
    tools = None
    for tc in TOOLS_COLS:
        if tc in row and row[tc]:
            tools = row[tc]
            break
    for msg_col in ("messages", "conversations", "conversation", "prompt", "input_messages", "chat"):
        val = row.get(msg_col)
        if isinstance(val, list) and val and isinstance(val[0], dict) and ("role" in val[0] or "from" in val[0]):
            rendered = render_messages(val, tools=tools)
            if rendered:
                return rendered, env_json, rid
        if isinstance(val, str) and val.lstrip().startswith("[{") and ('"role"' in val or '"from"' in val):
            rendered = render_messages(val, tools=tools)
            if rendered:
                return rendered, env_json, rid

    # 6. Structured multi-field rendering
    parts = []
    seen_vals: set[str] = set()

    def add_section(heading: str | None, val: Any) -> None:
        s = stringify(val)
        if not s or s in seen_vals:
            return
        seen_vals.add(s)
        parts.append(f"## {heading}\n{s}" if heading else s)

    for c in SYSTEM_COLS:
        if c in row and row[c]:
            add_section("System Instructions", row[c])
    if tools:
        add_section("Available Tools", tools)
    for c in CONTEXT_COLS:
        if c in row and row[c] and c.lower() not in FORBIDDEN_COLS:
            add_section(c.replace("_", " ").title(), row[c])
    for c in PROMPT_COLS:
        if c in row and row[c] and c.lower() not in FORBIDDEN_COLS:
            add_section(None if not parts else c.replace("_", " ").title(), row[c])
    for c in OPTIONS_COLS:
        if c in row and row[c]:
            add_section("Options", row[c])

    # Fallback: include any non-forbidden, non-id string column if we still have nothing
    if not parts:
        for k, v in row.items():
            kl = k.lower()
            if kl in FORBIDDEN_COLS or kl in ("id", "idx", "index", "split", "source", "license", "subset"):
                continue
            s = stringify(v)
            if len(s) >= 10:
                add_section(k.replace("_", " ").title(), s)

    return "\n\n".join(parts).strip(), env_json, rid


def pick_hf_files(files: list[str], subset: str | None) -> tuple[str, list[str]]:
    """Classify HF repo files into ('parquet'|'jsonl'|'harbor_dir'|'other', matched_files)."""
    norm = [f for f in files if not f.startswith(".") and not f.endswith((".gitattributes", ".DS_Store"))]
    if subset:
        sub_l = subset.lower()
        sub_matches = [f for f in norm if sub_l in f.lower()]
        if sub_matches:
            norm = sub_matches

    parquets = sorted(f for f in norm if f.endswith(".parquet"))
    if parquets:
        # Prefer train split if multiple splits exist, unless all splits are small/eval
        train_p = [f for f in parquets if "train" in f.lower()]
        return "parquet", (train_p if train_p else parquets)

    jsonls = sorted(f for f in norm if f.endswith((".jsonl", ".jsonl.gz", ".json", ".json.gz")) and Path(f).name.lower() not in ("dataset_infos.json", "dataset_info.json", "config.json", "state.json", "manifest.json"))
    if jsonls:
        # Check if this is actually a Harbor/directory repo with many task.yaml / instruction.md
        instrs = sorted(f for f in norm if Path(f).name.lower() in ("instruction.md", "task.yaml", "task.yml", "task.toml"))
        if len(instrs) >= 20:
            return "harbor_dir", instrs
        train_j = [f for f in jsonls if "train" in f.lower()]
        return "jsonl", (train_j if train_j else jsonls)

    instrs = sorted(f for f in norm if Path(f).name.lower() in ("instruction.md", "task.yaml", "task.yml", "task.toml"))
    if instrs:
        return "harbor_dir", instrs

    csvs = sorted(f for f in norm if f.endswith((".csv", ".tsv")))
    if csvs:
        train_c = [f for f in csvs if "train" in f.lower()]
        return "csv", (train_c if train_c else csvs)

    return "other", norm[:30]


def load_parquet_sampled(
    repo: str,
    rev: str,
    parquet_files: list[str],
    rng: random.Random,
    token: str | None,
    tmp_dir: Path,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Download parquet files (with smart cap for huge multi-shard repos) and sample <=5000 rows."""
    # If there are > 40 parquet shards (e.g. huge 422k dataset), sample shards first
    # so we don't download 100GB of images just to keep 5000 rows.
    # Actually, let's check shard count: if > 30 shards, shuffle & take up to 20 shards
    # (recording that we sampled shards).
    selected_files = list(parquet_files)
    shard_subsampled = False
    if len(selected_files) > 30:
        rng_copy = random.Random(rng.randint(0, 2**63))
        rng_copy.shuffle(selected_files)

    local_paths: list[Path] = []
    file_row_counts: list[int] = []
    cols_seen: list[str] = []
    running_rows = 0
    for pf in selected_files:
        local = Path(hf_hub_download(repo, pf, revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl")))
        meta = pq.read_metadata(local)
        if not cols_seen:
            cols_seen = pq.read_schema(local).names
        local_paths.append(local)
        file_row_counts.append(meta.num_rows)
        running_rows += meta.num_rows
        if len(selected_files) > 30 and len(local_paths) >= 20 and running_rows >= max(MAX_ROWS_PER_SOURCE * 2, 40000):
            shard_subsampled = True
            break

    total_rows = sum(file_row_counts)
    if total_rows == 0:
        return [], 0, cols_seen

    def file_keep_cols(path: Path) -> list[str]:
        sch = pq.read_schema(path)
        cols = []
        for field in sch:
            fl = field.name.lower()
            if fl == "task_binary":
                cols.append(field.name)
            elif fl in ("image", "images", "screenshot", "screenshots", "png", "jpg", "video", "audio", "pdf", "chart", "figure"):
                continue
            elif pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type):
                continue
            else:
                cols.append(field.name)
        return cols if cols else sch.names

    if total_rows > MAX_ROWS_PER_SOURCE:
        chosen_global = set(rng.sample(range(total_rows), MAX_ROWS_PER_SOURCE))
    else:
        chosen_global = None

    rows: list[dict[str, Any]] = []
    offset = 0
    for local, nrows in zip(local_paths, file_row_counts):
        cols = file_keep_cols(local)
        pf = pq.ParquetFile(local)
        rg_offset = offset
        for rg_idx in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            if chosen_global is not None:
                local_idxs = sorted(i - rg_offset for i in chosen_global if rg_offset <= i < rg_offset + rg_rows)
                rg_offset += rg_rows
                if not local_idxs:
                    continue
                tbl = pf.read_row_group(rg_idx, columns=cols)
                tbl = tbl.take(local_idxs)
                rows.extend(tbl.to_pylist())
            else:
                rg_offset += rg_rows
                tbl = pf.read_row_group(rg_idx, columns=cols)
                rows.extend(tbl.to_pylist())
        offset += nrows

    if shard_subsampled:
        # Estimate total across all shards
        total_rows = int(total_rows * (len(parquet_files) / len(selected_files)))
    return rows, total_rows, cols_seen


def load_jsonl_sampled(
    repo: str,
    rev: str,
    json_files: list[str],
    rng: random.Random,
    token: str | None,
    tmp_dir: Path,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    selected = list(json_files)
    all_plain_json = all(f.endswith(".json") for f in selected)
    if all_plain_json and len(selected) > 50:
        # Per-task JSON file repo (e.g. ScaleCUA): sample up to MAX_ROWS_PER_SOURCE files directly
        total_files = len(selected)
        if total_files > MAX_ROWS_PER_SOURCE:
            rng_copy = random.Random(rng.randint(0, 2**63))
            selected = sorted(rng_copy.sample(selected, MAX_ROWS_PER_SOURCE))
        rows_j: list[dict[str, Any]] = []
        cols_j: list[str] = []
        def _dl_json(jf: str) -> dict[str, Any] | None:
            try:
                local = Path(hf_hub_download(repo, jf, revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl")))
                obj = json.loads(local.read_text(encoding="utf-8", errors="replace"))
                if isinstance(obj, dict):
                    obj.setdefault("id", jf)
                    return obj
            except Exception:
                return None
            return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as dl_ex:
            for obj in dl_ex.map(_dl_json, selected):
                if obj is not None:
                    if not cols_j:
                        cols_j = list(obj.keys())
                    rows_j.append(obj)
        return rows_j, total_files, cols_j

    if len(selected) > 30:
        rng_copy = random.Random(rng.randint(0, 2**63))
        rng_copy.shuffle(selected)
        selected = selected[:20]

    # Reservoir sampling across all lines so memory stays bounded at 5,000 rows
    reservoir: list[dict[str, Any]] = []
    seen = 0
    cols_seen: list[str] = []

    def add_obj(obj: Any) -> None:
        nonlocal seen, cols_seen
        if not isinstance(obj, dict):
            return
        if not cols_seen:
            cols_seen = list(obj.keys())
        seen += 1
        if len(reservoir) < MAX_ROWS_PER_SOURCE:
            reservoir.append(obj)
        else:
            j = rng.randint(0, seen - 1)
            if j < MAX_ROWS_PER_SOURCE:
                reservoir[j] = obj

    for jf in selected:
        local = Path(hf_hub_download(repo, jf, revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl")))
        opener = gzip.open if jf.endswith(".gz") else open
        with opener(local, "rt", encoding="utf-8", errors="replace") as f:
            if jf.endswith((".jsonl", ".jsonl.gz")):
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        add_obj(json.loads(line))
                    except Exception:
                        continue
            else:
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        for item in data:
                            add_obj(item)
                    elif isinstance(data, dict):
                        # Could be a single task dict or {split: [...]}
                        added_list = False
                        for v in data.values():
                            if isinstance(v, list) and v and isinstance(v[0], dict):
                                for item in v:
                                    add_obj(item)
                                added_list = True
                        if not added_list:
                            add_obj(data)
                except Exception:
                    continue
    return reservoir, seen, cols_seen


def load_csv_sampled(
    repo: str,
    rev: str,
    csv_files: list[str],
    rng: random.Random,
    token: str | None,
    tmp_dir: Path,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    reservoir: list[dict[str, Any]] = []
    seen = 0
    cols_seen: list[str] = []
    for cf in csv_files[:20]:
        local = Path(hf_hub_download(repo, cf, revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl")))
        delim = "\t" if cf.endswith(".tsv") else ","
        with open(local, "rt", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            if reader.fieldnames and not cols_seen:
                cols_seen = list(reader.fieldnames)
            for row in reader:
                seen += 1
                if len(reservoir) < MAX_ROWS_PER_SOURCE:
                    reservoir.append(dict(row))
                else:
                    j = rng.randint(0, seen - 1)
                    if j < MAX_ROWS_PER_SOURCE:
                        reservoir[j] = dict(row)
    return reservoir, seen, cols_seen


def load_harbor_dir_sampled(
    repo: str,
    rev: str,
    instr_files: list[str],
    all_files: list[str],
    rng: random.Random,
    token: str | None,
    tmp_dir: Path,
) -> tuple[list[dict[str, Any]], int, list[str]]:
    # Group by task directory (prefer instruction.md > task.yaml > task.toml)
    by_dir: dict[str, str] = {}
    for f in instr_files:
        d = str(Path(f).parent)
        name = Path(f).name.lower()
        prev = by_dir.get(d)
        if prev is None or (name == "instruction.md" and not prev.lower().endswith("instruction.md")):
            by_dir[d] = f

    # Map dir -> dockerfile if present
    docker_by_dir: dict[str, str] = {}
    for f in all_files:
        if Path(f).name.lower() == "dockerfile":
            p = Path(f)
            docker_by_dir[str(p.parent)] = f
            docker_by_dir[str(p.parent.parent)] = f

    dirs = sorted(by_dir.keys())
    total = len(dirs)
    if total > MAX_ROWS_PER_SOURCE:
        dirs = sorted(rng.sample(dirs, MAX_ROWS_PER_SOURCE))

    rows: list[dict[str, Any]] = []
    for d in dirs:
        f = by_dir[d]
        try:
            local = Path(hf_hub_download(repo, f, revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl")))
            raw = local.read_text(encoding="utf-8", errors="replace").strip()
            if f.lower().endswith((".yaml", ".yml")):
                data = yaml.safe_load(raw) or {}
                text = str(data.get("instruction") or data.get("prompt") or raw) if isinstance(data, dict) else raw
            else:
                text = raw
            row: dict[str, Any] = {"id": d, "instruction": text}
            if d in docker_by_dir:
                df_local = Path(hf_hub_download(repo, docker_by_dir[d], revision=rev, repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl")))
                row["dockerfile"] = df_local.read_text(encoding="utf-8", errors="replace").strip()[:8000]
            rows.append(row)
        except Exception:
            continue
    return rows, total, ["id", "instruction", "dockerfile"]


def load_github_source(src: dict[str, Any], rng: random.Random, tmp_dir: Path) -> tuple[list[dict[str, Any]], int, list[str]]:
    repo = src["repo"]
    rev = src["revision"]
    url = f"https://codeload.github.com/{repo}/tar.gz/{rev}"
    req = urllib.request.Request(url, headers={"User-Agent": "seedtasks-builder"})
    tar_path = tmp_dir / "repo.tar.gz"
    with urllib.request.urlopen(req, timeout=120) as resp:
        tar_path.write_bytes(resp.read())

    extract_dir = tmp_dir / "repo"
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_dir)

    all_files = sorted(p for p in extract_dir.rglob("*") if p.is_file())
    rows: list[dict[str, Any]] = []
    cols_seen: list[str] = []

    # 1. Look for parquet / jsonl / csv / tsv data files inside repo
    data_files = [
        p for p in all_files
        if p.suffix.lower() in (".parquet", ".jsonl", ".json", ".csv", ".tsv")
        and p.name.lower() not in ("package.json", "tsconfig.json", "pyproject.toml", "manifest.json")
        and not any(part.startswith(".") for part in p.parts)
    ]

    for p in data_files:
        suf = p.suffix.lower()
        try:
            if suf == ".parquet":
                tbl = pq.read_table(p)
                if not cols_seen:
                    cols_seen = tbl.schema.names
                rows.extend(tbl.to_pylist())
            elif suf == ".jsonl":
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            if not cols_seen:
                                cols_seen = list(obj.keys())
                            rows.append(obj)
            elif suf == ".json":
                obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                    if not cols_seen:
                        cols_seen = list(obj[0].keys())
                    rows.extend(obj)
            elif suf in (".csv", ".tsv"):
                delim = "\t" if suf == ".tsv" else ","
                with open(p, "rt", encoding="utf-8", errors="replace", newline="") as f:
                    reader = csv.DictReader(f, delimiter=delim)
                    if reader.fieldnames and not cols_seen:
                        cols_seen = list(reader.fieldnames)
                    for r in reader:
                        rows.append(dict(r))
        except Exception:
            continue

    # EnvCommons/ADME and EnvCommons/BioActive fetch TDC datasets from Harvard Dataverse
    if not rows and src["slug"] == "envcommons_adme":
        adme_specs = [
            ("Lipophilicity_AstraZeneca", 4259595, "Lipophilicity", "LogP"),
            ("Solubility_AqSolDB", 4259610, "Aqueous Solubility", "log(mol/L)"),
            ("PPBR_AZ", 6413140, "Plasma Protein Binding Rate", "%"),
            ("Caco2_Wang", 4259569, "Caco-2 Permeability", "log cm/s"),
            ("Clearance_Hepatocyte_AZ", 4266187, "Hepatocyte Clearance", "uL/min/10^6 cells"),
            ("Clearance_Microsome_AZ", 4266186, "Microsome Clearance", "uL/min/mg"),
            ("VDss_Lombardo", 4267387, "Volume of Distribution", "L/kg"),
            ("Half_Life_Obach", 4266799, "Half-Life", "hr"),
        ]
        per_ds = 125
        for ds_name, dv_id, prop_name, units in adme_specs:
            req_tdc = urllib.request.Request(
                f"https://dataverse.harvard.edu/api/access/datafile/{dv_id}",
                headers={"User-Agent": "seedtasks-builder"},
            )
            text = urllib.request.urlopen(req_tdc, timeout=60).read().decode("utf-8", errors="replace")
            reader = csv.DictReader(io.StringIO(text), delimiter="\t")
            ds_rows = [r for r in reader if (r.get("Drug") or "").strip()]
            if len(ds_rows) > per_ds:
                ds_rows = rng.sample(ds_rows, per_ds)
            for idx_r, r in enumerate(ds_rows):
                smiles = (r.get("Drug") or "").strip()
                rows.append({
                    "id": f"{ds_name}:{idx_r}",
                    "question": (
                        f"You are a molecular property prediction expert.\n\n"
                        f"Given the molecule with SMILES notation: {smiles}\n\n"
                        f"Predict its {prop_name} in units of {units}.\n"
                        f"Provide a single numerical prediction."
                    ),
                })
        cols_seen = ["id", "question"]
    elif not rows and src["slug"] == "envcommons_bioactive":
        req_tdc = urllib.request.Request(
            "https://dataverse.harvard.edu/api/access/datafile/4259593",
            headers={"User-Agent": "seedtasks-builder"},
        )
        text = urllib.request.urlopen(req_tdc, timeout=60).read().decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text), delimiter="\t")
        seen_smiles: set[str] = set()
        hiv_rows = []
        for r in reader:
            sm = (r.get("Drug") or "").strip()
            if sm and sm not in seen_smiles:
                seen_smiles.add(sm)
                hiv_rows.append(sm)
        if len(hiv_rows) > 1000:
            hiv_rows = rng.sample(hiv_rows, 1000)
        for idx_r, smiles in enumerate(hiv_rows):
            rows.append({
                "id": f"hiv:{idx_r}",
                "question": (
                    f"You are a drug discovery expert specializing in bioactivity prediction.\n\n"
                    f"Given the molecule with SMILES notation: {smiles}\n\n"
                    f"Predict whether this molecule is active (1) or inactive (0) against "
                    f"HIV replication. Active compounds inhibit HIV replication in vitro.\n\n"
                    f"Classes: 0 = inactive, 1 = active\n\n"
                    f"Provide your prediction as 0 or 1."
                ),
            })
        cols_seen = ["id", "question"]

    # Special fallback for procedural EnvCommons repos (e.g. EnigmaDecrypt) that have README/code but no static data files
    if not rows and "enigma" in src["slug"]:
        readme = next((p for p in all_files if p.name.lower() == "readme.md"), None)
        rtxt = readme.read_text(encoding="utf-8", errors="replace")[:4000] if readme else ""
        # Generate 500 procedural task specs L1..L5 x 100 seeds
        for level in range(1, 6):
            for seed in range(100):
                rows.append({
                    "id": f"L{level}-{seed}",
                    "instruction": (
                        f"EnigmaDecrypt task `L{level}-{seed}` (level {level}, seed {seed}).\n"
                        f"Decrypt the Enigma-encrypted ciphertext generated by EnvCommons/EnigmaDecrypt@{rev[:8]} "
                        f"for task ID `L{level}-{seed}` using computational cryptanalysis.\n\n"
                        f"## Environment Reference\n{rtxt}"
                    ),
                })
        cols_seen = ["id", "instruction"]

    total = len(rows)
    if total > MAX_ROWS_PER_SOURCE:
        idxs = sorted(rng.sample(range(total), MAX_ROWS_PER_SOURCE))
        rows = [rows[i] for i in idxs]
    return rows, total, cols_seen


def process_one_source(
    src: dict[str, Any],
    s3_prefix: str,
    token: str | None,
    force: bool = False,
) -> dict[str, Any]:
    slug = src["slug"]
    fs, root_path = fsspec.core.url_to_fs(s3_prefix)
    per_dir = f"{root_path.rstrip('/')}/per_source"
    pq_path = f"{per_dir}/{slug}.parquet"
    meta_path = f"{per_dir}/{slug}.meta.json"

    if not force and fs.exists(meta_path) and fs.exists(pq_path):
        try:
            existing = json.loads(fs.cat_file(meta_path).decode("utf-8"))
            if existing.get("status") == "ok" and existing.get("kept_rows", 0) > 0:
                log.info("[%s] SKIP (already built: %d rows)", slug, existing["kept_rows"])
                return existing
        except Exception:
            pass

    rng = source_rng(slug)
    api = HfApi(token=token)
    meta: dict[str, Any] = {
        "slug": slug,
        "source": src["label"],
        "repo": src["repo"],
        "revision": src["revision"],
        "subset": src.get("subset"),
        "license": src["license"],
        "agentic": src["agentic"],
        "sft_tasks_only": src["sft_tasks_only"],
        "grader": src["grader"],
        "seed": MASTER_SEED,
        "status": "pending",
        "total_rows": 0,
        "kept_rows": 0,
        "dropped_empty": 0,
        "columns_seen": [],
        "notes": "",
    }

    try:
        with tempfile.TemporaryDirectory(prefix=f"seed_{slug[:24]}_") as td:
            tmp_dir = Path(td)
            if src["kind"] == "gh":
                raw_rows, total_rows, cols_seen = load_github_source(src, rng, tmp_dir)
            elif "dataworld" in slug:
                top_entries = list(api.list_repo_tree(src["repo"], revision=src["revision"], repo_type="dataset", recursive=False))
                task_dirs = sorted(
                    e.path for e in top_entries
                    if hasattr(e, "path") and e.path.startswith("dataworld-")
                )
                total_rows = len(task_dirs)
                if total_rows > MAX_ROWS_PER_SOURCE:
                    task_dirs = sorted(rng.sample(task_dirs, MAX_ROWS_PER_SOURCE))
                meta["notes"] = f"hf_layout=dataworld_shallow, dirs={total_rows}"
                raw_rows = []
                def _dl_dw(d: str) -> dict[str, Any] | None:
                    try:
                        ip = hf_hub_download(src["repo"], f"{d}/instruction.md", revision=src["revision"], repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl"))
                        row_d: dict[str, Any] = {"id": d, "instruction": Path(ip).read_text(encoding="utf-8", errors="replace").strip()}
                        try:
                            dp = hf_hub_download(src["repo"], f"{d}/environment/Dockerfile", revision=src["revision"], repo_type="dataset", token=token, local_dir=str(tmp_dir / "dl"))
                            row_d["dockerfile"] = Path(dp).read_text(encoding="utf-8", errors="replace").strip()[:8000]
                        except Exception:
                            pass
                        return row_d
                    except Exception:
                        return None
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as dl_ex:
                    for item in dl_ex.map(_dl_dw, task_dirs):
                        if item:
                            raw_rows.append(item)
                cols_seen = ["id", "instruction", "dockerfile"]
            else:
                all_files = api.list_repo_files(src["repo"], revision=src["revision"], repo_type="dataset")
                kind, matched = pick_hf_files(all_files, src.get("subset"))
                meta["notes"] = f"hf_layout={kind}, matched_files={len(matched)}"
                if kind == "parquet":
                    raw_rows, total_rows, cols_seen = load_parquet_sampled(
                        src["repo"], src["revision"], matched, rng, token, tmp_dir
                    )
                elif kind == "jsonl":
                    raw_rows, total_rows, cols_seen = load_jsonl_sampled(
                        src["repo"], src["revision"], matched, rng, token, tmp_dir
                    )
                elif kind == "csv":
                    raw_rows, total_rows, cols_seen = load_csv_sampled(
                        src["repo"], src["revision"], matched, rng, token, tmp_dir
                    )
                elif kind == "harbor_dir":
                    raw_rows, total_rows, cols_seen = load_harbor_dir_sampled(
                        src["repo"], src["revision"], matched, all_files, rng, token, tmp_dir
                    )
                else:
                    raise RuntimeError(f"Unsupported HF file layout ({kind}); sample files: {matched[:10]}")

            meta["total_rows"] = total_rows
            meta["columns_seen"] = cols_seen[:40]

            out_rows: list[dict[str, str]] = []
            dropped_empty = 0
            harness_rng = source_rng(f"{slug}:harness")
            rev_str = f"{src['repo']}@{src['revision']}"

            for idx, r in enumerate(raw_rows):
                task_text, env_json, rid = render_generic_row(r, src)
                if not task_text or len(task_text.strip()) < 5:
                    dropped_empty += 1
                    continue
                harness = harness_rng.choice(HARNESSES) if src["agentic"] else ""
                backend = "daytona:data" if src["agentic"] else ""
                task_id = f"{slug}:{rid}" if rid else f"{slug}:{idx}"
                out_rows.append({
                    "TASK": task_text,
                    "SOURCE": src["label"],
                    "MODEL": "",
                    "HARNESS": harness,
                    "RESPONSE": "",
                    "GRADER": src["grader"],
                    "LICENSE": src["license"],
                    "TASK_ID": task_id,
                    "BACKEND": backend,
                    "REVISION": rev_str,
                    "ENV_SPEC": env_json if src["agentic"] else "",
                })

            meta["kept_rows"] = len(out_rows)
            meta["dropped_empty"] = dropped_empty
            if out_rows:
                meta["sample_task_preview"] = out_rows[0]["TASK"][:300]
                meta["harness_counts"] = {
                    h: sum(1 for x in out_rows if x["HARNESS"] == h)
                    for h in ("pi", "opencode", "")
                    if any(x["HARNESS"] == h for x in out_rows)
                }
                tbl = pa.Table.from_pylist(out_rows, schema=SCHEMA)
                local_pq = tmp_dir / f"{slug}.parquet"
                pq.write_table(tbl, local_pq, compression="zstd")
                fs.makedirs(per_dir, exist_ok=True)
                fs.put_file(str(local_pq), pq_path)
                meta["status"] = "ok"
            else:
                meta["status"] = "empty"
                meta["notes"] += "; 0 non-empty tasks rendered"
    except Exception as e:
        meta["status"] = "error"
        meta["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        meta["traceback"] = traceback.format_exc()[-1000:]
        log.error("[%s] FAILED: %s", slug, meta["error"])

    fs.makedirs(per_dir, exist_ok=True)
    with fs.open(meta_path, "wb") as f:
        f.write(json.dumps(meta, indent=2).encode("utf-8"))

    log.info(
        "[%s] %s | kept=%d / total=%d (dropped=%d) | %s",
        slug, meta["status"], meta["kept_rows"], meta["total_rows"], meta["dropped_empty"], meta.get("notes", ""),
    )
    return meta


def merge_and_publish(
    sources: list[dict[str, Any]],
    s3_prefix: str,
    hf_repo: str | None,
    token: str | None,
    exclude_slugs: set[str],
) -> None:
    fs, root_path = fsspec.core.url_to_fs(s3_prefix)
    per_dir = f"{root_path.rstrip('/')}/per_source"
    tables: list[pa.Table] = []
    manifest: list[dict[str, Any]] = []

    for src in sources:
        slug = src["slug"]
        if slug in exclude_slugs:
            continue
        meta_path = f"{per_dir}/{slug}.meta.json"
        pq_path = f"{per_dir}/{slug}.parquet"
        if not fs.exists(meta_path):
            manifest.append({
                "source": src["label"],
                "slug": slug,
                "repo": src["repo"],
                "revision": src["revision"],
                "status": "missing",
                "kept_rows": 0,
                "total_rows": 0,
                "seed": MASTER_SEED,
                "license": src["license"],
                "agentic": src["agentic"],
                "notes": "not built",
            })
            continue
        meta = json.loads(fs.cat_file(meta_path).decode("utf-8"))
        manifest.append(meta)
        if meta.get("status") == "ok" and fs.exists(pq_path):
            with fs.open(pq_path, "rb") as f:
                tables.append(pq.read_table(f))

    if not tables:
        raise RuntimeError("No per-source parquets found to merge!")

    merged = pa.concat_tables(tables)
    log.info("Merged %d tables -> %d total rows", len(tables), merged.num_rows)

    with tempfile.TemporaryDirectory(prefix="seed_merge_") as td:
        td_path = Path(td)
        out_pq = td_path / "seed_tasks.parquet"
        out_manifest_json = td_path / "manifest.json"
        out_manifest_csv = td_path / "manifest.csv"

        pq.write_table(merged, out_pq, compression="zstd")
        out_manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        csv_fields = ["source", "repo", "revision", "kept_rows", "total_rows", "seed", "license", "agentic", "status", "notes"]
        with open(out_manifest_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            w.writeheader()
            for m in manifest:
                w.writerow(m)

        fs.put_file(str(out_pq), f"{root_path.rstrip('/')}/seed_tasks.parquet")
        fs.put_file(str(out_manifest_json), f"{root_path.rstrip('/')}/manifest.json")
        fs.put_file(str(out_manifest_csv), f"{root_path.rstrip('/')}/manifest.csv")
        log.info("Wrote merged outputs to %s", s3_prefix)

        if hf_repo:
            if not token:
                raise RuntimeError("HF upload requested but no HF token available")
            api = HfApi(token=token)
            api.create_repo(hf_repo, repo_type="dataset", private=True, exist_ok=True)
            api.upload_file(path_or_fileobj=str(out_pq), path_in_repo="data/seed_tasks.parquet", repo_id=hf_repo, repo_type="dataset")
            api.upload_file(path_or_fileobj=str(out_manifest_json), path_in_repo="manifest.json", repo_id=hf_repo, repo_type="dataset")
            api.upload_file(path_or_fileobj=str(out_manifest_csv), path_in_repo="manifest.csv", repo_id=hf_repo, repo_type="dataset")
            log.info("Uploaded private HF dataset to %s", hf_repo)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="sources.json")
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--public-only", action="store_true")
    parser.add_argument("--skip-evals", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cap", type=int, default=5000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--hf-repo", default=None)
    args = parser.parse_args()

    global MAX_ROWS_PER_SOURCE
    MAX_ROWS_PER_SOURCE = args.cap
    log.info("MAX_ROWS_PER_SOURCE=%d", MAX_ROWS_PER_SOURCE)

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    token = get_hf_token()
    log.info("Loaded %d sources (hf_token_present=%s)", len(sources), bool(token))

    selected = sources
    if args.public_only:
        selected = [s for s in selected if not s.get("needs_hf_token")]
    if args.skip_evals:
        selected = [s for s in selected if not s.get("is_eval")]
    if args.only:
        want = set(args.only)
        selected = [s for s in selected if s["slug"] in want or s["label"] in want]
    if args.exclude:
        excl = set(args.exclude)
        selected = [s for s in selected if s["slug"] not in excl and s["label"] not in excl]

    if selected and not (args.merge and args.only == []):
        log.info("Processing %d sources with %d workers...", len(selected), args.workers)
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one_source, s, args.s3_prefix, token, args.force): s["slug"] for s in selected}
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())

        ok = [r for r in results if r["status"] == "ok"]
        bad = [r for r in results if r["status"] != "ok"]
        total_kept = sum(r["kept_rows"] for r in ok)
        log.info("=== BUILD SUMMARY: ok=%d failed/empty=%d total_kept=%d ===", len(ok), len(bad), total_kept)
        for b in bad:
            log.warning("  BAD [%s] status=%s err=%s notes=%s", b["slug"], b["status"], b.get("error", ""), b.get("notes", ""))

    if args.merge:
        merge_and_publish(sources, args.s3_prefix, args.hf_repo, token, set(args.exclude))


if __name__ == "__main__":
    main()
