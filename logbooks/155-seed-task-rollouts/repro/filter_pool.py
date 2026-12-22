#!/usr/bin/env python3
"""Filter the v4 seed-task pool, join Atlas license lineage, and write the rollout shard manifest.

Pipeline step 1 of the seed-task rollout program (marin-logbooks#155):

1. Verify that only fuzzed variants of the eval families are present. Rows that
   match an original benchmark label, rows under a fuzzed label that lack the
   fuzz markers, and fuzzed rows that overlap an original benchmark item are
   removed and counted.
2. Map each pool source to its Atlas source id (explicit table, never guessed)
   and copy the Atlas license receipt, verdict, and lineage. Sources with no
   Atlas entry carry the pool LICENSE and a null Atlas id; mapped sources whose
   Atlas entry has no license receipt also fall back to the pool LICENSE.
3. Cover every runnable task and teacher pair once with seed 20261222 in eight
   passes, and write the shard manifest.

Reads and writes S3 through the job's ambient fsspec/S3 configuration; runs as
an in-region Iris CPU job on cw-rno2a.
"""

from __future__ import annotations

import argparse
import collections
import csv
import dataclasses
import datetime as dt
import hashlib
import io
import json
import logging
import math
import random
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.licenses import LicenseReceipt
from fuzz_evals import EVAL_SPECS, load_original_eval_texts, normalize_text, shingles, token_set
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pool_filter")

PROGRAM_SEED = 20261222
SHARD_TARGET = 2000
# One neutral tokenizer measures every prompt; a 10% margin covers per-teacher
# tokenizer differences. Raw counts are kept beside the estimate. Token counts are
# informational: the cross product assigns every task to every teacher.
TOKEN_SAFETY = 1.10
TOKENIZER_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
TOKENIZER_REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"

ATLAS_URL = "https://atlas.oa.dev/api/sources"
POOL_PARQUET = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/seed_tasks.parquet"
POOL_MANIFEST = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/manifest.csv"
OUTPUT_PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"

MARIN_TEACHER_CONFIG_REVISION = "4308e862ae4921209fb2fa90a465f8145ea10e90"
TEACHER_CONFIG_DIR = "experiments/evaluation/serve/models"

# Explicit pool-source -> Atlas source id map. Keys are pool manifest slugs, so a
# fuzzed source inherits the license lineage of the source it was fuzzed from.
# Every value is an id that exists in the live catalog; the job fails loudly if
# one disappears instead of guessing a replacement.
ATLAS_SOURCE_MAP: dict[str, tuple[str, str]] = {
    "openswe_oss": (
        "TaskTrove:GAIR__OpenSWE__openswe_oss",
        "pool rows are the TaskTrove GAIR OpenSWE release",
    ),
    "swe_rebench_v2_1": (
        "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
        "same upstream dataset and revision (2e60e03b38381e916f7a57c05b25e4ce5d98de9c)",
    ),
    "calibforge": (
        "TaskTrove:smartie-calibforge-rebuilt-v1",
        "same rebuilt Calibforge release (1,294 tasks)",
    ),
    "tasktrove_laion_toolscale_v4": ("TaskTrove:laion__toolscale-v4", "exact Atlas id"),
    "tasktrove_laion_nemotron_gym_instruction_following_citation_v2": (
        "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
        "exact Atlas id",
    ),
    "tasktrove_laion_nemotron_gym_instruction_following_freeform_v2": (
        "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
        "exact Atlas id",
    ),
    "tasktrove_laion_nemotron_gym_arc_agi_python_inductive_v2": (
        "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2",
        "exact Atlas id",
    ),
    "facet_terminal_facet_terminal_facet_terminal_tasks_6k": (
        "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
        "exact Atlas id",
    ),
    "marcusm117_proofnet_verified": (
        "marcusm117:ProofNet-Verified",
        "Atlas id for the same source; the pool label uses a slash separator",
    ),
}


@dataclasses.dataclass(frozen=True)
class Teacher:
    slug: str
    name: str
    repo: str
    revision: str
    license: str
    max_context: int
    region: str
    config_path: str
    service_name: str


TEACHERS: tuple[Teacher, ...] = (
    Teacher(
        "deepseek-v4.1-flash-1214",
        "DeepSeek V4.1 Flash 1214",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "1589ebaad349c28fa53ee02584ff0b48c1728522",
        "mit",
        262_144,
        "cw-rno2a",
        f"{TEACHER_CONFIG_DIR}/deepseek-ai/DeepSeek-V4.1-Flash-1214.yaml",
        service_name="deepseek-v4.1-flash-1214",
    ),
    Teacher(
        "amazon-ergo-1.0",
        "Amazon Ergo 1.0",
        "Amazon-FMR/Ergo",
        "6c3135eb42c8ef2ae46eb693e1a503f57432ff26",
        "amazon-ergo-open-weight-license",
        262_144,
        "cw-rno2a",
        f"{TEACHER_CONFIG_DIR}/Amazon-FMR/Ergo.yaml",
        service_name="amazon-ergo-1.0",
    ),
    Teacher(
        "mistral-5-flash-preview",
        "Mistral 5 Flash Preview",
        "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "418b84aa0a1f4c912fe220f544f515a44b259389",
        "mistral-5-ecosystem-open-weight-license",
        262_144,
        "cw-rno2a",
        f"{TEACHER_CONFIG_DIR}/mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml",
        service_name="mistral-5-flash-preview",
    ),
    Teacher(
        "kimi-k3.1-pro-reap50",
        "Kimi K3.1 Pro REAP-50",
        "penfever/Kimi-K3.1-Pro-REAP50",
        "5bab385893e7480668371cf8ac2e6b4b92fe4b9e",
        "kimi-k3.1-pro-license",
        262_144,
        "cw-rno2a",
        f"{TEACHER_CONFIG_DIR}/penfever/Kimi-K3.1-Pro-REAP50.yaml",
        service_name="kimi-k3.1-pro-reap50-h100",
    ),
    Teacher(
        "muse-spark-open-nvfp4",
        "Muse Spark Open NVFP4",
        "unsloth/Muse-Spark-Open-816B-A42B-NVFP4",
        "fc6908f53c6882d4ec48fca5ba144e41d21e1f92",
        "muse-model-license",
        131_072,
        "cw-us-east-02a",
        f"{TEACHER_CONFIG_DIR}/unsloth/Muse-Spark-Open-816B-A42B-NVFP4.yaml",
        service_name="muse-spark-open-816b-a42b-nvfp4-h100",
    ),
    Teacher(
        "inkling-2-small",
        "Inkling 2 Small",
        "thinkingmachines/Inkling-2-Small",
        "885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        "apache-2.0",
        131_072,
        "cw-us-east-02a",
        f"{TEACHER_CONFIG_DIR}/thinkingmachines/Inkling-2-Small-H100.yaml",
        service_name="inkling-2-small-h100",
    ),
    Teacher(
        "glm-5.3-awq-int4",
        "GLM-5.3 AWQ INT4",
        "cyankiwi/GLM-5.3-AWQ-INT4",
        "d56665c74c8d6bf64e96197eb46318b62a38d184",
        "glm-5.3-license",
        131_072,
        "cw-us-west-01a",
        f"{TEACHER_CONFIG_DIR}/cyankiwi/GLM-5.3-AWQ-INT4.yaml",
        service_name="glm-5.3-awq-int4",
    ),
    Teacher(
        "tencent-hy4-nvfp4",
        "Tencent Hy4 NVFP4",
        "RedHatAI/Hy4-NVFP4",
        "88e74418d42f061b06c2b99e23e5a0a8df9c1fa3",
        "tencent-hy-license",
        98_304,
        "cw-us-west-01a",
        f"{TEACHER_CONFIG_DIR}/RedHatAI/Hy4-NVFP4.yaml",
        service_name="hy4-nvfp4-h100",
    ),
)

WEBUNIVERSE_SLUG = "webuniverse_nsl_webuniverse_env"
UNFIXABLE_STATE = "UNFIXABLE"
# Sources whose rows did run in their live check without a shipped image or
# Dockerfile. They stay in the cross product with a dedicated runner; the
# standard shard driver refuses a type=missing environment.
SPECIAL_RUNNERS = {
    "nvidia_nemotron_rl_sysbench_v1": "sysbench-default",
    "alibaba_nlp_open_deepresearch": "odr-live-search",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_source(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def pool_task_keys(columns: dict[str, list[Any]]) -> list[str]:
    """Return a unique, stable key for every pool row.

    TASK_ID repeats in the v4 pool on distinct tasks. A unique id keeps its
    TASK_ID; a repeated id gets a content-hash suffix so (task, teacher) coverage
    and resume remain unambiguous.
    """
    task_ids = columns["TASK_ID"]
    counts = collections.Counter(task_ids)
    key_counts: collections.Counter[str] = collections.Counter()
    keys: list[str] = []
    payload_fields = ("TASK", "SOURCE", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR", "GRADER", "REVISION", "HARNESS")
    for index, task_id in enumerate(task_ids):
        if counts[task_id] == 1:
            keys.append(task_id)
            continue
        payload = json.dumps([columns[name][index] or "" for name in payload_fields], ensure_ascii=False)
        digest = sha256_bytes(payload.encode("utf-8"))[:12]
        base = f"{task_id}#{digest}"
        occurrence = key_counts[base]
        key_counts[base] += 1
        keys.append(base if occurrence == 0 else f"{base}-{occurrence + 1:02d}")
    if len(set(keys)) != len(keys):
        raise ValueError("Derived pool task keys are not unique")
    return keys


def environment_format(environment: str) -> str:
    """Classify an agentic ENVIRONMENT as runnable or not.

    Most sources store a JSON object with type image or dockerfile. WebUniverse-Env
    stores a raw Dockerfile string. An empty environment, an explicit ``missing``
    type, or an object without its declared payload is not runnable.
    """
    text = (environment or "").strip()
    if not text:
        return "missing"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return "dockerfile_text" if text.upper().startswith("FROM") else "invalid"
    if not isinstance(parsed, dict):
        return "invalid"
    kind = parsed.get("type")
    if kind == "dockerfile" and parsed.get("dockerfile"):
        return "json_dockerfile"
    if kind == "image" and parsed.get("image"):
        return "json_image"
    return "missing" if kind == "missing" else "invalid"


def fetch_atlas(url: str) -> tuple[dict[str, Any], bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": "marin-pool-filter/1.0"})
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                raw = response.read()
            return json.loads(raw), raw
        except Exception as error:  # network errors are retried, then the job fails
            last_error = error
            log.warning("Atlas fetch attempt %d failed: %s", attempt + 1, error)
    raise RuntimeError(f"Could not fetch the live Atlas catalog: {last_error}")


def read_manifest(path: str) -> list[dict[str, Any]]:
    fs, fs_path = fsspec.core.url_to_fs(path)
    with fs.open(fs_path, "rb") as handle:
        text = handle.read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    return [row for row in rows if (row.get("status") or "").strip()]


def classify_receipt(receipt: dict[str, Any] | None) -> tuple[str | None, list[str], str | None]:
    """Return (Atlas verdict, usable license ids, compact lineage JSON)."""
    if not receipt:
        return None, [], None
    parsed = LicenseReceipt.model_validate(receipt)
    usable = [item for item in parsed.license_ids if item != "missing"]
    lineage = {
        "source_id": parsed.source_id,
        "dataset_id": parsed.dataset_id,
        "revision": parsed.revision,
        "resolver_version": parsed.resolver_version,
        "resolved_at": parsed.resolved_at,
        "resolved_source": parsed.resolved_source.model_dump() if parsed.resolved_source else None,
        "wrapper_chain": [item.model_dump() for item in parsed.wrapper_chain],
        "decisions": [item.model_dump() for item in parsed.decisions],
        "license_ids": list(parsed.license_ids),
        "classification": parsed.classification.value,
    }
    return parsed.classification.value, usable, json.dumps(lineage, sort_keys=True)


def fused_markers(slug: str, original_label: str, row: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check the fuzz markers written by fuzz_evals.py / fuzz_webuniverse.py."""
    failures = []
    if row["SOURCE"] != f"{original_label} (fuzzed)":
        failures.append("source_label")
    if slug == WEBUNIVERSE_SLUG:
        if "Fuzzed variant" not in (row["GRADER"] or ""):
            failures.append("grader_marker")
        if "+synth:" not in (row["REVISION"] or ""):
            failures.append("revision_marker")
    else:
        if "_fuzzed:" not in (row["TASK_ID"] or ""):
            failures.append("task_id_marker")
        if "+fuzzed:" not in (row["REVISION"] or ""):
            failures.append("revision_marker")
        if "[fuzzed variant via" not in (row["GRADER"] or ""):
            failures.append("grader_marker")
    return not failures, failures


def eval_check(
    table_rows: dict[str, list[Any]],
    fuzzed_sources: dict[str, str],
    repro_dir: Path,
) -> tuple[dict[int, str], dict[str, Any]]:
    """Verify the eval rule and return (removal reason by row index, audit)."""
    source_rows = table_rows["SOURCE"]
    removed: dict[int, str] = {}
    details = []
    originals_by_slug = {}
    sources_meta = {item["slug"]: item for item in json.loads((repro_dir / "sources.json").read_text(encoding="utf-8"))}
    for slug in EVAL_SPECS:
        if slug not in sources_meta:
            raise ValueError(f"Eval slug {slug} is missing from sources.json")
        originals_by_slug[slug] = sources_meta[slug]["label"]

    original_norms = {normalized_source(label): slug for slug, label in originals_by_slug.items()}
    for index, source in enumerate(source_rows):
        if normalized_source(source) in original_norms:
            removed[index] = "original_label"

    for slug, original_label in sorted(fuzzed_sources.items()):
        indices = [index for index, source in enumerate(source_rows) if source == f"{original_label} (fuzzed)"]
        marker_failures = collections.Counter()
        failed_indices = []
        for index in indices:
            row = {name: table_rows[name][index] for name in table_rows}
            passed, failures = fused_markers(slug, original_label, row)
            if not passed:
                failed_indices.append(index)
                removed[index] = "fuzz_marker_failed"
                marker_failures.update(failures)
        originals_loaded = 0
        contaminated = 0
        decontam_checked = slug != WEBUNIVERSE_SLUG
        if decontam_checked:
            source_meta = sources_meta[slug]
            original_texts = load_original_eval_texts(source_meta)
            originals_loaded = len(original_texts)
            if originals_loaded == 0:
                raise ValueError(f"Could not load any original items for {slug}; the eval rule cannot be verified")
            cjk = bool(EVAL_SPECS[slug].get("cjk"))
            original_shingles: set[str] = set()
            original_sets = []
            original_norms_text = set()
            for text in original_texts:
                original_shingles.update(shingles(text, cjk))
                candidate_set = token_set(text, cjk)
                if candidate_set:
                    original_sets.append(candidate_set)
                original_norms_text.add(normalize_text(text))
            for index in indices:
                text = table_rows["TASK"][index] or ""
                is_contaminated = normalize_text(text) in original_norms_text
                if not is_contaminated:
                    candidate_shingles = shingles(text, cjk)
                    is_contaminated = bool(candidate_shingles and (candidate_shingles & original_shingles))
                if not is_contaminated:
                    candidate_set = token_set(text, cjk)
                    if candidate_set:
                        for reference in original_sets:
                            intersection = len(candidate_set & reference)
                            if intersection and intersection / len(candidate_set | reference) >= 0.40:
                                is_contaminated = True
                                break
                if is_contaminated:
                    contaminated += 1
                    removed.setdefault(index, "original_decontamination")
        details.append(
            {
                "slug": slug,
                "source": f"{original_label} (fuzzed)",
                "original_label": original_label,
                "rows": len(indices),
                "marker_failures": dict(marker_failures),
                "marker_failed_rows": len(set(failed_indices)),
                "originals_loaded": originals_loaded,
                "decontam_checked": decontam_checked,
                "decontam_flagged_rows": contaminated,
                "removed_rows": len([index for index in indices if index in removed]),
            }
        )

    originals_present = sum(1 for index, source in enumerate(source_rows) if normalized_source(source) in original_norms)
    reasons = collections.Counter(removed.values())
    audit = {
        "fuzzed_sources": details,
        "originals_present_rows": originals_present,
        "original_labels_checked": sorted(originals_by_slug.values()),
        "removed_rows": len(removed),
        "removed_by_reason": dict(sorted(reasons.items())),
        "method": (
            "Original-label rows are removed. Rows under a fuzzed label must carry that source's fuzz "
            "markers. For the seven eval families, the originals are loaded from their pinned sources and "
            "every fuzzed row is checked with the same 8-gram / CJK-12-character shingle and Jaccard>=0.40 "
            "rules fuzz_evals.py applied; any overlap is removed. WebUniverse-Env originals live in "
            "per-task archives, so its decontamination is not re-run here; marker checks still apply."
        ),
    }
    return removed, audit


def token_counts(tokenizer: Any, texts: list[str], batch_size: int = 2048) -> list[int]:
    counts: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False)
        counts.extend(len(item) for item in encoded["input_ids"])
        if start % (batch_size * 20) == 0:
            log.info("Tokenized %d / %d prompts", min(start + batch_size, len(texts)), len(texts))
    return counts


def assign_cross_product(slug: str, indices: list[int]) -> list[tuple[int, Teacher, int]]:
    """Cover every (task, teacher) pair once across eight seeded passes.

    Pass 1 gives each task one teacher by a seeded balanced assignment within the
    source. Passes 2 to 8 each give every task one teacher it has not had yet, in a
    seeded order, balancing each pass across teachers. No task is skipped for
    context length or for being agentic.
    """
    order_rng = random.Random(f"{PROGRAM_SEED}:{slug}:task-order")
    task_order = list(indices)
    order_rng.shuffle(task_order)

    pairs: list[tuple[int, Teacher, int]] = []
    used: dict[int, set[str]] = {index: set() for index in indices}

    pass_one_rng = random.Random(f"{PROGRAM_SEED}:{slug}:pass1")
    pass_one_order = list(TEACHERS)
    pass_one_rng.shuffle(pass_one_order)
    counts: collections.Counter[str] = collections.Counter()
    for index in task_order:
        chosen = min(pass_one_order, key=lambda teacher: (counts[teacher.slug], pass_one_order.index(teacher)))
        counts[chosen.slug] += 1
        used[index].add(chosen.slug)
        pairs.append((index, chosen, 1))

    for pass_number in range(2, 9):
        pass_rng = random.Random(f"{PROGRAM_SEED}:{slug}:pass{pass_number}")
        teacher_order = list(TEACHERS)
        pass_rng.shuffle(teacher_order)
        pass_task_order = list(indices)
        pass_rng.shuffle(pass_task_order)
        counts = collections.Counter()
        for index in pass_task_order:
            eligible = [teacher for teacher in teacher_order if teacher.slug not in used[index]]
            if not eligible:
                raise ValueError(f"Task {index} from {slug} has no unused teacher in pass {pass_number}")
            chosen = min(eligible, key=lambda teacher: (counts[teacher.slug], teacher_order.index(teacher)))
            counts[chosen.slug] += 1
            used[index].add(chosen.slug)
            pairs.append((index, chosen, pass_number))

    for index, teachers in used.items():
        if len(teachers) != len(TEACHERS):
            raise ValueError(f"Task {index} from {slug} did not cover every teacher")
    if len(pairs) != len(indices) * len(TEACHERS):
        raise ValueError(f"{slug}: {len(pairs)} pairs for {len(indices)} tasks")
    return pairs


def split_shards(count: int) -> list[int]:
    """Split a teacher's task count into shard sizes no larger than SHARD_TARGET."""
    shard_count = max(1, math.ceil(count / SHARD_TARGET))
    base, remainder = divmod(count, shard_count)
    return [base + 1 if index < remainder else base for index in range(shard_count)]


def write_remote(fs: Any, local: Path, remote: str) -> None:
    fs.makedirs(remote.rsplit("/", 1)[0], exist_ok=True)
    fs.put_file(str(local), remote)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-parquet", default=POOL_PARQUET)
    parser.add_argument("--pool-manifest", default=POOL_MANIFEST)
    parser.add_argument("--output-prefix", default=OUTPUT_PREFIX)
    parser.add_argument("--atlas-url", default=ATLAS_URL)
    parser.add_argument("--revision", required=True, help="Git revision of this script's branch")
    args = parser.parse_args()

    repro_dir = Path(__file__).resolve().parent
    started = dt.datetime.now(dt.UTC)
    log.info("Reading pool parquet %s", args.pool_parquet)
    fs_out, _ = fsspec.core.url_to_fs(args.output_prefix)
    pool_fs, pool_path = fsspec.core.url_to_fs(args.pool_parquet)
    with pool_fs.open(pool_path, "rb") as handle:
        input_sha256 = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            input_sha256.update(chunk)
    with pool_fs.open(pool_path, "rb") as handle:
        table = pq.read_table(handle)
    log.info("Pool has %d rows and columns %s", table.num_rows, table.column_names)

    manifest_rows = read_manifest(args.pool_manifest)
    manifest_by_source = {row["source"]: row for row in manifest_rows}
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    n_rows = len(columns["SOURCE"])
    all_task_keys = pool_task_keys(columns)
    duplicate_id_rows = sum(1 for a, b in zip(columns["TASK_ID"], all_task_keys, strict=False) if a != b)
    input_id_counts = collections.Counter(columns["TASK_ID"])
    task_id_stats = {
        "unique_task_ids": len(input_id_counts),
        "repeated_task_ids": sum(1 for count in input_id_counts.values() if count > 1),
        "rows_with_repeated_task_id": sum(count for count in input_id_counts.values() if count > 1),
        "disambiguated_rows": duplicate_id_rows,
    }
    log.info("Derived unique pool task keys; %d rows disambiguated", duplicate_id_rows)
    del input_id_counts
    missing_manifest = sorted({source for source in columns["SOURCE"] if source not in manifest_by_source})
    if missing_manifest:
        raise ValueError(f"Pool sources missing from manifest.csv: {missing_manifest}")

    fuzzed_sources: dict[str, str] = {}
    for row in manifest_rows:
        source = row["source"]
        if "(fuzzed)" in source:
            fuzzed_sources[row["slug"]] = source.replace(" (fuzzed)", "")

    log.info("Checking the eval-original rule for %d fuzzed sources", len(fuzzed_sources))
    removed, eval_audit = eval_check(columns, fuzzed_sources, repro_dir)
    log.info("Removed %d rows under the eval rule", len(removed))
    removed_task_ids = {columns["TASK_ID"][index] for index in removed}

    filtered = table.filter(pa.array([index not in removed for index in range(n_rows)], type=pa.bool_()))
    filtered_keys = [all_task_keys[index] for index in range(n_rows) if index not in removed]
    filtered = filtered.append_column("POOL_TASK_KEY", pa.array(filtered_keys))
    filtered_columns = {name: filtered.column(name).to_pylist() for name in filtered.column_names}
    removed_rows = [
        {
            "task_id": columns["TASK_ID"][index],
            "source": columns["SOURCE"][index],
            "reason": reason,
        }
        for index, reason in sorted(removed.items())
    ]
    source_order: list[str] = []
    for source in columns["SOURCE"]:
        if source not in source_order:
            source_order.append(source)
    del columns
    del table
    log.info("Filtered pool has %d rows", filtered.num_rows)

    log.info("Fetching the live Atlas catalog")
    atlas, atlas_raw = fetch_atlas(args.atlas_url)
    atlas_by_id = {item["id"]: item for item in atlas["sources"]}
    for slug, (atlas_id, _) in ATLAS_SOURCE_MAP.items():
        if atlas_id not in atlas_by_id:
            raise ValueError(f"Atlas source {atlas_id} (mapped from {slug}) is not in the live catalog")
    exact_atlas_ids = {normalized_source(item["id"]) for item in atlas["sources"]}
    unexpected = []
    for source in set(filtered_columns["SOURCE"]):
        label = source.replace(" (fuzzed)", "")
        if normalized_source(label) in exact_atlas_ids:
            slug = manifest_by_source[source]["slug"]
            if slug not in ATLAS_SOURCE_MAP:
                unexpected.append((source, slug))
    if unexpected:
        raise ValueError(f"Unmapped sources have exact Atlas ids; decide their mapping: {unexpected}")

    atlas_fetched_at = dt.datetime.now(dt.UTC).isoformat()
    atlas_snapshot = atlas.get("snapshot_id")

    log.info("Loading the tokenizer %s@%s", TOKENIZER_REPO, TOKENIZER_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)
    raw_tokens = token_counts(tokenizer, filtered_columns["TASK"])
    estimated_tokens = [math.ceil(value * TOKEN_SAFETY) for value in raw_tokens]

    indices_by_source: dict[str, list[int]] = {source: [] for source in source_order}
    for index, source in enumerate(filtered_columns["SOURCE"]):
        indices_by_source[source].append(index)

    # A task is runnable when its source is not UNFIXABLE and, for agentic
    # sources, it declares a pool harness. A missing upstream environment is
    # allowed only for the two sources with a dedicated special runner; the
    # standard shard driver refuses a type=missing environment.
    excluded_task_reason: dict[int, str] = {}
    env_formats: list[str] = ["none"] * len(filtered_columns["SOURCE"])
    runner_by_task: list[str] = ["shard"] * len(filtered_columns["SOURCE"])
    for source, indices in indices_by_source.items():
        meta = manifest_by_source[source]
        slug = meta["slug"]
        agentic = (meta.get("agentic") or "").strip().lower() == "true"
        if (meta.get("livecheck_state") or "").strip() == UNFIXABLE_STATE:
            for index in indices:
                excluded_task_reason[index] = "unfixable_source"
            continue
        if not agentic:
            continue
        special_runner = SPECIAL_RUNNERS.get(slug)
        for index in indices:
            fmt = environment_format(filtered_columns["ENVIRONMENT"][index])
            env_formats[index] = fmt
            harness = (filtered_columns["HARNESS"][index] or "").strip()
            if special_runner:
                runner_by_task[index] = special_runner
            elif fmt in {"json_image", "json_dockerfile", "dockerfile_text"}:
                runner_by_task[index] = "shard"
            else:
                excluded_task_reason[index] = f"environment_{fmt}"
                continue
            if harness not in {"pi", "opencode"}:
                excluded_task_reason[index] = "invalid_harness"
    log.info(
        "Runnable task gate excluded %d tasks: %s",
        len(excluded_task_reason),
        dict(sorted(collections.Counter(excluded_task_reason.values()).items())),
    )
    log.info("Runner assignment: %s", dict(sorted(collections.Counter(runner_by_task).items())))

    # Source license rows.
    source_records = []
    for source in source_order:
        meta = manifest_by_source[source]
        slug = meta["slug"]
        atlas_id, match_basis = ATLAS_SOURCE_MAP.get(slug, (None, None))
        atlas_source = atlas_by_id.get(atlas_id) if atlas_id else None
        receipt = atlas_source.get("license_receipt") if atlas_source else None
        verdict, usable_ids, lineage_json = classify_receipt(receipt)
        pool_license = (meta.get("license") or "").strip()
        if usable_ids:
            task_license = ", ".join(usable_ids)
            license_source = "atlas_receipt"
        else:
            task_license = pool_license
            license_source = "pool_license" if atlas_source is None else "pool_license_no_atlas_receipt"
        source_records.append(
            {
                "source": source,
                "slug": slug,
                "repo": meta.get("repo") or "",
                "revision": meta.get("revision") or "",
                "agentic": (meta.get("agentic") or "").strip().lower() == "true",
                "livecheck_state": (meta.get("livecheck_state") or "").strip(),
                "pool_license": pool_license,
                "atlas_source_id": atlas_id,
                "atlas_match_basis": match_basis,
                "atlas_source_status": atlas_source.get("status") if atlas_source else None,
                "atlas_data_restriction": atlas_source.get("data_restriction") if atlas_source else None,
                "atlas_license_ids": json.dumps(usable_ids),
                "atlas_license_verdict": verdict,
                "atlas_license_receipt_json": json.dumps(receipt, sort_keys=True) if receipt else None,
                "license_lineage_json": lineage_json,
                "task_license": task_license,
                "license_source": license_source,
                "atlas_snapshot_id": atlas_snapshot,
            }
        )
    license_by_source = {record["source"]: record for record in source_records}

    source_meta_out = []
    assignment_rows = []
    shard_rows = []
    total_pairs = 0
    for source in source_order:
        meta = manifest_by_source[source]
        slug = meta["slug"]
        agentic = (meta.get("agentic") or "").strip().lower() == "true"
        livecheck_state = (meta.get("livecheck_state") or "").strip()
        all_source_indices = indices_by_source[source]
        source_exclusions = collections.Counter(
            excluded_task_reason[index] for index in all_source_indices if index in excluded_task_reason
        )
        source_indices = [index for index in all_source_indices if index not in excluded_task_reason]
        license_record = license_by_source[source]
        if livecheck_state == UNFIXABLE_STATE:
            source_meta_out.append(
                {
                    "source": source,
                    "slug": slug,
                    "agentic": agentic,
                    "livecheck_state": livecheck_state,
                    "runnable": False,
                    "tasks": 0,
                    "filtered_rows": len(all_source_indices),
                    "pairs": 0,
                    "excluded_tasks": dict(sorted(source_exclusions.items())),
                }
            )
            continue
        source_pairs = assign_cross_product(slug, source_indices)
        total_pairs += len(source_pairs)
        teacher_counts = collections.Counter(teacher.slug for _, teacher, _ in source_pairs)
        pass_counts = collections.Counter(pass_number for _, _, pass_number in source_pairs)

        harness_by_task = {
            index: ((filtered_columns["HARNESS"][index] or "").strip() if agentic else "chat")
            for index in source_indices
        }
        grouped: dict[tuple[str, int, str, str], list[int]] = collections.defaultdict(list)
        for index, teacher, pass_number in source_pairs:
            grouped[(teacher.slug, pass_number, harness_by_task[index], runner_by_task[index])].append(index)

        for teacher in TEACHERS:
            for pass_number in range(1, 9):
                for harness in ("pi", "opencode", "chat"):
                    runners = sorted(
                        {
                            key[3]
                            for key in grouped
                            if key[0] == teacher.slug and key[1] == pass_number and key[2] == harness
                        }
                    )
                    for runner in runners:
                        indices = grouped[(teacher.slug, pass_number, harness, runner)]
                        sizes = split_shards(len(indices))
                        offset = 0
                        for shard_index, size in enumerate(sizes):
                            chunk = indices[offset : offset + size]
                            offset += size
                            task_ids = [filtered_columns["TASK_ID"][index] for index in chunk]
                            task_keys = [filtered_columns["POOL_TASK_KEY"][index] for index in chunk]
                            chunk_env_formats = sorted({env_formats[index] for index in chunk})
                            env_format = chunk_env_formats[0] if len(chunk_env_formats) == 1 else "mixed"
                            shard_id = f"p{pass_number}-{slug}__{teacher.slug}__{harness}__{runner}__{shard_index:03d}"
                            execution_region = "cw-rno2a" if agentic else teacher.region
                            shard_rows.append(
                                {
                                    "shard_id": shard_id,
                                    "pass": pass_number,
                                    "queue_position": 0,
                                    "source": source,
                                    "source_slug": slug,
                                    "source_repo": meta.get("repo") or "",
                                    "source_revision": meta.get("revision") or "",
                                    "atlas_source_id": license_record["atlas_source_id"],
                                    "atlas_source_status": license_record["atlas_source_status"],
                                    "task_license": license_record["task_license"],
                                    "license_lineage": license_record["license_lineage_json"],
                                    "teacher": teacher.service_name,
                                    "teacher_display": teacher.name,
                                    "teacher_slug": teacher.slug,
                                    "teacher_repo": teacher.repo,
                                    "teacher_revision": teacher.revision,
                                    "teacher_license": teacher.license,
                                    "teacher_config": teacher.config_path,
                                    "teacher_config_revision": MARIN_TEACHER_CONFIG_REVISION,
                                    "teacher_max_context": teacher.max_context,
                                    "region": teacher.region,
                                    "execution_region": execution_region,
                                    "agentic": agentic,
                                    "harness": harness,
                                    "runner": runner,
                                    "env_format": env_format,
                                    "pool": f"{args.output_prefix}/seed_tasks.filtered.parquet",
                                    "pool_revision": "",
                                    "source_pool": args.pool_parquet,
                                    "source_pool_sha256": input_sha256.hexdigest(),
                                    "n_tasks": len(chunk),
                                    "est_prompt_tokens_max": max(estimated_tokens[index] for index in chunk),
                                    "est_prompt_tokens_sum": sum(estimated_tokens[index] for index in chunk),
                                    "task_ids": task_ids,
                                    "task_keys": task_keys,
                                    "task_keys_sha256": sha256_bytes("\n".join(task_keys).encode("utf-8")),
                                }
                            )
                            for index in chunk:
                                assignment_rows.append(
                                    {
                                        "task_id": filtered_columns["TASK_ID"][index],
                                        "pool_task_key": filtered_columns["POOL_TASK_KEY"][index],
                                        "shard_id": shard_id,
                                        "pass": pass_number,
                                        "source": source,
                                        "source_slug": slug,
                                        "atlas_source_id": license_record["atlas_source_id"],
                                        "teacher": teacher.service_name,
                                        "teacher_display": teacher.name,
                                        "teacher_slug": teacher.slug,
                                        "region": teacher.region,
                                        "execution_region": execution_region,
                                        "agentic": agentic,
                                        "harness": harness,
                                        "runner": runner,
                                        "env_format": env_formats[index],
                                        "est_prompt_tokens": estimated_tokens[index],
                                        "raw_prompt_tokens": raw_tokens[index],
                                        "task_license": license_record["task_license"],
                                    }
                                )
        source_meta_out.append(
            {
                "source": source,
                "slug": slug,
                "agentic": agentic,
                "livecheck_state": livecheck_state,
                "runnable": True,
                "tasks": len(source_indices),
                "filtered_rows": len(all_source_indices),
                "pairs": len(source_pairs),
                "teacher_counts": dict(sorted(teacher_counts.items())),
                "pass_counts": dict(sorted(pass_counts.items())),
                "excluded_tasks": dict(sorted(source_exclusions.items())),
            }
        )
        log.info("[%s] %d tasks x %d teachers = %d pairs", source, len(source_indices), len(TEACHERS), len(source_pairs))

    shard_rows.sort(key=lambda row: (row["pass"], sha256_bytes(f"{PROGRAM_SEED}:queue:{row['shard_id']}".encode())))
    for queue_position, row in enumerate(shard_rows, start=1):
        row["queue_position"] = queue_position

    # Assertions that make a bad manifest fail before publication.
    shard_ids = [row["shard_id"] for row in shard_rows]
    if len(shard_ids) != len(set(shard_ids)):
        raise ValueError("Duplicate shard ids")
    for row in shard_rows:
        if not (0 < row["n_tasks"] <= SHARD_TARGET):
            raise ValueError(f"Shard {row['shard_id']} has {row['n_tasks']} tasks")
        if len(row["task_ids"]) != row["n_tasks"] or len(row["task_keys"]) != row["n_tasks"]:
            raise ValueError(f"Shard {row['shard_id']} task list count mismatch")
        if len(set(row["task_keys"])) != row["n_tasks"]:
            raise ValueError(f"Shard {row['shard_id']} has duplicate task keys")
        teacher_region = next(item.region for item in TEACHERS if item.slug == row["teacher_slug"])
        if row["region"] != teacher_region:
            raise ValueError(f"Teacher region mismatch in {row['shard_id']}")
        expected_execution = "cw-rno2a" if row["agentic"] else teacher_region
        if row["execution_region"] != expected_execution:
            raise ValueError(f"Execution region mismatch in {row['shard_id']}")
        if row["agentic"]:
            if row["harness"] not in {"pi", "opencode"}:
                raise ValueError(f"Agentic shard {row['shard_id']} has harness {row['harness']}")
            if row["runner"] == "shard":
                if row["env_format"] not in {"json_image", "json_dockerfile", "dockerfile_text", "mixed"}:
                    raise ValueError(f"Standard shard {row['shard_id']} has env format {row['env_format']}")
            elif row["runner"] not in set(SPECIAL_RUNNERS.values()):
                raise ValueError(f"Shard {row['shard_id']} has unknown runner {row['runner']}")
        elif row["harness"] != "chat" or row["runner"] != "shard":
            raise ValueError(f"Non-agentic shard {row['shard_id']} has harness/runner {row['harness']}/{row['runner']}")
    if sum(row["n_tasks"] for row in shard_rows) != total_pairs:
        raise ValueError("Shard task counts do not match the cross product")
    if len(assignment_rows) != total_pairs:
        raise ValueError("Assignment rows do not match the cross product")
    for meta_out in source_meta_out:
        if not meta_out["runnable"]:
            continue
        expected = meta_out["tasks"] * len(TEACHERS)
        if meta_out["pairs"] != expected:
            raise ValueError(f"{meta_out['slug']} has {meta_out['pairs']} pairs, expected {expected}")
        if meta_out["tasks"] == 0:
            continue
        if sum(meta_out["teacher_counts"].values()) != expected:
            raise ValueError(f"{meta_out['slug']} teacher counts do not cover the cross product")
        if set(meta_out["teacher_counts"].values()) != {meta_out["tasks"]}:
            raise ValueError(f"{meta_out['slug']} does not give every teacher every task")
        if any(count != meta_out["tasks"] for count in meta_out["pass_counts"].values()):
            raise ValueError(f"{meta_out['slug']} pass counts are not one per task")
    assigned_keys = {row["pool_task_key"] for row in assignment_rows}
    filtered_keys_set = set(filtered_columns["POOL_TASK_KEY"])
    if not assigned_keys <= filtered_keys_set:
        raise ValueError("An assignment names a task outside the filtered pool")
    removed_task_keys = {all_task_keys[index] for index in removed}
    if removed_task_keys & assigned_keys:
        raise ValueError("A removed eval row was assigned")

    # Write outputs.
    with tempfile.TemporaryDirectory(prefix="pool_filter_") as tmp:
        tmp_path = Path(tmp)

        filtered_path = tmp_path / "seed_tasks.filtered.parquet"
        pq.write_table(filtered, filtered_path, compression="zstd", row_group_size=10_000)
        filtered_sha256 = sha256_file(filtered_path)
        for row in shard_rows:
            row["pool_revision"] = filtered_sha256
        log.info("Uploading filtered parquet (%d rows)", filtered.num_rows)
        write_remote(fs_out, filtered_path, f"{args.output_prefix}/seed_tasks.filtered.parquet")

        sources_table = pa.Table.from_pylist(source_records)
        sources_path = tmp_path / "sources_license.parquet"
        pq.write_table(sources_table, sources_path, compression="zstd")
        write_remote(fs_out, sources_path, f"{args.output_prefix}/sources_license.parquet")

        assignments_table = pa.Table.from_pylist(assignment_rows)
        pair_count = len(assignment_rows)
        del assignment_rows
        assignments_path = tmp_path / "assignments.parquet"
        pq.write_table(assignments_table, assignments_path, compression="zstd", row_group_size=50_000)
        write_remote(fs_out, assignments_path, f"{args.output_prefix}/assignments.parquet")

        removed_table = pa.Table.from_pylist(
            removed_rows,
            schema=pa.schema(
                [
                    ("task_id", pa.string()),
                    ("source", pa.string()),
                    ("reason", pa.string()),
                ]
            ),
        )
        removed_path = tmp_path / "removed_eval_rows.parquet"
        pq.write_table(removed_table, removed_path, compression="zstd")
        write_remote(fs_out, removed_path, f"{args.output_prefix}/removed_eval_rows.parquet")

        shards_table = pa.Table.from_pylist(shard_rows)
        shards_path = tmp_path / "shards.parquet"
        pq.write_table(shards_table, shards_path, compression="zstd")
        write_remote(fs_out, shards_path, f"{args.output_prefix}/shards.parquet")
        shards_sha256 = sha256_file(shards_path)

        atlas_path = tmp_path / "atlas_sources.json"
        atlas_path.write_bytes(atlas_raw)
        write_remote(fs_out, atlas_path, f"{args.output_prefix}/atlas/api_sources.json")

        region_counts = collections.Counter(row["region"] for row in shard_rows)
        teacher_counts = collections.Counter(row["teacher_slug"] for row in shard_rows)
        pass_counts = collections.Counter(row["pass"] for row in shard_rows)
        runnable_rows = sum(meta["tasks"] for meta in source_meta_out if meta["runnable"])
        excluded_task_reasons = collections.Counter(
            reason
            for meta in source_meta_out
            for reason, count in meta.get("excluded_tasks", {}).items()
            for _ in range(count)
        )
        audit = {
            "program": "seed-task rollouts, marin-logbooks#155, pipeline step 1",
            "generated_at": started.isoformat(),
            "completed_at": dt.datetime.now(dt.UTC).isoformat(),
            "code_revision": args.revision,
            "program_seed": PROGRAM_SEED,
            "inputs": {
                "pool_parquet": args.pool_parquet,
                "pool_parquet_sha256": input_sha256.hexdigest(),
                "pool_rows": n_rows,
                "pool_sources": len(source_order),
                "atlas_url": args.atlas_url,
                "atlas_snapshot_id": atlas_snapshot,
                "atlas_fetched_at": atlas_fetched_at,
                "atlas_sha256": sha256_bytes(atlas_raw),
                "teacher_config_revision": MARIN_TEACHER_CONFIG_REVISION,
            },
            "eval_check": eval_audit,
            "filtered_rows": filtered.num_rows,
            "filtered_parquet_sha256": filtered_sha256,
            "task_id_stats": task_id_stats,
            "runnable_rows": runnable_rows,
            "runnable_tasks": runnable_rows,
            "excluded_task_reasons": dict(sorted(excluded_task_reasons.items())),
            "teacher_count": len(TEACHERS),
            "assigned_pairs": pair_count,
            "cross_product_pairs": runnable_rows * len(TEACHERS),
            "removed_rows": len(removed),
            "removed_by_reason": eval_audit["removed_by_reason"],
            "removed_task_ids_preview": sorted(removed_task_ids)[:100],
            "excluded_sources": [
                {
                    "source": meta["source"],
                    "slug": meta["slug"],
                    "rows": meta["filtered_rows"],
                    "livecheck_state": meta["livecheck_state"],
                    "excluded_tasks": meta["excluded_tasks"],
                }
                for meta in source_meta_out
                if not meta["runnable"]
            ],
            "sources": source_meta_out,
            "source_licenses": source_records,
            "token_estimator": {
                "tokenizer": f"{TOKENIZER_REPO}@{TOKENIZER_REVISION}",
                "safety_factor": TOKEN_SAFETY,
                "prompt_tokens_max": max(raw_tokens),
                "estimated_prompt_tokens_max": max(estimated_tokens),
                "used_for_assignment": False,
            },
            "assignment_method": (
                "Full task x teacher cross product in eight passes. Within each source, pass 1 gives every "
                "task one teacher by a seeded balanced assignment; passes 2-8 each give every task one "
                "teacher it has not had yet, in a seeded order and balanced within the pass. Every "
                "(task, teacher) pair occurs exactly once. No task is excluded for context length or for "
                "being agentic; a rollout that runs out of context is retained with stop_reason "
                "context_length by the driver."
            ),
            "shards": {
                "count": len(shard_rows),
                "target_tasks": SHARD_TARGET,
                "min_tasks": min(row["n_tasks"] for row in shard_rows),
                "max_tasks": max(row["n_tasks"] for row in shard_rows),
                "per_region": dict(sorted(region_counts.items())),
                "per_teacher": dict(sorted(teacher_counts.items())),
                "per_pass": dict(sorted(pass_counts.items())),
                "parquet_sha256": shards_sha256,
            },
        }
        audit_path = tmp_path / "pool_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_remote(fs_out, audit_path, f"{args.output_prefix}/pool_audit.json")

        shard_manifest = {
            "generated_at": started.isoformat(),
            "code_revision": args.revision,
            "pool_parquet": args.pool_parquet,
            "filtered_parquet": f"{args.output_prefix}/seed_tasks.filtered.parquet",
            "pool": f"{args.output_prefix}/seed_tasks.filtered.parquet",
            "pool_revision": filtered_sha256,
            "source_pool": args.pool_parquet,
            "source_pool_sha256": input_sha256.hexdigest(),
            "assignments_parquet": f"{args.output_prefix}/assignments.parquet",
            "sources_license_parquet": f"{args.output_prefix}/sources_license.parquet",
            "seed": PROGRAM_SEED,
            "shard_rows": [
                {
                    "shard_id": row["shard_id"],
                    "pass": row["pass"],
                    "queue_position": row["queue_position"],
                    "source": row["source"],
                    "source_slug": row["source_slug"],
                    "teacher": row["teacher"],
                    "teacher_display": row["teacher_display"],
                    "teacher_slug": row["teacher_slug"],
                    "teacher_repo": row["teacher_repo"],
                    "teacher_revision": row["teacher_revision"],
                    "teacher_license": row["teacher_license"],
                    "teacher_config": row["teacher_config"],
                    "teacher_config_revision": row["teacher_config_revision"],
                    "teacher_max_context": row["teacher_max_context"],
                    "region": row["region"],
                    "execution_region": row["execution_region"],
                    "agentic": row["agentic"],
                    "harness": row["harness"],
                    "runner": row["runner"],
                    "env_format": row["env_format"],
                    "pool": row["pool"],
                    "pool_revision": row["pool_revision"],
                    "source_pool": row["source_pool"],
                    "source_pool_sha256": row["source_pool_sha256"],
                    "n_tasks": row["n_tasks"],
                    "task_license": row["task_license"],
                    "license_lineage": row["license_lineage"],
                    "atlas_source_id": row["atlas_source_id"],
                    "task_keys_sha256": row["task_keys_sha256"],
                }
                for row in shard_rows
            ],
        }
        shard_manifest_path = tmp_path / "shard_manifest.json"
        shard_manifest_path.write_text(json.dumps(shard_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        write_remote(fs_out, shard_manifest_path, f"{args.output_prefix}/shard_manifest.json")

        readme = build_readme(audit)
        readme_path = tmp_path / "README.md"
        readme_path.write_text(readme, encoding="utf-8")
        write_remote(fs_out, readme_path, f"{args.output_prefix}/README.md")

    log.info(
        "WROTE %s | filtered=%d runnable=%d pairs=%d removed=%d shards=%d",
        args.output_prefix,
        filtered.num_rows,
        runnable_rows,
        pair_count,
        len(removed),
        len(shard_rows),
    )
    log.info(
        "REGIONS %s | TEACHERS %s",
        dict(sorted(collections.Counter(row["region"] for row in shard_rows).items())),
        dict(sorted(collections.Counter(row["teacher_slug"] for row in shard_rows).items())),
    )


def build_readme(audit: dict[str, Any]) -> str:
    sources = audit["source_licenses"]
    atlas_mapped = [item for item in sources if item["atlas_source_id"]]
    atlas_with_receipt = [item for item in sources if item["atlas_license_verdict"]]
    return f"""# Seed-task rollout shard manifest (seed {audit["program_seed"]})

Pipeline step 1 of the seed-task rollout program
([marin-logbooks#155](https://github.com/marin-community/marin-logbooks/issues/155)).
Code revision: `{audit["code_revision"]}`.

## Inputs

- Pool: `{audit["inputs"]["pool_parquet"]}` (sha256
  `{audit["inputs"]["pool_parquet_sha256"]}`), {audit["inputs"]["pool_rows"]:,} rows and
  {audit["inputs"]["pool_sources"]} sources. The manifest's `pool` is the filtered
  parquet in this prefix and `pool_revision` is its sha256; `source_pool` and
  `source_pool_sha256` name the original v4 artifact.
- Atlas: `{audit["inputs"]["atlas_url"]}`, snapshot
  `{audit["inputs"]["atlas_snapshot_id"]}`, fetched {audit["inputs"]["atlas_fetched_at"]}
  (sha256 `{audit["inputs"]["atlas_sha256"]}`; raw copy in `atlas/api_sources.json`).
- Teacher configs: marin PR #13659, revision `{audit["inputs"]["teacher_config_revision"]}`.

## Files

| file | contents |
| --- | --- |
| `seed_tasks.filtered.parquet` | the v4 parquet with eval-rule rows removed, plus a derived unique `POOL_TASK_KEY` |
| `assignments.parquet` | one row per (task, teacher) pair with its key, pass, shard and region |
| `shards.parquet` | one row per shard with source, teacher, harness, region, license, `task_ids` and `task_keys` |
| `shard_manifest.json` | shard rows without the large task lists |
| `sources_license.parquet` | one row per source: pool LICENSE, Atlas id, receipt, verdict, lineage |
| `removed_eval_rows.parquet` | every eval-rule removal, with its reason |
| `pool_audit.json` | counts, the eval check, the assignment method, and assertions |
| `atlas/api_sources.json` | immutable copy of the live Atlas response |

## Counts

- Pool rows: {audit["inputs"]["pool_rows"]:,}
- Repeated TASK_IDs: {audit["task_id_stats"]["repeated_task_ids"]:,}
  ({audit["task_id_stats"]["rows_with_repeated_task_id"]:,} rows);
  {audit["task_id_stats"]["disambiguated_rows"]:,} rows carry a content-suffixed `POOL_TASK_KEY`.
- Eval-rule rows removed: {audit["eval_check"]["removed_rows"]:,}
  ({audit["eval_check"]["originals_present_rows"]:,} original-label rows; the rest are fuzz-marker or
  decontamination failures, itemised in `pool_audit.json`).
- Filtered rows: {audit["filtered_rows"]:,}
- Runnable tasks: {audit["runnable_tasks"]:,}; excluded before assignment:
  {audit["excluded_task_reasons"]}
- Teacher count: {audit["teacher_count"]}
- Assigned (task, teacher) pairs: {audit["assigned_pairs"]:,} of {audit["cross_product_pairs"]:,}
- Shards: {audit["shards"]["count"]:,} (min {audit["shards"]["min_tasks"]},
  max {audit["shards"]["max_tasks"]}, target {audit["shards"]["target_tasks"]})
- Per region: {audit["shards"]["per_region"]}
- Per teacher: {audit["shards"]["per_teacher"]}
- Per pass: {audit["shards"]["per_pass"]}

## Eval rule

Only fuzzed variants of the eval families are present. Original-label rows are
removed. Rows under a fuzzed label must carry that source's fuzz markers. The
seven eval families' originals are loaded from their pinned sources and every
fuzzed row is checked with the same 8-gram / CJK-12-character shingle and
Jaccard>=0.40 rules the fuzzer applied; overlaps are removed. See
`pool_audit.json` for per-source counts.

## Atlas licenses

{len(atlas_mapped)} of {len(sources)} pool sources map to an Atlas source id.
{len(atlas_with_receipt)} of those Atlas entries carry a license receipt, whose
verdict and lineage are copied here. Sources with no Atlas entry carry the pool's
own `LICENSE` with `atlas_source_id = null`; mapped sources whose Atlas entry has
no receipt also carry the pool `LICENSE` and leave the Atlas verdict and lineage
null. The mapping is explicit in `filter_pool.py` (`ATLAS_SOURCE_MAP`) with its
match basis; no license resolver is run.

## Assignment

Every runnable task meets every teacher once: the full task x teacher cross
product in eight passes, seeded with `{audit["program_seed"]}`. Pass 1 gives each
task one teacher by a seeded balanced assignment within its source, so a complete
one-rollout-per-task dataset exists early. Each later pass gives every task one
teacher it has not had yet, balancing that pass across teachers. No task is
skipped for context length or for being agentic. A rollout that runs out of
context is retained with `stop_reason = context_length`; it is not an infra
failure. `pass` and `queue_position` order each teacher's queue: pass 1 shards
come first, and within a pass the order is a seeded shuffle. Pass numbers order
queues but never block a fast teacher.

TASK_ID repeats on distinct tasks in the v4 pool, so the filtered parquet carries
a derived `POOL_TASK_KEY`: the TASK_ID when unique, otherwise
`TASK_ID#<content-hash>` (plus an occurrence suffix for identical content). Every
shard row has `task_ids` (original) and `task_keys` (unique, same order); resume
and coverage must use `task_keys`.

Shards are split by harness (`pi`/`opencode` for agentic, `chat` for
non-agentic) and by `runner`. `runner = shard` is the standard sandbox path.
SysBench keeps its dedicated `sysbench-default` runner and Open-DeepResearch keeps
its `odr-live-search` runner; both live-checked without a shipped upstream image,
so their shards carry `env_format = missing` and must not go to the standard
driver. The source is excluded before assignment only when it is UNFIXABLE, its
harness is not `pi`/`opencode`, or an agentic environment is invalid and has no
special runner; counts by reason are in `pool_audit.json`.

Prompt tokens are measured with `{audit["token_estimator"]["tokenizer"]}` and
scaled by {audit["token_estimator"]["safety_factor"]}; they are informational and
do not gate assignment.

Each shard has one source, one teacher, one pass and at most
{audit["shards"]["target_tasks"]} tasks; a group is split into equal chunks no
larger than the target. `queue_position` orders the global shard queue.
`shard_id` is the output parquet stem: `p{{pass}}-{{source_slug}}__{{teacher_slug}}__{{index}}`.
A rerun must skip (task, teacher) pairs already written by the shard, so
preemption loses only the shard in flight.
"""


if __name__ == "__main__":
    main()
