# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sanitize Taskforge pipeline evidence before private archive publication."""

import gzip
import io
import json
import re
import shutil
import tarfile
import zipfile
import zlib
from functools import lru_cache
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import zstandard
from p1_seal_hf_archive import cleaned_text
from rigging.redaction import is_credential_env_var, is_sensitive_key_name

ARCHIVE_FIELDS = frozenset(
    {
        "env",
        "environ",
        "environment",
        "environment_json",
        "environment_variables",
        "env_vars",
        "job_config",
        "job_configuration",
        "secret_env",
        "secrets",
        "task_config",
        "task_environment",
    }
)
SECRET_VALUE = re.compile(
    r"""(?i)(?P<name>\b[A-Z][A-Z0-9_-]*(?:KEY|TOKEN|PASSWORD|SECRET|AUTHORIZATION|COOKIE)\b)"""
    r"""(?P<sep>["']?\s*[:=]\s*["']?)(?P<value>[^"'\s,;}{\]\)]+)"""
)
AUTH_HEADER = re.compile(r"(?i)\b(?:Bearer|Basic)\s+[a-z0-9+/_=.\-]{12,}")
COOKIE_HEADER = re.compile(r"(?im)(^\s*(?:set-cookie|cookie):\s*)[^\n]+")
URL_SECRET = re.compile(
    r"(?i)([?&](?:x-amz-signature|x-amz-credential|x-amz-security-token|access_token|api_key|token|signature)=)[^&#\s\"']+"
)
URL_USERINFO = re.compile(r"(?i)(https?://)[^/\s@]+:[^/\s@]+@")
PREFIXED_SECRET_HINTS = (
    "@",
    "-----BEGIN",
    "sk-",
    "AKIA",
    "ASIA",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "hf_",
    "api_org_",
    "xox",
    "eyJ",
    "s.",
    "b.",
    "r.",
)
SECRET_ASSIGNMENT_HINTS = ("key", "token", "password", "secret", "authorization", "cookie")
ENV_LINE = re.compile(r"(?m)^\s*(?:export\s+)?[A-Z][A-Z0-9_]{2,}=[^\n]+$")
METRIC_LINE = re.compile(r"(?:INFO\s+)?(?:\[[0-9:\-\. ]+\]\s*)?([A-Z][A-Z0-9_]{4,})\s+(\{.*\}|\d+(?:[ .]\d+)*)\s*$")
METRIC_NAMES = frozenset(
    {
        "accepted",
        "abandoned",
        "held",
        "invalid",
        "completed",
        "failed",
        "rejected",
        "total",
        "count",
        "counts",
        "bytes",
        "rows",
        "seen",
        "flagged",
        "eligible",
        "excluded",
        "rewards",
        "reward",
        "score",
        "scores",
        "mean",
        "in_band",
        "too_easy",
        "too_hard",
        "duration",
        "seconds",
        "seconds_elapsed",
        "elapsed_seconds",
        "candidates",
        "trials",
        "pass_rate",
        "counterpart_pass_rate",
        "shards",
        "controls",
        "input_tokens",
        "output_tokens",
        "tokens",
        "submitted",
        "pending",
        "running",
        "attempt",
        "latency",
    }
)


class OmitPayload(ValueError):
    """A source payload cannot be included under the archive's scrub rules."""


def prohibited_path(name):
    parts = {part.lower() for part in PurePosixPath(name).parts}
    base = PurePosixPath(name).name.lower()
    return (
        any(part in {".aws", ".ssh", ".config", "credentials", "secrets", ".git"} for part in parts)
        or base.startswith((".env", "dotenv", "env-dump", "environment-dump"))
        or bool(re.search(r"(^|[._-])(job[-_]config(?:uration)?|task[-_]environment|environment_json)([._-]|$)", base))
        or base
        in {
            "env.json",
            "environment.json",
            "job.yaml",
            "job.yml",
            "job.json",
            "job-spec.json",
            "job_spec.json",
            "pod.json",
            "pod.yaml",
            "credentials.json",
            "credentials.csv",
        }
        or base.endswith((".pem", ".key", ".p12", ".pfx"))
    )


def scrub_text(value):
    fast = value.isascii()
    if not fast or any(prefix in value for prefix in PREFIXED_SECRET_HINTS):
        value = cleaned_text(value)
    lowered = value.lower()
    if not fast or "bearer" in lowered or "basic" in lowered:
        value = AUTH_HEADER.sub("[REDACTED AUTHORIZATION]", value)
    if not fast or "cookie" in lowered:
        value = COOKIE_HEADER.sub(r"\1[REDACTED]", value)
    if "?" in value or "&" in value:
        value = URL_SECRET.sub(r"\1[REDACTED]", value)
    if not fast or "http" in lowered:
        value = URL_USERINFO.sub(r"\1", value)
    if fast and not ((":" in value or "=" in value) and any(key in lowered for key in SECRET_ASSIGNMENT_HINTS)):
        return value

    def hide(match):
        name, sep, child = match.group("name", "sep", "value")
        sensitive = is_credential_env_var(name, child) or is_sensitive_key_name(name)
        return f"{name}{sep}[REDACTED]" if sensitive and child != "[REDACTED" else match.group(0)

    return SECRET_VALUE.sub(hide, value)


@lru_cache(maxsize=2048)
def scrub_field(key):
    normalized = key.casefold().replace("-", "_")
    return (
        normalized in ARCHIVE_FIELDS,
        is_credential_env_var(key, "configured"),
        (normalized != "secret_ref" and is_sensitive_key_name(key)),
    )


def scrub_value(value, *, tabular=False):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if isinstance(key, str):
                exclude, credential, sensitive = scrub_field(key)
                if exclude:
                    if tabular:
                        result[key] = None
                    continue
                if credential or (isinstance(child, (str, bytes)) and sensitive):
                    result[key] = None if tabular else "[REDACTED]"
                    continue
                if not tabular:
                    key = scrub_text(key)
            result[key] = scrub_value(child, tabular=tabular)
        return result
    if isinstance(value, (tuple, list)):
        cleaned = [scrub_value(item, tabular=tabular) for item in value]
        return tuple(cleaned) if isinstance(value, tuple) else cleaned
    if isinstance(value, bytes):
        try:
            return scrub_text(value.decode()).encode()
        except UnicodeDecodeError:
            return None
    return scrub_text(value) if isinstance(value, str) else value


def scrub_metrics_line(line):
    """Return only structured counters, scores and durations from process logs."""
    match = METRIC_LINE.search(line.strip().rsplit(" | ", 1)[-1])
    if match is None:
        return None
    name, payload = match.groups()
    if any(word in name for word in ("ENV", "CONFIG", "SECRET", "TOKEN_VALUE")):
        return None
    if payload.startswith("{"):
        try:
            row = json.loads(payload)
        except json.JSONDecodeError:
            return None
        values = {
            key: value
            for key, value in row.items()
            if key.casefold() in METRIC_NAMES and type(value) in (int, float, bool)
        }
        if not values:
            return None
    else:
        values = [float(value) for value in payload.split()]
    return {"event": name, "values": values}


def metrics_only(name):
    path = PurePosixPath(name)
    base = path.name.lower()
    return (
        base.endswith((".log", ".out", ".err"))
        or base in {"stdout", "stderr", "console.txt"}
        or (bool({"process-logs", "job-logs", "iris-logs"} & set(path.parts)))
    )


def write_sanitized_lines(source, target, name):
    with source.open(encoding="utf-8") as incoming, target.open("w", encoding="utf-8") as outgoing:
        private_block = None
        for line in incoming:
            if metrics_only(name):
                row = scrub_metrics_line(line)
                if row is not None:
                    outgoing.write(json.dumps(row, sort_keys=True) + "\n")
                continue
            if name.lower().endswith((".jsonl", ".ndjson")) and line.strip():
                try:
                    original = json.loads(line)
                except json.JSONDecodeError:
                    original = None
                else:
                    updated = scrub_value(original)
                    outgoing.write(line if original == updated else json.dumps(updated, ensure_ascii=False) + "\n")
                    continue
            if private_block is not None:
                if private_block in line:
                    private_block = None
                continue
            beginning = re.search(r"-----BEGIN ([A-Z ]*PRIVATE KEY)-----", line)
            if beginning and f"-----END {beginning[1]}-----" not in line:
                private_block = f"-----END {beginning[1]}-----"
                outgoing.write("[REDACTED PRIVATE KEY]\n")
                continue
            if ENV_LINE.fullmatch(line.rstrip("\n")):
                name_part = line.partition("=")[0].strip().removeprefix("export ")
                if is_credential_env_var(name_part, "configured"):
                    outgoing.write(f"{name_part}=[REDACTED]\n")
                    continue
            outgoing.write(scrub_text(line))


def sanitized_schema(schema):
    if schema.metadata is None:
        return schema
    metadata = {
        key: scrub_value(value)
        for key, value in schema.metadata.items()
        if key.decode(errors="replace").casefold() not in ARCHIVE_FIELDS
    }
    return schema.with_metadata({key: value for key, value in metadata.items() if value is not None})


def sanitized_table(source, target, arrow=False):
    if arrow:
        with pa.memory_map(str(source)) as view:
            try:
                loader = ipc.open_file(view)
            except pa.ArrowInvalid:
                loader = ipc.open_stream(view)
                batches = loader
            else:
                batches = (loader.get_batch(row) for row in range(loader.num_record_batches))
            schema = sanitized_schema(loader.schema)
            with ipc.new_file(target, schema) as writer:
                write_tabular_batches(writer, batches, schema)
    else:
        loader = pq.ParquetFile(source)
        schema = sanitized_schema(loader.schema_arrow)
        with pq.ParquetWriter(target, schema, compression="zstd") as writer:
            write_tabular_batches(writer, loader.iter_batches(batch_size=1024), schema)


def write_tabular_batches(writer, batches, schema):
    for batch in batches:
        rows = batch.to_pylist()
        scrubbed = [scrub_value(row, tabular=True) for row in rows]
        writer.write_batch(pa.RecordBatch.from_pylist(scrubbed, schema=schema))


def sanitized_compressed(source, target, name):
    if name.endswith((".tgz", ".tzst")):
        name = name[:-4] + (".tar.gz" if name.endswith(".tgz") else ".tar.zst")
    is_gzip = name.endswith(".gz")
    suffix = ".gz" if is_gzip else ".zst"
    with TemporaryDirectory(prefix="tf188-decompress-", dir=target.parent) as scratch:
        decoded, updated = Path(scratch) / "decoded", Path(scratch) / "updated"
        with decoded.open("wb") as output:
            if is_gzip:
                with gzip.open(source, "rb") as stream:
                    shutil.copyfileobj(stream, output)
            else:
                with source.open("rb") as stream:
                    zstandard.ZstdDecompressor().copy_stream(stream, output)
        mode = sanitize_payload(decoded, updated, name.removesuffix(suffix))
        with updated.open("rb") as stream, target.open("wb") as output:
            if is_gzip:
                with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed:
                    shutil.copyfileobj(stream, compressed)
            else:
                zstandard.ZstdCompressor(level=5).copy_stream(stream, output)
    return mode


def archive_members(source, name):
    if name.endswith(".zip"):
        with zipfile.ZipFile(source) as archive:
            for entry in archive.infolist():
                kind = (entry.external_attr >> 16) & 0o170000
                if entry.is_dir() or kind not in (0, 0o100000):
                    continue
                with archive.open(entry) as stream:
                    yield entry.filename, stream
    else:
        with tarfile.open(source, "r:") as archive:
            for entry in archive:
                if entry.isfile():
                    with archive.extractfile(entry) as stream:
                        yield entry.name, stream


def sanitized_archive(source, target, name):
    omissions = []
    known = set()
    with TemporaryDirectory(prefix="tf188-member-", dir=target.parent) as scratch, tarfile.open(target, "w") as out:
        raw = Path(scratch) / "raw"
        updated = Path(scratch) / "updated"
        for member_name, stream in archive_members(source, name):
            member = PurePosixPath(member_name)
            if member.is_absolute() or ".." in member.parts or str(member) in known:
                omissions.append({"path": scrub_text(member_name), "reason": "unsafe_or_duplicate_member"})
                continue
            known.add(str(member))
            try:
                with raw.open("wb") as output:
                    shutil.copyfileobj(stream, output)
                result = sanitize_payload(raw, updated, str(member))
            except OmitPayload as exc:
                omissions.append({"path": scrub_text(member_name), "reason": str(exc)})
                continue
            except (zipfile.BadZipFile, EOFError, zlib.error):
                omissions.append({"path": scrub_text(member_name), "reason": "corrupt_compressed_member"})
                continue
            archive_member(out, updated, f"members/{scrub_text(str(member))}{result[1]}")
        if omissions:
            report = json.dumps(omissions, sort_keys=True).encode()
            entry = tarfile.TarInfo("excluded-members.json")
            entry.size = len(report)
            out.addfile(entry, io.BytesIO(report))
    return ("sanitized_container_with_exclusions" if omissions else "sanitized_container", "")


def archive_member(archive, path, member):
    info = tarfile.TarInfo(member)
    info.size = path.stat().st_size
    with path.open("rb") as stream:
        archive.addfile(info, stream)


def sanitize_payload(source, target, name):
    """Write a safe derivative and return its transform and optional extension."""
    if prohibited_path(name):
        raise OmitPayload("job_configuration_environment_or_credential_payload")
    name = name.lower()
    suffix = PurePosixPath(name).suffix
    if suffix in {".gz", ".zst", ".tgz", ".tzst"}:
        try:
            mode, extension = sanitized_compressed(source, target, name)
        except (gzip.BadGzipFile, EOFError, zlib.error, zstandard.ZstdError) as error:
            raise OmitPayload("corrupt_compressed_payload") from error
        return mode, extension
    if suffix in {".tar", ".zip"}:
        mode, _ = sanitized_archive(source, target, name)
        return mode, ".tar" if suffix == ".zip" else ""
    if suffix in {".parquet", ".arrow", ".feather"}:
        sanitized_table(source, target, arrow=suffix != ".parquet")
        return "sanitized_tabular", ""
    if suffix in {".npy", ".npz"}:
        if suffix == ".npy":
            values = [np.load(source, allow_pickle=False, mmap_mode="r")]
        else:
            with np.load(source, allow_pickle=False) as arrays:
                values = [arrays[key] for key in arrays.files]
        if any(value.dtype.kind not in "biufc" for value in values):
            raise OmitPayload("non_numeric_numpy_payload")
        shutil.copyfile(source, target)
        return "numeric_array", ""
    if name.endswith(".json") and not metrics_only(name):
        try:
            with source.open(encoding="utf-8") as stream:
                value = json.load(stream)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise OmitPayload("invalid_structured_payload") from error
        scrubbed = scrub_value(value)
        if value == scrubbed:
            shutil.copyfile(source, target)
        else:
            with target.open("w", encoding="utf-8") as stream:
                json.dump(scrubbed, stream, ensure_ascii=False)
                stream.write("\n")
        return "sanitized_json", ""
    try:
        write_sanitized_lines(source, target, name)
    except UnicodeDecodeError as error:
        raise OmitPayload("unsupported_binary") from error
    if metrics_only(name):
        return "process_metrics_only", ".jsonl"
    return "sanitized_text", ""
