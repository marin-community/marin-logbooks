# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import io
import json
import tarfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard
from botocore.exceptions import ClientError
from p1_pipeline_archive import pack_shard
from p1_pipeline_archive_scrub import OmitPayload, sanitize_payload


def test_preserves_raw_judgments_and_removes_job_environment_and_auth(tmp_path):
    source, target = tmp_path / "judge.jsonl", tmp_path / "scrubbed.jsonl"
    fake_key = "sk-" + "a1B2" * 12
    source.write_text(
        json.dumps(
            {
                "judge_prompt": "Review the reference",
                "raw_output": "The reference is correct. Contact examiner@example.test.",
                "request": {"Authorization": f"Bearer {fake_key}"},
                "job_config": {"environment": {"EXPOSED_EXAMPLE": "should never be archived"}},
                "score": 1,
                "max_tokens": 64,
            }
        )
        + "\n"
    )
    sanitize_payload(source, target, source.name)
    row = json.loads(target.read_text())
    assert row["judge_prompt"] == "Review the reference"
    assert row["raw_output"] == "The reference is correct. Contact [REDACTED EMAIL]."
    assert row["score"] == 1 and row["max_tokens"] == 64
    assert row["request"]["Authorization"] == "[REDACTED]"
    assert "job_config" not in row


def test_process_log_archive_keeps_only_structured_metrics(tmp_path):
    source, target = tmp_path / "job.log", tmp_path / "scrubbed.jsonl"
    source.write_text(
        'SANDBOX_ENV {"accepted": 42, "environment": "private"}\n'
        'RUN_RESULT {"accepted": 3, "note": "private", "rows": 5}\n'
        "arbitrary free text and credentials\n"
        "ENCODER_PROGRESS 256 512\n"
    )
    assert sanitize_payload(source, target, source.name) == ("process_metrics_only", ".jsonl")
    assert [json.loads(line) for line in target.read_text().splitlines()] == [
        {"event": "RUN_RESULT", "values": {"accepted": 3, "rows": 5}},
        {"event": "ENCODER_PROGRESS", "values": [256, 512]},
    ]


def test_parquet_scrubbing_keeps_schema_and_records(tmp_path):
    source, target = tmp_path / "candidates.parquet", tmp_path / "scrubbed.parquet"
    table = pa.table(
        {
            "candidate": ["examiner@example.test", "No change"],
            "state": ["accepted", "rejected"],
            "policy": [{"max_tokens": 16, "env": "PATH=value"}, {"max_tokens": 32, "env": "OTHER=value"}],
        }
    )
    pq.write_table(table, source)
    sanitize_payload(source, target, source.name)
    after = pq.read_table(target)
    assert after.schema == table.schema
    assert after.to_pylist() == [
        {"candidate": "[REDACTED EMAIL]", "state": "accepted", "policy": {"max_tokens": 16, "env": None}},
        {"candidate": "No change", "state": "rejected", "policy": {"max_tokens": 32, "env": None}},
    ]


def test_sandbox_artifact_excludes_job_configuration_and_keeps_files(tmp_path):
    source, target = tmp_path / "staged.tar", tmp_path / "scrubbed.tar"
    files = {
        "./app/corrupt.jsonl.gz": b"truncated compressed payload",
        "./app/reference.py": b"# examiner@example.test\n",
        "./env.json": b'{"private": "example"}',
    }
    with tarfile.open(source, "w") as stream:
        for name, value in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(value)
            stream.addfile(member, io.BytesIO(value))
    transform, _ = sanitize_payload(source, target, source.name)
    assert transform == "sanitized_container_with_exclusions"
    with tarfile.open(target) as stream:
        assert set(stream.getnames()) == {"members/app/reference.py", "excluded-members.json"}
        assert stream.extractfile("members/app/reference.py").read() == b"# [REDACTED EMAIL]\n"
        omissions = json.load(stream.extractfile("excluded-members.json"))
        assert {row["reason"] for row in omissions} == {
            "corrupt_compressed_payload",
            "job_configuration_environment_or_credential_payload",
        }
    with pytest.raises(OmitPayload, match="job_configuration_environment"):
        sanitize_payload(source, target, "env.json")


def test_regional_shard_binds_source_and_sanitized_checkpoint(tmp_path):
    original = b'{"reference":"inspector@example.test","score":1}'
    storage = {"prefix/p1/workpiece.json": original}

    class MemoryStorage:
        def get_object(self, *, Bucket, Key, IfMatch=None):
            assert Bucket == "test"
            if Key not in storage:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            if IfMatch is not None:
                assert IfMatch == '"test-etag"'
            return {"Body": io.BytesIO(storage[Key])}

        def put_object(self, *, Bucket, Key, Body, **_):
            assert Bucket == "test"
            storage[Key] = Body if isinstance(Body, bytes) else Body.read()

    shard = {
        "stage": "candidates",
        "part": 0,
        "bytes": len(original) + 200,
        "objects": [
            ["p1/workpiece.json", len(original), "test-etag", "2027-01-01T00:00:00+00:00"],
            ["p1/env.json", 200, "test-etag", "2027-01-01T00:00:00+00:00"],
        ],
    }
    report = pack_shard(MemoryStorage(), "s3://test/prefix", "s3://test/staging", {}, shard, tmp_path)
    assert report["counts"] == {"archived": 1, "excluded_job_config_environment_or_credential_file": 1}
    stem = "staging/intermediates/candidates/part-00000"
    decoder = zstandard.ZstdDecompressor()
    with decoder.stream_reader(io.BytesIO(storage[stem + ".objects.jsonl.zst"])) as stream:
        index = [json.loads(line) for line in stream.read().splitlines()]
    assert index[0]["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert index[1]["source_etag"] is None
    with (
        decoder.stream_reader(io.BytesIO(storage[stem + ".tar.zst"])) as raw,
        tarfile.open(fileobj=raw, mode="r|") as archive,
    ):
        member = archive.next()
        assert member.name == index[0]["member"]
        clean = archive.extractfile(member).read()
        assert json.loads(clean) == {"reference": "[REDACTED EMAIL]", "score": 1}
        assert hashlib.sha256(clean).hexdigest() == index[0]["archive_sha256"]
        assert archive.next() is None
