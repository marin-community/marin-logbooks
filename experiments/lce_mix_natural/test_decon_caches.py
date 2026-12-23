# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for preemption-safe decode-batch decontamination scanning."""

from __future__ import annotations

import json
from pathlib import Path

import cloudpickle
import numpy as np
import pyarrow as pa
from levanter.store.cache import write_levanter_cache
from marin.datakit.decon import DeconKeys, locator_table
from marin.datakit.decon_keys import LOCATOR_COLUMNS, WINDOW, text_stream
from marin.datakit.decon_tables import read_table, write_table
from zephyr.context import ZephyrContext
from zephyr.runners import InlineRunner

from experiments.lce_mix_natural import decon_caches, key_locators
from experiments.lce_mix_natural.inventory import consolidate_finished_shards


class _CharTokenizer:
    """Minimal byte-level tokenizer for fast offline tests without Hub access."""

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(int(t) for t in tokens).decode("utf-8", errors="ignore")


def _encode(text: str) -> np.ndarray:
    return np.asarray(list(text.encode("utf-8")), dtype=np.int32)


def test_shard_decode_batches_and_range_roundtrip(tmp_path: Path) -> None:
    shard_dir = str(tmp_path / "part-00000-of-00001")
    docs = [
        {"input_ids": np.arange(10, dtype=np.int32)},
        {"input_ids": np.arange(10, 25, dtype=np.int32)},
        {"input_ids": np.arange(25, 65, dtype=np.int32)},  # larger than max_tokens=20
        {"input_ids": np.arange(65, 75, dtype=np.int32)},
        {"input_ids": np.arange(75, 85, dtype=np.int32)},
    ]
    write_levanter_cache(iter(docs), shard_dir, metadata={})

    batches = decon_caches.shard_decode_batches(shard_dir, max_tokens=20)
    assert batches == [(0, 1), (1, 2), (2, 3), (3, 5)]

    reconstructed = []
    for start, stop in batches:
        reconstructed.extend(
            (row, tokens.tolist()) for row, tokens in decon_caches.iter_document_range(shard_dir, start, stop)
        )
    expected = [(row, tokens.tolist()) for row, tokens in decon_caches.iter_documents(shard_dir)]
    assert reconstructed == expected


def test_scan_cache_shards_merges_and_resumes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(decon_caches, "decoder", lambda: _CharTokenizer())

    needle = "unusualbenchmarkquestionstring12345"
    needle_stream = text_stream(needle)
    key_window = needle_stream[:WINDOW]
    key_hash = int(np.uint64(decon_caches.record_pairs.__globals__["window_hashes"](key_window, WINDOW)[0]))

    locators_path = str(tmp_path / "locators.parquet")
    values = [
        pa.array(["item-1"]),
        pa.array(["question"]),
        pa.array(["test_eval"]),
        pa.array([key_hash], type=pa.uint64()),
        pa.array([key_window]),
        pa.array([0]),
        pa.array([needle_stream]),
        pa.array([len(needle)]),
    ]
    locators = pa.table(dict(zip(LOCATOR_COLUMNS, values, strict=True)))
    write_table(locators, locators_path)

    shard_dir = str(tmp_path / "part-00000-of-00001")
    texts = [
        "clean document zero without any overlap whatsoever",
        f"prefix text then {needle} and some suffix text",
        "another completely clean document number two",
        f"second hit with {needle} embedded inside",
    ]
    write_levanter_cache(({"input_ids": _encode(t)} for t in texts), shard_dir, metadata={})

    keys = DeconKeys(
        keys_path=str(tmp_path / "keys.parquet"),
        locators_path=locators_path,
        items_dir=str(tmp_path / "items"),
        width=WINDOW,
        counters={},
    )
    out_dir = str(tmp_path / "scan_out")
    ctx = ZephyrContext(
        name="test-scan", resources=decon_caches.SHARD_WORKER, max_workers=1, stage_runner_factory=InlineRunner
    )

    # max_batch_tokens=80 forces multiple decode batches across the 4 documents.
    scan = decon_caches.scan_cache_shards(
        [shard_dir], keys, out_dir, max_workers=1, max_batch_tokens=80, zephyr_context=ctx
    )
    assert scan.pair_files == ["part-00000-of-00001"]
    assert scan.counters["decon/records"] == 4
    assert scan.counters["decon/candidate_records"] == 2
    assert scan.counters["decon/pairs"] == 2

    pairs = read_table(str(Path(out_dir) / "pairs" / "part-00000-of-00001")).to_pylist()
    assert sorted(row["record"] for row in pairs) == [
        "part-00000-of-00001/0000001",
        "part-00000-of-00001/0000003",
    ]
    done_stats = json.loads((Path(out_dir) / "stats" / "part-00000-of-00001.json").read_text())
    assert done_stats["records"] == 4
    assert done_stats["pairs"] == 2

    # Second call resumes cleanly from canonical stats/<shard>.json without re-scanning.
    scan2 = decon_caches.scan_cache_shards(
        [shard_dir], keys, out_dir, max_workers=1, max_batch_tokens=80, zephyr_context=ctx
    )
    assert scan2 == scan


def test_worker_functions_are_cloudpicklable() -> None:
    for fn in (
        decon_caches._scan_batch_task,
        decon_caches.reference_records,
        decon_caches.decoded_records,
        decon_caches.id_records,
        decon_caches._deliver_shard,
    ):
        restored = cloudpickle.loads(cloudpickle.dumps(fn))
        assert restored is fn


def test_drop_extensionless_mark_and_resume(tmp_path: Path) -> None:
    source = tmp_path / "source" / "part-00000-of-00001"
    target = tmp_path / "target" / source.name
    write_levanter_cache([{"input_ids": _encode("clean")}, {"input_ids": _encode("hit")}], str(source), metadata={})
    marks = tmp_path / "marks"
    marks.mkdir()
    marked_id = decon_caches.record_id(str(source), 1)
    write_table(
        pa.table({"id": [marked_id], "contaminated": [True], "matched_items": [["item-1"]], "max_score": [0.9]}),
        str(marks / source.name),
    )
    hits = decon_caches.contaminated_rows(str(marks), [str(source)])
    task = (str(source), str(target), hits[source.name])
    result = decon_caches._deliver_shard(task)
    assert result["dropped"] == 1
    assert decon_caches._deliver_shard(task) == result
    ledger = consolidate_finished_shards([str(target)], str(target.parent))
    assert ledger.total_num_rows == 1
    assert ledger.field_counts["input_ids"] == len("clean")
    assert [tokens.tolist() for _, tokens in decon_caches.iter_documents(str(target))] == [_encode("clean").tolist()]


def test_copy_clean_shard(tmp_path: Path) -> None:
    source = tmp_path / "source" / "part-00000-of-00001"
    target = tmp_path / "target" / source.name
    tokens = _encode("clean")
    write_levanter_cache([{"input_ids": tokens}], str(source), metadata={})
    result = decon_caches._deliver_shard((str(source), str(target), []))
    assert result["written"] == 1
    assert [value.tolist() for _, value in decon_caches.iter_documents(str(target))] == [tokens.tolist()]


def test_component_finishes_multiple_caches_on_the_shared_pool(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    monkeypatch.setattr(decon_caches, "decoder", lambda: _CharTokenizer())
    monkeypatch.setattr(decon_caches, "DECON_ROOT", str(tmp_path / "decon"))
    monkeypatch.setattr(decon_caches, "r4_cache_dir", lambda cache: str(tmp_path / "r4" / Path(cache).name))

    needle = text_stream("unrelatedbenchmarkquestionstring12345")
    key_hash = int(decon_caches.record_pairs.__globals__["window_hashes"](needle[:WINDOW], WINDOW)[0])
    locators = tmp_path / "locators.parquet"
    values = [
        pa.array(["item"]),
        pa.array(["question"]),
        pa.array(["eval"]),
        pa.array([key_hash], type=pa.uint64()),
        pa.array([needle[:WINDOW]]),
        pa.array([0]),
        pa.array([needle]),
        pa.array([len(needle)]),
    ]
    write_table(pa.table(dict(zip(LOCATOR_COLUMNS, values, strict=True))), str(locators))
    keys = DeconKeys(
        keys_path=str(tmp_path / "keys.parquet"),
        locators_path=str(locators),
        items_dir=str(tmp_path / "items"),
        width=WINDOW,
        counters={},
    )
    monkeypatch.setattr(decon_caches, "load_keys", lambda _: keys)

    caches = [tmp_path / "source" / name for name in ("a", "b")]
    for cache in caches:
        shard = cache / "part-00000-of-00001"
        write_levanter_cache([{"input_ids": _encode("A standalone clean document.")}], str(shard), metadata={})
        consolidate_finished_shards([str(shard)], str(cache))

    report = decon_caches.run_component(
        "A", slice_index=0, slice_count=1, max_workers=2, drop=True, caches=[str(cache) for cache in caches]
    )
    for cache in caches:
        counts = report["caches"][decon_caches.cache_key(str(cache))]
        assert counts["scan"]["decon/records"] == 1
        assert counts["contaminated_documents"] == 0
        assert counts["delivered"]["copied"] == 1
        target = tmp_path / "r4" / cache.name / "part-00000-of-00001"
        assert decon_caches.shard_records(str(target)) == 1


def test_locator_batches_match_original_eval_wide_templates(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(key_locators, "LOCATOR_BATCH_ROWS", 2)
    items = tmp_path / "items"
    items.mkdir()
    questions = [
        "Shared instruction: " + text + " common ending"
        for text in ("apples are an autumn harvest item", "zebras run across the savanna", "oranges are citrus fruit")
    ]
    rows = [
        {"id": f"item-{i}", "eval": "suite", "question": question, "choices": [], "passage": ""}
        for i, question in enumerate(questions)
    ]
    items_path = items / "suite.parquet"
    write_table(pa.Table.from_pylist(rows), str(items_path))
    keys = pa.table(
        {
            "id": [row["id"] for row in rows],
            "kind": ["question"] * len(rows),
            "key1_hash": pa.array([1, 2, 3], type=pa.uint64()),
            "key1_offset": [0] * len(rows),
        }
    )
    keys_path = tmp_path / "keys.parquet"
    write_table(keys, str(keys_path))
    task = (str(items_path), str(keys_path), str(tmp_path / "parts"))
    result = key_locators.file_locators(task)
    merged = pa.concat_tables(
        [key_locators.trim_questions(read_table(path), result["bounds"], WINDOW) for path in result["parts"]]
    )
    assert merged.to_pylist() == locator_table(keys, str(items), WINDOW).to_pylist()
    assert key_locators.file_locators(task) == result


def test_load_keys_resolves_persisted_datakit_paths(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MARIN_PREFIX", str(tmp_path))
    keys = DeconKeys(
        keys_path=str(tmp_path / "keys.parquet"),
        locators_path=str(tmp_path / "locators.parquet"),
        items_dir=str(tmp_path / "items"),
        width=WINDOW,
        counters={},
    )
    output = str(tmp_path / "descriptor")
    decon_caches.save_keys(keys, output)
    assert decon_caches.load_keys(output) == keys
