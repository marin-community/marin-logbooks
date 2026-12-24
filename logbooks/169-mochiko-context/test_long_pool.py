# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from pathlib import Path

import jax
import numpy as np
import pytest
from haliax import Axis
from levanter.data.text.datasets import BlockShuffleConfig, DatasetComponent, LengthSkewDatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat, preprocessor_for_format
from levanter.data.text.length_bucket import BucketLengthStats, DocumentLengthStats
from levanter.schedule import BatchSchedule
from levanter.store.cache import write_levanter_cache
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer

from .long_pool import long_pool_report, with_long_pool

LENGTH = 65_536


@pytest.fixture(params=[LENGTH, 4 * LENGTH])
def seq_len(request):
    return request.param


@pytest.fixture
def data(tmp_path, seq_len):
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    stage_gpt2_tokenizer(Path(__file__).parents[2] / "lib/levanter/tests", tokenizer_dir)
    tokenizer = load_tokenizer(str(tokenizer_dir))
    eos_id = tokenizer.eos_token_id
    assert eos_id is not None
    metadata = preprocessor_for_format(TextLmDatasetFormat(), tokenizer, enforce_bos=True, enforce_eos=True).metadata
    cells, stats = {}, {}
    # Both cells have 16 short and 12 long rows. Only A has four usable extra-long rows
    # after simulated epoch slicing. Each row carries its physical ID in the first token.
    cutoff = max(2 * LENGTH, seq_len)
    for name, first, extra_long in [("a", 100, 8), ("b", 200, 4)]:
        documents = []
        for token in range(first, first + 16):
            tokens = np.full(LENGTH, token, dtype=np.int32)
            tokens[-1] = eos_id
            documents.extend([{"input_ids": tokens}] * (seq_len // LENGTH))
        first += 16
        # Documents exactly at the cutoff belong to the control long pool only.
        at_cutoff = cutoff // seq_len
        for size in [at_cutoff] * ((12 - extra_long) // at_cutoff) + [4] * (extra_long // 4):
            tokens = np.repeat(np.arange(first, first + size, dtype=np.int32), seq_len)
            tokens[-1] = eos_id
            documents.append({"input_ids": tokens})
            first += size
        cache = str(tmp_path / name)
        write_levanter_cache(documents, cache, metadata=metadata)
        above = {LENGTH: 12 * seq_len, cutoff: extra_long * seq_len}
        stats[name] = DocumentLengthStats(
            num_documents=len(documents),
            total_tokens=28 * seq_len,
            tokens_above=above,
            chunk_total_tokens=[28 * seq_len],
            chunk_tokens_above={k: [v] for k, v in above.items()},
        )
        cells[name] = LengthSkewDatasetComponent(
            child=DatasetComponent(source=None, cache_dir=cache, format=TextLmDatasetFormat(), flat_cache=True),
            threshold=LENGTH,
            long_weight=4.0,
            stats_path=str(tmp_path),
            stats_key=name,
        )
    summary = BucketLengthStats(chunk_rows=65_536, buckets=stats)
    (tmp_path / "length_stats.json").write_text(summary.model_dump_json())
    return LmDataConfig(
        components=cells,
        tokenizer=str(tokenizer_dir),
        train_weights=[(0, {"a": 0.5, "b": 0.5})],
        mixture_start_step=12,
        mixture_block_size=8,
        experiment_budget=50,
        target_budget=100,
        shuffle=BlockShuffleConfig(io_block_size=2, window_blocks=4, perm_type="feistel"),
        auto_build_caches=False,
    )


def _batch(data, seq_len, indices):
    schedule = BatchSchedule(2)
    dataset = data.train_mixture(Axis("position", seq_len), schedule, key=jax.random.PRNGKey(19))
    start = schedule.global_data_offset_by_step(12)
    assert dataset.first_readable_index() == start
    return dataset.as_sync_dataset().get_batch([start + i for i in indices])


@pytest.mark.parametrize("tiny_cell", [False, True])
def test_only_eligible_long_slots_change_and_resume_replays_the_same_rows(data, seq_len, tiny_cell):
    if tiny_cell:
        # sampled_data collapses a cell to its original reader if either length bucket is too small.
        data = dataclasses.replace(data, components={**data.components, "b": data.components["b"].child})
    control = _batch(data, seq_len, range(8))
    treated = with_long_pool(data, min_tokens=max(2 * LENGTH, seq_len), pilot_rows=8, seq_len=seq_len)
    report = long_pool_report(treated)
    assert report.seq_len == seq_len
    assert [cell.expected_rows for cell in report.cells] == [4, 4]
    actual = _batch(treated, seq_len, range(8))
    retry = _batch(treated, seq_len, range(4, 8))
    selected = []
    for base, changed in zip(control, actual, strict=True):
        token = int(base.tokens[0])
        if 116 <= token < 128:
            selected.append(int(changed.tokens[0]))
        else:
            # Every short slot and the small long pool in cell B retain the exact control rows.
            np.testing.assert_array_equal(changed.tokens, base.tokens)
            np.testing.assert_array_equal(changed.loss_weight, base.loss_weight)
            np.testing.assert_array_equal(changed.attn_mask.segment_ids[0], base.attn_mask.segment_ids[0])
    assert len(set(selected)) == len(selected) == 3
    assert min(selected) >= 120 and max(selected) < 128
    assert any(int(before.tokens[0]) != int(after.tokens[0]) for before, after in zip(control, actual, strict=True))
    for row, again in zip(actual[4:], retry, strict=True):
        np.testing.assert_array_equal(row.tokens, again.tokens)


def test_supply_guards_a_full_shuffled_block_even_for_a_partial_pilot(data, seq_len, tmp_path):
    # Reporting must work from offsets alone, even when no cell cache is accessible.
    components = {
        name: dataclasses.replace(cell, child=dataclasses.replace(cell.child, cache_dir=str(tmp_path / "missing")))
        for name, cell in data.components.items()
    }
    plan = with_long_pool(
        dataclasses.replace(data, components=components),
        min_tokens=max(2 * LENGTH, seq_len),
        pilot_rows=4,
        seq_len=seq_len,
    )
    report = long_pool_report(plan)
    assert report.guarded_rows == 8
    assert report.expected_long_rows == 3
    assert report.expected_replaced_rows == 1.5
    first, second = report.cells
    assert first.use_candidate
    assert first.control_long_rows == 6 and first.candidate_long_rows == 4
    # Two rows cover the expected 1.5 draws but a shuffled partial block can consume index 2.
    assert second.expected_long_rows == 1.5
    assert second.candidate_long_rows == 2 and second.required_long_rows == 3
    assert not second.use_candidate


def test_larger_budget_keeps_the_control_stream_instead_of_wrapping(data, seq_len):
    plan = with_long_pool(data, min_tokens=max(2 * LENGTH, seq_len), pilot_rows=9, seq_len=seq_len)
    report = long_pool_report(plan)
    assert report.guarded_rows == 16
    assert report.expected_replaced_rows == 0
    for base, actual in zip(_batch(data, seq_len, range(9)), _batch(plan, seq_len, range(9)), strict=True):
        np.testing.assert_array_equal(actual.tokens, base.tokens)
