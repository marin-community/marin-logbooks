# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
from collections import Counter
from pathlib import Path

import jax
import numpy as np
import pytest
from levanter.checkpoint import discover_checkpoint_candidates
from levanter.data.text.formats import TextLmDatasetFormat, preprocessor_for_format
from levanter.data.text.length_bucket import BucketLengthStats, DocumentLengthStats
from levanter.store.cache import write_levanter_cache
from levanter.testing.tokenizer import stage_gpt2_tokenizer
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import materialized_config

from experiments.grug.moe_hero_ep.train import build_train_dataset

from . import train


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """Two local cells, one with too few long documents to survive simulated epoch slicing."""
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    stage_gpt2_tokenizer(Path(__file__).parents[2] / "lib/levanter/tests", tokenizer)
    metadata = preprocessor_for_format(
        TextLmDatasetFormat(), load_tokenizer(str(tokenizer)), enforce_bos=True, enforce_eos=True
    ).metadata
    rows = {}
    for cluster, long_docs in [(0, 8), (1, 1)]:
        short = np.full(65_536, 10 if cluster == 0 else 30, dtype=np.int32)
        long = np.full(131_072, 20 if cluster == 0 else 30, dtype=np.int32)
        docs = [{"input_ids": short}] * 16 + [{"input_ids": long}] * long_docs
        cache = tmp_path / f"cluster={cluster}/quality=3"
        write_levanter_cache(docs, str(cache), metadata=metadata)
        long_tokens = long_docs * long.size
        total = long_tokens + 16 * short.size
        rows[cluster] = DocumentLengthStats(
            num_documents=len(docs),
            total_tokens=total,
            tokens_above={65_536: long_tokens},
            chunk_total_tokens=[total],
            chunk_tokens_above={65_536: [long_tokens]},
        )
    stats = BucketLengthStats(
        chunk_rows=65_536,
        buckets={f"c{i:02d}q{j}": rows[int(i == 1)] for i in range(40) for j in range(5)},
    )
    (tmp_path / "length-stats").mkdir()
    (tmp_path / "length-stats/length_stats.json").write_text(stats.model_dump_json())
    monkeypatch.setattr(train, "SAMPLE", dataclasses.replace(train.SAMPLE, adopt_source=str(tmp_path)))
    return str(tokenizer)


def test_skew_redistributes_within_cell_and_keeps_tiny_cell_readable(sample, tmp_path):
    observed = []
    for multiplier in [1, 4]:
        step = train.pilot(
            "d512", phase="16k", updates=8, mix=train.LongMix(multiplier), version="dev", wandb_mode="offline"
        )
        config = materialized_config(step, str(tmp_path))
        weights = {"c00q3": 0.5, "c01q3": 0.5}
        data = dataclasses.replace(
            config.data,
            tokenizer=sample,
            components={cell: config.data.components[cell] for cell in weights},
            train_weights=[(0, weights)],
            mixture_block_size=20,
        )
        schedule = config.trainer.trainer.batch_schedule
        mixture = build_train_dataset(
            data, max_seq_len=config.model.max_seq_len, batch_schedule=schedule, key=jax.random.PRNGKey(0)
        )
        start = schedule.global_data_offset_by_step(config.stop_step - 8)
        examples = mixture.as_sync_dataset().get_batch(list(range(start, start + 20)))
        observed.append(Counter(int(ex.tokens[0]) for ex in examples))
    assert observed == [{10: 5, 20: 5, 30: 10}, {10: 2, 20: 8, 30: 10}]


@pytest.mark.parametrize("phase", ["16k", "65k"])
def test_checkpoint_slices_follow_phase_handoff(phase, tmp_path, sample):
    step = train.pilot(
        "d512", phase=phase, updates=10, at_update=(7, 3), mix=train.LongMix(4), version="dev", wandb_mode="offline"
    )
    config = materialized_config(step, str(tmp_path))
    trainer = config.trainer.trainer
    source = trainer.load_checkpoint_path[-1]
    start = int(source.rsplit("step-", 1)[1])
    checkpointer = trainer.checkpointer.create(trainer.id)
    tree = {"x": jax.numpy.zeros(2)}
    for current in range(start + 1, config.stop_step + 1):
        checkpointer.on_step(tree=tree, step=current)
    checkpointer.save_final_checkpoint(tree=tree, step=config.stop_step)
    checkpoints = discover_checkpoint_candidates(str(Path(step.path(str(tmp_path))) / "checkpoints"))
    assert sorted(c.step - start for c in checkpoints) == [3, 7, 10]
