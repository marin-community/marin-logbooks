# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exchange infrequent word tokens within one packed training document.

Both treatments move a word's first loss to its own distant repeats. Swapping
also exchanges every mention with a partner of equal frequency, prefix and
case. Selection uses the complete training document, including future labels.
"""

import dataclasses
import hashlib
import re
from collections.abc import Iterator, Sequence
from enum import StrEnum
from functools import cache

import jax
import numpy as np
from haliax import Axis
from jaxtyping import PRNGKeyArray
from levanter.data.dataset import AsyncDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer

from experiments.grug.moe_hero_ep.train import GrugRunConfig
from experiments.marin_tokenizer import marin_tokenizer

from .corpus import TOKENIZER_REVISION
from .distant import WINDOW
from .tail import _predictor_ranges, mixture_rows

_MAX_MENTIONS = 8
_TOKENS_PER_EDIT = 50
_WORD = re.compile(r"([Ġ_ ]?)([A-Za-z]{3,})")
_VOCABULARY = f"{marin_tokenizer}@{TOKENIZER_REVISION}"
RECIPE = (_VOCABULARY, _WORD.pattern, WINDOW, _MAX_MENTIONS, _TOKENS_PER_EDIT)


class Relabel(StrEnum):
    SWAP = "swap"
    WEIGHT = "weight"


def word_classes(vocab: dict[str, int], special_ids: Sequence[int]) -> np.ndarray:
    """Classify standalone ASCII BPE pieces. Ġ denotes a space in the Marin vocabulary."""
    classes = np.zeros(max(vocab.values()) + 1, dtype=np.uint8)
    for token, index in vocab.items():
        match = _WORD.fullmatch(token)
        if not match:
            continue
        prefix, letters = match.groups()
        if letters.islower():
            case = 1
        elif letters.istitle():
            case = 2
        elif letters.isupper():
            case = 3
        else:
            continue
        classes[index] = {"": 0, "Ġ": 3, " ": 3, "_": 6}[prefix] + case
    classes[list(special_ids)] = 0
    classes.flags.writeable = False
    return classes


@cache
def _vocab_classes(name: str) -> np.ndarray:
    # Keep the dataset tokenizer name unchanged for Harrier cache metadata.
    tokenizer = load_tokenizer(_VOCABULARY if name == marin_tokenizer else name)
    return word_classes(tokenizer.get_vocab(), tokenizer.all_special_ids)


def _pairs(tokens: np.ndarray, weights: np.ndarray, classes: np.ndarray) -> Iterator[np.ndarray]:
    """Yield token offsets [pair, member, mention] grouped by exact mention count."""
    budget = np.count_nonzero(weights) // _TOKENS_PER_EDIT
    if budget < 4:
        return
    positions = np.flatnonzero(classes[tokens])
    if len(positions) < 4:
        return
    # Sorting compact (id, position) keys keeps each type in occurrence order.
    bits = (len(tokens) - 1).bit_length()
    keys = (tokens[positions].astype(np.int64) << bits) | positions
    keys.sort()
    positions = keys & ((1 << bits) - 1)
    ordered = keys >> bits
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(ordered)])
    # The first token in the segment lacks a same-document predictor. A single
    # masked mention disqualifies the entire type, including any later repeats.
    supervised = np.r_[False, weights > 0][positions]
    gaps = np.diff(positions, prepend=0)
    gaps[starts] = 0
    eligible = np.flatnonzero(
        (counts >= 2)
        & (counts <= _MAX_MENTIONS)
        & np.logical_and.reduceat(supervised, starts)
        & (np.maximum.reduceat(gaps, starts) > WINDOW)
    )
    if len(eligible) < 2:
        return

    # Seed each contiguous document independently of neighbors, sampling order and worker rank.
    digest = hashlib.blake2b(tokens, digest_size=8, person=b"relabel169").digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    rng.shuffle(eligible)
    groups = classes[ordered[starts[eligible]]] * (_MAX_MENTIONS + 1) + counts[eligible]
    order = np.argsort(groups, kind="stable")
    boundaries = np.flatnonzero(np.diff(groups[order])) + 1
    buckets = np.split(eligible[order], boundaries)
    pairs = np.concatenate([bucket[: len(bucket) // 2 * 2].reshape(-1, 2) for bucket in buckets])
    pairs = pairs[rng.permutation(len(pairs))]
    sizes = counts[pairs[:, 0]]
    keep = 2 * np.cumsum(sizes) <= budget
    for size in np.unique(sizes[keep]):
        offsets = starts[pairs[keep & (sizes == size)]]
        yield positions[offsets[..., None] + np.arange(size)]


def relabel_example(example: GrugLmExample, *, mode: Relabel, classes: np.ndarray) -> GrugLmExample:
    """Move first-mention weight equally to same-word repeats with nearest gap over 4096."""
    starts, stops = _predictor_ranges(example)
    tokens = np.asarray(example.tokens)
    weights = np.asarray(example.loss_weight)
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Relabeling requires finite nonnegative loss weights")
    edited = adjusted = None
    for index in np.flatnonzero(stops - starts > WINDOW + 1):
        start, stop = starts[index], stops[index]
        for pairs in _pairs(tokens[start : stop + 1], weights[start:stop], classes):
            if adjusted is None:
                adjusted = weights.copy()
                if mode == Relabel.SWAP:
                    edited = tokens.copy()
            if edited is not None:
                edited[start + pairs] = tokens[start + pairs[:, ::-1]]
            # Predictor i scores token i+1. Each pair member retains its own weight budget.
            predictors = start + pairs - 1
            first = predictors[..., 0]
            distant = np.diff(predictors, axis=-1) > WINDOW
            share = weights[first] / distant.sum(axis=-1)
            adjusted[first] = 0
            adjusted[predictors[..., 1:]] += distant * share[..., None]
    if adjusted is None:
        return example
    return dataclasses.replace(
        example,
        tokens=example.tokens if edited is None else jax.device_put(edited, example.tokens.sharding),
        loss_weight=jax.device_put(adjusted, example.loss_weight.sharding),
    )


@dataclasses.dataclass(frozen=True)
class RelabelCounts:
    changed_tokens: int
    masked_first_labels: int
    distant_labels: int
    moved_weight: float


def relabel_counts(original: GrugLmExample, result: GrugLmExample) -> RelabelCounts:
    """Summarize a before/after pair without retaining any text."""
    before, after = np.asarray(original.loss_weight), np.asarray(result.loss_weight)
    masked = (before > 0) & (after == 0)
    return RelabelCounts(
        changed_tokens=int(np.count_nonzero(np.asarray(original.tokens) != np.asarray(result.tokens))),
        masked_first_labels=int(masked.sum()),
        distant_labels=int(np.count_nonzero(after > before)),
        moved_weight=float(before[masked].sum(dtype=np.float64)),
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _RelabelDataConfig(LmDataConfig):
    relabel: Relabel

    def _train_sets_and_caches(
        self,
        Pos: Axis,
        *,
        initial_batch_size: int | None = None,
        key: PRNGKeyArray,
    ) -> tuple[dict[str, AsyncDataset[GrugLmExample]], dict[str, TreeCache[dict]]]:
        datasets, caches = super()._train_sets_and_caches(Pos, initial_batch_size=initial_batch_size, key=key)
        classes = _vocab_classes(self.tokenizer)
        return {
            name: ds.map(relabel_example, mode=self.relabel, classes=classes) for name, ds in datasets.items()
        }, caches


def with_relabel(data: LmDataConfig, *, mode: Relabel) -> LmDataConfig:
    """Apply the token experiment only to training rows after slicing and shuffling."""
    if not data.block_cross_document_attention:
        raise ValueError("Relabeling requires document boundaries")
    fields = {field.name: getattr(data, field.name) for field in dataclasses.fields(LmDataConfig)}
    return _RelabelDataConfig(**fields, relabel=mode)


@dataclasses.dataclass
class RelabelAudit:
    rows: int = 0
    changed_rows: int = 0
    supervised: int = 0
    changed_tokens: int = 0
    masked_first_labels: int = 0
    distant_labels: int = 0
    original_weight: float = 0
    moved_weight: float = 0

    def add(self, example: GrugLmExample, classes: np.ndarray) -> None:
        """Check loss conservation and identical weighting in both arms."""
        result = relabel_example(example, mode=Relabel.SWAP, classes=classes)
        control = relabel_example(example, mode=Relabel.WEIGHT, classes=classes)
        if not np.array_equal(result.loss_weight, control.loss_weight):
            raise ValueError("Loss assignments differ between matched arms")
        mass = np.sum(np.asarray(example.loss_weight), dtype=np.float64)
        if not np.isclose(mass, np.sum(np.asarray(result.loss_weight), dtype=np.float64), rtol=1e-7, atol=0):
            raise ValueError("Supervision mass changed after exchanging words")
        counts = relabel_counts(example, result)
        self.rows += 1
        self.changed_rows += int(counts.changed_tokens > 0)
        self.supervised += int(np.count_nonzero(example.loss_weight))
        self.changed_tokens += counts.changed_tokens
        self.masked_first_labels += counts.masked_first_labels
        self.distant_labels += counts.distant_labels
        self.original_weight += float(mass)
        self.moved_weight += counts.moved_weight


def audit_relabel_mixture(config: GrugRunConfig, *, rows: int) -> RelabelAudit:
    """Count interventions on the unmodified mixture with the pilot's seed and offsets."""
    fields = {field.name: getattr(config.data, field.name) for field in dataclasses.fields(LmDataConfig)}
    original = dataclasses.replace(config, data=LmDataConfig(**fields))
    classes = _vocab_classes(config.data.tokenizer)
    audit = RelabelAudit()
    for example in mixture_rows(original, rows=rows):
        audit.add(example, classes)
    return audit
