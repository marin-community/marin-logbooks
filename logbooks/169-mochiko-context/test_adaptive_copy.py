# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

import numpy as np
import pytest

from .adaptive_copy import compare, copy_bits, longest_followers
from .analysis import Estimate
from .corpus import TOKENIZER_REVISION, Example, encode
from .long_agents import write_panel
from .suffix_cache import follower_likelihoods, interpolate
from .testing_corpus import code_tokenizer
from .testing_policy import NATIVE, conditional_row, mixture_bits


def _oracle(prompt, target, model, guard):
    """Enumerate complete candidate distributions and update the posterior in probability space."""
    history = list(prompt)
    posterior = np.array([0.75] + [0.25 / 12] * 12)
    predictions = []
    for label, base in zip(target, model, strict=True):
        length, followers = 0, []
        for size in range(min(32, len(history)), 1, -1):
            followers = [j for j in range(size, len(history)) if history[j - size : j] == history[-size:]]
            if followers:
                if followers[-1] < len(history) - guard:
                    length = size
                break
        members = [base]
        for order in (2, 4, 8, 16):
            for weight in (1 / 64, 1 / 4, 3 / 4):
                if length < order:
                    members.append(base)
                    continue
                counts = np.bincount([history[j] for j in followers], minlength=len(base))
                members.append((1 - weight) * base + weight * counts / len(followers))
        predictions.append(posterior @ np.stack(members))
        posterior *= np.asarray(members)[:, label]
        posterior /= posterior.sum()
        history.append(label)
    return np.stack(predictions)


def test_all_vocabulary_probabilities_follow_the_causal_posterior_and_sum_to_one():
    rng = np.random.default_rng(169)
    phrase = rng.integers(0, 7, size=52).tolist()
    prompt = phrase + [7] * 10 + phrase[:3]
    target = [*phrase[3:42], 7, 0, 7, 7, 7, 7, 2, 1]
    model = rng.dirichlet(np.ones(8), len(target))
    expected = _oracle(prompt, target, model, guard=8)
    actual = np.empty_like(expected)
    bits = -np.log2(model[np.arange(len(target)), target])
    # Every candidate at the same predictor must see the same posterior.
    for i in range(len(target)):
        for label in range(model.shape[1]):
            evidence = longest_followers(prompt, [*target[:i], label])
            losses = copy_bits(np.r_[bits[:i], -np.log2(model[i, label])], evidence, guard=8)
            actual[i, label] = 2 ** -losses[-1]
    np.testing.assert_allclose(actual.sum(axis=1), 1, atol=2e-13, rtol=0)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
    match = longest_followers(prompt, target)
    scored = copy_bits(bits, match, guard=8)
    np.testing.assert_allclose(np.exp2(-scored), actual[np.arange(len(target)), target], atol=2e-13, rtol=0)
    assert scored.sum() < copy_bits(bits, match, guard=8, fixed_prior=True).sum()


def test_a_recent_tie_blocks_distant_followers_and_misses_pay_the_probability_cost():
    prompt = [1, 2, 8, 1, 2, 8, 1, 2, 9, 1, 2]
    match = longest_followers(prompt, [8])
    assert match.probability[0] == pytest.approx(2 / 3)
    np.testing.assert_array_equal(copy_bits(np.array([6.5]), match, guard=3), [6.5])
    assert copy_bits(np.array([6.5]), match, guard=2)[0] < 6.5
    # Only order two is active. The three active specialists collectively
    # remove this much mass on an unseen follower, even on a very unlikely label.
    miss = longest_followers(prompt, [7])
    removed = (0.25 / 12) * (1 / 64 + 1 / 4 + 3 / 4)
    assert copy_bits(np.array([2000.0]), miss, guard=2)[0] == pytest.approx(2000 - math.log2(1 - removed))
    assert copy_bits(np.array([2000.0]), match, guard=2)[0] == pytest.approx(-math.log2(2 / 3 * removed))


def test_4k_stays_exact_until_an_observed_suffix_crosses_the_guard():
    prompt = [1, 2, 3] + [0] * 4093
    # The follower at offset two is first eligible at i=4611, strictly beyond 4608.
    for padding in (510, 512, 513):
        target = [0] * padding + [1, 2, 3, 9, 8, 7]
        bits = np.linspace(0.1, 8, len(target))
        scores = copy_bits(bits, longest_followers(prompt, target))
        changed = np.flatnonzero(scores != bits)
        np.testing.assert_array_equal(changed, [515, 516] if padding == 513 else [])
        if padding == 513:
            assert scores[515] < bits[515]
            assert scores[516] > bits[516]
            # No model loss or token after 515 may influence its mixture.
            other = copy_bits(bits[:516], longest_followers(prompt, target[:516]))
            np.testing.assert_array_equal(other, scores[:516])


def test_wrong_copy_regret_is_bounded_per_document():
    # Repeat many different high-order prefixes and systematically break their continuations.
    prompt, target = [], []
    for i in range(60):
        phrase = list(range(100 * i, 100 * i + 20))
        prompt.extend([*phrase, 10000])
        target.extend([*phrase, 10001])
    bits = np.zeros(len(target))
    match = longest_followers(prompt, target)
    fixed = copy_bits(bits, match, guard=0, fixed_prior=True)
    adaptive = copy_bits(bits, match, guard=0)
    assert fixed.sum() > 1
    assert 0 < adaptive.sum() <= -math.log2(0.75) + 1e-12


@pytest.fixture
def panel(tmp_path):
    short = "mncpmn"
    far = "mncpmnabc" + "x" * 4610 + short
    prompts = {"4k": short, "16k": "r" + short, "32k": far, "full": "r" + far}
    docs = [
        Example("book", "a", prompts, "abc"),
        Example("book", "b", prompts, "xyé"),
        Example("code", "a", prompts, "abc"),
    ]
    corpus, scores, qwen = tmp_path / "panel.gz", tmp_path / "scores", tmp_path / "qwen"
    digest = write_panel(corpus, docs)
    tokenizer = code_tokenizer([])
    qwen_tokenizer = code_tokenizer([("a", "b")])
    rows, reference = [], []
    for ex in docs:
        for cap, text in ex.prompts.items():
            row = conditional_row(ex, cap)
            count = len(encode(tokenizer, text))
            row.update(
                prompt_tokens=count,
                stage="ctx65k",
                size="d2048",
                checkpoint="synthetic",
                dataset_hash=digest,
                tokenizer_revision=TOKENIZER_REVISION,
            )
            row["conditional"].update(temperature=16, bank=count - 1)
            rows.append(row)
            if cap not in ("4k", "full"):
                continue
            total = len(ex.target.encode()) * (3 if cap == "4k" else 2)
            if ex.source == "book" and cap == "full":
                total += 1 if ex.uid == "a" else -1
            n = len(encode(qwen_tokenizer, ex.target))
            reference.append(
                dict(
                    row,
                    stage="qwen",
                    size="2B",
                    checkpoint="Qwen/Qwen3.5-2B-Base@" + "a" * 40,
                    tokenizer_revision="a" * 40,
                    bits=total,
                    prompt_tokens=len(encode(qwen_tokenizer, text)),
                    n_tokens=n,
                    first_bits=1,
                    token_bits=[1] * (n - 1) + [total - n + 1],
                )
            )
    scores.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    qwen.write_text("".join(json.dumps(row) + "\n" for row in reference))
    return scores, corpus, tokenizer, qwen, docs


def _document_losses(ex, corrected):
    # Direct sequence likelihood for a length 6,7,8 copy, or a miss followed by abstentions.
    n = len(ex.target.encode())
    short, full = (np.array(NATIVE[cap], float) for cap in ("4k", "full"))
    if corrected:
        short[0] -= 0.01 * n
        full[0] -= 0.01 * n
        full = np.diff([mixture_bits(short[:i], full[:i]) for i in range(4)])
    prob = np.exp2(-full)
    total = 0.75 * prob.prod()
    for order in (2, 4, 8, 16):
        for weight in (1 / 64, 1 / 4, 3 / 4):
            member = prob.copy()
            if ex.target == "abc":
                choose = np.array([6, 7, 8]) >= order
                member[choose] = (1 - weight) * member[choose] + weight
            elif order <= 6:
                member[0] *= 1 - weight
            total += (0.25 / 12) * member.prod()
    return short.sum(), full.sum(), -math.log2(total)


def test_paired_report_tracks_full_and_gain_against_native_corrected_short_and_qwen(panel):
    scores, corpus, tokenizer, qwen, docs = panel
    rows = compare([(corpus, scores, qwen)], tokenizer, caps=tuple(NATIVE), coefficient=0.125)
    pooled = {(row.base, row.method): row for row in rows if row.source == "book_code"}
    for base in ("native", "both"):
        model, copy = pooled[base, "base"], pooled[base, "adaptive"]
        losses = np.array([_document_losses(doc, base == "both") for doc in docs])
        book = losses[:2].sum(axis=0) / 7
        code = losses[2] / 3
        short, plain, full = (book + code) / 2
        assert model.full.value == pytest.approx(plain)
        assert copy.n_docs == 3
        assert copy.full.value == pytest.approx(full)
        assert copy.g4.value == pytest.approx(short - full)
        assert copy.delta_full.value == pytest.approx(full - plain)
        assert copy.delta_4k == copy.delta_16k == Estimate(0, 0, 0)
        assert copy.delta_g4.value == pytest.approx(plain - full)
        assert copy.delta_g16 == copy.delta_g4
        assert copy.full_minus_qwen.value == pytest.approx(full - 2)
        assert copy.qwen_minus_g4.value == pytest.approx(1 - short + full)
        assert copy.delta_full_gap is None and copy.delta_g4_gap is None
        assert copy.full_minus_short_copy.value == pytest.approx(full - pooled[base, "short_copy"].full.value)
        # The two book bootstrap extremes repeat a single document. Code is fixed.
        draws = np.array([(losses[i] / n + code) / 2 for i, n in enumerate([3, 4])])
        delta = draws[:, 2] - draws[:, 1]
        assert copy.delta_full.low == pytest.approx(min(delta))
        assert copy.delta_full.high == pytest.approx(max(delta))
        assert copy.delta_g4.low == pytest.approx(-max(delta))
        assert copy.delta_g4.high == pytest.approx(-min(delta))
        qwen_full = 2 + np.array([1 / 3, -1 / 4]) / 2
        gap = draws[:, 2] - qwen_full
        assert copy.full_minus_qwen.low == pytest.approx(min(gap))
        assert copy.full_minus_qwen.high == pytest.approx(max(gap))
        advantage = 3 - qwen_full - (draws[:, 0] - draws[:, 2])
        assert copy.qwen_minus_g4.low == pytest.approx(min(advantage))
        assert copy.qwen_minus_g4.high == pytest.approx(max(advantage))

    # The old suffix cache still runs on the original native likelihoods.
    control = []
    for ex in docs:
        prompt, target = encode(tokenizer, ex.prompts["full"]), encode(tokenizer, ex.target)
        p = follower_likelihoods(prompt, target, 1, 4608)
        control.append(interpolate(np.array(NATIVE["full"]), p, np.array([1 / 256])).sum())
    assert pooled["native", "static"].full.value == pytest.approx((sum(control[:2]) / 7 + control[2] / 3) / 2)
    single = compare([(corpus, scores)], tokenizer, sources=("code",))
    result = next(r for r in single if r.method == "adaptive")
    assert result.n_docs == 1 and result.delta_16k is None
    assert result.full.value == pytest.approx(_document_losses(docs[2], False)[2] / 3)


def _split_panels(tmp_path, panel):
    scores, _, _, qwen, docs = panel
    panels = []
    for source in ("book", "code"):
        corpus = tmp_path / f"{source}.gz"
        digest = write_panel(corpus, [doc for doc in docs if doc.source == source])
        paths = []
        for path in (scores, qwen):
            filtered = tmp_path / f"{source}.{path.name}"
            rows = [r for r in map(json.loads, path.read_text().splitlines()) if r["source"] == source]
            filtered.write_text("".join(json.dumps(dict(r, dataset_hash=digest)) + "\n" for r in rows))
            paths.append(filtered)
        panels.append((corpus, *paths))
    return panels


def test_disjoint_panels_pair_native_and_qwen_copy_despite_different_token_boundaries(tmp_path, panel):
    scores, corpus, tokenizer, qwen, _ = panel
    # Qwen merges ab, so abc has two tokens. The Marin fixture has three.
    qwen_tokenizer = code_tokenizer([("a", "b")])
    settings = dict(coefficient=0.125, qwen_tokenizer=qwen_tokenizer, caps=tuple(NATIVE))
    split = _split_panels(tmp_path, panel)
    rows = compare(split[::-1], tokenizer, **settings)
    assert rows == compare([(corpus, scores, qwen)], tokenizer, **settings)
    code = {(r.base, r.method): r for r in rows if r.source == "code"}
    reference = code["qwen", "adaptive"]
    # Exact sequence mass of the six active and six abstaining specialists.
    prob = np.exp2([-1, -5])
    mass = 0.875 * prob.prod() + (0.25 / 6) * sum(
        ((1 - weight) * prob + weight).prod() for weight in (1 / 64, 1 / 4, 3 / 4)
    )
    assert reference.full.value == pytest.approx(-math.log2(mass) / 3)
    assert reference.delta_4k == Estimate(0, 0, 0)
    assert reference.delta_full.value < 0
    assert reference.delta_16k is None
    for base in ("native", "both"):
        adaptive = code[base, "adaptive"]
        assert adaptive.full_minus_qwen_same_method.value == pytest.approx(adaptive.full.value - reference.full.value)
        assert adaptive.qwen_same_method_minus_g4.value == pytest.approx(reference.g4.value - adaptive.g4.value)
        assert adaptive.full_minus_qwen.value == pytest.approx(adaptive.full.value - 2)
        assert adaptive.delta_full_gap.value == pytest.approx(adaptive.delta_full.value - reference.delta_full.value)
        assert adaptive.delta_g4_gap.value == pytest.approx(reference.delta_g4.value - adaptive.delta_g4.value)
    with pytest.raises(ValueError, match="Tokenization"):
        compare(split, tokenizer, qwen_tokenizer=tokenizer)


def test_pooling_rejects_duplicate_domains_and_mixed_models(tmp_path, panel):
    tokenizer = panel[2]
    split = _split_panels(tmp_path, panel)
    with pytest.raises(ValueError, match="disjoint"):
        compare([split[0], split[0]], tokenizer)
    path = split[1][1]
    rows = map(json.loads, path.read_text().splitlines())
    path.write_text("".join(json.dumps(dict(r, checkpoint="other")) + "\n" for r in rows))
    with pytest.raises(ValueError, match="checkpoints"):
        compare(split, tokenizer)


@pytest.mark.parametrize("fault", ["token_bits", "prompt_tokens", "conditional", "native_only", "prompt_hash"])
def test_corrupt_token_losses_and_different_scoring_inputs_are_rejected(panel, fault):
    scores, corpus, tokenizer, _, _ = panel
    rows = list(map(json.loads, scores.read_text().splitlines()))
    if fault == "token_bits":
        rows[0]["token_bits"][1] += 0.5
    elif fault == "conditional":
        rows[0]["conditional"]["token_delta_bits"][1][1] += 0.5
    elif fault == "native_only":
        del rows[0]["conditional"]
    elif fault == "prompt_tokens":
        rows[0]["prompt_tokens"] += 1
        rows[0]["conditional"]["bank"] += 1
    else:
        rows[0]["prompt_hash"] = "different"
    scores.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        compare([(corpus, scores)], tokenizer, coefficient=0.125)
