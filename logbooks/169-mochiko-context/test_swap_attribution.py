# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import numpy as np
import pytest

from .attribution import token_ends
from .corpus import Example, encode
from .direct_262 import DIRECT_END, PILOTS
from .direct_transfer import Panel
from .exchange_gap import Result
from .exchange_gap import compare as exchange_compare
from .interpolate import Endpoint
from .long_agents import write_panel
from .matched_continuation import DIRECT_65K
from .mean_262 import WINDOWS
from .mrcr_replication import QWEN, QWEN_REVISION
from .prefix_swap import _hash, _key, blocks, write_pairing
from .repeat_262 import PANELS, _checkpoint
from .swap_attribution import _document, _labels, compare
from .temporal_mean import TemporalMean
from .testing_corpus import code_tokenizer

DISTANT = "abcdefghijklmnop"
LOCAL = "ABCDEFGHIJKLMNOP"
TARGET = DISTANT + "?" + LOCAL + "%"
RECENT = "." + LOCAL + "!"


def test_post_hoc_span_and_visible_prefix_have_different_timing_on_shared_segments():
    ex = Example("book", "a", {"64k": RECENT, "full": DISTANT + "#" + RECENT}, TARGET + DISTANT + "~")
    tokenizers = code_tokenizer([]), code_tokenizer([("a", "b")])
    ends = token_ends(tokenizers[1], ex.target)
    span, prefix = _labels(ex, np.r_[0, ends[:-1]], ends)
    assert ends[0] == 2
    assert (span[0], prefix[0]) == (2, 0)
    # The first occurrence is distant. By the second, a previous target copy is visible.
    assert list(prefix[np.isin(ends, [17, 34, 51])]) == [2, 1, 1]
    assert list(span[np.isin(ends, [16, 33, 50])]) == [2, 1, 1]
    changed = replace(ex, target=DISTANT + "!" * (len(ex.target) - 16))
    _, after = _labels(changed, np.r_[0, ends[:-1]], ends)
    np.testing.assert_array_equal(after[ends <= 17], prefix[ends <= 17])

    def losses(tok):
        bits = np.arange(1, len(token_ends(tok, ex.target)) + 1)
        return {(ex.source, ex.uid, c): bits for c in ("64k", "full", "swapped")}

    left, right = map(losses, tokenizers)
    contributions = _document(ex, tokenizers, [left, left, right])
    # Two Marin tokens share the first Qwen segment. Both losses go to the same category.
    assert contributions[0, 0, 2] == 16
    assert contributions[0, 1, 2] == sum(range(1, 17))
    assert contributions[0, 7, 2] == sum(range(1, 16))
    with pytest.raises(ValueError, match="Tokenization"):
        _document(ex, tokenizers, [left, left, left])


def _panel(root, tag, tokenizers, target, *, change_target=False):
    source = PANELS[tag][0]
    docs = []
    for uid in ("uvwx" if source == "book" else "uvwxy"):
        full = uid + DISTANT + uid * 4100 + RECENT
        docs.append(Example(source, uid, {"64k": RECENT, "full": full}, TARGET))
    # All distant lengths tie. The book pairs differ in both target length and effect size.
    groups = list(blocks(docs, lengths={_key(ex): 1 for ex in docs}))
    if source == "book":
        groups[1] = [replace(ex, target=TARGET * 2) for ex in groups[1]]
    docs = [ex for group in groups for ex in group]
    corpus = root / f"m169-{tag}-v1.jsonl.gz"
    panel = Panel(corpus, write_panel(corpus, docs))
    write_pairing(root / f"m169-{tag}-pairs64.json", docs, tokenizers[0], "64k")

    name, start = DIRECT_65K["d2048"]
    mean = TemporalMean(
        tuple(
            Endpoint(_checkpoint(f"grug/{PILOTS['d2048'] if t <= 128 else DIRECT_END}", start + t), f"m{t}", "params")
            for t in WINDOWS["d2048", target]
        )
    )
    models = {
        "d2048-65dir": dict(checkpoint=_checkpoint(name, start)),
        f"d2048-262x16dirmean-u{target}": mean.metadata(),
        "q2b": dict(checkpoint=f"{QWEN}@{QWEN_REVISION}"),
    }
    for family, tok in zip(("marin", "qwen"), tokenizers, strict=True):
        qwen = family == "qwen"
        swapped, effects = [], {}
        for j, group in enumerate(groups):
            for i, ex in enumerate(group):
                # Only Qwen exceeds the cutoff for one book pair. All other pairs stay.
                keep = len(RECENT) + (4097 if qwen and source == "book" and j == 0 else 2)
                text = group[i - 1].prompts["full"][:-keep] + ex.prompts["full"][-keep:]
                if qwen and change_target:
                    ex = replace(ex, target=ex.target + "z")
                swapped.append(replace(ex, prompts={**ex.prompts, "swapped": text}))
                effects[ex.uid] = (1 + 2 * j if source == "book" else 5), ((-1) ** i if len(group) == 2 else 0)
        digest = write_panel(root / f"m169-{tag}-m64-{family}.jsonl.gz", swapped)
        for arm, (label, meta) in enumerate(models.items()):
            if (label == "q2b") != qwen:
                continue
            identity = (
                dict(size="2B", stage="qwen")
                if qwen
                else dict(
                    size="d2048",
                    stage="ctx262k",
                    qk=1.48,
                    log_scaling_n_floor=16384,
                    log_scaling_alpha=0.2,
                    log_scaling_power=1.0,
                )
            )
            for exchange in (False, True):
                prefix = "s64" if exchange else "" if qwen else "cond"
                path = root / f"cg169-{prefix}{tag}-{label}-tok.jsonl"
                with path.open("w") as out:
                    for ex in swapped:
                        scale, perturbation = effects[ex.uid]
                        lengths = np.diff(np.r_[0, token_ends(tok, ex.target)])
                        for cap in (("swapped",) if exchange else ("64k", "full")):
                            # Equal and opposite perturbations cancel only in paired block draws.
                            shift = {"64k": 0, "full": -scale, "swapped": 2 * scale + perturbation}[cap]
                            bits = lengths * (15 + arm * shift)
                            row = dict(
                                **meta,
                                **identity,
                                source=source,
                                uid=ex.uid,
                                condition=cap,
                                dataset_hash=digest if exchange else panel.sha256,
                                prompt_hash=_hash(ex.prompts[cap]),
                                target_hash=_hash(ex.target),
                                prompt_tokens=len(encode(tok, ex.prompts[cap])),
                                n_bytes=len(ex.target.encode()),
                                n_tokens=len(bits),
                                token_bits=bits.tolist(),
                                bits=float(bits.sum()),
                                first_bits=float(bits[0]),
                            )
                            out.write(json.dumps(row) + "\n")
    return panel


@pytest.mark.parametrize("target", [512, 1024, 1833])
def test_joint_draws_preserve_trios_and_recover_all_loss_and_gain_differences(tmp_path, target):
    tokenizers = code_tokenizer([]), code_tokenizer([("a", "b")])
    panels = {tag: _panel(tmp_path, tag, tokenizers, target) for tag in ("project262", "crossbooks262")}
    result = compare(tmp_path, panels, target, tokenizers, sensitivity=True)
    full = result["primary"]["book_code"]
    assert (full.documents, full.blocks) == (9, 4)
    assert full.max_bridge_bytes == {"marin": 2, "qwen": 4097}
    parts = full.contributions
    for name in ("mean_minus_parent", "qwen_minus_mean"):
        delta = getattr(parts["total"], name)
        # Book effect (1 + 2*3)/3 and code effect 5 contribute equally.
        gain = 11 / 3
        assert delta["gain"].value == pytest.approx(gain)
        assert (delta["gain"].low, delta["gain"].high) == pytest.approx((3, 4))
        assert (delta["benefit"].low, delta["benefit"].high) == pytest.approx((9, 12))
        assert delta["distractor_cost"].value == pytest.approx(2 * gain)
        for label in ("span", "prefix"):
            categories = [part for key, part in parts.items() if key.startswith(label)]
            assert sum(c.byte_share.value for c in categories) == pytest.approx(1)
            for metric, total in delta.items():
                assert sum(getattr(c, name)[metric].value for c in categories) == pytest.approx(total.value)
    strict = result["pairs_4096"]["book_code"]
    assert (strict.documents, strict.blocks) == (4, 2)
    assert strict.contributions["total"].mean_minus_parent["gain"].value == pytest.approx(4)


def test_total_intervals_match_independent_exchange_analysis_on_both_tokenizer_cuts(tmp_path):
    tokenizers = code_tokenizer([]), code_tokenizer([("a", "b")])
    panels = {tag: _panel(tmp_path, tag, tokenizers, 512) for tag in ("newbooks262", "fresh262")}
    result = compare(tmp_path, panels, 512, tokenizers, sensitivity=True)
    inputs = [
        (
            tmp_path / f"m169-{tag}-m64-marin.jsonl.gz",
            tmp_path / f"cg169-cond{tag}-d2048-262x16dirmean-u512-tok.jsonl",
            tmp_path / f"cg169-s64{tag}-d2048-262x16dirmean-u512-tok.jsonl",
            tmp_path / f"m169-{tag}-m64-qwen.jsonl.gz",
            tmp_path / f"cg169-{tag}-q2b-tok.jsonl",
            tmp_path / f"cg169-s64{tag}-q2b-tok.jsonl",
        )
        for tag in panels
    ]
    plans = [tmp_path / f"m169-{tag}-pairs64.json" for tag in panels]
    for reference in exchange_compare(inputs, recent="64k", pairings=plans):
        assert isinstance(reference, Result) and reference.mochiko_minus_qwen is not None
        subset = "primary" if reference.bridge_limit_bytes is None else "pairs_4096"
        total = result[subset][reference.source].contributions["total"]
        # exchange_gap subtracts Qwen. Our requested Qwen-minus-mean contrast flips both interval ends.
        for metric, expected in reference.mochiko_minus_qwen.items():
            actual = total.qwen_minus_mean[metric]
            assert (actual.value, actual.low, actual.high) == pytest.approx(
                (-expected.value, -expected.high, -expected.low)
            )


def test_rejects_changed_target_and_corrupt_swap_token_bits(tmp_path):
    tokenizers = code_tokenizer([]), code_tokenizer([("a", "b")])
    panels = {tag: _panel(tmp_path, tag, tokenizers, 512, change_target=True) for tag in ("newbooks262", "fresh262")}
    with pytest.raises(ValueError, match="Different original targets"):
        compare(tmp_path, panels, 512, tokenizers)
    path = tmp_path / "cg169-s64newbooks262-d2048-65dir-tok.jsonl"
    data = path.read_text().splitlines()
    row = json.loads(data[0])
    row["token_bits"][-1] += 1
    data[0] = json.dumps(row)
    path.write_text("\n".join(data))
    with pytest.raises(ValueError, match="disagree with aggregate"):
        compare(tmp_path, panels, 512, tokenizers)
