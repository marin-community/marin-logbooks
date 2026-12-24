# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .corpus import TOKENIZER_REVISION
from .direct_transfer import Panel
from .interpolate import Endpoint
from .long_transfer import EXTENSIONS
from .mean_transfer import fit
from .normalized_transfer import RUNS
from .temporal_mean import TemporalMean
from .testing_policy import ordinary_panel
from .train import PUBLISHED_PREFIX

HANDOFF = {"d768": 11420, "d1024": 30552, "d1536": 90767, "d2048": 220788}
FIRST = ("d768", (32, 64, 128, 256))
SECOND = ("d1024", (256, 384, 512, 768))
EARLY = ("d1536", (1280, 1536, 1792, 2048))
LATE = ("d1536", (1792, 2048, 2304, 2560))


@pytest.fixture
def panels(tmp_path):
    inputs, templates = [], {}
    for tag, sources in (("p65", ("book", "code")), ("crossbooks65", ("book",)), ("project65", ("code",))):
        directory = tmp_path / tag
        directory.mkdir()
        docs = [(s, str(i), text, {"4k": [1], "full": [1]}) for s in sources for i, text in enumerate(("x", "é!"))]
        path, corpus = ordinary_panel(directory, docs)
        templates[tag] = [json.loads(line) for line in path.read_text().splitlines()]
        inputs.append(Panel(corpus, templates[tag][0]["dataset_hash"]))

    def save(size, steps, *, slope=1, sealed=False):
        pilot = RUNS[size] if size in ("d768", "d1024") else EXTENSIONS[size]
        root = f"{PUBLISHED_PREFIX}/grug/{pilot}/2026.12.23/checkpoints"
        sources = tuple(Endpoint(f"{root}/step-{HANDOFF[size] + u}", f"m{u}", "master_params") for u in steps)
        mean = TemporalMean(sources).metadata()
        for tag, rows in templates.items():
            for i, t in enumerate((*steps, steps[-1])):
                averaged = i == 4
                conditional = size == "d2048" and tag != "p65" and not averaged
                prefix = tag if tag == "p65" else ("cond" if conditional else "l") + tag
                suffix = "tok" if conditional else "a"
                stem = "65x16gd4kmean" if averaged else "65x16gd4k"
                path = tmp_path / f"cg169-{prefix}-{size}-{stem}-u{t}-{suffix}.jsonl"
                if averaged and sealed:
                    path.write_text("unavailable")
                    continue
                with path.open("w") as out:
                    for row in reversed(rows) if i % 2 else rows:
                        n = row["n_bytes"]
                        code = row["source"] == "code"
                        # Width-specific drift, common benefit from averaging. Pooling by bytes
                        # gives multiplier 1 for books, 2 for code on the original draw.
                        multiplier = (2 if code else 1) * (1.3 if n == 1 else 0.9)
                        drift = -1.5 if averaged else i - 3
                        short = row["condition"] == "4k"
                        effect = (slope * drift * 0.0002 - 0.0005 * averaged) * (1 if short else 4)
                        bits = n * (1 + 0.1 * code + 0.2 * short + multiplier * effect)
                        item = dict(
                            row,
                            size=size,
                            stage="ctx65k",
                            qk=1.48,
                            log_scaling_n_floor=16384,
                            log_scaling_alpha=0.2,
                            log_scaling_power=1.0,
                            bits=bits,
                            token_bits=[bits],
                        )
                        item.update(mean if averaged else {"checkpoint": sources[i].path})
                        if conditional:
                            item.update(tokenizer_revision=TOKENIZER_REVISION, conditional={"delta_bits": {}})
                        out.write(json.dumps(item) + "\n")
        return path

    return inputs, save


@pytest.mark.parametrize(
    ("donor", "target"),
    [
        (FIRST, SECOND),
        (SECOND, EARLY),
        (SECOND, LATE),
        (EARLY, ("d2048", (4352, 4608, 4864, 5120))),
        (LATE, ("d2048", (5376, 5632, 5888, 6144))),
    ],
)
def test_transfer_replaces_drift_before_seeing_recipient_mean_and_pairs_all_documents(tmp_path, panels, donor, target):
    inputs, save = panels
    save(*donor)
    save(*target, slope=2, sealed=True)
    args = (tmp_path, *inputs, target[0], target[1][-1])
    blind = list(fit(*args))
    assert all(r.actual is None and not r.error for r in blind)
    save(*target, slope=2)
    checked = list(fit(*args, verify=True))
    assert [r.forecast for r in blind] == [r.forecast for r in checked]
    for panel in ("development", "fresh"):
        rows = {r.domain: r for r in checked if r.panel == panel}
        pooled = rows["book_code"]
        assert rows["book"].forecast["local"]["4k"] == pytest.approx(-0.0006)
        assert rows["code"].forecast["raw"]["full"] == pytest.approx(-0.0064)
        assert pooled.forecast["transfer"] == pytest.approx({"4k": -0.00165, "full": -0.0066, "G4": 0.00495})
        assert pooled.actual["G4"].value == pytest.approx(0.00495)
        assert pooled.max_absolute_error["transfer"].high < 1e-12
        for other in ("raw", "zero", "local"):
            assert pooled.transfer_minus_method_max_error[other].high < 0


def test_first_width_needs_no_donor_and_checks_a_self_consistent_but_wrong_source(tmp_path, panels):
    inputs, save = panels
    path = save(*FIRST)
    rows = list(fit(tmp_path, *inputs, "d768", 256, verify=True))
    assert all(set(row.forecast) == {"zero", "local"} and row.actual for row in rows)
    records = [json.loads(s) for s in path.read_text().splitlines()]
    sources = records[0]["temporal_sources"]
    sources[0]["path"] = sources[0]["path"].replace("step-11452", "step-11451")
    other = TemporalMean(tuple(Endpoint(**source) for source in sources)).metadata()
    path.write_text("".join(json.dumps({**row, **other}) + "\n" for row in records))
    with pytest.raises(ValueError, match="four-save window"):
        list(fit(tmp_path, *inputs, "d768", 256, verify=True))


def test_rejects_individual_wrong_artifact_and_later_row_mean_metadata_drift(tmp_path, panels):
    inputs, save = panels
    mean = save(*SECOND)
    save(*EARLY, sealed=True)
    args = (tmp_path, *inputs, "d1536", 2048)
    single = tmp_path / "cg169-p65-d1536-65x16gd4k-u1280-a.jsonl"
    original = single.read_text()
    single.write_text(original.replace("28e69004", "ffffffff"))
    with pytest.raises(ValueError, match="direct checkpoint"):
        list(fit(*args))
    single.write_text(original)
    rows = mean.read_text().splitlines()
    rows[-1] = rows[-1].replace("m768", "changed")
    mean.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Inconsistent temporal_mean"):
        list(fit(*args))
