# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check used slots and document exposure on the actual Grug training readers."""

import argparse
import dataclasses
import hashlib
import json
from collections.abc import Iterable

import numpy as np
from levanter.data.text.examples import GrugLmExample
from rigging.filesystem.s3_compat import configure_coreweave_s3

from .intact import Archive, IntactRows, with_intact_rows
from .pool_audit import Anchors, Exposure, panel_anchors
from .slot_plan import slot_config
from .tail import mixture_rows


def audit(
    original: Iterable[GrugLmExample],
    same: Iterable[GrugLmExample],
    natural: Iterable[GrugLmExample],
    anchors: Anchors,
    plan: dict[bytes, np.ndarray],
    sources: dict[bytes, np.ndarray],
) -> dict:
    """Verify the realized treatment on every slot in both arms in a single pass."""
    control, h, n = Exposure(), Exposure(), Exposure()
    seen = set()
    for i, (row, harrier, fresh) in enumerate(zip(original, same, natural, strict=True)):
        key = hashlib.sha256(np.asarray(row.tokens, dtype=np.int32)).digest()
        control.add(row, anchors)
        for edited, table, measure in [(harrier, plan, h), (fresh, sources, n)]:
            if not np.array_equal(edited.tokens, table.get(key, row.tokens)):
                raise ValueError(f"Replacement mismatch at {i}")
            if not np.array_equal(edited.loss_weight, row.loss_weight):
                raise ValueError(f"Prediction mask changed at {i}")
            measure.add(edited, anchors)
            actual, baseline = edited.attn_mask.segment_ids, row.attn_mask.segment_ids
            if actual is None or baseline is None:
                raise ValueError("Require explicit document boundaries")
            for a, b in zip(actual, baseline, strict=True):
                if key in plan:
                    if np.any(np.asarray(a) != 0):
                        raise ValueError(f"Remaining internal boundary at {i}")
                elif not np.array_equal(a, b):
                    raise ValueError(f"Unplanned attention change at {i}")
        if key in plan:
            if key in seen:
                raise ValueError(f"Repeated slot at {i}")
            seen.add(key)
    if plan.keys() != seen or sources.keys() != seen:
        raise ValueError(f"Applied {len(seen)} of {len(plan)} planned substitutions")
    for candidate in (h, n):
        if candidate.hits != control.hits or candidate.intact != control.intact + len(seen):
            raise ValueError("Changed evaluation overlap or unplanned document fragmentation")
        if len(candidate.row_ids) != len(control.row_ids):
            raise ValueError("Changed the number of distinct training rows")
    return dict(selected=len(seen), control=control.summary(), harrier=h.summary(), natural=n.summary())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True)
    parser.add_argument("--updates", required=True, type=int)
    parser.add_argument("--intact-plan", nargs=2, required=True)
    parser.add_argument("--intact-source", nargs=2, required=True)
    parser.add_argument("--corpus", nargs="+", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    config, count = slot_config(args.size, args.updates)
    tokenizer = config.data.the_tokenizer
    anchors = panel_anchors(tokenizer, args.corpus)
    plan = Archive(*args.intact_plan)
    arms = [IntactRows(plan), IntactRows(plan, Archive(*args.intact_source))]
    data = [dataclasses.replace(config, data=with_intact_rows(config.data, arm)) for arm in arms]
    original, same, natural = (mixture_rows(c, rows=count) for c in [config, *data])
    h, n = (arm.table(eos=tokenizer.eos_token_id, vocabulary=len(tokenizer)) for arm in arms)
    report = audit(original, same, natural, anchors, h, n)
    if report["control"]["rows"] != count:
        raise ValueError("Incomplete horizon")
    print(json.dumps(dict(anchors=len(anchors.spans), **report), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
