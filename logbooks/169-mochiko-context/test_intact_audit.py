# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib

import jax.numpy as jnp
import numpy as np
import pytest
from levanter.data.text.examples import GrugLmExample

from .intact import replace_slot
from .intact_audit import audit
from .pool_audit import Anchors


def test_realized_exposure_catches_a_skipped_substitution():
    ids = np.arange(65536, dtype=np.int32)
    first = GrugLmExample.causal(jnp.array(ids), segment_ids=jnp.arange(len(ids)) // 32768)
    untouched = GrugLmExample.causal(jnp.array(ids + 1), eos_id=-1)
    key = hashlib.sha256(ids).digest()
    h, n = {key: ids + 2}, {key: ids + 3}
    base = [first, untouched]
    same = [replace_slot(first, table=h), untouched]
    natural = [replace_slot(first, table=n), untouched]
    report = audit(base, same, natural, Anchors(), h, n)
    assert report["natural"]["after_63k"] == report["harrier"]["after_63k"]
    assert report["natural"]["after_63k"] > report["control"]["after_63k"]
    with pytest.raises(ValueError, match="Replacement mismatch at 0"):
        audit(base, same, base, Anchors(), h, n)
