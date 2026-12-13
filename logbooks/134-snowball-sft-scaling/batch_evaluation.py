# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the frozen evaluation with BATCH scheduling for its serving children."""

from pathlib import Path

from marin.evaluation.harbor.driver_config import harbor_runtime_descriptor

path = Path("logbooks/134-snowball-sft-scaling/evaluate.py")
if harbor_runtime_descriptor() != "harbor @ vendor/harbor#tree=c609798c9a":
    raise RuntimeError("Expected the frozen v7 evaluation tree")
source = path.read_text()
old = 'priority_band=priority_band_value("interactive"),'
if source.count(old) != 1:
    raise RuntimeError("Expected one frozen scheduling setting")
source = source.replace(old, 'priority_band=priority_band_value("batch"),')
exec(compile(source, str(path), "exec"), {"__file__": str(path), "__name__": "__main__"})
