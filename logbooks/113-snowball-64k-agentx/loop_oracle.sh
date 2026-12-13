#!/bin/bash
# In the rank-local checkout with h100-compact-layer-loops.patch applied, run on one EP8 H100 host.
# Stage loop_oracle.py beside cohort_makespan.py. Apply oracle-dot.patch with git apply --unidiff-zero.
set -eu
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.94 JAX_PLATFORMS=cuda,cpu
python experiments/evaluation/knotmeter/cohort/loop_oracle.py --weights "$1" --bundle "$2"
