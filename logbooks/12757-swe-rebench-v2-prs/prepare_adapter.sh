#!/usr/bin/env bash
set -eu -o pipefail
# Run from the Marin checkout. Use its installed Python dependencies, including tomlkit.
adapter=artifacts/issue-12757/adapter
dataset=experiments/post_training/task_curation/datasets
mkdir -p "$adapter"
git archive 5c189924504d39376e0618936885d49dcaf84bab experiments/__init__.py \
    "$dataset/native_harbor.py" "$dataset/tasktrove/conversion/archive.py" \
    "$dataset/swe_rebench_v2"/{convert.py,groups.py,workspace.py,upstream,inputs/base-image-bindings.json} \
    experiments/post_training/task_curation/{environment.py,environment_fidelity.py} \
    vendor/harbor/src/{harbor,harbor_config} lib/{rigging,finestore,verifyit,shellbox,taskcompendium}/src | tar x -C "$adapter"
