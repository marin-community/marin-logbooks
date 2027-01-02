#!/usr/bin/env bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# One CPU coordinator with a four-node training child, as in the #172 run_cards recipe.
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(contrast|direct|gentle|standard|mixed|actions|short|broad|permissions|prompted|grades|index|dropless|repeat|variety|variety2|variety3|intact|retained|crossed|linked|prior|fields|fields2|fields3|records|records2|records3|clauses|clauses2|clauses3|renewal|renewal2|decisions|decisions2|retractions|retractions2|coldparent|coldmerge)$ || ! $2 =~ ^cw-(us-west-01a|us-east-02a|rno2a)$ || ! $3 =~ ^(preview|submit)$ ]]; then
    echo "Usage: train.sh direct|contrast|gentle|standard|mixed|actions|short|broad|permissions|prompted|grades|index|dropless|repeat|variety|variety2|variety3|intact|retained|crossed|linked|prior|fields|fields2|fields3|records|records2|records3|clauses|clauses2|clauses3|renewal|renewal2|decisions|decisions2|retractions|retractions2|coldparent|coldmerge CLUSTER preview|submit" >&2
    exit 2
fi
unset HF_TOKEN WANDB_API_KEY
export MARIN_PREFIX="${MARIN_PREFIX:?set a region-local storage prefix}"
family=events
recipe=experiments.post_training.instructions233.train
if [[ $1 =~ ^(gentle|standard|mixed|actions|short|broad|permissions|prompted|grades|index|dropless|repeat|variety|variety2|variety3|intact|retained|crossed|linked|prior|fields|fields2|fields3|records|records2|records3|clauses|clauses2|clauses3|renewal|renewal2|decisions|decisions2|retractions|retractions2|coldparent|coldmerge)$ ]]; then
    family=workshop
    recipe=experiments.post_training.instructions233.distill
fi
uv run --no-sync python -m "$recipe" --preset "$1"
if [[ "$3" == preview ]]; then exit 0; fi
name="ih233-$family-$1-20261231-1"
if [[ "$1" == actions ]]; then name="ih233-$family-$1-20261231-37"; fi
if [[ "$1" == short ]]; then name="ih233-$family-$1-20261231-41"; fi
if [[ "$1" == broad ]]; then name="ih233-$family-$1-20261231-42"; fi
if [[ "$1" == permissions ]]; then name="ih233-$family-$1-20270101-44"; fi
if [[ "$1" == prompted ]]; then name="ih233-$family-$1-20270101-45"; fi
if [[ "$1" == grades ]]; then name="ih233-$family-$1-20270101-46"; fi
if [[ "$1" == index ]]; then name="ih233-$family-$1-20270101-48"; fi
if [[ "$1" == dropless ]]; then name="ih233-$family-$1-20270101-49"; fi
if [[ "$1" == repeat ]]; then name="ih233-$family-$1-20270101-50"; fi
if [[ "$1" == variety ]]; then name="ih233-$family-$1-20270101-51"; fi
if [[ "$1" == variety2 ]]; then name="ih233-$family-$1-20270101-54"; fi
if [[ "$1" == variety3 ]]; then name="ih233-$family-$1-20270101-55"; fi
if [[ "$1" == intact ]]; then name="ih233-$family-$1-20270101-59"; fi
if [[ "$1" == retained ]]; then name="ih233-$family-$1-20270101-60"; fi
if [[ "$1" == crossed ]]; then name="ih233-$family-$1-20270101-61"; fi
if [[ "$1" == linked ]]; then name="ih233-$family-$1-20270101-62"; fi
if [[ "$1" == prior ]]; then name="ih233-$family-$1-20270101-63"; fi
if [[ "$1" == fields ]]; then name="ih233-$family-$1-20270101-66"; fi
if [[ "$1" == fields2 ]]; then name="ih233-$family-$1-20270101-67"; fi
if [[ "$1" == fields3 ]]; then name="ih233-$family-$1-20270101-68"; fi
if [[ "$1" == records ]]; then name="ih233-$family-$1-20270101-69"; fi
if [[ "$1" == clauses ]]; then name="ih233-$family-$1-20270101-73"; fi
if [[ "$1" == records2 ]]; then name="ih233-$family-$1-20270101-70"; fi
if [[ "$1" == clauses2 ]]; then name="ih233-$family-$1-20270101-74"; fi
if [[ "$1" == records3 ]]; then name="ih233-$family-$1-20270101-71"; fi
if [[ "$1" == clauses3 ]]; then name="ih233-$family-$1-20270101-75"; fi
if [[ "$1" == coldparent ]]; then name="ih233-$family-$1-20270101-76"; fi
if [[ "$1" == coldmerge ]]; then name="ih233-$family-$1-20270101-77"; fi
if [[ "$1" == renewal ]]; then name="ih233-$family-$1-20270101-81"; fi
if [[ "$1" == renewal2 ]]; then name="ih233-$family-$1-20270101-82"; fi
if [[ "$1" == retractions ]]; then name="ih233-$family-$1-20270102-90"; fi
if [[ "$1" == retractions2 ]]; then name="ih233-$family-$1-20270102-91"; fi
if [[ "$1" == decisions ]]; then name="ih233-$family-$1-20270102-88"; fi
if [[ "$1" == decisions2 ]]; then name="ih233-$family-$1-20270102-89"; fi
uv run --no-sync iris --cluster=marin job run --no-wait --job-name "$name" \
    --target-cluster "$2" --priority interactive --cpu 4 --memory 16G --disk 25G \
    --enable-extra-resources --extra cpu --max-retries 0 --timeout 43200 \
    --tracking-category sft --tracking-gh-issue https://github.com/marin-community/marin-logbooks/issues/233 \
    --description "Measure transfer of $1 $family revisions on Snowball with matched supervision" \
    --exclude '^scratch/' -e MARIN_PREFIX "$MARIN_PREFIX" -e GIT_COMMIT "$(git rev-parse HEAD)" \
    -- python -m "$recipe" --preset "$1" --run
