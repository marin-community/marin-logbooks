# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned runnerV1 adapter; sampling raw probabilities precedes this processor."""

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from experiments.post_training.structure_closure.serving_replay import TRACE_KEY, FrozenAnswerProcessor


class FrozenAnswerAdapter(AdapterLogitsProcessor):
    @classmethod
    def validate_params(cls, params):
        FrozenAnswerProcessor(params.extra_args[TRACE_KEY])

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params):
        return FrozenAnswerProcessor(params.extra_args[TRACE_KEY])
