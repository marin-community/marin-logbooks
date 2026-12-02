# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned runnerV1 adapter; sampling raw probabilities precedes this processor."""

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from experiments.post_training.structure_closure.serving_replay import TRACE_KEY, FrozenAnswerProcessor


class FrozenAnswerAdapter(AdapterLogitsProcessor):
    @classmethod
    def validate_params(cls, params):
        if params.extra_args and TRACE_KEY in params.extra_args:
            FrozenAnswerProcessor(params.extra_args[TRACE_KEY])

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params):
        if not params.extra_args or TRACE_KEY not in params.extra_args:
            return None
        return FrozenAnswerProcessor(params.extra_args[TRACE_KEY])
