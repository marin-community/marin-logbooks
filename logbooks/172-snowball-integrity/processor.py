# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage alongside marker_policy in the pinned GPU server package."""

from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from .marker_policy import constrain


class Boundaries(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        return constrain
