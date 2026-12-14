# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep only scheduled, sampled and committed widths for each DS4 request."""

import json
import os
import re
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class ValidationScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.by_request = {}
        self.folder = Path(os.environ["MOCHI_BURST_DIR"])

    def update_from_output(self, scheduler_output, model_runner_output):
        self.scheduled_widths = {key: len(ids) for key, ids in scheduler_output.scheduled_spec_decode_tokens.items()}
        return super().update_from_output(scheduler_output, model_runner_output)

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        before = len(new_token_ids)
        committed, stopped = super()._update_request_with_output(request, new_token_ids, is_stale=is_stale)
        match = re.search(r"valds([0-9]{4})-", request.request_id)
        if match:
            if is_stale:
                raise RuntimeError("Unexpected stale validation sample")
            key = match.group(1)
            self.by_request.setdefault(key, []).append(
                (self.scheduled_widths.get(request.request_id, 0), before, len(committed))
            )
            if stopped:
                with (self.folder / f"{key}.json").open("x") as f:
                    json.dump(self.by_request.pop(key), f)
        return committed, stopped
