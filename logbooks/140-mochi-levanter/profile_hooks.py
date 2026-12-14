# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM 36cef9c0caf3 worker and scheduler extensions. Capture once, without inputs or stack traces."""

import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
from vllm.distributed.parallel_state import get_dp_group, get_ep_group, get_tp_group
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.worker.gpu_worker import Worker

from .profile_math import START, STEPS, TRIM, analyze, is_decode, stats


def receipt(name, report):
    path = Path(os.environ["MOCHI_TRACE_DIR"]) / (name + ".json")
    with path.open("x") as file:
        json.dump(report, file, allow_nan=False)


class TraceScheduler(AsyncScheduler):
    """Absolute local scheduling times for vanilla async decoding before profiling starts."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.scheduler_config.async_scheduling:
            raise RuntimeError("Profile requires default async scheduling")
        self._streak = 0
        self._schedule_us = []
        self._update_us = []
        self._interval_us = []
        self._previous = None
        self._done = False

    def schedule(self, *args, **kwargs):
        start = time.perf_counter_ns()
        output = super().schedule(*args, **kwargs)
        elapsed = (time.perf_counter_ns() - start) / 1000
        if self._done:
            return output
        if not is_decode(output):
            self._streak = 0
            self._schedule_us.clear()
            self._update_us.clear()
            self._interval_us.clear()
            self._previous = None
            return output
        self._streak += 1
        if START - 48 <= self._streak < START - 8:
            self._schedule_us.append(elapsed)
            if self._previous is not None:
                self._interval_us.append((start - self._previous) / 1000)
            self._previous = start
        if self._streak == START - 8:
            rank = self.parallel_config.data_parallel_rank
            receipt(
                f"scheduler-{rank}",
                dict(
                    dp=rank,
                    schedule_us=stats(self._schedule_us),
                    update_us=stats(self._update_us),
                    interval_us=stats(self._interval_us),
                ),
            )
            self._done = True
        return output

    def update_from_output(self, *args, **kwargs):
        start = time.perf_counter_ns()
        output = super().update_from_output(*args, **kwargs)
        if not self._done and START - 48 <= self._streak < START - 8:
            self._update_us.append((time.perf_counter_ns() - start) / 1000)
        return output


class TraceWorker(Worker):
    def init_device(self):
        result = super().init_device()
        if not self.use_v2_model_runner:
            raise RuntimeError("Profile hooks require v2")
        self._streak = 0
        self._profile = None
        self._done = False
        self._modes = []
        self._batch = []
        self._interval_us = []
        self._previous = None
        return result

    def _start_trace(self):
        # Install only after warm-up, outside graph compilation. Record mode at the V2 dispatch boundary.
        runner = self.model_runner
        original_prepare = runner.prepare_inputs

        def prepare(scheduler_output, batch_req_state, batch_desc):
            self._modes.append((batch_desc.cg_mode.name, int(batch_desc.num_tokens)))
            return original_prepare(scheduler_output, batch_req_state, batch_desc)

        sampler = type(runner.sampler)
        original_sample = sampler.__call__

        def sample(*args, **kwargs):
            with torch.profiler.record_function("mochi.sampler"):
                return original_sample(*args, **kwargs)

        self._original_prepare = original_prepare
        self._original_sample = original_sample
        runner.prepare_inputs = prepare
        sampler.__call__ = sample
        self._profile = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=False,
            with_modules=False,
        )
        self._profile.start()

    def _stop_trace(self):
        self._profile.stop()
        type(self.model_runner.sampler).__call__ = self._original_sample
        self.model_runner.prepare_inputs = self._original_prepare
        ep = get_ep_group().rank_in_group
        tp = get_tp_group()
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "window.json"
            self._profile.export_chrome_trace(str(raw))
            if raw.stat().st_size > 256 * 1024 * 1024:
                raise ValueError("Trace too large for bounded analysis")
            report = analyze(json.loads(raw.read_bytes()), tp.world_size)
        self._profile = None
        if len(self._modes) != STEPS or not all(self._batch):
            raise RuntimeError("Incomplete warm uniform decode trace")
        receipt(
            f"gpu-{ep}",
            dict(
                dp=get_dp_group().rank_in_group,
                ep=ep,
                tp=tp.rank_in_group,
                tp_size=tp.world_size,
                batch=self._batch,
                dispatch=self._modes,
                unprofiled_interval_us=stats(self._interval_us),
                graph_modes=dict(Counter(m for m, _ in self._modes[TRIM:-TRIM])),
                **report,
            ),
        )
        self._done = True

    def execute_model(self, scheduler_output):
        if self._done:
            return super().execute_model(scheduler_output)
        decode = is_decode(scheduler_output)
        if self._profile is None:
            self._streak = self._streak + 1 if decode else 0
            if not decode:
                self._previous = None
                self._interval_us.clear()
            if START - 48 <= self._streak < START - 8:
                t = time.perf_counter_ns()
                if self._previous is not None:
                    self._interval_us.append((t - self._previous) / 1000)
                self._previous = t
            if self._streak == START:
                self._start_trace()
        if self._profile is None:
            return super().execute_model(scheduler_output)
        self._batch.append(len(scheduler_output.num_scheduled_tokens) if decode else 0)
        with torch.profiler.record_function("mochi.forward"):
            result = super().execute_model(scheduler_output)
        if len(self._batch) == STEPS:
            self._stop_trace()
        return result
