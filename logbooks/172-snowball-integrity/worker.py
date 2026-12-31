# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply the same practice mask on the pinned vLLM V2 sampling path."""

from vllm.v1.worker.gpu_worker import Worker

from .marker_policy import constrain


class BoundaryWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        if not self.use_v2_model_runner or self.vllm_config.speculative_config is not None:
            raise ValueError("Expected the non-speculative V2 runner")
        sampler = self.model_runner.sampler
        states = sampler.req_states
        sample = sampler.sample

        def masked_sample(logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, *args, **kwargs):
            # Dummy batches run during profiling before any request is admitted.
            if states.req_id_to_index:
                lengths = states.total_len.gpu[idx_mapping.long()].tolist()
                for row, (request, length) in enumerate(zip(idx_mapping_np, lengths, strict=True)):
                    start = int(states.prompt_len.np[request])
                    ids = states.all_token_ids.gpu[int(request), :length].tolist()
                    constrain(ids[:start], ids[start:], logits[row])
            return sample(logits, expanded_idx_mapping, idx_mapping, idx_mapping_np, *args, **kwargs)

        sampler.sample = masked_sample
