# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare pinned vLLM Hero router rounding with unchanged Megatron scoring."""

from types import MethodType

from skyrl_train.models.grug_megatron import GrugTopKRouter

from experiments.post_training.structure_closure.numerics_diag_gpu import PolicyDiagnosticWorker, run_groups
from experiments.post_training.structure_closure.numerics_routing import RouteMode, bf16_router_forward


class RoundedRouterWorker(PolicyDiagnosticWorker):
    def init_model(self, model_path, num_training_steps):
        super().init_model(model_path, num_training_steps)
        patched = 0
        for chunk in self.actor_module:
            for module in chunk.modules():
                if isinstance(module, GrugTopKRouter):
                    module.forward = MethodType(bf16_router_forward, module)
                    patched += 1
        if patched != len(self.traces):
            raise ValueError("Rounding ablation did not cover every captured Grug router")


def driver(output, cfg):
    run_groups(
        output,
        cfg,
        groups=(
            (PolicyDiagnosticWorker, (("policy_response", RouteMode.CAPTURE, True),)),
            (
                RoundedRouterWorker,
                (
                    ("rounded_response", RouteMode.CAPTURE, True),
                    ("rounded_full", RouteMode.FIXED_ROUTES, True),
                    ("rounded_fixed_mixture", RouteMode.FIXED_MIXTURE, True),
                ),
            ),
        ),
        comparisons=(
            ("policy_response", "historical_policy_response"),
            ("policy_response", "generation"),
            ("rounded_response", "generation"),
            ("rounded_full", "generation"),
            ("rounded_fixed_mixture", "generation"),
            ("rounded_response", "policy_response"),
            ("rounded_full", "policy_response"),
            ("rounded_fixed_mixture", "policy_response"),
        ),
    )
