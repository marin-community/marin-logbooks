# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A budget-matched terminal decay on top of the direct 65K Grug schedule."""

import dataclasses

import jax.numpy as jnp
import optax
from levanter.optim.config import OptimizerConfig

from experiments.grug.moe_hero_ep.optimizer import GrugMoeMuonHConfig


@dataclasses.dataclass(frozen=True)
class Cooldown:
    """Branch at a saved phase update and cool all rates to a fraction of their own peaks."""

    restore_update: int
    duration: int
    terminal_ratio: float

    def optimizer(self, base: GrugMoeMuonHConfig, updates: int) -> GrugMoeMuonHConfig:
        """Retain Grug's transforms and clock and replace only the final rate schedule."""
        extension = base.schedule_extension
        if extension is None or updates > extension.steps:
            raise ValueError("Cooldown requires a budget inside the Grug schedule extension")
        if self.duration < 2 or not 0 < self.restore_update <= updates - self.duration:
            raise ValueError("Cooldown requires at least two updates and a restore at or before the decay starts")
        end_ratio = base.min_lr_ratio + (extension.final_lr_ratio - base.min_lr_ratio) * (updates - 1) / extension.steps
        if not 0 < self.terminal_ratio < end_ratio:
            raise ValueError(f"Cooldown terminal ratio must be positive and below the ordinary last ratio {end_ratio:g}")
        fields = {field.name: getattr(base, field.name) for field in dataclasses.fields(base) if field.init}
        return _CooldownOptimizer(**fields, updates=updates, terminal_decay=self)


@OptimizerConfig.register_subclass("mochiko_169_terminal_cooldown")
@dataclasses.dataclass(frozen=True, kw_only=True)
class _CooldownOptimizer(GrugMoeMuonHConfig):
    updates: int
    terminal_decay: Cooldown

    def lr_scheduler(self, num_train_steps, override_lr=None):
        # Grug calls this for both MuonH/AdamH and ordinary Adam. Optax counts before updating,
        # so the last rate is used at stop_step - 1 and the tail spans duration - 1 intervals.
        ordinary = super().lr_scheduler(num_train_steps, override_lr)
        peak = self.learning_rate if override_lr is None else override_lr
        decay = self.terminal_decay
        first = num_train_steps + self.updates - decay.duration
        tail = optax.linear_schedule(ordinary(first), peak * decay.terminal_ratio, decay.duration - 1)
        return lambda count: jnp.where(count <= first, ordinary(count), tail(count - first))
