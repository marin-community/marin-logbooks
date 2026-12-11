# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Optimizer variants for cold-start SFT ablations of the routed expert banks (marin#11858, marin#12610)."""

import dataclasses
from dataclasses import dataclass
from enum import StrEnum

import jax
import optax
from levanter.optim.config import OptimizerConfig
from levanter.utils.jax_utils import leaf_key_paths

from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig, clip_global_norm_before, resharded

BANK_GROUP = "bank"


class BankOptimizer(StrEnum):
    """Update rule for the routed expert banks (``expert_mlp`` weights)."""

    MUONH = "muonh"
    ADAM = "adam"
    # Adam without the first moment: the bias-corrected second moment only.
    RMSPROP = "rmsprop"


class OptimizerFamily(StrEnum):
    # MuonH on matrices and GatedNorms, AdamH on the output projection, Adam on the rest.
    GROUPED = "grouped"
    # Adam on every parameter at ``adam_lr``.
    ADAM = "adam"


@OptimizerConfig.register_subclass("grug_moe_bank_ablation_v1")
@dataclass(frozen=True)
class GrugMoeBankAblationConfig(GrugMoeMuonHConfig):
    """``GrugMoeMuonHConfig`` with the routed expert banks in their own group.

    The banks train with ``bank_optimizer`` at ``bank_lr_multiplier`` times the rate their rule has elsewhere:
    ``learning_rate`` for MuonH, ``adam_lr`` for Adam and RMSProp. With ``family`` set to ``adam`` every parameter,
    banks included, trains on Adam at ``adam_lr``.
    """

    bank_optimizer: BankOptimizer = BankOptimizer.MUONH
    bank_lr_multiplier: float = 1.0
    family: OptimizerFamily = OptimizerFamily.GROUPED

    def __post_init__(self):
        if self.expert_banks_to_adam:
            raise ValueError("bank_optimizer selects the bank rule; leave expert_banks_to_adam unset")
        if self.family == OptimizerFamily.ADAM and (
            self.bank_optimizer != BankOptimizer.ADAM or self.bank_lr_multiplier != 1.0
        ):
            raise ValueError("The adam family trains the banks on Adam at adam_lr")

    @property
    def bank_lr(self) -> float:
        base = self.learning_rate if self.bank_optimizer == BankOptimizer.MUONH else self.adam_lr
        return base * self.bank_lr_multiplier

    def bank_transform(self, learning_rate) -> optax.GradientTransformation:
        if self.bank_optimizer == BankOptimizer.MUONH:
            return self.muonh_transform(learning_rate)
        if self.bank_optimizer == BankOptimizer.ADAM:
            return resharded(self.adam_transform(learning_rate))
        # Adam's update with beta1 = 0, which needs no first-moment slot.
        return resharded(
            optax.chain(
                optax.scale_by_rms(decay=self.beta2, eps=self.epsilon, eps_in_sqrt=False, bias_correction=True),
                optax.scale(-learning_rate),
            )
        )

    def build(self, num_train_steps):
        n = self.schedule_num_train_steps_override or num_train_steps

        def optimizer(learning_rate, adam_lr, bank_lr):
            if self.family == OptimizerFamily.ADAM:
                inner = resharded(self.adam_transform(adam_lr))
            else:
                inner = optax.multi_transform(
                    {
                        "muonh": self.muonh_transform(learning_rate),
                        "adamh": self.adamh_transform(learning_rate),
                        "adam": self.adam_transform(adam_lr),
                        BANK_GROUP: self.bank_transform(bank_lr),
                    },
                    self.create_mask,
                )
            if self.global_grad_norm:
                return clip_global_norm_before(inner, self.global_grad_norm)
            return inner

        return optax.inject_hyperparams(optimizer)(
            learning_rate=self.lr_scheduler(n),
            adam_lr=self.lr_scheduler(n, override_lr=self.adam_lr),
            bank_lr=self.lr_scheduler(n, override_lr=self.bank_lr),
        )

    def create_mask(self, params):
        # The base rule sends the banks to muonh after its Adam and AdamH name checks.
        def relabel(label, path):
            return BANK_GROUP if label == "muonh" and ".expert_mlp." in path.lower() else label

        return jax.tree.map(relabel, super().create_mask(params), leaf_key_paths(params))


def bank_ablation_config(
    base: GrugMoeMuonHConfig,
    *,
    bank_optimizer: BankOptimizer,
    bank_lr_multiplier: float,
    family: OptimizerFamily,
) -> GrugMoeMuonHConfig:
    """``base`` with the bank rule applied, as a plain ``GrugMoeMuonHConfig`` whenever that class expresses it.

    MuonH or Adam banks at their group's own rate are the base class's two routings, so those arms keep its config
    and code path.
    """
    if base.expert_banks_to_adam:
        raise ValueError("Pass the base config with the banks on MuonH")
    if (
        family == OptimizerFamily.GROUPED
        and bank_lr_multiplier == 1.0
        and bank_optimizer in (BankOptimizer.MUONH, BankOptimizer.ADAM)
    ):
        return dataclasses.replace(base, expert_banks_to_adam=bank_optimizer == BankOptimizer.ADAM)
    return GrugMoeBankAblationConfig(
        **dataclasses.asdict(base),
        bank_optimizer=bank_optimizer,
        bank_lr_multiplier=bank_lr_multiplier,
        family=family,
    )
