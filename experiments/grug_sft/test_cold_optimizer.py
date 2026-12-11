# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
import textwrap

import pytest

# experiments.grug.moe.optimizer registers the same optimizer names as the module under test, and the test session
# imports both, so each check runs in its own interpreter.
_PRELUDE = textwrap.dedent(
    """
    import jax
    import jax.numpy as jnp
    import optax

    from experiments.grug_sft.cold_optimizer import BankOptimizer, GrugMoeBankAblationConfig, OptimizerFamily
    from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

    EXPERTS, HIDDEN, INNER, VOCAB = 3, 8, 4, 11
    SHAPES = {
        "token_embed": (VOCAB, HIDDEN),
        "output_proj": (HIDDEN, VOCAB),
        "blocks": [
            {
                "attn": {"w_q": (HIDDEN, HIDDEN), "attn_gate": (2,)},
                "rms_mlp": {"weight": (HIDDEN,)},
                "mlp": {
                    "router": (HIDDEN, EXPERTS),
                    "shared": {"w_up": (HIDDEN, HIDDEN)},
                    "expert_mlp": {"w_up": (EXPERTS, HIDDEN, INNER), "w_down": (EXPERTS, INNER, HIDDEN)},
                },
            }
            for _ in range(2)
        ],
    }
    STEPS = 3
    SETTINGS = dict(learning_rate=0.02, adam_lr=0.003, warmup=0.0, weight_decay=0.0, global_grad_norm=1.0)


    def tree(seed):
        keys = iter(jax.random.split(jax.random.key(seed), 64))
        return jax.tree.map(
            lambda shape: jax.random.normal(next(keys), shape), SHAPES, is_leaf=lambda x: isinstance(x, tuple)
        )


    def last_update(config):
        # The last of STEPS updates on fixed parameters with fresh gradients each step, so moments matter.
        transform = config.build(num_train_steps=10)
        params = tree(0)
        state = transform.init(params)
        for step in range(STEPS):
            updates, state = transform.update(tree(1 + step), state, params)
        return updates


    def banks(updates):
        return [block["mlp"]["expert_mlp"] for block in updates["blocks"]]


    def without_banks(updates):
        def drop(block):
            return {**block, "mlp": {name: leaf for name, leaf in block["mlp"].items() if name != "expert_mlp"}}

        return {**updates, "blocks": [drop(block) for block in updates["blocks"]]}


    def same(a, b):
        return all(jax.tree.leaves(jax.tree.map(lambda x, y: bool(jnp.allclose(x, y, rtol=1e-5, atol=1e-9)), a, b)))


    def ablation(bank_optimizer, **settings):
        return GrugMoeBankAblationConfig(**{**SETTINGS, **settings}, bank_optimizer=bank_optimizer)
    """
)


def _run(check: str) -> None:
    result = subprocess.run([sys.executable, "-c", _PRELUDE + textwrap.dedent(check)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("bank_optimizer", "banks_to_adam"), [("muonh", False), ("adam", True)])
def test_bank_group_at_multiplier_one_takes_the_base_recipe_step(bank_optimizer, banks_to_adam):
    # Splitting the banks into their own group must not change the update the base class's two routings give.
    _run(
        f"""
        split = last_update(ablation(BankOptimizer({bank_optimizer!r})))
        base = last_update(GrugMoeMuonHConfig(**SETTINGS, expert_banks_to_adam={banks_to_adam}))
        assert same(split, base)
        """
    )


@pytest.mark.parametrize(
    ("bank_optimizer", "banks_to_adam", "bank_rate"), [("muonh", False, "learning_rate"), ("adam", True, "adam_lr")]
)
def test_bank_lr_multiplier_changes_the_rate_of_the_banks_only(bank_optimizer, banks_to_adam, bank_rate):
    _run(
        f"""
        scaled = last_update(ablation(BankOptimizer({bank_optimizer!r}), bank_lr_multiplier=10.0))
        base = GrugMoeMuonHConfig(**SETTINGS, expert_banks_to_adam={banks_to_adam})
        faster_rate = {{{bank_rate!r}: 10.0 * SETTINGS[{bank_rate!r}]}}
        faster = GrugMoeMuonHConfig(**{{**SETTINGS, **faster_rate}}, expert_banks_to_adam={banks_to_adam})
        assert same(without_banks(scaled), without_banks(last_update(base)))
        assert same(banks(scaled), banks(last_update(faster)))
        assert not same(banks(scaled), banks(last_update(base)))
        """
    )


def test_rmsprop_banks_take_the_adam_step_without_momentum():
    _run(
        """
        rmsprop = last_update(ablation(BankOptimizer.RMSPROP))
        adam = last_update(ablation(BankOptimizer.ADAM))
        momentum_free_adam = last_update(ablation(BankOptimizer.ADAM, beta1=0.0))
        assert same(banks(rmsprop), banks(momentum_free_adam))
        assert not same(banks(rmsprop), banks(adam))
        assert same(without_banks(rmsprop), without_banks(adam))
        """
    )


def test_adam_family_is_globally_clipped_adam_on_every_parameter():
    _run(
        """
        config = ablation(BankOptimizer.ADAM, family=OptimizerFamily.ADAM)
        reference = optax.chain(
            optax.clip_by_global_norm(config.global_grad_norm),
            optax.scale_by_adam(config.beta1, config.beta2, config.epsilon),
            optax.scale_by_schedule(lambda count: -config.lr_scheduler(10, override_lr=config.adam_lr)(count)),
        )
        params = tree(0)
        state = reference.init(params)
        for step in range(STEPS):
            expected, state = reference.update(tree(1 + step), state, params)
        assert same(last_update(config), expected)
        """
    )
