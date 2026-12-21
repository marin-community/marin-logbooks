# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Snowball & Mochiko prefix routed-layer muting and report generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from build_report import aggregate_records, build_groups, parse_jsonl_logs, render_html, write_summary_csv
from eval_prefix import (
    ALL_SPECS,
    DOMAINS,
    MOCHIKO_SPECS,
    PREFIX_JSONL_TAG,
    SNOWBALL_SPECS,
    load_snowball_hf,
    mochiko_model_config,
    mute_mochiko_prefix,
    mute_snowball_layer,
    mute_snowball_prefix,
    mute_snowball_window,
    resolve_specs,
    score_mochiko,
    score_snowball,
)
from jax.sharding import AxisType, Mesh
from levanter.models.snowball import (
    SnowballConfig,
    SnowballTransformer,
    snowball_from_state_dict,
    snowball_to_state_dict,
)
from levanter.testing.devices import use_test_devices
from safetensors.numpy import save_file

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer


def _single_device_mesh() -> Mesh:
    dev = jax.devices("cpu")[0]
    return Mesh(
        np.asarray([dev]).reshape((1, 1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )


def _tiny_mochiko(num_layers: int = 4) -> Transformer:
    cfg = GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_shared_experts=2,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=1,
        head_dim=8,
        max_seq_len=32,
        sliding_window=8,
        global_every=2,
        capacity_factor=4.0,
        initializer_std=0.2,
        latent_dim=16,
        sconv=True,
        rope_fused=True,
        attention_implementation="reference",
        moe_implementation="scatter",
    )
    return Transformer.init(cfg, key=jax.random.PRNGKey(0))


def _tiny_snowball(num_layers: int = 4) -> tuple[SnowballTransformer, SnowballConfig]:
    cfg = SnowballConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        max_seq_len=32,
        sliding_window=8,
        initializer_std=0.2,
        attention_implementation="reference",
        moe_implementation="scatter",
    )
    return SnowballTransformer.init(cfg, key=jax.random.PRNGKey(1)), cfg


def test_mochiko_prefix_mutes_only_routed_outputs_in_first_n_layers():
    """Muting layers 0..N-1 in Mochiko removes routed experts in 0..N-1 while keeping attn, shared, residual, and >=N."""
    mesh = _single_device_mesh()
    tokens = jnp.asarray([[1, 5, 9, 2, 7, 3, 11, 4], [2, 8, 6, 12, 3, 9, 5, 1]], dtype=jnp.int32)
    with jax.set_mesh(mesh):
        model = _tiny_mochiko(num_layers=4)
        base_loss = np.asarray(score_mochiko(model, tokens))
        m0_loss = np.asarray(score_mochiko(mute_mochiko_prefix(model, 0), tokens))
        np.testing.assert_array_equal(m0_loss, base_loss)

        m2 = mute_mochiko_prefix(model, 2)
        m2_loss = np.asarray(score_mochiko(m2, tokens))
        assert not np.allclose(m2_loss, base_loss), "Muting routed layers 0..1 must change loss on non-zero weights"

        # Perturbing routed expert weights in muted layers (0, 1) must have ZERO effect on m2 loss.
        perturbed_muted_routed = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.mlp.expert_mlp.w_down,
            m2,
            m2.stacked_blocks.stacked.mlp.expert_mlp.w_down.at[:2].add(1.0),
        )
        np.testing.assert_array_equal(np.asarray(score_mochiko(perturbed_muted_routed, tokens)), m2_loss)

        # Perturbing routed expert weights in unmuted layer 2 MUST change loss.
        perturbed_live_routed = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.mlp.expert_mlp.w_down,
            m2,
            m2.stacked_blocks.stacked.mlp.expert_mlp.w_down.at[2].add(0.5),
        )
        assert not np.allclose(np.asarray(score_mochiko(perturbed_live_routed, tokens)), m2_loss)

        # Perturbing shared expert weights in muted layer 0 MUST change loss (shared path preserved).
        perturbed_shared = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.shared[0].w_down,
            m2,
            m2.stacked_blocks.stacked.shared[0].w_down.at[0].add(0.5),
        )
        assert not np.allclose(np.asarray(score_mochiko(perturbed_shared, tokens)), m2_loss)

        # Perturbing attention output weights in muted layer 0 MUST change loss (attention preserved).
        perturbed_attn = eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.attn.w_o,
            m2,
            m2.stacked_blocks.stacked.attn.w_o.at[0].add(0.5),
        )
        assert not np.allclose(np.asarray(score_mochiko(perturbed_attn, tokens)), m2_loss)


def test_snowball_prefix_mutes_only_routed_outputs_on_4_device_fsdp_mesh():
    """Snowball incremental prefix muting works on a 4-device explicit FSDP mesh (data=4, expert=1)."""
    with use_test_devices(4) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape((1, 4, 1, 1, 1)),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        tokens = jnp.asarray(
            [
                [1, 5, 9, 2, 7, 3, 11, 4],
                [2, 8, 6, 12, 3, 9, 5, 1],
                [4, 3, 7, 1, 9, 10, 2, 6],
                [7, 6, 5, 4, 3, 2, 1, 8],
            ],
            dtype=jnp.int32,
        )
        with jax.set_mesh(mesh):
            model, cfg = _tiny_snowball(num_layers=4)
            # Also exercise state_dict round-trip (same path as HF safetensors loading).
            sd = snowball_to_state_dict(model)
            reloaded = snowball_from_state_dict(SnowballTransformer.init(cfg, key=jax.random.PRNGKey(99)), sd)

            base_loss = np.asarray(score_snowball(reloaded, tokens))
            np.testing.assert_allclose(base_loss, np.asarray(score_snowball(model, tokens)), rtol=0, atol=1e-6)

            middle = mute_snowball_window(reloaded, 1, 3)
            for i, block in enumerate(middle.blocks):
                original = reloaded.blocks[i]
                if i in (1, 2):
                    assert not np.any(np.asarray(block.mlp.expert_mlp.w_down))
                    assert np.any(np.asarray(original.mlp.expert_mlp.w_down))
                else:
                    np.testing.assert_array_equal(block.mlp.expert_mlp.w_down, original.mlp.expert_mlp.w_down)
                np.testing.assert_array_equal(block.shared.w_down, original.shared.w_down)
                np.testing.assert_array_equal(block.attn.w_o, original.attn.w_o)

            # Incremental layer muting matches bulk mute_snowball_prefix exactly.
            inc = reloaded
            for n in range(1, cfg.num_layers + 1):
                inc = mute_snowball_layer(inc, n - 1)
                bulk = mute_snowball_prefix(reloaded, n)
                np.testing.assert_array_equal(
                    np.asarray(score_snowball(inc, tokens)), np.asarray(score_snowball(bulk, tokens))
                )

            m2 = mute_snowball_prefix(reloaded, 2)
            m2_loss = np.asarray(score_snowball(m2, tokens))
            assert not np.allclose(m2_loss, base_loss)

            # Perturbing routed expert gate weights in muted layer 0 has ZERO effect.
            perturbed_muted_routed = eqx.tree_at(
                lambda m: m.blocks[0].mlp.expert_mlp.w_gate,
                m2,
                m2.blocks[0].mlp.expert_mlp.w_gate + 1.0,
            )
            np.testing.assert_array_equal(np.asarray(score_snowball(perturbed_muted_routed, tokens)), m2_loss)

            # Perturbing routed expert w_down in unmuted layer 2 MUST change loss.
            perturbed_live_routed = eqx.tree_at(
                lambda m: m.blocks[2].mlp.expert_mlp.w_down,
                m2,
                m2.blocks[2].mlp.expert_mlp.w_down + 0.5,
            )
            assert not np.allclose(np.asarray(score_snowball(perturbed_live_routed, tokens)), m2_loss)

            # Perturbing shared expert in muted layer 0 MUST change loss.
            perturbed_shared = eqx.tree_at(
                lambda m: m.blocks[0].shared.w_down,
                m2,
                m2.blocks[0].shared.w_down + 0.5,
            )
            assert not np.allclose(np.asarray(score_snowball(perturbed_shared, tokens)), m2_loss)

            # Perturbing attention w_o in muted layer 0 MUST change loss.
            perturbed_attn = eqx.tree_at(
                lambda m: m.blocks[0].attn.w_o,
                m2,
                m2.blocks[0].attn.w_o + 0.5,
            )
            assert not np.allclose(np.asarray(score_snowball(perturbed_attn, tokens)), m2_loss)


def test_mochiko_configs_match_recipe_across_all_rungs_and_stages():
    expected_shapes = {
        "d512": (6, 512, 256),
        "d768": (8, 768, 384),
        "d1024": (12, 1024, 512),
        "d1536": (16, 1536, 768),
    }
    expected_qk = {
        "ctx4k": (4096, 1.3, None),
        "ctx16k": (16384, 1.48, None),
        "ctx65k": (65536, 1.66, None),
        "ctx262k": (262144, 1.66, 65536),
        "sft": (262144, 1.66, 65536),
    }
    assert len(MOCHIKO_SPECS) == 20
    assert len(SNOWBALL_SPECS) == 4
    for spec in MOCHIKO_SPECS:
        cfg = mochiko_model_config(spec.variant, spec.stage)
        layers, hidden, latent = expected_shapes[spec.variant]
        seq_len, qk_mult, n_floor = expected_qk[spec.stage]
        assert cfg.num_layers == layers
        assert cfg.hidden_dim == hidden
        assert cfg.latent_dim == latent
        assert cfg.num_experts == 384
        assert cfg.num_experts_per_token == 8
        assert cfg.num_shared_experts == 2
        assert cfg.max_seq_len == seq_len
        assert math.isclose(cfg.qk_mult, qk_mult)
        assert cfg.log_scaling_n_floor == n_floor
        assert cfg.num_expert_waves == 1
        assert cfg.expert_chunks == 1

    assert len(resolve_specs(["mochiko-all"])) == 20
    assert len(resolve_specs(["snowball-all"])) == 4
    assert len(resolve_specs(["mochiko-d1024"])) == 5


def test_report_pipeline_paired_se_and_html_csv(tmp_path: Path):
    """End-to-end test of JSONL parsing, paired SE math, summary CSV, and self-contained HTML."""
    rng = np.random.default_rng(42)
    log_path = tmp_path / "synthetic.log"
    lines: list[str] = []
    specs_to_emit = [
        (ALL_SPECS["snowball-base-42150"], 26, 2560, None, 256, 4, 1),
        (ALL_SPECS["mochiko-d512-ctx4k"], 6, 512, 256, 384, 8, 2),
        (ALL_SPECS["mochiko-d512-sft"], 6, 512, 256, 384, 8, 2),
    ]
    for spec, depth, hidden, latent, experts, top_k, shared in specs_to_emit:
        for domain in DOMAINS:
            base_docs = rng.normal(loc=3.0 if domain == "c4_en" else 2.0, scale=0.4, size=32)
            for n in range(depth + 1):
                shift = 0.002 * (n**1.5)
                doc_losses = base_docs + shift + (0.0 if n == 0 else rng.normal(0.0, 0.0005 * n, size=32))
                rec = {
                    "run": spec.run,
                    "family": spec.family,
                    "variant": spec.variant,
                    "stage": spec.stage,
                    "step": spec.step,
                    "depth": depth,
                    "hidden_dim": hidden,
                    "latent_dim": latent,
                    "num_experts": experts,
                    "top_k": top_k,
                    "num_shared": shared,
                    "uri": spec.uri,
                    "domain": domain,
                    "n": n,
                    "losses": [round(float(x), 8) for x in doc_losses],
                }
                lines.append(f"[12:00:00] task=test | {PREFIX_JSONL_TAG}{json.dumps(rec)}")
    log_path.write_text("\n".join(lines) + "\n")

    records = parse_jsonl_logs([log_path])
    summaries = aggregate_records(records)
    assert [s.run for s in summaries] == ["mochiko-d512-ctx4k", "mochiko-d512-sft", "snowball-base-42150"]
    for s in summaries:
        for dom in range(3):
            means, errs = s.data[dom]
            assert len(means) == s.depth + 1
            assert errs[0] == 0.0
            assert errs[-1] > 0.0

    groups = build_groups(summaries)
    assert [g["id"] for g in groups] == ["snowball", "mochiko-scale", "mochiko-d512"]

    csv_path = tmp_path / "summary.csv"
    write_summary_csv(summaries, csv_path)
    csv_lines = csv_path.read_text().strip().splitlines()
    # Header + 3 domains * (27 + 7 + 7) = 1 + 123 = 124
    assert len(csv_lines) == 124

    html = render_html(summaries)
    assert "<!doctype html>" in html
    assert "Snowball Base · 65K cooldown (step 42,150)" in html
    assert "Mochiko d512 · 262K SFT" in html
    assert "s3://marin-us-east-02a/marin/exports/grug/june-67b-a2b/step-42150" in html
    assert "__DATA_JSON__" not in html


def test_load_snowball_hf_from_safetensors_on_4_device_mesh(tmp_path: Path):
    """End-to-end test of load_snowball_hf (config.json + safetensors + donate='all' JIT) on a 4-device mesh."""
    with use_test_devices(4) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape((1, 4, 1, 1, 1)),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        tokens = jnp.asarray(
            [
                [1, 5, 9, 2, 7, 3, 11, 4],
                [2, 8, 6, 12, 3, 9, 5, 1],
                [4, 3, 7, 1, 9, 10, 2, 6],
                [7, 6, 5, 4, 3, 2, 1, 8],
            ],
            dtype=jnp.int32,
        )
        with jax.set_mesh(mesh):
            model, cfg = _tiny_snowball(num_layers=4)
            expected = np.asarray(score_snowball(model, tokens))
            sd = snowball_to_state_dict(model)
            ckpt_dir = tmp_path / "snowball_hf"
            ckpt_dir.mkdir()
            hf_cfg = cfg.to_hf_config(cfg.vocab_size)
            (ckpt_dir / "config.json").write_text(hf_cfg.to_json_string())
            np_sd = {k: np.asarray(v, dtype=np.float32) for k, v in sd.items()}
            save_file(np_sd, str(ckpt_dir / "model.safetensors"))

            loaded, loaded_cfg = load_snowball_hf(
                str(ckpt_dir),
                attention_implementation="reference",
                moe_implementation="scatter",
                dtype=jnp.float32,
            )
            assert loaded_cfg.num_layers == 4
            assert loaded_cfg.moe_capacity_factor is None
            actual = np.asarray(score_snowball(loaded, tokens))
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
