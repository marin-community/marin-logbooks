# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build an eval-only position-gated Snowball hook from the measured probes and SAE slices."""

import argparse
import hashlib
import importlib
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from artifact_sources import BUCKET, TOKENIZER, fetch_audit_sources
from rigging.filesystem.storage_path import StoragePath
from token_calibration import PANEL_SOURCES

ORTH = "c4ca7e79f83e1cd2b886ff4db90613f47073cd5d/logbooks/203-loop-sae/scripts"
ORTH_SHA256 = "2694ca9c7cc52a80d77b7235e6b601e4aa850a2bdb15abae42f69b75bb5fd6ff"
EXIT_MARKERS = (
    "<|end_think|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    " Answer",
    " answer",
    "answer",
    " ANSW",
    "Final",
    "Answer",
)
FLOAT = np.float32
HOOK = "snowball-v025-snappy"


def load_arrays(path: StoragePath) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as arrays:
        return {name: arrays[name] for name in arrays.files}


def exit_basis(directory: Path, checkpoint: StoragePath, orth) -> np.ndarray:
    """Use the same exit-subspace construction and the Snowball tokenizer and LM head."""
    token_helpers = importlib.import_module("tok_helpers")
    tokenizer = token_helpers.download_tokenizer(str(checkpoint), directory / "tokenizer")
    marker_ids = []
    for marker in EXIT_MARKERS:
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected one Snowball token for {marker!r}")
        marker_ids.append(ids[0])
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    by_shard = {}
    for name in ("lm_head.weight", "model.norm.weight"):
        by_shard.setdefault(index[name], []).append(name)
    tensors = {}
    for shard, names in by_shard.items():
        local = orth._dl(str(checkpoint / shard), directory / shard)
        tensors.update(orth._read_safetensors_f32(local, names))
    exit_rows = tensors["lm_head.weight"][marker_ids] * tensors["model.norm.weight"][None, :]
    if np.linalg.matrix_rank(exit_rows) != len(marker_ids):
        raise ValueError("The frozen exit-token directions must span nine dimensions")
    return np.linalg.qr(exit_rows.T, mode="reduced")[0].astype(FLOAT)


def fit_slice(calibration: StoragePath, layer: int) -> dict[str, np.ndarray]:
    root = calibration / f"fit/sae-{layer}"
    paths = sorted((root / "*_slice.npz").glob(), key=str)
    if len(paths) != 1:
        raise ValueError(f"Expected one fitted SAE slice for Snowball layer {layer}")
    return load_arrays(paths[0])


def assemble(directory: Path, calibration: StoragePath, output: StoragePath) -> None:
    fetch_audit_sources(directory, PANEL_SOURCES)
    fetch_audit_sources(directory, {ORTH: {"build_exit_orth_hooks": ORTH_SHA256}})
    orth = importlib.import_module("build_exit_orth_hooks")
    base = StoragePath(TOKENIZER)
    config = json.loads((base / "config.json").read_text())
    head_count = int(config["num_attention_heads"])
    width = int(config["hidden_size"])
    basis = exit_basis(directory, base, orth)
    probe_file = calibration / "fit/f2/f2_v2_probes_bundle.npz"
    probes = load_arrays(probe_file)
    static = json.loads(Path(__file__).with_name("arm-c.json").read_text())["head_o_proj_scale"]
    payload = {}
    gate_layers = []
    for head in static:
        layer = int(head["layer"])
        previous = f"L{layer - 1:02d}"
        weight = probes[f"{previous}_w"].reshape(1, width).astype(FLOAT)
        bias = (probes[f"{previous}_b_raw"] - probes[f"{previous}_th_p995"]).reshape(1).astype(FLOAT)
        sharpness = np.asarray([8.0], dtype=FLOAT)
        delta = np.zeros((1, head_count, 1), dtype=FLOAT)
        delta[0, int(head["head"]), 0] = float(head["scale"]) - 1.0
        key = f"f2_L{layer}_"
        payload.update({key + "w": weight, key + "b": bias, key + "sharpness": sharpness, key + "delta_scale": delta})
        if layer == 22:
            payload.update({"f1_latch_w": weight, "f1_latch_b": bias, "f1_latch_sharpness": sharpness})
        gate_layers.append(layer)
    for layer, limit, normalized in ((22, 16, False), (23, 12, True)):
        arrays = fit_slice(calibration, layer)
        count = min(limit, arrays["w_enc"].shape[0])
        if count == 0 or arrays["w_enc"].shape[1] != width:
            raise ValueError(f"No qualified, correctly shaped SAE features for layer {layer}")
        decoder = orth._orth_w_dec(arrays["w_dec"][:, :count], basis, f"L{layer}")
        if np.max(np.abs(basis.T @ decoder)) > 0.0005:
            raise ValueError("The fitted clamp is not orthogonal to the frozen exit-token basis")
        prefix = f"f1_L{layer}_"
        payload.update(
            {
                prefix + "w_enc": arrays["w_enc"][:count].astype(FLOAT),
                prefix + "b_enc": arrays["b_enc"][:count].astype(FLOAT),
                prefix + "w_dec": decoder,
                prefix + "b_dec": arrays["b_dec"].astype(FLOAT),
                prefix + "thresh": arrays["thresh_p99"][:count].astype(FLOAT),
                prefix + "alpha": np.full(count, 8.0, dtype=FLOAT),
                prefix + "unit_rms": np.array(normalized),
                prefix + "use_latched_gate": np.array(True),
            }
        )
    payload["spec_json"] = np.array(
        json.dumps(
            {
                "name": HOOK,
                "f2_layers": gate_layers,
                "f1_layers": [22, 23],
                "f1_latch_layer": 22,
                "f1_latch_on_input": True,
                "pos_gate_start": 128.0,
                "pos_gate_end": 256.0,
            }
        )
    )
    buffer = io.BytesIO()
    np.savez(buffer, **payload)
    contents = buffer.getvalue()
    output.write_bytes(contents)
    digest = hashlib.sha256(contents).hexdigest()
    (output.parent / "h3_orth_export_manifest.json").write_text(
        json.dumps({"companion_runtime_hook": {"filename": output.name, "sha256": digest}}, sort_keys=True)
    )
    print(
        "SNAPPY_HOOK",
        json.dumps(
            {
                "gated_layers": gate_layers,
                "orthogonal_layers": [22, 23],
                "bytes": len(contents),
                "sha256": digest,
            }
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if "IRIS_OUTPUT_DIR" not in os.environ or any(
        not uri.startswith(f"{BUCKET}/marin/experiments/snowball-v025-followup/")
        for uri in (args.calibration, args.output)
    ):
        parser.error("Build the eval hook from the sealed Reno activation and fit artifacts")
    with TemporaryDirectory(prefix="snowball-build-snappy-") as temporary:
        sys.path.insert(0, temporary)
        assemble(Path(temporary), StoragePath(args.calibration), StoragePath(args.output))


if __name__ == "__main__":
    main()
