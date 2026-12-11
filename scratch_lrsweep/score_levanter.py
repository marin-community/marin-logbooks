# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score held-out documents' next-token loss with the training model code at the training context (scratch).

Loads a Snowflake checkpoint's params and pending router-bias state, packs the documents first-fit-decreasing into
262,144-token rows with segment ids (attention never crosses documents, as in packed SFT training), and runs the
training forward pass on the training mesh. Writes the same per-document CSV as ``score_loss`` (vLLM): summed
negative log-likelihood over every predicted token and over assistant message bodies.

Usage: python -m scratch_lrsweep.score_levanter --width W --checkpoint s3://.../step-N --docs s3://.../docs.jsonl \
    --tokenizer s3://.../tokenizer.json --label L --out s3://.../dir
"""

import argparse
import csv
import dataclasses
import io
import json
import logging
import time

import fsspec
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.checkpoint import load_checkpoint
from levanter.data.text.examples import GrugLmExample
from levanter.grug.sharding import compact_grug_mesh
from rigging.filesystem.s3_compat import configure_coreweave_s3
from tokenizers import Tokenizer

from experiments.grug_sft.ladder import OVERTRAINED_RUNGS, Stage, model_config, stage_plans
from experiments.grug_sft.snowflake_contam import GPU_ATTENTION
from experiments.grug_sft.special_token_train import _BATCH_AXES, _apply_qb_betas
from experiments.june_tpu_67b_a2b.moe.model import Block, Transformer
from scratch_lrsweep.score_loss import BOS, assistant_mask

logger = logging.getLogger(__name__)

PAD_SEGMENT = -1
DROPLESS_CAPACITY_FACTOR = 4.0
MIXED_PRECISION = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")


def document_ids(doc: dict, tokenizer: Tokenizer | None) -> list[int]:
    if "input_ids" in doc:
        ids = list(doc["input_ids"])
    else:
        assert tokenizer is not None, "documents without input_ids need --tokenizer"
        ids = tokenizer.encode(doc["text"], add_special_tokens=False).ids
    return ids if ids[:1] == [BOS] else [BOS, *ids]


def pack(lengths: list[int], row_len: int) -> list[list[int]]:
    """First-fit-decreasing bin packing of document indices into rows of at most row_len tokens."""
    rows: list[list[int]] = []
    free: list[int] = []
    for index in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if lengths[index] > row_len:
            raise ValueError(f"document {index} has {lengths[index]} tokens, over the {row_len}-token row")
        slot = next((r for r, space in enumerate(free) if space >= lengths[index]), None)
        if slot is None:
            rows.append([])
            free.append(row_len)
            slot = len(rows) - 1
        rows[slot].append(index)
        free[slot] -= lengths[index]
    return rows


def load_model(width: int, checkpoint: str, mesh, capacity_factor: float) -> Transformer:
    rung = OVERTRAINED_RUNGS[width]
    plan = next(p for p in stage_plans(rung) if p.stage == Stage.SFT)
    config = model_config(rung, plan, GPU_ATTENTION)
    config = dataclasses.replace(config, capacity_factor=capacity_factor)
    shape = jax.eval_shape(lambda: MIXED_PRECISION.cast_to_param(Transformer.init(config, key=jax.random.PRNGKey(0))))
    num_moe = sum(1 for b in shape.blocks if isinstance(b, Block) and b.mlp is not None)
    exemplar = {"params": shape, "pending_qb_betas": jax.ShapeDtypeStruct((num_moe, config.num_experts), jnp.float32)}
    loaded = load_checkpoint(exemplar, checkpoint, mesh=mesh, allow_partial=True)
    return _apply_qb_betas(loaded["params"], loaded["pending_qb_betas"])


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, choices=OVERTRAINED_RUNGS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--context-axis-size", type=int, default=2)
    parser.add_argument("--expert-axis-size", type=int, default=4)
    # Training drops tokens past expert capacity (factor 1.0). Held-out loss scores the dropless model, as vLLM
    # serves it: at 4.0 the d512 scores match vLLM to 5e-4 per set, while 1.0 reads 0.039 nats higher.
    parser.add_argument("--capacity-factor", type=float, default=DROPLESS_CAPACITY_FACTOR)
    # Diagnostic: one document per row instead of packing.
    parser.add_argument("--one-doc-per-row", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()

    tokenizer = None
    if args.tokenizer:
        with fsspec.open(args.tokenizer, "rb") as handle:
            tokenizer = Tokenizer.from_str(handle.read().decode())
    with fsspec.open(args.docs, "r") as handle:
        docs = [json.loads(line) for line in handle if line.strip()]
    ids = [document_ids(doc, tokenizer) for doc in docs]

    rung = OVERTRAINED_RUNGS[args.width]
    row_len = next(p for p in stage_plans(rung) if p.stage == Stage.SFT).context
    rows = [[i] for i in range(len(ids))] if args.one_doc_per_row else pack([len(x) for x in ids], row_len)
    mesh = compact_grug_mesh(expert_axis_size=args.expert_axis_size, context_axis_size=args.context_axis_size)
    batch_rows = int(np.prod([mesh.shape[a] for a in _BATCH_AXES if a in mesh.shape]))
    rows += [[] for _ in range(-len(rows) % batch_rows)]
    logger.info("%d documents, %d tokens, %d rows of %d", len(ids), sum(map(len, ids)), len(rows), row_len)

    # Per document: [nll over all predicted tokens, predicted tokens, nll over assistant tokens, assistant tokens].
    totals = np.zeros((len(ids), 4), dtype=np.float64)
    masks = [np.asarray(assistant_mask(x), dtype=bool) for x in ids]
    sharding = NamedSharding(mesh, P(_BATCH_AXES, None))

    with set_mesh(mesh):
        model = load_model(args.width, args.checkpoint, mesh, args.capacity_factor)

        @jax.jit
        def per_token_loss(model: Transformer, tokens: jax.Array, segments: jax.Array) -> jax.Array:
            batch = jax.vmap(lambda t, s: GrugLmExample.causal(t, segment_ids=s))(tokens, segments)
            compute = MIXED_PRECISION.cast_to_compute(model)
            return compute.next_token_loss(batch.tokens, batch.loss_weight, mask=batch.attn_mask, reduction="none")

        for start in range(0, len(rows), batch_rows):
            began = time.time()
            tokens = np.zeros((batch_rows, row_len), dtype=np.int32)
            segments = np.full((batch_rows, row_len), PAD_SEGMENT, dtype=np.int32)
            spans: list[tuple[int, int, int, int]] = []  # (row, offset, doc, length)
            for r, row in enumerate(rows[start : start + batch_rows]):
                offset = 0
                for doc in row:
                    n = len(ids[doc])
                    tokens[r, offset : offset + n] = ids[doc]
                    segments[r, offset : offset + n] = doc
                    spans.append((r, offset, doc, n))
                    offset += n
            loss = per_token_loss(model, jax.device_put(tokens, sharding), jax.device_put(segments, sharding))
            loss = np.asarray(jax.device_get(loss), dtype=np.float64)
            for r, offset, doc, n in spans:
                # Position i predicts token i + 1; the last position of a document predicts across the boundary.
                values = loss[r, offset : offset + n - 1]
                assistant = masks[doc][1:]
                totals[doc] = (values.sum(), n - 1, values[assistant].sum(), assistant.sum())
            logger.info("rows %d-%d of %d in %.1fs", start, start + batch_rows - 1, len(rows), time.time() - began)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["label", "set", "id", "tokens", "nll", "assistant_tokens", "assistant_nll"])
    for doc, (nll, n, assistant_nll, n_assistant) in zip(docs, totals, strict=True):
        writer.writerow([args.label, doc["set"], doc["id"], int(n), nll, int(n_assistant), assistant_nll])
    with fsspec.open(f"{args.out}/{args.label}.csv", "w") as handle:
        handle.write(buffer.getvalue())
    logger.info("wrote %s/%s.csv", args.out, args.label)


if __name__ == "__main__":
    main()
