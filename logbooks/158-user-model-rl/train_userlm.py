# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch==2.8.0", "peft==0.17.1", "transformers==4.55.4", "accelerate==1.10.1",
#     "huggingface-hub==0.34.4", "boto3==1.40.27",
# ]
# ///

"""One H100 LoRA pass with optional DPO against frozen SFT scores."""

import argparse
import gzip
import hashlib
import json
import os
import random
from pathlib import Path

import boto3
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 158
BUCKET = "marin-us-east-08a"
Example = tuple[list[int], list[int]]


def scores(model, batch: list[Example]) -> tuple[torch.Tensor, int]:
    """Return summed conditional log probabilities per reply, excluding every prompt and padding token."""
    width = max(len(p) + len(t) for p, t in batch)
    ids = torch.zeros((len(batch), width), dtype=torch.long)
    targets = torch.full_like(ids, -100)
    for i, (p, t) in enumerate(batch):
        ids[i, : len(p) + len(t)] = torch.tensor(p + t)
        targets[i, len(p) : len(p) + len(t)] = torch.tensor(t)
    # Right padding cannot affect earlier tokens in a causal decoder. Only project supervised positions.
    labels = targets[:, 1:].to(model.device)
    positions = labels != -100
    hidden = model.get_base_model().model(input_ids=ids[:, :-1].to(model.device), use_cache=False).last_hidden_state
    logits = model.get_base_model().lm_head(hidden[positions]).float()
    values = -F.cross_entropy(logits, labels[positions], reduction="none")
    rows = positions.nonzero()[:, 0]
    return values.new_zeros(len(batch)).index_add(0, rows, values), values.numel()


def step(model, optimizer, loss: torch.Tensor) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def fit(model, data: dict) -> None:
    """Train on length-bucketed replies, then compare same-prefix preferred and rejected continuations."""
    rng = random.Random(SEED)
    examples = data["examples"]
    rng.shuffle(examples)
    examples.sort(key=lambda pair: sum(map(len, pair)))
    microbatch = data["microbatch"]
    batches = [examples[i : i + microbatch] for i in range(0, len(examples), microbatch)]
    rng.shuffle(batches)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=data["learning_rate"])
    model.train()
    accumulate = data["accumulate"]
    updates = (len(batches) + accumulate - 1) // accumulate
    for i, start in enumerate(range(0, len(batches), accumulate), 1):
        group = batches[start : start + accumulate]
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=model.device)
        for batch in group:
            logp, count = scores(model, batch)
            loss = -logp.sum() / (count * len(group))
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if i == 1 or i % 25 == 0 or i == updates:
            print(f"sft {i}/{updates} mean_microbatch_nll={total.item():.4f}", flush=True)
    model.save_pretrained("sft_adapter", save_embedding_layers=False)

    pairs = data["pairs"]
    if not pairs:
        return
    groups = [pairs[i : i + 4] for i in range(0, len(pairs), 4)]

    def margins(group) -> torch.Tensor:
        batch = [(p, t) for p, chosen, rejected in group for t in (chosen, rejected)]
        logp, _ = scores(model, batch)
        chosen, rejected = logp.view(-1, 2).unbind(1)
        return chosen - rejected

    model.eval()
    with torch.no_grad():
        reference = [margins(group) for group in groups]
    model.train()
    optimizer = torch.optim.AdamW(params, lr=5e-6)
    for i, (group, ref) in enumerate(zip(groups, reference, strict=True), 1):
        loss = -F.logsigmoid(0.1 * (margins(group) - ref)).mean()
        step(model, optimizer, loss)
        if i == 1 or i % 12 == 0:
            print(f"dpo {i}/{len(groups)} loss={loss.item():.4f}", flush=True)
    model.save_pretrained("dpo_adapter", save_embedding_layers=False)


def train(source: Path, run: str) -> None:
    """Export adapters and a merged BF16 checkpoint for vLLM in the cluster's model bucket."""
    torch.manual_seed(SEED)
    with gzip.open(source, "rt") as stream:
        data = json.load(stream)
    s3 = boto3.client("s3")
    prefix = f"marin/models/user-model-158/{run}"
    if s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix + "/", MaxKeys=1)["KeyCount"]:
        raise FileExistsError(prefix)
    print("examples", len(data["examples"]), "pairs", len(data["pairs"]), torch.cuda.get_device_name(), flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        data["base"],
        revision=data["revision"],
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        use_safetensors=True,
    )
    if data["checkpointing"]:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=data["rank"],
        lora_alpha=2 * data["rank"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    fit(model, data)
    tokenizer = AutoTokenizer.from_pretrained(data["base"], revision=data["revision"])
    torch.cuda.empty_cache()
    model.merge_and_unload(safe_merge=True).save_pretrained("merged", max_shard_size="4GB")
    tokenizer.save_pretrained("merged")
    manifest = {
        "run": run,
        "base": data["base"],
        "revision": data["revision"],
        "data_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "files": {},
    }
    folders = ["sft_adapter", "merged"]
    if data["pairs"]:
        folders.append("dpo_adapter")
    for folder in folders:
        for file in sorted(Path(folder).iterdir()):
            if file.is_file():
                key = f"{prefix}/{file}"
                s3.upload_file(str(file), BUCKET, key)
                size = s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]
                if size != file.stat().st_size:
                    raise ValueError(f"Upload size mismatch for {file}")
                manifest["files"][str(file)] = size
    output = json.dumps(manifest, sort_keys=True)
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/manifest.json", Body=output.encode())
    (Path(os.environ["IRIS_OUTPUT_DIR"]) / "manifest.json").write_text(output)
    print("exported", prefix, output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("run")
    args = parser.parse_args()
    train(args.data, args.run)
