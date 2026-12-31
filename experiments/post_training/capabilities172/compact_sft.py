# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One pass over matched shortest and random correct Snowball completions."""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import click
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.tokenizers import load_tokenizer
from marin.execution.artifact import Artifact
from marin.execution.lazy import OUT, ArtifactStep, apply
from marin.execution.step_runner import StepRunner
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.capabilities172 import compact_tasks, transfer_client
from experiments.post_training.snowball_sft import OPENTHOUGHTS_SPEC, snowball_resources
from experiments.sft.launcher import ArtifactDatasetSpec, HFModel, SFTPreset, SFTSpec, build_chat_data_config

VERSION = "2026.12.27.1"
ARMS = ("short", "random")
BATCH = 32
UPDATES = 16
SEQ_LEN = 2048
TRAIN_FILE = "verified.jsonl"


def _key(messages: list[dict] | tuple[dict, ...]) -> str:
    return json.dumps(messages, sort_keys=True)


def verified_rows(files: dict[str, bytes]) -> dict[str, list[dict]]:
    """Check both arms against the same ordered, distinct practice prompts and their reference answers."""
    targets = {_key(task.messages): task.target for task in compact_tasks.problems("train")}
    rows = {}
    prompts = {}
    for arm in ARMS:
        rows[arm] = []
        prompts[arm] = []
        for index, line in enumerate(files[arm].splitlines()):
            messages = json.loads(line)["messages"]
            prompt = _key(messages[:-1])
            reply = messages[-1]
            # All practice contexts contain only system and user messages. The assistant mask
            # therefore supervises just the sampled final turn, including its reasoning.
            if prompt not in targets or reply["role"] != "assistant" or reply["content"] != targets[prompt]:
                raise ValueError(f"{arm} row {index} does not match a practice prompt and its exact answer")
            reasoning = reply["reasoning_content"]
            if not reasoning.strip() or "<|" in reasoning:
                raise ValueError(f"{arm} row {index} needs plain reasoning without control tokens")
            prompts[arm].append(prompt)
            rows[arm].append({"messages": messages, "chat_template_kwargs": {"enable_thinking": True}})
    if prompts["short"] != prompts["random"]:
        raise ValueError("Arms must have identical prompts in the same order")
    if len(prompts["short"]) != BATCH * UPDATES or len(set(prompts["short"])) != BATCH * UPDATES:
        raise ValueError(f"Expected {BATCH * UPDATES} distinct practice prompts per arm")
    return rows


def practice_rows(source: str, pins: dict[str, str]) -> dict[str, list[dict]]:
    """Read both verified practice files, checking content and prompt pairing."""
    files = {}
    for name in ARMS:
        raw = (StoragePath(source) / f"{name}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != pins[name]:
            raise ValueError(f"{name}.jsonl did not match its SHA-256 pin")
        files[name] = raw
    return verified_rows(files)


def _stage(*, source: str, pins: dict[str, str], arm: str, output: str) -> None:
    rows = practice_rows(source, pins)[arm]
    path = StoragePath(output)
    path.mkdirs()
    (path / TRAIN_FILE).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def preset(arm: str, pins: dict[str, str]) -> SFTPreset[SFTSpec]:
    """Bind document cache and checkpoint identities to both private files."""
    if any(not re.fullmatch("[0-9a-f]{64}", pins[name]) for name in ARMS):
        raise ValueError("Supply both lowercase SHA-256 hex digests")
    pair = hashlib.sha256("".join(pins[name] for name in ARMS).encode()).hexdigest()
    source = ArtifactStep.adopt(f"inputs/ih172/{pair}", VERSION, source="documents", read_only=True, config=pins)
    name = f"ih172/{pair}/compact-{arm}"
    data = apply(f"documents/{name}", _stage, version=VERSION, source=source, pins=pins, arm=arm, output=OUT)
    return training_preset(arm, name, data, version=VERSION, seq_len=SEQ_LEN, updates=UPDATES, learning_rate=1e-6)


def training_preset(
    arm: str,
    name: str,
    data: ArtifactStep[Artifact],
    *,
    version: str,
    seq_len: int,
    updates: int,
    learning_rate: float,
) -> SFTPreset[SFTSpec]:
    """Use the release initializer and the same assistant-only training setup for both studies."""
    model = OPENTHOUGHTS_SPEC.model
    if not isinstance(model, HFModel):
        raise TypeError("Requires the Snowball HF initializer")
    spec = replace(
        OPENTHOUGHTS_SPEC,
        name=f"checkpoints/{name}",
        version=version,
        model=replace(model, model_ref=f"{transfer_client.BASE_MODEL}@{transfer_client.BASE_REVISION}"),
        datasets=[ArtifactDatasetSpec("compact", data, TRAIN_FILE, 1.0)],
        seq_len=seq_len,
        pack=False,
        batch_size=BATCH,
        num_train_steps=updates,
        env_vars=(("WANDB_MODE", "offline"),),
        optimizer=replace(OPENTHOUGHTS_SPEC.optimizer, learning_rate=learning_rate),
    )
    return SFTPreset(arm, spec, replace(snowball_resources(4), preemptible=True))


@click.group()
def cli():
    """Preflight local samples or build a single matched Snowball run."""


@cli.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--tokenizer", type=click.Path(exists=True, file_okay=False), default="scratch/tokenizer")
def preflight(directory: Path, tokenizer: str):
    """Check full rendered lengths and exact supervised spans with the training preprocessor."""
    files = {arm: (directory / f"{arm}.jsonl").read_bytes() for arm in ARMS}
    pins = {arm: hashlib.sha256(raw).hexdigest() for arm, raw in files.items()}
    tok = load_tokenizer(tokenizer)
    stats = {}
    for arm, rows in verified_rows(files).items():
        spec = preset(arm, pins).recipe
        stats[arm] = render_stats(spec, rows, str(directory), tokenizer, tok, pins[arm], arm)
    click.echo(json.dumps(stats))


def render_stats(
    spec: SFTSpec,
    rows: list[dict],
    directory: str,
    tokenizer: str,
    tok,
    digest: str,
    arm: str,
    *,
    excluded_markers: tuple[str, ...] = (),
    focus_boxes: bool = False,
) -> dict:
    """Verify the rendered reply and any marker exclusions against the original assistant mask."""
    component = build_chat_data_config(spec, [directory], tokenizer).components["compact"]
    fmt = component.format
    assert isinstance(fmt, ChatLmDatasetFormat)
    preprocess = fmt.build_preprocessor(tok)
    encoded = preprocess(rows)
    for index, (row, item) in enumerate(zip(rows, encoded, strict=True)):
        ids = item["input_ids"]
        if len(ids) > spec.seq_len:
            raise ValueError(f"{arm} row {index} exceeds {spec.seq_len} tokens")
        reply = row["messages"][-1]
        expected = f"{reply['content']}<|eot_id|>"
        thinking = row["chat_template_kwargs"]["enable_thinking"]
        mode = "/think" if thinking else "/nothink"
        if f"Reasoning: {mode}" not in tok.decode(ids.tolist()):
            raise ValueError(f"{arm} row {index} has an unexpected reasoning mode")
        if thinking:
            expected = f"<|start_think|>{reply['reasoning_content']}<|end_think|>{expected}"
        elif reply.get("reasoning_content"):
            raise ValueError(f"{arm} row {index} contains reasoning in nonthinking mode")
        mask = item["assistant_masks"]
        focus = focus_boxes and "chat_template" in row["chat_template_kwargs"]
        if excluded_markers or focus:
            # Compare every token and loss position with the original chat template.
            (control,) = preprocess([dict(row, chat_template_kwargs={"enable_thinking": thinking})])
            if ids.tolist() != control["input_ids"].tolist():
                raise ValueError(f"{arm} row {index} changed the rendered tokens")
            supervised = control["assistant_masks"]
            if tok.decode(ids[supervised == 1].tolist()) != expected:
                raise ValueError(f"{arm} row {index} has an unexpected control span")
            wanted = supervised.copy()
            if focus:
                # Only the derivation and its trailing newline should disappear from the loss.
                work, box = (reply.get("reasoning_content") or reply["content"]).rsplit("\n", 1)
                if not box.startswith(r"\boxed{") or not work.strip():
                    raise ValueError(f"{arm} row {index} has no terminal box after the work")
                start = int(supervised.argmax()) + int(thinking)
                work_ids = tok.encode(work + "\n", add_special_tokens=False)
                if ids[start : start + len(work_ids)].tolist() != work_ids:
                    raise ValueError(f"{arm} row {index} has a token crossing the box boundary")
                wanted[start : start + len(work_ids)] = 0
            for marker in excluded_markers:
                (marker_id,) = tok.encode(marker, add_special_tokens=False)
                positions = ids == marker_id
                if int(positions.sum()) != int(thinking):
                    raise ValueError(f"{arm} row {index} has unexpected reasoning markers")
                wanted[positions] = 0
            if mask.tolist() != wanted.tolist():
                raise ValueError(f"{arm} row {index} changed the wrong loss positions")
        elif tok.decode(ids[mask == 1].tolist()) != expected:
            raise ValueError(f"{arm} row {index} has an unexpected supervised span")
    return {
        "sha256": digest,
        "rows": len(rows),
        "max_tokens": max(len(item["input_ids"]) for item in encoded),
        "supervised_tokens": sum(int(item["assistant_masks"].sum()) for item in encoded),
    }


@cli.command()
@click.argument("arm", type=click.Choice(ARMS))
@click.argument("short_sha256")
@click.argument("random_sha256")
@click.option("--run", is_flag=True)
def train(arm: str, short_sha256: str, random_sha256: str, run: bool):
    """Preview the graph locally, or run on the Iris coordinator."""
    model = preset(arm, {"short": short_sha256, "random": random_sha256}).model()
    StepRunner().run([model.step.lower()], dry_run=not run)


if __name__ == "__main__":
    cli()
