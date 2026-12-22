#!/usr/bin/env python3
"""Live check for the non-agentic seed-task sources.

For each non-agentic source: draw N rows with the same sampler and renderer that built the
parquet, make one plain chat call to GLM-5.3-Flash on Together (no harness, no sandbox), and
grade the answer with the best grader the source itself supports. Records, per source and per
task: the rendered task, the answer, the grade, and a status that states exactly why a source
is not green.

Runs in-region on cw-rno2a; writes JSONL to regional S3.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import logging
import os
import random
import re
import sys
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_seed_tasks as bst

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck")

MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
SECRET_DIR = Path("/run/rigging/secrets")
LIVE_SEED = bst.MASTER_SEED + 7
ROWS_PER_SOURCE = 3
MAX_LOADED_ROWS = 240
# Sources whose shipped rows are not a plain copy of the upstream repo: the eval sources carry
# fuzzed task text, and the EnvCommons entries were materialised by a bundled prepare_data.py.
SHIPPED_SLUGS = {
    "bytedance_seed_beyondaime",
    "cyberagent_adtec",
    "facebook_advancedif",
    "openstellarteam_chinese_simpleqa",
    "bytedance_seed_discox",
    "abachaa_medec",
    "marcusm117_proofnet_verified",
    "envcommons_adme",
    "envcommons_bioactive",
}

# Grader families
MCQA = "mcqa"
NUMERIC = "numeric"
EXACT = "exact"
JUDGE = "judge"
JSONSCHEMA = "jsonschema"
RDKIT = "rdkit"
BUNDLE_REGEX = "bundle_regex"
NO_GRADER = "no_grader"
TOOLCHAIN = "toolchain"
FUZZED_NO_REF = "fuzzed_no_reference"


@dataclass
class Plan:
    """How one source's answers are graded."""

    kind: str
    note: str = ""
    needs_image: bool = False
    tool: str = ""
    ref: Callable[[dict[str, Any]], Any] | None = None
    answer_suffix: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


def _first(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    for n in names:
        if row.get(n) not in (None, "", [], {}):
            return row[n]
    return None


# ---------------------------------------------------------------- references


def ref_letter(row: dict[str, Any]) -> Any:
    """The reference as an option letter: int indices and option texts become letters."""
    ans = _first(row, ("answer", "Answer", "label", "correct_answer"))
    if isinstance(ans, list):
        ans = ans[0] if ans else None
    choices = row.get("choices") or row.get("options")
    if isinstance(ans, int) and isinstance(choices, list) and 0 <= ans < 26:
        return chr(65 + ans)
    if isinstance(ans, str):
        text = ans.strip()
        if len(text) <= 2 and text.isalpha():
            return text.upper()
        if isinstance(choices, list) and text in choices:
            return chr(65 + choices.index(text))
    return ans


def ref_choice_text(row: dict[str, Any]) -> Any:
    """Reference answer as text: option indices become the option they name."""
    ans = _first(row, ("answer", "Answer", "label", "correct_answer"))
    choices = row.get("choices") or row.get("options")
    if isinstance(ans, list):
        ans = ans[0] if ans else None
    if isinstance(ans, int) and isinstance(choices, list) and 0 <= ans < len(choices):
        return choices[ans]
    if isinstance(choices, list) and isinstance(ans, str) and len(ans) <= 2 and ans.isalpha():
        idx = ord(ans.upper()) - 65
        if 0 <= idx < len(choices):
            return choices[idx]
    return ans


def ref_text(row: dict[str, Any]) -> Any:
    return _first(row, ("answer", "solution", "output", "target", "response", "completion", "gold"))


def ref_alea_gold(row: dict[str, Any]) -> Any:
    meta = row.get("meta")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except json.JSONDecodeError:
            return None
    if isinstance(meta, dict):
        gold = meta.get("gold")
        if isinstance(gold, dict):
            return gold
    return None


def ref_go_pred(row: dict[str, Any]) -> Any:
    return row.get("go_pred") or row.get("go_ids")


def ref_zinc(row: dict[str, Any]) -> Any:
    return row.get("smiles")


def ref_schema(row: dict[str, Any]) -> Any:
    return row.get("schema_str")


PLANS: dict[str, Plan] = {
    # ---- closed-form question answering with a stored answer
    "ricdomolm_caselawqa_8k": Plan(JUDGE, "answer compared by judge; mixed question family", ref=ref_choice_text),
    "tiger_lab_webinstruct_verified": Plan(JUDGE, "stored answer compared by judge", ref=ref_text),
    "datajuicer_verisciqa": Plan(JUDGE, "stored option text; figure dropped from TASK", needs_image=True, ref=ref_choice_text),
    "alea_institute_alea_web_svg": Plan(NUMERIC, "meta.gold numeric answer", ref=ref_alea_gold),
    "sagawa_zinc_canonicalized": Plan(RDKIT, "reference SMILES canonicalisation", ref=ref_zinc),
    "nvidia_nemotron_rl_instruction_following_structured_outputs_v2": Plan(
        JSONSCHEMA, "schema_str validated on the reply", ref=ref_schema
    ),
    # ---- instruction following with the source's own verifier
    "tasktrove_laion_nemotron_gym_instruction_following_citation_v2": Plan(
        BUNDLE_REGEX, "bundle regex verifier run on the reply as answer.txt", answer_suffix=False
    ),
    "tasktrove_laion_nemotron_gym_instruction_following_freeform_v2": Plan(
        BUNDLE_REGEX, "bundle regex verifier run on the reply as answer.txt", answer_suffix=False
    ),
    # ---- reference-answer judging
    "mbzuai_medix_rl_data": Plan(JUDGE, "solution compared by judge; image dropped from TASK", needs_image=True, ref=ref_text),
    "wanglab_bioreason_pro_rl_reasoning_data": Plan(JUDGE, "go_pred compared by judge", ref=ref_go_pred),
    # ---- eval sources whose fuzzed rows carry no answer
    "marcusm117_proofnet_verified": Plan(
        JUDGE, "reference-free rubric judge on the proof; Lean kernel not exercised, so weaker"
    ),
    "cyberagent_adtec": Plan(JUDGE, "reference-free rubric judge (free-form source), flagged weaker"),
    "facebook_advancedif": Plan(JUDGE, "reference-free rubric judge (free-form source), flagged weaker"),
    "bytedance_seed_beyondaime": Plan(NUMERIC, "solve-and-agree reference, numeric checker"),
    "openstellarteam_chinese_simpleqa": Plan(EXACT, "solve-and-agree reference, exact string checker"),
    "bytedance_seed_discox": Plan(JUDGE, "reference-free rubric judge (free-form source), flagged weaker"),
    "abachaa_medec": Plan(JUDGE, "reference-free rubric judge (free-form source), flagged weaker"),
    # ---- programmatic RL-verifier sources (reference lives in the verifier/data)
    "envcommons_adme": Plan(NO_GRADER, "verifier ships in the EnvCommons GitHub repo; dataset rows carry inputs only"),
    "envcommons_bioactive": Plan(NO_GRADER, "verifier ships in the EnvCommons GitHub repo; dataset rows carry inputs only"),
    # ---- proof and compile sources
    "goedel_v3": Plan(TOOLCHAIN, "Lean 4 + Mathlib kernel replay", tool="lean"),
    "goedellm_rl_dataset_v2_lean4_completion": Plan(TOOLCHAIN, "Lean 4 + Mathlib kernel replay", tool="lean"),
    "goedellm_rl_dataset_v2_lean4_revision": Plan(TOOLCHAIN, "Lean 4 + Mathlib kernel replay", tool="lean"),
    "project_numina_kimina_prover_promptset": Plan(TOOLCHAIN, "Lean 4 + Mathlib kernel replay", tool="lean"),
    "nvidia_nemotron_math_proofs_v3_rl": Plan(JUDGE, "natural-language proof judged; no stored reference"),
    "ai_institute_bsc_systemverilog_rl_12k": Plan(TOOLCHAIN, "SystemVerilog compile + testbench", tool="verilog"),
    "praha_labs_tikz_qwen4_datikz_422k": Plan(TOOLCHAIN, "LaTeX/TikZ compile + image similarity", tool="latex"),
    "kyhe_spec_first_geometry_tikz": Plan(TOOLCHAIN, "LaTeX/TikZ compile + image similarity", tool="latex"),
    "piyushgupta53_english_to_latex_notation_sft": Plan(JUDGE, "LaTeX compared to the reference rendering", ref=ref_text),
    "ccore_threejs_3d_scenes_v2": Plan(TOOLCHAIN, "Three.js headless render + rubric", tool="threejs"),
    "crawlshark_text_to_svg": Plan(TOOLCHAIN, "SVG render + visual similarity", tool="svg"),
    "dattasid_draftforge_cad_engineering_drawings": Plan(TOOLCHAIN, "CadQuery execution + drawing match", tool="cad"),
    # ---- SFT tasks-only sources
    "ricardo_stage_3": Plan(NO_GRADER, "SFT traces only, no ground truth upstream"),
    "nvidia_nemotron_sft_finance_document_grounded_reasoning_v1": Plan(NO_GRADER, "SFT source, tasks only"),
    "openmed_medical_reasoning_sft_qwen3_next_80b": Plan(NO_GRADER, "SFT source, tasks only"),
    "nvidia_when2call": Plan(NO_GRADER, "SFT source, tasks only"),
    # ---- remaining judge sources
    "nemotron_nemotron_cascade_2_rl_data_if_rl": Plan(JUDGE, "constraint list checked by judge", ref=ref_text),
    "vinod_anbalagan_chart_reasoning_verified": Plan(JUDGE, "stored answer compared by judge", ref=ref_choice_text),
}


# ---------------------------------------------------------------- model


def together_key() -> str:
    """Together credential from the job environment or the mounted secret bundle."""
    key = os.environ.get("TOGETHER_API_KEY")
    if key:
        return key
    for name in ("TOGETHER_API_KEY", "together_api_key", "TOGETHER_API_KEY.txt"):
        path = SECRET_DIR / name
        if path.exists():
            text = path.read_text().strip().splitlines()
            for line in text:
                if line.startswith("TOGETHER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"')
            if text:
                return text[0].strip().strip('"')
    raise RuntimeError(f"no TOGETHER_API_KEY in the environment or {SECRET_DIR}")


def together_call(messages: list[dict[str, Any]], temperature: float = 0.0, max_tokens: int = 32768) -> str:
    key = together_key()
    body = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
        }
    ).encode()
    last: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                TOGETHER_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    # urllib's default agent is refused by the endpoint's edge; a plain client agent is not.
                    "User-Agent": "curl/8.0",
                },
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode())
            return payload["choices"][0]["message"]["content"] or ""
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"together call failed: {last}")


PROMPT_SUFFIX = (
    "\n\n---\nAnswer the task above completely. Finish with a final line of exactly the form\n"
    "FINAL ANSWER: <your answer>"
)


# ---------------------------------------------------------------- graders


def _last_line_answer(text: str) -> str:
    m = re.findall(r"(?:FINAL ANSWER|ANSWER)\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("*_` ")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1].strip("*_` ") if lines else ""


def grade_mcqa(text: str, options: list[str] | None, ref: Any) -> tuple[float | None, str]:
    declared = re.findall(r"(?:FINAL ANSWER|ANSWER)\s*[:：]\s*(.+)", text, flags=re.IGNORECASE)
    ans = declared[-1].strip() if declared else _last_line_answer(text)
    letters = re.findall(r"\b([A-J])\b", ans.upper())[:1]
    if not letters:
        return None, f"no option letter in final answer: {ans[:80]!r}"
    picked = letters[0]
    target = str(ref).strip().upper() if ref is not None else ""
    if target and target.isalpha() and len(target) <= 2:
        return (1.0 if picked == target else 0.0), f"picked {picked}, reference {target}"
    if options and target in options:
        return (1.0 if options[ord(picked) - 65] == target else 0.0), "compared against option text"
    return None, f"reference {target!r} is not an option letter"


def grade_numeric(text: str, ref: Any) -> tuple[float | None, str]:
    ans = _last_line_answer(text)
    nums = re.findall(r"-?\d+(?:\.\d+)?", ans.replace(",", ""))
    if not nums:
        return None, f"no number in final answer: {ans[:80]!r}"
    got = float(nums[-1])
    if isinstance(ref, dict):
        ref = next(iter(ref.values())) if ref else None
    try:
        want = float(ref)
    except (TypeError, ValueError):
        return None, f"__nonnumeric__:{ref!r}"
    ok = abs(got - want) <= max(1e-6, abs(want) * 1e-6)
    return (1.0 if ok else 0.0), f"got {got}, reference {want}"


def grade_exact(text: str, ref: Any) -> tuple[float | None, str]:
    ans = _last_line_answer(text)

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    if ref is None:
        return None, "no reference"
    return (1.0 if norm(ans) == norm(str(ref)) else 0.0), "normalised string equality"


def grade_judge(task: str, text: str, ref: Any) -> tuple[float | None, str]:
    ref_block = f"\n\nReference answer:\n{ref}" if ref not in (None, "", [], {}) else ""
    rubric = (
        "You are grading one answer to a task. Compare the candidate answer with the reference answer"
        if ref_block
        else "You are grading one answer to a task that ships no reference answer. Decide whether the answer is a "
        "complete, correct response to the task as stated, using your own knowledge"
    )
    prompt = (
        f"{rubric}. Reply with a JSON object {{\"score\": 0 or 1, \"reason\": \"one sentence\"}} and nothing else. "
        "Score 1 only when the answer is correct and answers what was asked.\n\n"
        f"Task:\n{task[:8000]}{ref_block[:4000]}\n\nCandidate answer:\n{text[:8000]}"
    )
    obj = _judge_json(prompt)
    return float(1 if obj.get("score") in (1, "1", True) else 0), str(obj.get("reason", ""))[:200]


def _judge_json(prompt: str) -> dict[str, Any]:
    """Ask the judge for {score, reason}; LaTeX braces in the reason must not break parsing."""
    last = ""
    decoder = json.JSONDecoder()
    for _ in range(2):
        raw = together_call([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=4096)
        last = raw
        text = re.sub(r"```(?:json)?", "", raw)
        for idx, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text, idx)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "score" in obj:
                return obj
    # A judge that writes LaTeX without escaping it produces JSON that cannot parse; the score
    # token is still unambiguous, so read it directly rather than scoring the item as an error.
    m = re.search(r'"score"\s*:\s*([01])', last)
    if m:
        reason = re.search(r'"reason"\s*:\s*"(.*?)(?:"\s*[,}]|$)', last, flags=re.S)
        return {"score": int(m.group(1)), "reason": (reason.group(1) if reason else "")[:200], "parsed_fallback": True}
    raise RuntimeError(f"judge returned no score object: {last[:200]!r}")


def grade_jsonschema(text: str, schema_str: str) -> tuple[float | None, str]:
    try:
        schema = json.loads(schema_str)
    except (TypeError, json.JSONDecodeError):
        return None, "schema_str is not JSON"
    body = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    candidate = body.group(1) if body else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        return 0.0, "no JSON object in the reply"
    try:
        obj = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        return 0.0, f"reply JSON does not parse: {exc}"
    try:
        import jsonschema

        jsonschema.validate(obj, schema)
        return 1.0, "validated against schema_str"
    except ImportError:
        required = set(schema.get("required", []))
        if required and not required.issubset(obj.keys()):
            return 0.0, f"missing required keys {sorted(required - set(obj.keys()))}"
        return 1.0, "required keys present (jsonschema not installed)"
    except Exception as exc:  # noqa: BLE001 - validation failure is the grade
        return 0.0, f"schema violation: {str(exc)[:160]}"


def grade_rdkit(text: str, ref: Any) -> tuple[float | None, str]:
    from rdkit import Chem

    ans = _last_line_answer(text)
    m = re.search(r"[A-Za-z0-9@+\-\[\]\(\)=#$:/\\%.]{3,}", ans)
    if not m:
        return None, "no SMILES-like string in the final answer"
    got = Chem.MolFromSmiles(m.group(0))
    want = Chem.MolFromSmiles(str(ref)) if ref else None
    if got is None:
        return 0.0, "reply is not a valid SMILES"
    if want is None:
        return None, "reference SMILES does not parse"
    ok = Chem.MolToSmiles(got) == Chem.MolToSmiles(want)
    return (1.0 if ok else 0.0), f"canonical {Chem.MolToSmiles(got)[:60]} vs {Chem.MolToSmiles(want)[:60]}"


def grade_bundle_regex(bundle: bytes, text: str) -> tuple[float | None, str]:
    """Run the task bundle's own regex verifier against the reply, no sandbox."""
    with tarfile.open(fileobj=io.BytesIO(bundle)) as tf:
        names = {m.name: m for m in tf.getmembers()}
        data_name = next((n for n in names if n.endswith("verifier_data.json")), None)
        if not data_name:
            return None, "bundle has no verifier_data.json"
        data = json.loads(tf.extractfile(data_name).read().decode())
    if "needles" in data:
        needles = [str(n) for n in data.get("needles") or []]
        mode = str(data.get("mode") or "any_of")
        wer = text if data.get("case_sensitive") else text.lower()
        items = needles if data.get("case_sensitive") else [n.lower() for n in needles]
        if not items:
            return None, "verifier_data has no needles"
        hits = [n for n in items if n in wer]
        if mode == "exact":
            ok = len(items) == 1 and wer.strip() == items[0].strip()
        elif mode == "all_of":
            ok = len(hits) == len(items)
        elif mode == "none_of":
            ok = not hits
        else:
            ok = bool(hits)
        return (1.0 if ok else 0.0), f"needles mode={mode} hits={len(hits)}/{len(items)}"

    regexes = data.get("verify_regex") or []
    min_matches = int(data.get("verify_min_matches") or 1)
    if not regexes:
        return None, f"verifier_data has no verify_regex or needles (keys={sorted(data)})"
    text = text[: 256 * 1024]
    anchored: set[int] = set()
    inline = 0
    for pat in regexes:
        try:
            rx = re.compile(pat, re.MULTILINE)
        except re.error as exc:
            return None, f"verifier regex {pat!r} does not compile: {exc}"
        anchored_pat = pat.startswith("^")
        for m in rx.finditer(text):
            if anchored_pat:
                anchored.add(text.rfind("\n", 0, m.start()) + 1)
            else:
                inline += 1
    total = len(anchored) + inline
    return (1.0 if total >= min_matches else 0.0), f"{total} matches, need {min_matches}"


# ---------------------------------------------------------------- source loading


def load_shipped_rows(shipped: str, slugs: set[str]) -> dict[str, list[dict[str, Any]]]:
    """Read the shipped v2 parquet once and group task text for the slugs in `slugs`."""
    import fsspec
    import pyarrow.parquet as pq

    fs, path = fsspec.core.url_to_fs(shipped)
    payload = fs.cat_file(path)
    tbl = pq.read_table(io.BytesIO(payload), columns=["TASK", "TASK_ID"])
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in slugs}
    for task, tid in zip(tbl["TASK"].to_pylist(), tbl["TASK_ID"].to_pylist()):
        slug = (tid or "").split(":", 1)[0]
        slug = slug[: -len("_fuzzed")] if slug.endswith("_fuzzed") else slug
        if slug in out:
            out[slug].append({"_shipped_task": task, "_shipped_id": tid})
    return out


def load_check_rows(src: dict[str, Any], token: str | None, tmp_dir: Path) -> list[dict[str, Any]]:
    """Draw ROWS_PER_SOURCE renderable rows from one source with the build-time loaders."""
    from huggingface_hub import HfApi

    bst.MAX_ROWS_PER_SOURCE = MAX_LOADED_ROWS
    rng = bst.source_rng(f"{src['slug']}:livecheck")
    api = HfApi(token=token)
    if src["kind"] == "gh":
        rows, _, _ = bst.load_github_source(src, rng, tmp_dir)
        return rows[:MAX_LOADED_ROWS]
    all_files = api.list_repo_files(src["repo"], revision=src["revision"], repo_type="dataset", token=token)
    kind, matched = bst.pick_hf_files(all_files, src.get("subset"))
    if kind == "parquet":
        rows, _, _ = bst.load_parquet_sampled(src["repo"], src["revision"], matched, rng, token, tmp_dir)
    elif kind == "jsonl":
        rows, _, _ = bst.load_jsonl_sampled(src["repo"], src["revision"], matched, rng, token, tmp_dir)
    elif kind == "csv":
        rows, _, _ = bst.load_csv_sampled(src["repo"], src["revision"], matched, rng, token, tmp_dir)
    else:
        raise RuntimeError(f"{src['slug']}: unsupported layout {kind}")
    return rows[:MAX_LOADED_ROWS]


def check_source(
    src: dict[str, Any],
    token: str | None,
    per_source: int,
    shipped: dict[str, list[dict[str, Any]]] | None = None,
    keys: dict[str, dict[str, str]] | None = None,
    reference_mode: bool = False,
) -> dict[str, Any]:
    slug = src["slug"]
    plan = PLANS.get(slug)
    if plan is None:
        return {"slug": slug, "label": src["label"], "status": "no_plan", "tasks": [],
                "cause": "live-check plan missing for this source"}
    started = time.time()
    records: list[dict[str, Any]] = []
    source_keys = (keys or {}).get(slug) or {}
    if slug in SHIPPED_SLUGS and shipped is not None:
        rows = shipped.get(slug, [])
        if source_keys:
            rows = [r for r in rows if r["_shipped_id"] in source_keys]
    else:
        with tempfile.TemporaryDirectory(prefix=f"lc_{slug[:18]}_") as td:
            try:
                rows = load_check_rows(src, token, Path(td))
            except Exception as exc:  # noqa: BLE001 - reported as the source's cause
                return {"slug": slug, "label": src["label"], "status": "load_failed",
                        "cause": f"{type(exc).__name__}: {exc}"[:300], "tasks": []}
    rng = random.Random(f"{slug}:{LIVE_SEED}")
    if len(rows) > per_source:
        rows = rng.sample(rows, per_source)
    for row in rows:
        if "_shipped_task" in row:
            task_text, rid = row["_shipped_task"], (row["_shipped_id"] or "").split(":", 1)[-1]
        else:
            task_text, _, rid = bst.render_generic_row(row, src)
        rec = {"task_id": f"{slug}:{rid}", "prompt_chars": len(task_text or ""), "task": (task_text or "")[:4000]}
        if not task_text or len(task_text.strip()) < 5:
            rec.update(status="empty_task", grade=None, cause="renderer produced no task text")
            records.append(rec)
            continue
        if reference_mode:
            ref = plan.ref(row) if plan.ref else None
            if source_keys and (row.get("_shipped_id") or "") in source_keys:
                ref = source_keys[row.get("_shipped_id") or ""]
            if ref in (None, "", [], {}):
                rec.update(status="no_reference", grade=None, cause="source stores no reference answer for this row")
                records.append(rec)
                continue
            answer = str(ref)
            rec["reference_graded"] = True
        else:
            try:
                prompt = task_text + PROMPT_SUFFIX if plan.answer_suffix else task_text
                answer = together_call([{"role": "user", "content": prompt}])
            except Exception as exc:  # noqa: BLE001 - reported per task
                rec.update(status="model_error", grade=None, cause=f"{type(exc).__name__}: {exc}"[:200])
                records.append(rec)
                continue
        if not answer.strip():
            rec.update(status="model_error", grade=None, cause="empty reply content (reasoning consumed the budget)")
            records.append(rec)
            continue
        rec["response"] = answer[:6000]
        ref = plan.ref(row) if plan.ref else None
        task_id_full = row.get("_shipped_id") or ""
        if source_keys and task_id_full in source_keys:
            ref = source_keys[task_id_full]
        rec["reference"] = str(ref)[:400] if ref is not None else ""
        try:
            if plan.kind == MCQA:
                grade, why = grade_mcqa(answer, row.get("choices") or row.get("options"), ref)
            elif plan.kind == NUMERIC:
                grade, why = grade_numeric(answer, ref)
                if grade is None and why.startswith("__nonnumeric__"):
                    grade, why = grade_judge(task_text, answer, ref)
            elif plan.kind == EXACT:
                grade, why = grade_exact(answer, ref)
            elif plan.kind == JUDGE:
                grade, why = grade_judge(task_text, answer, ref)
            elif plan.kind == JSONSCHEMA:
                grade, why = grade_jsonschema(answer, ref or "")
            elif plan.kind == RDKIT:
                grade, why = grade_rdkit(answer, ref)
            elif plan.kind == FUZZED_NO_REF and ref:
                grade, why = grade_judge(task_text, answer, ref)
            elif plan.kind == BUNDLE_REGEX:
                bundle = row.get("task_binary")
                grade, why = grade_bundle_regex(bytes(bundle), answer) if bundle else (None, "no task_binary")
            else:
                grade, why = None, plan.note
        except Exception as exc:  # noqa: BLE001 - a grader error is a failure of the check
            rec.update(status="grader_error", grade=None, cause=f"{type(exc).__name__}: {exc}"[:300])
            records.append(rec)
            continue
        if grade is None and ref is not None and plan.kind in (NUMERIC, MCQA, EXACT, RDKIT):
            grade = 0.0
            why = f"answer did not state a parseable {plan.kind} value; exact checker scored 0 ({why})"
        rec["grade"] = grade
        rec["grader_note"] = why
        rec["status"] = "graded" if grade is not None else plan.kind
        rec["cause"] = plan.note if grade is None else ""
        log.info("   %-58s %-10s grade=%s %s", rec["task_id"][:58], rec["status"], grade, why[:140])
        records.append(rec)

    graded = [r for r in records if r.get("grade") is not None]
    status = "green" if len(graded) == len(records) and records else "not_green"
    if plan.kind in (NO_GRADER, FUZZED_NO_REF, TOOLCHAIN) and not graded:
        status = plan.kind
    return {
        "slug": slug,
        "label": src["label"],
        "grader_kind": plan.kind,
        "plan_note": plan.note,
        "needs_image": plan.needs_image,
        "tool": plan.tool,
        "status": status,
        "seconds": round(time.time() - started, 1),
        "mean_grade": (sum(float(r["grade"]) for r in graded) / len(graded)) if graded else None,
        "tasks": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default="sources.json")
    parser.add_argument("--out", required=True, help="s3:// prefix for the JSONL and summary")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--per-source", type=int, default=ROWS_PER_SOURCE)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--keys", default="", help="JSONL of derived reference answers for fuzzed rows")
    parser.add_argument(
        "--grade-reference",
        action="store_true",
        help="grade the stored reference answer instead of a model reply, to prove the grader itself works",
    )
    parser.add_argument(
        "--shipped",
        default="s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/seed_tasks.parquet",
        help="published v2 parquet, used for the fuzzed and materialised sources",
    )
    args = parser.parse_args()

    sources = json.loads(Path(args.sources).read_text(encoding="utf-8"))
    targets = [s for s in sources if not s["agentic"]]
    if args.only:
        want = set(args.only)
        targets = [s for s in targets if s["slug"] in want]
    token = bst.get_hf_token()
    shipped: dict[str, list[dict[str, Any]]] | None = None
    need_shipped = {s["slug"] for s in targets} & SHIPPED_SLUGS
    if need_shipped:
        log.info("reading shipped rows for %d sources from %s", len(need_shipped), args.shipped)
        shipped = load_shipped_rows(args.shipped, need_shipped)
        for slug, rows in shipped.items():
            log.info("shipped rows %-50s %d", slug, len(rows))
    keys: dict[str, dict[str, str]] = {}
    if args.keys:
        import fsspec

        kfs, kpath = fsspec.core.url_to_fs(args.keys)
        for line in kfs.cat_file(kpath).decode().splitlines():
            rec = json.loads(line)
            if rec.get("key"):
                keys.setdefault(rec["slug"], {})[rec["task_id"]] = rec["key"]
        log.info("loaded reference keys for %d sources: %s", len(keys), {k: len(v) for k, v in keys.items()})
    log.info("live check: %d non-agentic sources, model=%s, per_source=%d", len(targets), MODEL, args.per_source)

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(check_source, s, token, args.per_source, shipped, keys, args.grade_reference): s for s in targets}
        for fut in concurrent.futures.as_completed(futs):
            src = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001 - one source must not kill the run
                res = {"slug": src["slug"], "label": src["label"], "status": "crashed",
                       "cause": f"{type(exc).__name__}: {exc}"[:300], "tasks": []}
            results.append(res)
            log.info(
                "%-58s %-18s grade=%s",
                res["slug"], res["status"],
                "n/a" if res.get("mean_grade") is None else f"{res['mean_grade']:.2f}",
            )

    results.sort(key=lambda r: r["slug"])
    import fsspec

    fs, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs.makedirs(root, exist_ok=True)
    with fs.open(f"{root}/livecheck_nonagentic.jsonl", "wb") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False).encode() + b"\n")
    summary = {
        "model": MODEL,
        "seed": LIVE_SEED,
        "per_source": args.per_source,
        "counts": {
            k: sum(1 for r in results if r["status"] == k)
            for k in sorted({r["status"] for r in results})
        },
        "sources": [
            {k: r[k] for k in ("slug", "label", "status", "grader_kind", "mean_grade", "plan_note") if k in r}
            for r in results
        ],
    }
    with fs.open(f"{root}/livecheck_nonagentic_summary.json", "wb") as fh:
        fh.write(json.dumps(summary, indent=2, ensure_ascii=False).encode())
    print(json.dumps(summary["counts"], indent=2))
    for r in results:
        print(f"{r['status']:22s} {r['slug']:58s} {r.get('plan_note','')[:80]}")


if __name__ == "__main__":
    sys.exit(main())
