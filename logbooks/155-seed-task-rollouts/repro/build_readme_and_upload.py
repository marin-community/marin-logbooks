#!/usr/bin/env python3
"""Build rich README.md (dataset_info/configs + per-source table + 1-sentence descriptions + 2-3 pretty-printed samples per source) from s3://marin-rno2a parquet and upload ONLY README.md to open-athena/seed-tasks-frontier-rollouts-20261217."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import fsspec
import pyarrow.parquet as pq
from huggingface_hub import HfApi

REPO_ID = "open-athena/seed-tasks-frontier-rollouts-20261217"
TASK_CUT_CHARS = 1500
SAMPLES_PER_SOURCE = 2

DESCRIPTIONS: dict[str, str] = {
    "openswe_oss": "Open-source software engineering tasks requiring multi-file repository bug fixes and feature implementations from the base-only repaired GAIR OpenSWE-OSS release (PR #13484).",
    "swe_rebench_v2_1": "Sealed software engineering repository tasks from Marin's repaired SWE-rebench v2.1 release (Big Mochi cohort) graded against repository test suites.",
    "calibforge": "Rebuilt terminal-agent engineering tasks from Marin's CalibForge v4 cohort (2026.12.16.1) preserving native agent interpreters and offline verifier scripts.",
    "math_tir": "De-duplicated Nemotron Ultra tool-integrated mathematical reasoning problems where agents solve boxed-answer math tasks with Python execution.",
    "goedel_v3": "Formal Lean 4 theorem-proving prompts from PrincetonPLI's Goedel-Prover-V3 training set (tasks only, proofs excluded).",
    "ricardo_stage_3": "Synthetic multi-domain reasoning and knowledge tasks from Ricardo Olmedo's Phase 3 DeepSeek synthetic release (tasks only).",
    "tasktrove_laion_toolscale_v4": "Multi-turn tool-use agent tasks from TaskTrove (ToolScale v4) testing structured API and tool orchestration.",
    "tasktrove_laion_nemotron_gym_instruction_following_citation_v2": "Instruction-following tasks from TaskTrove requiring accurate inline citation formatting grounded in supplied context.",
    "tasktrove_laion_nemotron_gym_instruction_following_freeform_v2": "Freeform instruction-following tasks from TaskTrove evaluated against detailed multi-criterion rubrics.",
    "facet_terminal_facet_terminal_facet_terminal_tasks_6k": "Command-line and shell-scripting agentic tasks from FACET-Terminal-Tasks-6k executed inside Linux container environments.",
    "goedellm_rl_dataset_v2_lean4_completion": "Lean 4 formal theorem completion prompts from Goedel-LM RL Dataset V2.",
    "goedellm_rl_dataset_v2_lean4_revision": "Lean 4 formal proof revision tasks from Goedel-LM RL Dataset V2 asking models to repair or complete formal proofs.",
    "nemotron_nemotron_cascade_2_rl_data_if_rl": "Programmatically verifiable instruction-following RL tasks from NVIDIA's Nemotron-Cascade-2 dataset.",
    "marcusm117_proofnet_verified": "Decontaminated, fuzzed undergraduate Lean 4 theorem-proving tasks synthesized blind to ProofNet-Verified via rdolmedo/synth-data.",
    "tasktrove_laion_nemotron_gym_arc_agi_python_inductive_v2": "Inductive ARC-AGI reasoning tasks where an agent writes a Python grid transformation program tested on held-out grids.",
    "cli_gym": "Containerized command-line engineering and systems-administration tasks from LiberCoders' CLI-Gym.",
    "nvidia_nemotron_rl_sysbench_v1": "Multi-turn systems and software engineering environment tasks from NVIDIA's Nemotron-RL-SysBench-v1.",
    "artillerywu_deepresearch_9k": "Open-ended deep research tasks from DeepResearch-9K requiring multi-step information synthesis and structured reporting.",
    "alibaba_nlp_open_deepresearch": "Web-grounded deep research questions from Alibaba-NLP's Open-DeepResearch dataset.",
    "project_numina_kimina_prover_promptset": "Formal Lean 4 mathematics theorem-proving prompts from Project Numina's Kimina-Prover-Promptset.",
    "nvidia_nemotron_sft_finance_document_grounded_reasoning_v1": "Document-grounded financial analysis and reasoning prompts from NVIDIA's Finance SFT dataset (tasks only).",
    "openmed_medical_reasoning_sft_qwen3_next_80b": "Clinical and biomedical reasoning prompts from OpenMed's Medical-Reasoning-SFT dataset (tasks only).",
    "xlangai_cua_gym": "Desktop computer-use agent tasks from xlangai's CUA-Gym targeting GUI/desktop Daytona sandboxes.",
    "nvidia_nemotron_math_proofs_v3_rl": "Natural-language mathematical proof problems from NVIDIA's Nemotron-Math-Proofs-v3-RL.",
    "nvidia_nemotron_rl_finance_tool_calling_v1": "Multi-turn financial tool-calling tasks from NVIDIA's Nemotron-RL-Finance-Tool-Calling-v1.",
    "nvidia_when2call": "Tool-calling decision and abstention prompts from NVIDIA's When2Call dataset (tasks only).",
    "ai_institute_bsc_systemverilog_rl_12k": "Hardware description tasks asking models to write SystemVerilog RTL modules verified by simulation testbenches.",
    "silicon_evol_silicongym_data": "Hardware design and RTL verification tasks from SiliconGym-Data targeting simulation sandboxes.",
    "extreme1228_scalecua": "Large-scale OSWorld and ScienceBoard computer-use agent tasks from ScaleCUA targeting desktop Daytona sandboxes.",
    "dattasid_draftforge_cad_engineering_drawings": "CAD and engineering drawing specification tasks from DraftForge.",
    "praha_labs_tikz_qwen4_datikz_422k": "Scientific diagram generation prompts asking for LaTeX/TikZ code from Praha-Labs' DaTikZ-422k (subsetted to 5,000 tasks).",
    "kyhe_spec_first_geometry_tikz": "Specification-first geometric figure generation tasks targeting clean LaTeX/TikZ output.",
    "harness_hub_ultracyber": "Defensive cybersecurity and CTF-style Harbor tasks from UltraCyber executed in isolated containers.",
    "piyushgupta53_english_to_latex_notation_sft": "English-to-LaTeX mathematical notation translation prompts (SFT tasks only).",
    "baidu_frontier_research_officerl_500": "Agentic office document creation and editing tasks from Baidu Frontier Research's OfficeRL-500.",
    "spreadsheet_rl_spreadsheet_rl": "Agentic Excel and spreadsheet manipulation tasks from Spreadsheet-RL verified by workbook state checks.",
    "webuniverse_nsl_webuniverse_env": "Gated web-browsing agent environment tasks from WebUniverse-Env (skipped per user authorization).",
    "ccore_threejs_3d_scenes_v2": "3D scene synthesis tasks asking models to generate interactive Three.js graphics code.",
    "crawlshark_text_to_svg": "Text-to-SVG vector graphics generation prompts from crawlshark/text-to-svg.",
    "alea_institute_alea_web_svg": "Web vector graphics generation tasks from ALEA Institute's alea-web-svg dataset.",
    "zhanli_li_dataworld_train_2k_part1": "Data analysis and causal reasoning Harbor tasks executed over generated multi-file workspaces in DataWorld-Train-2k-part1.",
    "ai_and_termgrade_environments": "Containerized Linux terminal engineering environments from ai-and/termgrade-environments.",
    "harness_hub_automation_adapter_envs": "Contract-driven software automation and adapter Harbor tasks from harness-hub/automation-adapter-envs.",
    "programgym_programgym_1648": "Repository-level programming tasks from ProgramGym-1648 backed by per-task Dockerfiles and test suites.",
    "litefold_retroenv_curated": "Curated chemical retrosynthesis planning tasks from LiteFold's RetroEnv-Curated environment.",
    "fineenvs_geoguesser_tasks": "Geographic localization and reasoning tasks from FineEnvs/geoguesser-tasks.",
    "envcommons_adme": "Single-turn molecular ADME property prediction tasks built from the eight Therapeutics Data Commons endpoints in EnvCommons/ADME.",
    "cyberagent_adtec": "Decontaminated, fuzzed advertisement copywriting and evaluation tasks synthesized blind to CyberAgent's AdTEC via rdolmedo/synth-data.",
    "facebook_advancedif": "Decontaminated, fuzzed multi-constraint instruction-following tasks synthesized blind to Facebook's AdvancedIF via rdolmedo/synth-data.",
    "bytedance_seed_beyondaime": "Decontaminated, fuzzed Olympiad-level integer-answer math problems synthesized blind to BeyondAIME via rdolmedo/synth-data.",
    "envcommons_bioactive": "Single-turn HIV bioactivity classification tasks built from the TDC HIV dataset in EnvCommons/BioActive.",
    "wanglab_bioreason_pro_rl_reasoning_data": "Biomedical and molecular biology reasoning tasks from Wang Lab's BioReason-Pro RL dataset.",
    "ricdomolm_caselawqa_8k": "Legal question-answering and case-law reasoning tasks from ricdomolm/caselawqa-8k.",
    "openstellarteam_chinese_simpleqa": "Decontaminated, fuzzed Chinese factual short-answer QA items synthesized blind to Chinese-SimpleQA via rdolmedo/synth-data.",
    "bytedance_seed_discox": "Decontaminated, fuzzed discourse-level professional translation tasks synthesized blind to DiscoX via rdolmedo/synth-data.",
    "envcommons_enigmadecrypt": "Procedural multi-turn computational cryptanalysis tasks from EnvCommons/EnigmaDecrypt (levels L1-L5).",
    "sagawa_zinc_canonicalized": "Molecular formula-to-SMILES generation tasks sampled from sagawa/ZINC-canonicalized.",
    "tiger_lab_webinstruct_verified": "Multi-domain verified reasoning QA tasks sampled from TIGER-Lab/WebInstruct-verified.",
    "abachaa_medec": "Decontaminated, fuzzed clinical medical-error-detection vignettes synthesized blind to MEDEC via rdolmedo/synth-data.",
    "mbzuai_medix_rl_data": "Medical reasoning and clinical QA tasks from MBZUAI's MediX-RL dataset.",
    "datajuicer_verisciqa": "Verified scientific question-answering tasks from Data-Juicer's VeriSciQA.",
    "nvidia_nemotron_rl_agentic_finance_v1": "Agentic SEC-filing financial research tasks from NVIDIA's Nemotron-RL-Agentic-Finance-v1.",
    "nvidia_nemotron_rl_litmus_bench_v0_3": "Agentic benchmark and tool-use tasks from NVIDIA's Nemotron-RL-litmus-bench-v0.3.",
    "nvidia_nemotron_rl_agentic_conversational_tool_use_seed_v1": "Multi-turn conversational tool-use agent tasks from NVIDIA's Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1.",
    "vinod_anbalagan_chart_reasoning_verified": "Verified chart interpretation and quantitative reasoning tasks from chart-reasoning-verified.",
    "birdsql_six_gym_sqlite": "Agentic SQLite query repair and debugging tasks from BIRD-SQL's six-gym-sqlite.",
    "birdsql_six_gym_pg_1_5": "Agentic PostgreSQL query repair and debugging tasks from BIRD-SQL's six-gym-pg-1.5.",
    "nvidia_nemotron_rl_instruction_following_structured_outputs_v2": "Structured-output instruction-following tasks from NVIDIA's Nemotron-RL-Instruction-Following-Structured-Outputs-v2.",
}


def get_token() -> str:
    for path in (os.environ.get("HF_TOKEN_PATH", ""), "/run/rigging/secrets/HF_TOKEN"):
        if path and Path(path).is_file():
            tok = Path(path).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN not found")
    return tok


def wrap_and_cut_task(text: str, limit: int = TASK_CUT_CHARS, width: int = 100) -> str:
    full_len = len(text)
    truncated = False
    if full_len > limit:
        text = text[:limit].rstrip()
        truncated = True
    wrapped_lines: list[str] = []
    for line in text.splitlines():
        if len(line) <= width:
            wrapped_lines.append(line)
        else:
            wrapped_lines.append(textwrap.fill(line, width=width, break_long_words=False, break_on_hyphens=False))
    out = "\n".join(wrapped_lines)
    if truncated:
        out += f"\n\n... [truncated at ~{limit:,} chars; full TASK length: {full_len:,} chars]"
    return out


def safe_fence(body: str) -> str:
    """Choose a tilde fence longer than any run of tildes in body."""
    n = 4
    while "~" * n in body:
        n += 1
    return "~" * n


def main() -> None:
    s3_prefix = sys.argv[1].rstrip("/")
    fs, root = fsspec.core.url_to_fs(s3_prefix)
    root = root.rstrip("/")

    manifest = json.loads(fs.cat_file(f"{root}/manifest.json").decode("utf-8"))

    with tempfile.TemporaryDirectory(prefix="readme_gen_") as td:
        td_path = Path(td)
        local_pq = td_path / "seed_tasks.parquet"
        fs.get_file(f"{root}/seed_tasks.parquet", str(local_pq))
        pq_bytes = local_pq.stat().st_size

        tbl = pq.read_table(local_pq)
        num_rows = tbl.num_rows
        nbytes = tbl.nbytes

        # Collect harness counts and first 2 sample rows per SOURCE
        src_col = tbl["SOURCE"].to_pylist()
        har_col = tbl["HARNESS"].to_pylist()
        harness_by_source: dict[str, Counter] = defaultdict(Counter)
        sample_indices: dict[str, list[int]] = defaultdict(list)

        for idx, (s, h) in enumerate(zip(src_col, har_col)):
            harness_by_source[s][h] += 1
            if len(sample_indices[s]) < SAMPLES_PER_SOURCE:
                sample_indices[s].append(idx)

        all_sample_idxs = sorted({i for idxs in sample_indices.values() for i in idxs})
        sub_tbl = tbl.take(all_sample_idxs)
        idx_to_row = {orig_i: row for orig_i, row in zip(all_sample_idxs, sub_tbl.to_pylist())}

        # Build YAML frontmatter with dataset_info + configs for HF Dataset Viewer
        lines: list[str] = [
            "---",
            "pretty_name: Seed Tasks for Frontier Open-Model Rollouts (2026-12-17)",
            "dataset_info:",
            "  features:",
            "    - name: TASK",
            "      dtype: string",
            "    - name: SOURCE",
            "      dtype: string",
            "    - name: MODEL",
            "      dtype: string",
            "    - name: HARNESS",
            "      dtype: string",
            "    - name: RESPONSE",
            "      dtype: string",
            "    - name: GRADER",
            "      dtype: string",
            "    - name: LICENSE",
            "      dtype: string",
            "    - name: TASK_ID",
            "      dtype: string",
            "    - name: BACKEND",
            "      dtype: string",
            "    - name: REVISION",
            "      dtype: string",
            "    - name: ENV_SPEC",
            "      dtype: string",
            "  splits:",
            "    - name: train",
            f"      num_bytes: {nbytes}",
            f"      num_examples: {num_rows}",
            f"  download_size: {pq_bytes}",
            f"  dataset_size: {nbytes}",
            "configs:",
            "  - config_name: default",
            "    data_files:",
            "      - split: train",
            "        path: data/seed_tasks.parquet",
            "---",
            "",
            "# Seed Tasks for Frontier Open-Model Rollouts (2026-12-17)",
            "",
            f"Unified seed-task parquet containing **{num_rows:,} rows** across **67 included sources** "
            "(plus 1 skipped gated source, `WebUniverse-NSL/WebUniverse-Env`, authorized by the user) "
            "for synthesizing frontier open-model rollouts.",
            "",
            "- **Schema**: `TASK | SOURCE | MODEL | HARNESS | RESPONSE | GRADER | LICENSE | TASK_ID | BACKEND | REVISION | ENV_SPEC`",
            "- **Agentic rows (`BACKEND=\"daytona:data\"`)**: **105,935** (`pi`: 53,272 / `opencode`: 52,663; seeded 50/50 random)",
            "- **Non-agentic rows (`BACKEND=\"\"`, `HARNESS=\"\"`)**: **141,513**",
            "- **Fuzzed eval benchmarks**: **1,622** rows across 7 eval sources generated blind and decontaminated via `rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef` (zero original eval items included)",
            "- **Subsetting & Seeding**: Master seed `20261217`; large sources capped to 5,000 seeded random rows; `MODEL` and `RESPONSE` empty (`\"\"`); SFT sources contain tasks only.",
            "- **Machine-readable manifest**: See `manifest.json` and `manifest.csv`.",
            "",
            "## Per-Source Summary",
            "",
            "| # | Source | Kept / Total | Agentic | Harness Split | License | Status |",
            "|---:|---|---:|:---:|---|---|---|",
        ]

        for i, m in enumerate(manifest, 1):
            src_name = m["source"]
            kept = m.get("kept_rows", 0)
            total = m.get("total_rows", 0)
            agentic = "yes" if m.get("agentic") else "no"
            hc = harness_by_source.get(src_name, Counter())
            if m.get("status") == "skipped":
                h_str = "skipped"
            elif m.get("agentic"):
                h_str = f"pi: {hc.get('pi', 0):,} / opencode: {hc.get('opencode', 0):,}"
            else:
                h_str = "none"
            lic = str(m.get("license", "undeclared")).replace("|", "/")
            st = "fuzzed" if m.get("fuzzed") else m.get("status", "ok")
            lines.append(f"| {i} | `{src_name}` | {kept:,} / {total:,} | {agentic} | {h_str} | `{lic}` | {st} |")

        lines.extend([
            "",
            "## Source Descriptions & Sample Rows",
            "",
            "Each source below includes a one-sentence description and 2 pretty-printed sample rows "
            f"(`TASK` wrapped at 100 chars and cut at ~{TASK_CUT_CHARS:,} chars with a truncation note; "
            "all other fields shown in full).",
            "",
        ])

        for i, m in enumerate(manifest, 1):
            slug = m["slug"]
            src_name = m["source"]
            desc = DESCRIPTIONS.get(slug, f"Tasks from `{m['repo']}` at pinned revision `{m['revision'][:12]}`.")
            kept = m.get("kept_rows", 0)
            total = m.get("total_rows", 0)
            lines.append(f"### {i}. `{src_name}`")
            lines.append("")
            lines.append(desc)
            lines.append("")
            if m.get("status") == "skipped":
                lines.append(f"*Skipped ({m.get('notes', 'gated')}); 0 rows in parquet.*")
                lines.append("")
                continue

            idxs = sample_indices.get(src_name, [])
            for s_num, orig_idx in enumerate(idxs, 1):
                row = idx_to_row[orig_idx]
                task_display = wrap_and_cut_task(row["TASK"])
                meta_lines = [
                    f"SOURCE:   {row['SOURCE']}",
                    f"TASK_ID:  {row['TASK_ID']}",
                    f"MODEL:    {row['MODEL']!r}",
                    f"HARNESS:  {row['HARNESS']!r}",
                    f"RESPONSE: {row['RESPONSE']!r}",
                    f"BACKEND:  {row['BACKEND']!r}",
                    f"LICENSE:  {row['LICENSE']}",
                    f"REVISION: {row['REVISION']}",
                    f"GRADER:   {row['GRADER']}",
                ]
                if row["ENV_SPEC"]:
                    meta_lines.append(f"ENV_SPEC: {row['ENV_SPEC']}")
                else:
                    meta_lines.append("ENV_SPEC: ''")

                block = "\n".join(meta_lines) + "\n\n--- TASK ---\n" + task_display
                fence = safe_fence(block)
                lines.append(f"**Sample {s_num}** (row {orig_idx:,} of {num_rows:,}; source kept {kept:,}/{total:,}):")
                lines.append("")
                lines.append(f"{fence}text")
                lines.append(block)
                lines.append(fence)
                lines.append("")

        readme_text = "\n".join(lines)
        readme_path = td_path / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8")
        print(f"Generated README.md: {len(readme_text):,} chars, {len(lines):,} lines")

        token = get_token()
        api = HfApi(token=token)
        info_pre = api.dataset_info(REPO_ID)
        assert info_pre.private is True, f"Refusing upload: {REPO_ID} is NOT private"

        commit = api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message="Rewrite README.md with dataset_info/configs, per-source table, descriptions, and sample rows",
        )
        info_post = api.dataset_info(REPO_ID)
        assert info_post.private is True, f"Post-upload check failed: private={info_post.private}"
        print(f"README_UPLOAD_OK repo={REPO_ID} private={info_post.private} sha={info_post.sha} commit_url={commit.commit_url}")


if __name__ == "__main__":
    main()
