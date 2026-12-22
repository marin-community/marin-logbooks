#!/usr/bin/env python3
"""Generate/refresh SOURCES-BOARD.md from sources.json plus the v1 env audit.

Preserves existing STATE / CAUSE / EVIDENCE / OWNER cells for rows already in the
board so both lanes can edit the markdown by hand without losing each other's work.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
BOARD = HERE / "SOURCES-BOARD.md"

# ENV_SPEC coverage per agentic source in 20261217-v1 (from
# /benfeuer/seedtasks-audit-env-v1). Sources absent here are non-agentic.
V1_ENV_COVERAGE = {
    "Alibaba-NLP/Open-DeepResearch": "0/2216",
    "CLI-Gym": "1655/1655",
    "Calibforge": "0/1294",
    "EnvCommons/EnigmaDecrypt": "0/500",
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k": "5000/5000",
    "FineEnvs/geoguesser-tasks": "0/3452",
    "LiteFold/RetroEnv-Curated": "0/5000",
    "OpenSWE-OSS": "5000/5000",
    "ProgramGym/programgym-1648": "1648/1648",
    "SWE-Rebench v2.1": "5000/5000",
    "Spreadsheet-RL/Spreadsheet-RL": "0/5000",
    "TaskTrove:laion__nemotron-gym-arc-agi-python-inductive-v2": "5000/5000",
    "TaskTrove:laion__toolscale-v4": "4048/4048",
    "Zhanli-Li/DataWorld-Train-2k-part1": "589/589",
    "ai-and/termgrade-environments": "1004/1004",
    "artillerywu/DeepResearch-9K": "0/5000",
    "baidu-frontier-research/OfficeRL-500": "0/621",
    "birdsql/six-gym-pg-1.5": "5000/5000",
    "birdsql/six-gym-sqlite": "5000/5000",
    "extreme1228/ScaleCUA": "0/5000",
    "harness-hub/UltraCyber": "669/5000",
    "harness-hub/automation-adapter-envs": "0/1397",
    "math_tir": "1501/1501",
    "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1": "0/5000",
    "nvidia/Nemotron-RL-Agentic-Finance-v1": "0/5000",
    "nvidia/Nemotron-RL-Finance-Tool-Calling-v1": "0/5000",
    "nvidia/Nemotron-RL-SysBench-v1": "0/1010",
    "nvidia/Nemotron-RL-litmus-bench-v0.3": "0/5000",
    "silicon-evol/SiliconGym-Data": "0/5000",
    "xlangai/CUA-Gym": "0/5000",
}

ROW_RE = re.compile(r"^\|\s*(?P<slug>[^|]+?)\s*\|\s*(?P<label>[^|]*?)\s*\|"
                    r"\s*(?P<agentic>[^|]*?)\s*\|\s*(?P<owner>[^|]*?)\s*\|\s*(?P<state>[^|]*?)\s*\|"
                    r"\s*(?P<cause>[^|]*?)\s*\|\s*(?P<evidence>[^|]*?)\s*\|\s*(?P<updated>[^|]*?)\s*\|")


def existing_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not BOARD.exists():
        return rows
    for line in BOARD.read_text(encoding="utf-8").splitlines():
        m = ROW_RE.match(line)
        if m and m.group("slug") not in ("slug", "---"):
            rows[m.group("slug").strip()] = m.groupdict()
    return rows


LIVE_STATES = HERE / "livecheck_states.tsv"


def livecheck_states() -> dict[str, dict[str, str]]:
    """Read the partner lane's latest live-check results: slug, state, score, cause."""
    out: dict[str, dict[str, str]] = {}
    if not LIVE_STATES.exists():
        return out
    for line in LIVE_STATES.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        slug, state, score = parts[0], parts[1], parts[2]
        cause = parts[3] if len(parts) > 3 else ""
        evidence = parts[4] if len(parts) > 4 else ""
        out[slug] = {"state": state, "score": score, "cause": cause, "evidence": evidence}
    return out


def main() -> None:
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    prev = existing_rows()
    live = livecheck_states()
    out = [
        "# SOURCES-BOARD — one row per source (owner lane, state, cause, evidence)",
        "",
        "GREEN = 3 live-check tasks build their environment (agentic) on Daytona DATA, run end to end",
        "with GLM-5.3-Flash (Together) in the assigned harness (or plain chat for non-agentic), carry full",
        "context, and get a real grade from the row's GRADER. UNFIXABLE = concrete, evidenced reason.",
        "",
        "Owner: `builder` = agy lane (agy-372d72cbe7c3), `partner` = opencode lane (this lane).",
        "Both lanes edit; keep the cause column one sentence and the evidence column a path or URL.",
        "",
        "| slug | source | agentic | owner | state | cause | evidence | updated |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for src in sources:
        slug = src["slug"]
        label = src["label"]
        agentic = "yes" if src["agentic"] else "no"
        old = prev.get(slug, {})
        default_owner = "builder" if src["agentic"] else "partner"
        owner = old.get("owner") or default_owner
        if owner.strip() in ("", "TBD"):
            owner = default_owner
        state = old.get("state") or "RED"
        cause = old.get("cause") or ""
        evidence = old.get("evidence") or ""
        updated = old.get("updated") or ""
        live_row = live.get(slug)
        if live_row:
            state = live_row["state"]
            score = live_row["score"]
            grades = f"grades {score}" if any(ch.isdigit() for ch in score) else "chat ran"
            cause = f"live check 3 tasks, {grades}: {live_row['cause']}"[:220]
            base = live_row.get("evidence") or "seedpartner-livecheck/20261217-v12"
            evidence = f"s3://marin-rno2a/marin/users/benfeuer/seedtasks/{base}"
            updated = "2026-12-17 22:05 EST"
        if not cause:
            if src["agentic"]:
                cov = V1_ENV_COVERAGE.get(label)
                if cov is None:
                    cause = "not in v1 env audit"
                elif cov.startswith("0/"):
                    cause = f"v1 ENV_SPEC empty ({cov})"
                elif not cov.split("/")[0] == cov.split("/")[1]:
                    cause = f"v1 ENV_SPEC partial ({cov})"
                else:
                    cause = f"v1 ENV_SPEC present ({cov})"
            else:
                cause = "non-agentic row; plain chat only"
        out.append(f"| {slug} | {label} | {agentic} | {owner} | {state} | {cause} | {evidence} | {updated} |")
    out.append("")
    out.append("## Split (agreed over rhizome 2026-12-17 19:20, revised 21:00)")
    out.append("")
    out.append("`builder` (agy lane) owned v2 environment extraction, merge and HF publication, then every")
    out.append("containerized agentic source. `partner` (this lane) owns all 37 non-agentic sources, and took")
    out.append("eight agentic sources the builder could not run: the five Nemotron-RL sets, DeepResearch-9K,")
    out.append("Open-DeepResearch and geoguesser. Evidence roots: non-agentic")
    out.append("`seedpartner-livecheck/20261217-v12`, agentic `20261217-v2/livecheck/agentic-partner`, keys")
    out.append("`seedpartner-livecheck/20261217-v8`.")
    out.append("")
    out.append("Weaker grades, flagged rather than hidden: the five free-form fuzzed eval sources (MEDEC, AdTEC,")
    out.append("AdvancedIF, DisCoX, ProofNet) are judged by a reference-free rubric, and ProofNet's Lean kernel is")
    out.append("never exercised.")
    out.append("")
    BOARD.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {BOARD} with {len(sources)} rows")


if __name__ == "__main__":
    main()
