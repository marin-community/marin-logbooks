"""Record Phase 1 n1000 terminal outcomes from Iris and Finelog."""

import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = "/benfeuer/sftscale134-eval-n1000-batch-eos-v2"
ANALYSIS = "/benfeuer/sftscale134-analyze-eos-v2"
STATUS = Path(__file__).resolve().parents[1] / "STATUS.md"
SUBMITTED = datetime(2026, 12, 14, 13, 25, 45, tzinfo=UTC)
IRIS = ["uv", "run", "--no-sync", "iris", "--cluster", "marin"]


def note(message):
    line = f"\n- {datetime.now(UTC):%Y-%m-%d %H:%M UTC}. {message}\n"
    with STATUS.open("a") as file:
        file.write(line)
    print(line, flush=True)


def logs(job, *options):
    return subprocess.check_output([*IRIS, "job", "logs", job, *options], text=True)


def swe_length():
    stages = re.findall(
        r"I(\d{8} \d\d:\d\d:\d\d).*starting Harbor job.*?n1000-eos-v1-(swe100|tb2|bfcl|aime)-",
        logs(ROOT, "--max-lines", "32", "--substring", "starting Harbor job"),
    )
    starts = {name: datetime.strptime(stamp, "%Y%m%d %H:%M:%S").replace(tzinfo=UTC) for stamp, name in stages}
    if "swe100" not in starts:
        raise RuntimeError("SWE start marker missing")
    end = min((stamp for name, stamp in starts.items() if stamp > starts["swe100"] and name != "swe100"),
              default=datetime.now(UTC))
    bounds = (int(SUBMITTED.timestamp() * 1000), int(end.timestamp() * 1000))
    query = f"""
    WITH series AS (
      SELECT resource_attributes_json, attributes_json,
             json_get(attributes_json,'finished_reason') AS reason, max(value) AS count
      FROM "telemetry_v1.vllm"
      WHERE cluster = 'cw-rno2a' AND name = 'request_success_total'
        AND timestamp_ms >= {bounds[0]} AND timestamp_ms < {bounds[1]}
        AND resource_attributes_json LIKE '%{ROOT}/inference-worker-%'
        AND json_get(attributes_json,'source_temporality') = 'cumulative_snapshot'
      GROUP BY resource_attributes_json, attributes_json
    )
    SELECT reason, sum(count) AS count, count(*) AS series FROM series
    WHERE reason IN ('stop', 'length') GROUP BY reason
    """
    rows = json.loads(subprocess.check_output(
        ["uv", "run", "--no-sync", "finelog", "query", "marin-cw", "--format", "json"],
        input=query, text=True))
    counts = {row["reason"]: int(row["count"]) for row in rows}
    total = sum(counts.values())
    if total < 2:
        raise RuntimeError("No completed SWE traffic in archived counters")
    length = counts.get("length", 0)
    coverage = ", ".join(f'{row["reason"]} {row["series"]}' for row in rows)
    return (
        f"Completed n1000 SWE window: {length}/{total} length finishes ({length / total:.2%}) "
        f"versus archived n0 54/38,301 (0.141%). Candidate counts include the startup probe "
        f"and use last archived cumulative snapshots before {end:%Y-%m-%d %H:%M:%S UTC} "
        f"({coverage} counter series)."
    )


def sealed_timeout_rows():
    lines = [line.split(" | ", 1)[1] for line in logs(ANALYSIS, "--max-lines", "5500").splitlines(keepends=True)
             if " | " in line]
    for index, line in enumerate(lines):
        if line.strip() != "{":
            continue
        try:
            report, _ = json.JSONDecoder().raw_decode("".join(lines[index:]))
        except ValueError:
            continue
        evidence = {point["traces"]: point["coverage"] for point in report.get("evidence", [])}
        if set(evidence) == {0, 1000, 3162, 10000, 31623, 94334}:
            details = []
            for benchmark, trained in sorted(evidence[1000].items()):
                base = evidence[0][benchmark]
                current = trained.get("error_counts", {}).get("AgentTimeoutError", 0)
                original = base.get("error_counts", {}).get("AgentTimeoutError", 0)
                details.append(f'{benchmark} {current}/{trained.get("results", 0)} vs {original}/{base["results"]}')
            return "Seal-time agent-timeout counts per finished trial (n1000 vs n0): " + ", ".join(details) + ". TB2 cohorts differ."
    raise RuntimeError("Analysis log does not contain the six-point seal evidence")


def main():
    evaluation = subprocess.run([*IRIS, "job", "wait", ROOT], text=True, capture_output=True)
    states = evaluation.stdout.strip().splitlines()
    state = states[-1] if states else f"wait exited {evaluation.returncode}"
    note(f"n1000 official wait returned: {state}.")
    if evaluation.returncode:
        print(evaluation.stderr, flush=True)
        return
    try:
        note(swe_length())
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        note(f"n1000 final SWE length-rate extraction requires follow-up ({exc}).")
    analysis = subprocess.run([*IRIS, "job", "wait", ANALYSIS], text=True, capture_output=True)
    if analysis.returncode:
        note("The analysis wait exited without success. The sealed timeout comparison requires follow-up.")
        print(analysis.stderr, flush=True)
        return
    note(sealed_timeout_rows())


if __name__ == "__main__":
    main()
