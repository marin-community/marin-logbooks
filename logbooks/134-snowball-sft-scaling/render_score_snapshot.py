"""Render an Iris snapshot containing aggregate scores as Markdown and CSV."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.parse import quote


COLUMNS = {
    "swe100": "SWE-100",
    "bfcl": "BFCL",
    "tb2": "TB2 diagnostic",
    "aime": "AIME",
    "phase2": "Phase 2 SWE pass@1",
    "imo_answer": "IMO-AnswerBench",
    "imo_proof": "IMO-ProofBench",
    "healthbench": "HealthBench",
}
MODELS = (
    ("p1-n0", "1", "n0 October base"),
    ("p1-n1000", "1", "n1000"),
    ("p1-n3162", "1", "n3162"),
    ("p1-n10000", "1", "n10000"),
    ("p1-n31623", "1", "n31623"),
    ("p1-n94334", "1", "n94334"),
    ("p2-base", "2", "September base"),
    ("p2-sft", "2", "September SFT"),
    ("p3-base", "3", "October base"),
    ("p3-pooled-n1000", "3", "Pooled n1000"),
    ("p3-pooled-n3162", "3", "Pooled n3162"),
    ("p3-pooled-n10000", "3", "Pooled n10000"),
    ("p3-pooled-n31623", "3", "Pooled n31623"),
    ("p3-pooled-nmax", "3", "Pooled nmax"),
    ("p3-deepswe-n1000", "3", "DeepSWE n1000"),
    ("p3-deepswe-n3162", "3", "DeepSWE n3162"),
    ("p3-deepswe-nmax", "3", "DeepSWE nmax"),
)
EXPECTED = {
    "1": {"swe100": 300, "bfcl": 369, "tb2": 6, "aime": 180},
    "2": {"phase2": 800},
    "3": {"imo_answer": 1596, "imo_proof": 480, "healthbench": 1000},
}


def timestamp(value):
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    instant = datetime.fromisoformat(normalized)
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def percent(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def markdown_file(table, sources, snapshot, full_base):
    header, *rows = table
    def as_row(row):
        return "| " + " | ".join(row) + " |"

    lines = [
        "# #134 scores · 2026-12-14",
        "",
        f"Regional snapshot from {timestamp(snapshot['snapshot_started'])} to "
        f"{timestamp(snapshot['snapshot_finished'])}. "
        "Every fraction is scored trials over assigned trials. Transport errors are absent "
        "from the scored count. Timeouts and context-length errors use a verifier verdict "
        "when available and score zero otherwise.",
        "",
        as_row(header),
        as_row(["---", "---", *["---:"] * len(COLUMNS)]),
        *[as_row(row) for row in rows],
        "",
        "**Reading the table**",
        "",
        "- **→ proj** reports the running mean among scored trials. Early or fast finishes "
        "can skew the mean in either direction. A dash means no scored trials are available. "
        "**X** means the benchmark was outside that model's plan for these columns.",
        "- **Phase 1** uses the sealed first-pass October base and the EOS-corrected SFT archives. "
        "The 90% seal gate is model-wide, so individual benchmark coverage can be lower. "
        "TB2 uses the same two diagnostic tasks for every row. The separately sealed full-cohort "
        f"base scored {percent(full_base['score'])} "
        f"({full_base['scored']}/{full_base['assigned']}) [1].",
        "- **Phase 2** uses the transport-aware v4 archives. The projections are per-trial "
        "means and can overweight faster tasks. The sealed pass@1 uses the paired per-task estimator.",
        "- **Phase 3** uses the native October base and the EOS-corrected trained archives. "
        "IMO-ProofBench is mean points as a share of seven. HealthBench projections are "
        "unweighted rubric means and can overrepresent faster strata. Sealed HealthBench "
        "scores use the benchmark's stratified weighting and clamp to 0–100%.",
        "",
        "## Source notes",
        "",
        "All paths use `s3://marin-rno2a/marin/experiments/sftscale134/`. Seal times come from "
        "the seal payload or its object timestamp. Archive times indicate the regional read window. "
        "A glob with no match identifies the planned archive location.",
        "",
    ]
    root = "s3://marin-rno2a/marin/experiments/sftscale134/"
    for number, ((path, date, kind), note) in enumerate(sources.items(), 1):
        assert path.startswith(root)
        relative = path.removeprefix(root)
        details = f"{kind} {date}"
        if note:
            details += f". Latest archived trial {timestamp(note)}"
        link = "" if "*" in path else f". [Filer](https://filer.marina.oa.dev/#{quote(path, safe='')})"
        lines.append(f"{number}. `{relative}` · {details}{link}")
    return "\n".join(lines) + "\n"


def main(log_file, output, job):
    observations = {}
    snapshot = None
    for line in log_file.read_text().splitlines():
        payload = line.partition(" | ")[2]
        if not payload.startswith("{"):
            continue
        record = json.loads(payload)
        if "snapshot_row" in record:
            key = record["snapshot_row"]
            if key in observations and observations[key] != record["cells"]:
                raise ValueError(f"Conflicting aggregate rows for {key}")
            observations[key] = record["cells"]
        elif "snapshot_finished" in record:
            snapshot = record
    if snapshot is None or set(observations) != {key for key, _, _ in MODELS}:
        raise ValueError("The regional snapshot has missing rows or a missing completion marker")

    header = ["Phase", "Model", *COLUMNS.values()]
    csv_rows = [header]
    markdown_rows = [header]
    sources = {}

    def source_id(path, date, kind, latest=None):
        key = (path, date, kind)
        if key not in sources:
            sources[key] = latest
        return tuple(sources).index(key) + 1

    for key, phase, label in MODELS:
        cells = observations[key]
        assert {name: cell["assigned"] for name, cell in cells.items()} == EXPECTED[phase], (key, cells)
        plain = [phase, label]
        annotated = plain.copy()
        for name in COLUMNS:
            if name not in cells:
                plain.append("X")
                annotated.append("X")
                continue
            cell = cells[name]
            scored, assigned = cell["scored"], cell["assigned"]
            score = cell["score"]
            assert (score is None) == (scored == 0), (key, name, cell)
            if name != "healthbench" or cell["state"] == "sealed":
                assert score is None or 0 <= score <= 1, (key, name, cell)
            if cell["state"] == "sealed":
                display = f"{percent(score)} ({scored}/{assigned})"
            else:
                display = f"{scored}/{assigned} · {percent(score)} → proj"
            if cell["sealed_at"]:
                date = timestamp(cell["sealed_at"])
                kind = "sealed"
            else:
                date = f"{timestamp(snapshot['snapshot_started'])}–{timestamp(snapshot['snapshot_finished'])}"
                kind = "read"
            ids = [source_id(cell["path"], date, kind, cell.get("latest_trial"))]
            if cell.get("summary_path"):
                ids.append(source_id(cell["summary_path"], timestamp(cell["summary_at"]), "paired summary"))
            plain.append(display)
            annotated.append(f"{display} [{', '.join(map(str, ids))}]")
        csv_rows.append(plain)
        markdown_rows.append(annotated)

    document = markdown_file(markdown_rows, sources, snapshot, observations["p1-n0"]["tb2"]["full_base"])
    document += f"\n[Regional Iris read job](https://iris.oa.dev/#/job/{quote(job, safe='')})\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    md_tmp = output.with_suffix(".md.tmp")
    csv_output = output.with_suffix(".csv")
    csv_tmp = output.with_suffix(".csv.tmp")
    md_tmp.write_text(document)
    with csv_tmp.open("w", newline="") as stream:
        csv.writer(stream).writerows(csv_rows)
    with csv_tmp.open(newline="") as stream:
        assert list(csv.reader(stream)) == csv_rows
    csv_tmp.replace(csv_output)
    md_tmp.replace(output)
    print(f"Wrote {len(MODELS)} rows, {len(COLUMNS)} benchmarks and {len(sources)} source notes.")
    for row in csv_rows[:10]:
        print(" | ".join(row))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
