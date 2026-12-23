# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the adoption counts and verify the archived coverage and paper dates."""

import csv
from datetime import date, datetime
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def read_table(name: str) -> list[dict[str, str]]:
    with (EVIDENCE / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def print_cohorts() -> None:
    """Report 21-day merge and response rates without summing overlapping cohorts."""
    rows = read_table("cohorts.csv")
    for group in ("same", "fork", "outside", "fork_only_author"):
        cohort = [row for row in rows if row["cohort"] == group]
        total = sum(int(row["count"]) for row in cohort)
        nondraft = sum(int(row["count"]) for row in cohort if row["draft"] == "False")
        early = sum(int(row["count"]) for row in cohort if row["merged_21d"] == "True")
        merged = sum(int(row["count"]) for row in cohort if row["merged_snapshot"] == "True")
        replies = sum(int(row["count"]) for row in cohort if row["reply_21d"] == "True")
        print(f"{group}: {early}/{total} in 21 days ({early / total:.1%}), {merged} by snapshot, {nondraft} non-drafts")
        if group != "same":
            print(f"  replies in 21 days: {replies}/{total}")


def check_tables() -> None:
    """Validate the arithmetic on the dated study tables."""
    for row in read_table("paper_milestones.csv"):
        elapsed = datetime.fromisoformat(row["merged_utc"]).date() - date.fromisoformat(row["first_arxiv_date"])
        assert elapsed.days == int(row["elapsed_calendar_days"]), row["pr_url"]
    for row in read_table("coverage.csv"):
        for raw, total, value in [
            ("statements_executed", "statements_total", "statement_pct"),
            ("branches_taken", "branches_total", "branch_pct"),
        ]:
            if int(row[total]):
                expected = round(100 * int(row[raw]) / int(row[total]), 1)
                assert expected == float(row[value]), row["url"]


if __name__ == "__main__":
    print_cohorts()
    check_tables()
