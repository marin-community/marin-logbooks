"""Rebuild every changed-file count from a Marin clone containing the audit branches."""
import csv
import subprocess
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
repo = Path(sys.argv[1])
with (folder / "commits.csv").open() as file:
    commits = list(csv.DictReader(file))
with (folder / "changed-files.csv").open("w") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["launch", "added_vs_main_comparison", "removed_vs_main_comparison", "path"])
    for item in commits:
        command = ["git", "-C", str(repo), "diff", "--no-ext-diff", "--no-renames", "--numstat", "-z",
                   item["compared_to"], item["sha"]]
        entries = subprocess.check_output(command).decode().split("\0")[:-1]
        for row in entries:
            writer.writerow([item["sha"][:12], *row.split("\t", 2)])
        print(item["sha"][:12], len(entries), "changed paths")

