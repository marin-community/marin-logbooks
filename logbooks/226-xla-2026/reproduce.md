# Reproducing the XLA activity and review tables

Use an empty scratch directory and run these cells in order. Git 2.43, Python 3.12, uv and the GitHub CLI suffice. The first calculation works offline after fetching two public histories. The second needs authenticated read access to GitHub GraphQL on its first run. Keep the cache outside the archive. It holds public review metadata, and publishing it would duplicate mutable upstream records.

## Get the two snapshots

The extra week before January 1 keeps the shallow boundary outside the measurement window. The pinned tips limit the end of the sample even when upstream advances.

```bash
git clone --bare --filter=blob:none --single-branch --no-tags --shallow-since=2024-12-24 https://github.com/openxla/xla.git xla.git
git clone --bare --filter=blob:none --single-branch --no-tags --shallow-since=2024-12-24 https://github.com/jax-ml/jax.git jax.git
```

## Count commits, directories and recurring contributors

The time basis is UTC committer date. For a directory count, one touch is enough and repeated touches by one commit count once. The broad GPU group and narrower GPU implementation directories answer different questions. The latter includes test and build files in those directories. The separate file extension filter estimates commits touching implementation files across XLA.

```bash
uv run --no-project python - <<'PY'
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

xla = "7f1d7af53c603921137cf562329e298508413463"
jax = "77f05ac92fc2836a6f875b730b9e38cfe9097ca4"
years = (2025, 2026)
domains = {"google.com", "amd.com", "nvidia.com", "amazon.com", "intel.com", "openxla.org"}

def history(repo, tip, *options):
    return subprocess.check_output([
        "git", "-C", repo, "log", "--no-merges", "--full-history", "--no-renames",
        "--since-as-filter=2025-01-01T00:00:00Z", *options, tip,
    ], text=True)

def commits(repo, tip):
    text = history(repo, tip, "--name-only", "--format=%x1e%H%x09%ct%x09%an%x09%ae")
    for block in text.split("\x1e")[1:]:
        header, *paths = block.strip().splitlines()
        sha, timestamp, name, email = header.split("\t")
        time = datetime.fromtimestamp(int(timestamp), UTC)
        if time.year in years:
            yield sha, time, name, email, [p for p in paths if p]

groups = {
    "GPU": r"^xla/(.*?/)?(gpu|xla_gpu|cuda|rocm|sycl)/",
    "TPU": r"^xla/(.*?/)?(tpu|xla_tpu|megascale)/",
    "Trainium": r"^xla/(.*?/)?(trainium|neuron)/",
    "HLO and SPMD": r"^xla/(hlo|service/spmd)/",
    "core GPU": r"^xla/((backends|service|pjrt)/gpu|stream_executor/(gpu|cuda|rocm|sycl))/",
}
counts = Counter()
authors = {year: Counter() for year in years}
q4 = set()
landings = {}
for sha, time, name, email, paths in commits("xla.git", xla):
    year = time.year
    domain = email.lower().split("@")[-1]
    org = domain if domain in domains else "other"
    eligible = email != "google-ml-automation@google.com" and "[bot]" not in email
    landings[sha] = time, eligible
    counts[year, "all", org] += 1
    for group, pattern in groups.items():
        if any(re.match(pattern, path) for path in paths):
            counts[year, group, org] += 1
    if eligible:
        counts[year, "filtered", org] += 1
        authors[year][name] += 1
        if year == 2026 and time.month >= 10:
            q4.add(name)
        if any(p.startswith("xla/") and p.endswith((".cc", ".h", ".c", ".py", ".proto", ".td", ".cu"))
               and not re.search("test|bench", p) for p in paths):
            counts[year, "implementation", org] += 1

for year in years:
    for group in ("all", "filtered", "implementation", *groups):
        row = {org: counts[year, group, org] for org in sorted(domains | {"other"})}
        print(year, group, sum(row.values()), row)
top = set(dict(authors[2025].most_common(20)))
print("2025 top 20 active, >=10, Q4, repeat in 2026",
      len(top & authors[2026].keys()), sum(authors[2026][n] >= 10 for n in top),
      len(top & q4), len(top & dict(authors[2026].most_common(20)).keys()))
pallas = Counter()
for _, time, _, _, paths in commits("jax.git", jax):
    for area in ("mosaic", "mosaic_gpu"):
        if any(p.startswith(f"jax/_src/pallas/{area}/") for p in paths):
            pallas[time.year, area] += 1
print("Pallas", pallas)

# One PR can appear in several commits. Use the earliest matching landing.
marker = "COPYBARA_INTEGRATE_REVIEW=https://github.com/openxla/xla/pull/"
imports = history("xla.git", xla, "--format=%x1e%H%n%B", "--grep=^" + marker)
first = {}
for block in imports.split("\x1e")[1:]:
    sha, body = block.split("\n", 1)
    for number in re.findall("^" + re.escape(marker) + r"(\d+)", body, re.MULTILINE):
        first[number] = min(first.get(number, landings[sha]), landings[sha])
print("Distinct PRs", len(first))
Path("landings.tsv").write_text("".join(
    f"{n}\t{time.isoformat()}\t{int(eligible)}\n" for n, (time, eligible) in first.items()
))
PY
```

## Measure review concentration and time to land

The query batches 45 PRs at a time, about 57 requests in this window. It checks each cached response against the requested PR numbers and stops if any PR needs review pagination. Four IDs were unavailable in the December 30 snapshot. Public review state, usernames and visibility can change. A later query may differ.

```bash
uv run --no-project python - <<'PY'
import json
import math
import subprocess
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

landings = {}
for line in Path("landings.tsv").read_text().splitlines():
    number, when, eligible = line.split("\t")
    landings[int(number)] = datetime.fromisoformat(when), bool(int(eligible))
numbers = sorted(landings)
reviews = {}
for offset in range(0, len(numbers), 45):
    batch = numbers[offset:offset + 45]
    cache = Path(f"fulls{offset}.json")
    if not cache.exists():
        fields = " ".join(
            f"p{n}:pullRequest(number:{n})" +
            "{number author{login} reviews(first:40,states:[APPROVED]){totalCount nodes{author{login} submittedAt}}}"
            for n in batch
        )
        query = '{repository(owner:"openxla",name:"xla"){' + fields + '}}'
        result = subprocess.run(["gh", "api", "graphql", "-f", "query=" + query],
                                text=True, stdout=subprocess.PIPE, check=False)
        data = json.loads(result.stdout)
        errors = data.get("errors", [])
        if (result.returncode and not errors) or any(e["type"] != "NOT_FOUND" for e in errors):
            raise RuntimeError(errors or result.returncode)
        cache.write_text(result.stdout)
        time.sleep(0.5)
    response = json.loads(cache.read_text())["data"]["repository"]
    assert set(response) == {f"p{n}" for n in batch}
    for n in batch:
        pr = response[f"p{n}"]
        if pr:
            assert pr["number"] == n
            assert pr["reviews"]["totalCount"] == len(pr["reviews"]["nodes"])
            reviews[n] = pr

original = {"tixxx", "sergachev", "jreiffers", "ezhulenev", "mminutoli", "pemeliya"}
expanded = original | {"draganmladjenovic", "magaonka-amd", "nurmukhametov"}
change = date(2026, 11, 3)
trio = {"akuegel", "dimitar-asenov", "beckerhe"}
voters = {2025: Counter(), 2026: Counter()}
covered, totals = Counter(), Counter()
samples = []
for n, pr in reviews.items():
    landed, eligible = landings[n]
    year = landed.year
    approvals = sorted(
        (datetime.fromisoformat(r["submittedAt"]), r["author"]["login"].lower())
        for r in pr["reviews"]["nodes"] if r["author"]
    )
    before = [(t, u) for t, u in approvals if t <= landed]
    if eligible:
        people = {u for _, u in before if "[bot]" not in u}
        voters[year].update(sorted(people))
        totals[year] += 1
        covered[year] += bool(people & trio)
    selected = [t for t, u in before if t.date() >= date(2026, 8, 13)
                and u in (expanded if t.date() >= change else original)
                and u != pr["author"]["login"].lower()]
    if selected and selected[0].date() <= date(2026, 12, 15):
        samples.append((selected[0].date(), selected[-1].date(), landed.date()))
print("Retrieved, unavailable", len(reviews), sorted(set(numbers) - set(reviews)))
for year, users in voters.items():
    print(year, covered[year], totals[year], users.most_common(11))
print("Repeat top 10", len(set(dict(voters[2025].most_common(10))) & dict(voters[2026].most_common(10)).keys()))

def summarize(rows, start_index=0, exclude=()):
    waits = []
    for row in rows:
        start, end = row[start_index], row[2]
        days = (start + timedelta(days=i) for i in range(1, (end - start).days + 1))
        waits.append(sum(d.weekday() < 5 and d not in exclude for d in days))
    waits.sort()
    ranks = [waits[math.ceil(p * len(waits)) - 1] for p in (0.5, 0.8, 0.9)]
    print("n, p50/p80/p90, within five", len(waits), ranks, sum(w <= 5 for w in waits))

summarize(samples)
summarize([r for r in samples if r[0] < change])
summarize([r for r in samples if r[0] >= change])
summarize(samples, start_index=1)
summarize(samples, exclude={date(2026, m, d) for m, d in
                            [(9, 7), (10, 12), (11, 11), (11, 26), (11, 27), (12, 24), (12, 25)]})
PY
```

The separate search for approved PRs without a matching landing used GitHub's PR search, one query per co-maintainer with the terms `repo:openxla/xla is:pr reviewed-by:LOGIN updated:>=2026-08-13`. Inspect the actual APPROVED review timestamps, apply the same roster dates and author exclusion, and compare PR numbers against the Git landing list. The 13 unmatched cases in that cross-check remain outside the timing distribution. This search is sensitive to later PR edits and index coverage.
