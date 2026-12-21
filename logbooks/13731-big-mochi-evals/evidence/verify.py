import csv
from collections import Counter
from statistics import mean
from pathlib import Path
from html.parser import HTMLParser


class Cells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = []
        self.in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "td":
            self.in_cell = True
            self.cells.append(["", False])
        if tag == "strong" and self.in_cell:
            self.cells[-1][1] = True

    def handle_data(self, data):
        if self.in_cell:
            self.cells[-1][0] += data

    def handle_endtag(self, tag):
        if tag == "td":
            self.in_cell = False


p = Cells()
frag = Path("eval_table_embed.html").read_text()
assert frag in Path("eval_table.html").read_text()
p.feed(frag)
rows = list(csv.DictReader(open("provenance.csv")))
assert len(rows) == len(set((r["model"], r["evaluation"]) for r in rows)) == 414
assert len(p.cells) == 486
print(Counter(r["git_sha"][:12] for r in rows))
print("infra", sum(int(r["n_infra_error"] or 0) > 0 for r in rows))
for r in rows:
    assert "deepseek" not in r["model"]
    if r["score"]:
        assert r["verdict"] == "valid" and int(r["n_infra_error"]) <= 0.02 * int(r["n_attempted"])
        assert not (r["model"] == "glm-5.3-flash" and r["date_utc"].startswith("2026-12-18"))
for j in range(18):
    score = mean(float(r["score"]) for r in rows[j::18])
    assert p.cells.pop(0)[0] == f"{100 * score:.1f}"
aa = {r["model"]: r for r in csv.DictReader(open("progress_index.csv"))}
for r in rows[:18]:
    a = aa[r["model"]]
    assert p.cells.pop(0)[0] == (
        f"{float(a['score']):.2f}" + ("*" if a["match"] == "different_precision" else "") if a["score"] else "—"
    )
for n in (14, 9):
    group = rows[: n * 18]
    rows = rows[n * 18 :]
    for i in range(n + 1):
        expected = []
        for j in range(18):
            values = group[j::18] if i == n else [group[i * 18 + j]]
            score = (
                f"{100 * mean(float(r['score']) for r in values):.1f}" if all(r["score"] for r in values) else "—"
            )
            expected.append(score + ("†" if i < n and values[0]["fallback"] == "True" else ""))
        top = max(float(x.rstrip("†")) for x in expected if x != "—")
        for x in expected:
            y, bold = p.cells.pop(0)
            y = y.removesuffix("‡")
            assert x == y and bold == (x != "—" and float(x.rstrip("†")) == top), (x, y)
print("Verified 486 displayed cells")
