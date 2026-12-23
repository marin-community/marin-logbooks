"""Render the comparison inside either HTML report from the reduced results."""

import json
import sys
from pathlib import Path

from watchplot import watch_rows

root = Path(__file__).parent
rows = json.loads(Path("study.json").read_text())
template = (root / "ladder.template").read_text()
finding = Path("finding.txt").read_text()
html = template.replace("__DATA__", json.dumps(rows, separators=(",", ":"))).replace("__FINDING__", finding)
history = []
for source in Path("history").glob("counts-*.json"):
    r = json.loads(source.read_text())
    norms = [
        dict(
            gain=r["gain"][i],
            count=18432,
            below=sum(r["counts"]["joint_03"]["dead"][i]),
            strict=sum(r["counts"]["strict_001"]["dead"][i]),
        )
        for i in range(3)
    ]
    history.append(dict(name="full", label="Mochi · 48 layers (sample)", step=r["step"], norms=norms))
assert len(history) == 27
html = html.replace("__HISTORY__", json.dumps(sorted(history, key=lambda r: r["step"])))
html = html.replace("__WATCH__", json.dumps(watch_rows("new-watch.json"), separators=(",", ":")))
for name in sys.argv[1:]:
    path = Path(name)
    src = path.read_text()
    if "<!-- ladder23 start -->" in src:
        src = src.split("<!-- ladder23 start -->")[0] + src.split("<!-- ladder23 end -->", 1)[1].lstrip("\n")
    assert src.count('<details id="longStudy">') == 1
    path.write_text(src.replace('<details id="longStudy">', html + '<details id="longStudy">'))
