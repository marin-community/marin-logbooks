"""Render the comparison inside either HTML report from the reduced results."""

import json
import sys
from pathlib import Path

root = Path(__file__).parent
rows = json.loads(Path("study.json").read_text())
template = (root / "ladder.template").read_text()
finding = Path("finding.txt").read_text()
html = template.replace("__DATA__", json.dumps(rows, separators=(",", ":"))).replace("__FINDING__", finding)
for name in sys.argv[1:]:
    path = Path(name)
    src = path.read_text()
    if "<!-- ladder23 start -->" in src:
        src = src.split("<!-- ladder23 start -->")[0] + src.split("<!-- ladder23 end -->", 1)[1].lstrip("\n")
    assert src.count('<details id="longStudy">') == 1
    path.write_text(src.replace('<details id="longStudy">', html + '<details id="longStudy">'))
