import sys, re, io, contextlib
from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
from evalrecords.records import read_record
from experiments.evaluation.cli import print_record
for run in sys.argv[1:]:
    m = re.search(r"exp7-(adam|muonh)-banks-sft-step1679-[0-9a-f]{32}-(.+)-[0-9a-f]{32}$", run)
    try: r = read_record(run + "/record.json")
    except FileNotFoundError: continue
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): print_record(r)
    lines = [l.strip() for l in buf.getvalue().splitlines()]
    cov = next((l for l in lines if "scored" in l), "")
    met = [l for l in lines if re.search(r"\s(accuracy|score|pass@1|pass_at_1|mean|reward|exact_match|f1)\S*\s+-?[0-9.]+$", l) and "stderr" not in l]
    print(m.group(2), m.group(1), "|", cov.split(None,1)[-1] if cov else "", "|", " ; ".join(" ".join(x.split()[-2:]) for x in met[:2]))
