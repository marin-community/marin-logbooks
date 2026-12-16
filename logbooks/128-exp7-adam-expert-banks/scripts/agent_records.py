import sys, re, io, contextlib
from rigging.filesystem.s3_compat import configure_coreweave_s3; configure_coreweave_s3()
from evalrecords.records import read_record
from experiments.evaluation.cli import print_record
for run in sys.argv[1:]:
    m = re.search(r"exp7-(adam|muonh)-banks-(rl-step\d+|sft-step\d+)-[0-9a-f]{32}-(.+)-[0-9a-f]{32}$", run)
    tag = f"{m.group(3)} {m.group(1)} {m.group(2)}"
    try: r = read_record(run + "/record.json")
    except FileNotFoundError: print(tag, "| NO RECORD"); continue
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): print_record(r)
    lines = [l.strip() for l in buf.getvalue().splitlines() if l.strip()]
    st = re.search(r"\[(\w+)\]", lines[0]); cov = next((l.split(None, 1)[-1] for l in lines if "scored" in l), "")
    met = [" ".join(l.split()[-2:]) for l in lines[2:] if "=" not in l and "stderr" not in l and "timing" not in l][:8]
    print(tag, "|", st.group(1) if st else "?", "|", cov, "|", " ; ".join(met))
