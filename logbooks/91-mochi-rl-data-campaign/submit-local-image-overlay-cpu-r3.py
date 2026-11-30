import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = '/benfeuer/mochi-local-image-overlay-r3-20261130-cpu'
SOURCE = '33fa181e78461350a0afca480579a2fdcf5c481f'
REGISTRATION = '36149a93aad6eecb6df198c52c93691b'
OUT = Path('/Users/benfeuer/Documents/experiments/active/rl-data-campaign/lr-step-count/local-image-overlay-cpu-r3')
IMAGE = 'ghcr.io/marin-community/iris-task@sha256:867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14'
p = argparse.ArgumentParser()
p.add_argument('--submit', action='store_true')
a = p.parse_args()
OUT.mkdir(exist_ok=True)
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
assert source == SOURCE, 'Frozen qualification source mismatch'
assert not subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()
command = '''set -euo pipefail
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2
if ! command -v busybox >/dev/null; then
  apt-get update -qq
  apt-get install -y --no-install-recommends busybox-static
fi
command -v umoci
command -v bwrap
command -v busybox
uv run --no-sync --package marin-shellbox --with pytest --with pytest-asyncio --with pytest-timeout --with pytest-xdist python -m pytest -n 2 lib/shellbox/tests/test_local_machine.py::test_concurrent_local_image_guests_share_disk_without_sharing_writes lib/shellbox/tests/test_local_machine.py::test_prepared_local_task_applies_startup_overrides_with_private_writable_roots lib/shellbox/tests/test_local_machine.py::test_repeated_image_creation_cancellation_waits_for_external_unpacker_and_removes_bundle --junitxml "$IRIS_OUTPUT_DIR/overlay.xml" -rA
python - <<'CHECK'
import os,xml.etree.ElementTree as E
r=E.parse(os.environ['IRIS_OUTPUT_DIR']+'/overlay.xml').getroot()
s=list(r.iter('testsuite'))
assert sum(int(a.get('tests',0)) for a in s)==6
assert sum(int(a.get(k,0)) for a in s for k in ('skipped','failures','errors'))==0
print('All six real Linux OCI overlay cases passed; no skips')
CHECK
'''
argv = ['uv','run','--no-sync','iris','--cluster=cw-us-east-08a','job','run','--no-wait','--enable-extra-resources','--cpu','4','--memory','16GiB','--disk','64GB','--sync-package','marin-shellbox','--task-image',IMAGE,'--include','lib/shellbox/tests/conftest.py','--include','lib/shellbox/tests/test_local_machine.py','--priority','interactive','--timeout','2700','--max-retries','0','--container-profile','CONTAINER_PROFILE_PRIVILEGED','--job-name',ROOT.rsplit('/',1)[1],'--secret-behavior','isolate','--secret','CW_KEY_ID','env:CW_KEY_ID','--secret','CW_KEY_SECRET','env:CW_KEY_SECRET','--','bash','-c',command]
receipt = {'root':ROOT,'source':SOURCE,'registration':REGISTRATION,'argv':argv,'purpose':'Six offline OCI isolation, copy amplification, cleanup and cancellation cases; no model/checkpoint reads or writes'}
(OUT/'plan.json').write_text(json.dumps(receipt,indent=2))
if not a.submit:
    print('CPU plan ready',ROOT,SOURCE)
    raise SystemExit(0)
assert REGISTRATION != 'PENDING', 'Wait for exact CPU job registration'
assert not (OUT/'attempt.json').exists(), 'Prior attempt exists: reconcile, never retry blindly'
receipt['attempt_est']=datetime.now(ZoneInfo('America/New_York')).isoformat()
(OUT/'attempt.json').write_text(json.dumps(receipt,indent=2))
with (OUT/'submission.log').open('w') as log:
    subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,check=True)
receipt['accepted_est']=datetime.now(ZoneInfo('America/New_York')).isoformat()
(OUT/'receipt.json').write_text(json.dumps(receipt,indent=2))
print('Submitted',ROOT)
