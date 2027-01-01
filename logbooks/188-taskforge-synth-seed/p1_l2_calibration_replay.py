import argparse
import asyncio
from p1_decon import CONTROL_COUNT, compare, read
from rigging.filesystem.storage_path import StoragePath

parser = argparse.ArgumentParser()
parser.add_argument("output",type=StoragePath)
parser.add_argument("--verification-model",required=True)
args = parser.parse_args()
root = args.output
prior = read(root / "l2-receipt.json")
if prior["known_positives"] != CONTROL_COUNT or prior["screen_positive_hits"] == CONTROL_COUNT:
    raise ValueError("Replay requires an incomplete screen calibration on the known controls")
retained = root / "l2-attempts" / "first-screen"
for name in ("l2-models.json","l2-receipt.json","l2-verdicts.json","l2-families.json"):
    destination = retained / name
    payload = (root / name).read_bytes()
    if destination.exists() and destination.read_bytes() != payload:
        raise ValueError("Do not overwrite the pre-retry calibration evidence")
    destination.write_bytes(payload)
asyncio.run(compare(root,root / "pair-receipts-format-retry",hosted=True,verification_model=args.verification_model))
