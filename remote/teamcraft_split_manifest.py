"""Freeze a seed-level split before examining held-out TeamCraft RGB frames."""
import argparse
import json
from pathlib import Path

TRAIN = (1, 3, 11, 25, 31, 38, 46, 61, 88)
VAL = (95,)
TEST = (96, 111, 138, 145, 146)

parser = argparse.ArgumentParser()
parser.add_argument("capture_manifest", type=Path)
args = parser.parse_args()
rows = json.loads(args.capture_manifest.read_text())
by_seed = {row["seed"]: row for row in rows if row.get("seed") is not None}
splits = {"train": TRAIN, "validation": VAL, "test": TEST}
assert len(set(TRAIN + VAL + TEST)) == 15
result = {
    "protocol": "TeamCraft two-agent swamp scenes; seed-level disjoint split",
    "eligibility": "A captured scene still needs private-pixel and silent-versus-message action gates.",
    "splits": {
        name: [{"seed": seed,
                "target_count": by_seed.get(seed, {}).get("target_count"),
                "capture_status": by_seed.get(seed, {}).get("status", "not_started")}
               for seed in seeds]
        for name, seeds in splits.items()
    },
}
output = args.capture_manifest.with_name("teamcraft_seed_split.json")
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"output": str(output), "counts": {k: len(v) for k, v in splits.items()},
                  "captured": {k: sum(x["capture_status"] == "captured" for x in v)
                               for k, v in result["splits"].items()}}))
