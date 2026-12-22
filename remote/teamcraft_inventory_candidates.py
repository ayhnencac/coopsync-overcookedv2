"""Rank captured build scenes for target blocks held by only one agent.

This is a scheduling heuristic only. Inventory ownership does not establish
pixel visibility or that communication is necessary.
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("manifest", type=Path)
parser.add_argument("config_dir", type=Path)
args = parser.parse_args()
for row in json.loads(args.manifest.read_text()):
    if row["status"] != "captured":
        continue
    config = json.loads((args.config_dir / f'{row["seed"]}.json').read_text())
    v = config["variants_config"]
    cx, cy, cz = config["center_position"]
    for material, xyz in zip(v["block_type"], v["placement_shape"]):
        holders = [bot for bot in ("bot1", "bot2")
                   if config[bot]["inventory"].get(material, 0) > 0]
        if len(holders) != 1:
            continue
        x, y, z = cx - 1 + xyz[0], cy + xyz[1], cz - 1 + xyz[2]
        print(json.dumps({"seed": row["seed"], "target_count": row["target_count"],
                          "material": material, "coordinate": [x, y, z],
                          "sole_holder": holders[0]}))
