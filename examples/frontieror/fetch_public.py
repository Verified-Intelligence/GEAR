#!/usr/bin/env python3
"""Fetch only six public tiny instances and their source contracts, with pinned receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "ef42a2eac13595453f986d9df0b62e86e75ab596"
PROBLEMS = ("hoffman1993", "barnhart2000", "fischetti1998", "bodur2017", "cordeau2006", "nagy2015")
FILES = ("problem_description.txt", "mathematical_formulation.md", "instance_schema.json",
         "solution_schema.json", "feasibility_check.py", "instance/tiny_instance.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--problem", choices=PROBLEMS, action="append", help="Repeat to select a subset")
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    paths = ["LICENSE.md"] + [f"tasks/{slug}/{name}" for slug in (args.problem or PROBLEMS) for name in FILES]
    receipts = []
    for path in paths:
        url = f"https://huggingface.co/datasets/frontieror/FrontierOR/resolve/{args.revision}/{path}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        destination = args.output_dir / path.removeprefix("tasks/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        receipts.append({"path": str(destination.relative_to(args.output_dir)), "url": url,
                         "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
    manifest = {"dataset": "frontieror/FrontierOR", "revision": args.revision,
                "scope": "Upstream public tiny data; competition bundle/private-instance identity is unverified",
                "files": receipts}
    (args.output_dir / "receipts.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Fetched {len(receipts)} public files; receipts: {args.output_dir / 'receipts.json'}")


if __name__ == "__main__":
    main()
