#!/usr/bin/env python3
"""Clear execution outputs before publishing, without changing analysis source."""

import argparse
import json
from pathlib import Path


def main():
    default = Path(__file__).resolve().parents[1] / "notebooks/KMJ_Topic.ipynb"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", type=Path, default=default)
    parser.add_argument("--check", action="store_true", help="Only check; exit 1 if outputs are present.")
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    affected = 0
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            if cell.get("outputs") or cell.get("execution_count") is not None:
                affected += 1
            cell["outputs"] = []
            cell["execution_count"] = None
            cell.get("metadata", {}).pop("execution", None)
    notebook.get("metadata", {}).pop("widgets", None)
    if args.check:
        print(f"Code cells with execution output/state: {affected}")
        return 1 if affected else 0
    temporary = args.notebook.with_name(args.notebook.name + ".tmp")
    temporary.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    temporary.replace(args.notebook)
    print(f"Cleared execution output/state from {affected} code cells; analysis source preserved.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
