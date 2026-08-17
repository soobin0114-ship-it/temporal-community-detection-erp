#!/usr/bin/env python3
"""Run a retained project script with the curated repository paths available."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("script", help="Script path relative to the repository root")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    search_paths = [
        root,
        root / "01_data_preparation",
        root / "02_methods" / "louvain",
        root / "02_methods" / "mucha",
        root / "02_methods" / "dsbm",
        root / "03_evaluation" / "evaluator_v9_C3_C7",
        root / "04_experiments",
    ]
    for path in reversed(search_paths):
        sys.path.insert(0, str(path))

    target = (root / args.script).resolve()
    if root not in target.parents or not target.is_file():
        parser.error("script must resolve to a file inside the repository")
    sys.argv = [str(target), *args.script_args]
    runpy.run_path(str(target), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

