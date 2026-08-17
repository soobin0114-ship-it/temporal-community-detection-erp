#!/usr/bin/env python3
"""Generate manifests/MANIFEST.sha256 for all release files except itself."""

from __future__ import annotations

import hashlib
from pathlib import Path


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output = root / "manifests" / "MANIFEST.sha256"
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path != output
        and ".git" not in path.parts
        and "__pycache__" not in path.parts
    )
    lines = [f"{digest(path)}  {path.relative_to(root).as_posix()}" for path in files]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} entries to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

