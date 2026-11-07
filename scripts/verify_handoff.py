"""Verify source and separately transferred delivery files; never instantiate ToolEnv."""

from pathlib import Path
import hashlib
import json
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "HANDOFF_MANIFEST.json").read_text(encoding="utf-8"))
    errors, missing_assets = [], []
    for row in manifest["files"]:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            errors.append(f"Unsafe manifest path: {relative}")
            continue
        target = root / relative
        if not target.is_file():
            if row["transfer"] == "separate_from_git":
                missing_assets.append(str(relative))
            else:
                errors.append(f"Missing source: {relative}")
            continue
        checksum = hashlib.sha256()
        with target.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                checksum.update(block)
        if checksum.hexdigest() != row["sha256"] or target.stat().st_size != row["bytes"]:
            errors.append(f"Identity mismatch: {relative}")
    print(json.dumps({"status": "FAILED" if errors else "SOURCE_OK_ASSETS_MISSING" if missing_assets else "OK",
                      "errors": errors, "missing_separate_assets": missing_assets}, indent=2))
    return 1 if errors else 2 if missing_assets else 0


if __name__ == "__main__":
    sys.exit(main())
