"""Verify the files extracted from artifact.zip using only Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = (
    "data/demo/", "indexes/fashioniq/branch_a/", "indexes/fashioniq/branch_b/",
    "models/branch_a/", "models/branch_b/", "models/branch_c/",
)


def verify(root):
    root = root.resolve(strict=True)
    manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("application") != "VisFit web A/B/C":
        raise ValueError("Unsupported artifact manifest")
    records = manifest["files"]
    if not records or manifest["file_count"] != len(records):
        raise ValueError("Manifest file count is invalid")
    seen, total = set(), 0
    for record in records:
        name = record["path"]
        relative = PurePosixPath(name)
        if (name in seen or "\\" in name or relative.is_absolute() or ".." in relative.parts
                or not name.startswith(PREFIXES) or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
            raise ValueError(f"Invalid manifest path or checksum: {name}")
        seen.add(name)
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size != record["bytes"]:
            raise ValueError(f"File location or size mismatch: {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        total += record["bytes"]
    if total != manifest["total_bytes"]:
        raise ValueError("Manifest total size is invalid")
    return len(records), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository containing the extracted bundle")
    args = parser.parse_args()
    try:
        count, total = verify(args.root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Artifact verification failed: {exc}\n")
    print(f"Artifact verified: {count:,} files, {total / 1024**3:.2f} GiB; all SHA-256 checksums match.")


if __name__ == "__main__":
    main()
