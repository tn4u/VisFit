"""Install the Polyvore Disjoint validation gallery from original images and benchmark vectors."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from visfit.branch_c import OutfitService
from visfit.branch_c.retrieval import CATEGORY_ORDER, FEATURE_FINGERPRINT, read_json, sha256
from visfit.config import BRANCH_C_GALLERY_DIR, BRANCH_C_VALIDATION_GALLERY_DIR, PROJECT_ROOT
from visfit.outfit import CATEGORY_NAMES, TARGET_CATEGORIES


VALIDATION_COUNT = 14657
TARGET_COUNT = 11764
DATASET_REVISION = "22cc0c748c293a598e1df561a76abe96273cb76a"
EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif"}


def canonical_hash(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def validation_vectors(features):
    completed = read_json(features / "completed.json")
    contract = read_json(features / "contract.json")
    mapping_bytes = (features / "vector_mapping.jsonl").read_bytes()
    if (completed["fingerprint"] != FEATURE_FINGERPRINT or canonical_hash(contract) != FEATURE_FINGERPRINT
            or sha256(mapping_bytes) != completed["mapping_file_sha256"]):
        raise ValueError("Vector provenance does not match the Branch C checkpoints.")
    mapping = [json.loads(line) for line in mapping_bytes.splitlines()]
    if canonical_hash(mapping) != contract["mapping_sha256"] or len(mapping) != completed["vector_rows"]:
        raise ValueError("Incomplete or mismatched vector mapping.")

    selected = [row for row in mapping if "validation" in row["splits"]]
    positions = {row["item_id"]: i for i, row in enumerate(selected)}
    targets = sum(row["category"] in TARGET_CATEGORIES for row in selected)
    if len(selected) != len(positions) or len(positions) != VALIDATION_COUNT or targets != TARGET_COUNT:
        raise ValueError("Incorrect Disjoint validation coverage.")
    if any(not row["item_id"].isascii() or not row["item_id"].isdigit() for row in selected):
        raise ValueError("Invalid Polyvore item ID.")

    vectors = np.empty((len(selected), 512), dtype=np.float32)
    shard_size = contract["shard_size"]
    for shard, start in enumerate(range(0, len(mapping), shard_size)):
        rows = mapping[start:start + shard_size]
        wanted = [(i, positions[row["item_id"]]) for i, row in enumerate(rows) if row["item_id"] in positions]
        if not wanted:
            continue
        path = features / f"shard_{shard:05d}.npy"
        marker = read_json(path.with_suffix(".json"))
        raw = path.read_bytes()
        if (marker["fingerprint"] != FEATURE_FINGERPRINT or marker["start"] != start
                or marker["count"] != len(rows) or marker["ids_sha256"] != canonical_hash([r["item_id"] for r in rows])
                or marker["sha256"] != sha256(raw)):
            raise ValueError(f"Incorrect checksum or row mapping for {path.name}.")
        block = np.load(io.BytesIO(raw), allow_pickle=False)
        if block.shape != (len(rows), 512) or block.dtype != np.float32:
            raise ValueError(f"Incorrect vector shape or dtype for {path.name}.")
        source_indices, target_indices = zip(*wanted)
        vectors[list(target_indices)] = block[list(source_indices)]
    return selected, vectors


def source_images(source):
    if source.is_dir():
        for path in source.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
                yield path.stem, path.read_bytes()
        return
    if source.suffix.lower() != ".parquet" or not source.is_file():
        raise ValueError(f"Provide the validation Parquet file or an extracted image folder: {source}")
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ValueError("Install PyArrow to read Parquet, or provide an extracted image folder.") from exc
    with ParquetFile(source) as parquet:
        for batch in parquet.iter_batches(batch_size=256, columns=["item_id", "image"]):
            for row in batch.to_pylist():
                image = row["image"]
                yield str(row["item_id"]), image.get("bytes") if isinstance(image, dict) else image


def build_gallery(destination, selected, vectors, images, sample):
    (destination / "images").mkdir(parents=True)
    rows = {record["item_id"]: i for i, record in enumerate(selected)}
    labels = {item["item_id"]: item["label"] for item in sample["items"]}
    items = {}
    conflicts = set()
    for item_id, raw in images:
        if item_id not in rows or item_id in items or not isinstance(raw, bytes):
            continue
        row = rows[item_id]
        record = selected[row]
        image_hash = sha256(raw)
        if image_hash != record["image_sha256"]:
            conflicts.add(item_id)
            continue
        with Image.open(io.BytesIO(raw)) as img:
            extension = EXTENSIONS.get(img.format)
            if extension is None:
                raise ValueError(f"Unsupported image format for Polyvore ID {item_id}.")
            img.verify()
        relative = f"images/{item_id}{extension}"
        (destination / relative).write_bytes(raw)
        category = record["category"]
        items[item_id] = {"item_id": item_id, "category": category, "row": row, "image": relative,
                          "label": labels.get(item_id, f"{CATEGORY_NAMES[category]} · {item_id}"),
                          "image_sha256": image_hash, "vector_sha256": sha256(vectors[row].tobytes())}

    missing = rows.keys() - items.keys()
    if missing:
        raise ValueError(f"Missing {len(missing):,} original validation images, including "
                         f"{len(missing & conflicts):,} with a mismatched checksum. Example IDs: "
                         f"{', '.join(sorted(missing)[:5])}.")

    vector_path = destination / "vectors.npy"
    np.save(vector_path, vectors, allow_pickle=False)
    manifest = {**sample, "split": "validation", "subset": "disjoint", "vector_source": "benchmark",
                "category_order": CATEGORY_ORDER, "vectors_sha256": sha256(vector_path.read_bytes()),
                "items": [items[item_id] for item_id in rows]}
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False) + "\n", encoding="utf-8")


def install(source, features):
    destination = BRANCH_C_VALIDATION_GALLERY_DIR
    if not source.exists():
        raise FileNotFoundError(source)
    if destination.resolve() != destination:
        raise ValueError(f"Destination must be inside the demo: {destination}")
    if not destination.exists():
        selected, vectors = validation_vectors(features)
        sample = read_json(BRANCH_C_GALLERY_DIR / "manifest.json")
        if sample["dataset_revision"] != DATASET_REVISION or sample["feature_fingerprint"] != FEATURE_FINGERPRINT:
            raise ValueError("The sample gallery uses a different dataset revision or feature run.")
        with TemporaryDirectory(prefix=".branch-c-validation-", dir=destination.parent) as temp:
            staged = Path(temp) / "gallery"
            build_gallery(staged, selected, vectors, source_images(source), sample)
            counts = verify_gallery(staged)
            staged.rename(destination)
            return counts
    return verify_gallery(destination)


def verify_gallery(path):
    service = OutfitService(gallery_dir=path)
    counts = Counter(item.category for item in service.catalog.items.values())
    if (service.recommender.errors or sum(counts.values()) != VALIDATION_COUNT
            or sum(counts[category] for category in TARGET_CATEGORIES) != TARGET_COUNT):
        raise ValueError(f"Unexpected validation gallery coverage or ranking error: {service.recommender.errors}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="validation.parquet or extracted original images")
    parser.add_argument("--features", type=Path, required=True, help="Directory containing the original benchmark feature artifacts")
    args = parser.parse_args()
    try:
        counts = install(args.source, args.features)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Cannot import Polyvore Disjoint validation: {exc}\n")
    print(f"Validated {sum(counts.values()):,} gallery items and {TARGET_COUNT:,} targets in 9 categories.")


if __name__ == "__main__":
    main()
