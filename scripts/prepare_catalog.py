"""Import the FashionIQ official-val gallery into the local VisFit catalog."""
import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from visfit.catalog import GALLERY_CATEGORIES, SCHEMA, valid_product_id
from visfit.config import CATEGORIES, DATA_DIR

GALLERY_SIZE = 15_415
ZIP_PREFIX = "resized_images/resized_images/"
MAX_IMAGE_BYTES = 16 * 1024 * 1024


def read_splits(splits_dir: Path):
    splits = {}
    memberships = defaultdict(list)
    for category in GALLERY_CATEGORIES:
        filename = f"split.{category}.val.json"
        raw = (splits_dir / filename).read_bytes()
        ids = json.loads(raw)
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{filename}: cần một danh sách ID có dữ liệu")
        seen = set()
        for product_id in ids:
            if not valid_product_id(product_id):
                raise ValueError(f"{filename}: ID không hợp lệ {product_id!r}")
            if product_id in seen:
                raise ValueError(f"{filename}: ID trùng {product_id}")
            seen.add(product_id)
            memberships[product_id].append(category)
        splits[filename] = raw
    return splits, memberships


def extract_gallery(archive: ZipFile, ids: list[str], destination: Path, digest):
    expected = {f"{ZIP_PREFIX}{product_id}.jpg": product_id for product_id in ids}
    entries = {}
    for entry in archive.infolist():
        if entry.orig_filename not in expected:
            continue
        product_id = expected[entry.orig_filename]
        if product_id in entries:
            raise ValueError(f"ZIP có nhiều mục cho ảnh {product_id}: {entry.orig_filename}")
        file_type = stat.S_IFMT(entry.external_attr >> 16)
        if entry.is_dir() or file_type not in (0, stat.S_IFREG):
            raise ValueError(f"Mục ZIP không phải file ảnh thông thường: {entry.orig_filename}")
        entries[product_id] = entry
    missing = sorted(set(ids) - entries.keys())
    if missing:
        examples = ", ".join(missing[:30])
        suffix = f" và {len(missing) - 30} ID khác" if len(missing) > 30 else ""
        raise ValueError(f"ZIP thiếu {len(missing)} ảnh gallery: {examples}{suffix}")

    for product_id in ids:
        entry = entries[product_id]
        if not 0 < entry.file_size <= MAX_IMAGE_BYTES:
            raise ValueError(f"Ảnh {product_id} có dung lượng không hợp lệ: {entry.file_size} byte")
        try:
            data = archive.read(entry)
            with Image.open(BytesIO(data)) as image:
                if image.format != "JPEG":
                    raise ValueError(f"cần JPEG, nhận được {image.format}")
                image.load()
        except (OSError, ValueError, SyntaxError, RuntimeError, BadZipFile, Image.DecompressionBombError) as exc:
            raise ValueError(f"Ảnh hỏng {product_id} ({entry.filename}): {exc}") from exc
        # The output filename comes from the validated split ID, never from ZIP extraction.
        (destination / f"{product_id}.jpg").write_bytes(data)
        digest.update(product_id.encode("ascii"))
        digest.update(sha256(data).digest())


def build_database(path: Path, generation: str, ids: list[str], memberships: dict):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        with conn:
            conn.executemany(
                "INSERT INTO products VALUES (?, ?, ?, ?)",
                (
                    (product_id,
                     f"{' / '.join(CATEGORIES[c] for c in memberships[product_id])} · {product_id}",
                     f"images/{generation}/{product_id}.jpg",
                     "FashionIQ")
                    for product_id in ids
                ),
            )
            conn.executemany(
                "INSERT INTO product_categories VALUES (?, ?)",
                ((product_id, category) for product_id in ids for category in memberships[product_id]),
            )
            conn.execute("INSERT INTO catalog_info VALUES (?, ?)", (generation, f"metadata/{generation}"))


def publish_files(staged: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.parent.resolve() != destination.parent:
        raise ValueError(f"Thư mục đích đi qua liên kết: {destination.parent}")
    try:
        staged.rename(destination)
        return
    except OSError:
        if destination.resolve() != destination or not destination.is_dir():
            raise

    # Re-import of the same generation can also repair a missing or changed file.
    for source in staged.iterdir():
        target = destination / source.name
        if target.resolve() == target and target.is_file() and target.read_bytes() == source.read_bytes():
            continue
        os.replace(source, target)


def prepare_catalog(source_zip: Path, splits_dir: Path, data_dir: Path = DATA_DIR,
                    *, expected_total: int = GALLERY_SIZE):
    splits, memberships = read_splits(splits_dir)
    ids = sorted(memberships)
    if len(ids) != expected_total:
        raise ValueError(f"Union có {len(ids):,} ID, yêu cầu {expected_total:,} ID")

    data_dir = data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".catalog-import-", dir=data_dir) as staging_dir:
        stage = Path(staging_dir)
        images = stage / "images"
        metadata = stage / "metadata"
        images.mkdir()
        metadata.mkdir()
        digest = sha256()
        for filename, raw in splits.items():
            digest.update(filename.encode("ascii"))
            digest.update(sha256(raw).digest())
            (metadata / filename).write_bytes(raw)

        with ZipFile(source_zip) as archive:
            extract_gallery(archive, ids, images, digest)
        generation = digest.hexdigest()
        build_database(stage / "visfit.db", generation, ids, memberships)

        publish_files(images, data_dir / "images" / generation)
        publish_files(metadata, data_dir / "metadata" / generation)
        # Switch the active database only after its complete image and metadata generation exists.
        os.replace(stage / "visfit.db", data_dir / "visfit.db")

    return len(ids), sum(map(len, memberships.values())), generation


def main():
    # Redirected Windows streams can otherwise default to a legacy code page.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--splits-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        count, links, generation = prepare_catalog(args.source_zip, args.splits_dir)
    except (ValueError, OSError, BadZipFile, sqlite3.Error) as exc:
        parser.exit(1, f"Import thất bại: {exc}\n")
    print(f"Đã nhập {count:,} sản phẩm, {links:,} quan hệ category.")
    print(f"Database: {DATA_DIR / 'visfit.db'}")
    print(f"Phiên bản dữ liệu: {generation}")


if __name__ == "__main__":
    main()
