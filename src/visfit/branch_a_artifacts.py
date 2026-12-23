"""Integrity and catalog checks for the Branch A gallery and local model."""
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
import re
import sqlite3

from visfit.catalog import GALLERY_CATEGORIES, valid_product_id

COUNT = 15_415
DIMENSION = 512
MODEL_ID = "patrickjohncyh/fashion-clip"
REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"
MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
INDEX_FILES = ("gallery_embeds.npy", "image_ids.json", "gallery.faiss")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_hashes(directory: Path, names: tuple, hashes: dict):
    for name in names:
        if sha256(directory / name) != hashes.get(name):
            raise ValueError(f"Sai SHA-256: {name}")


def read_catalog(data_dir: Path, *, check_splits: bool = False):
    database = (data_dir / "visfit.db").resolve(strict=True)
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        generation, metadata = conn.execute(
            "SELECT generation, metadata_path FROM catalog_info"
        ).fetchone()
        rows = conn.execute("SELECT id, image_path FROM products ORDER BY id").fetchall()
    ids = {product_id for product_id, _ in rows}
    if len(ids) != COUNT or not all(valid_product_id(product_id) for product_id in ids):
        raise ValueError(f"Catalog phải có đúng {COUNT} ID hợp lệ")
    if not re.fullmatch(r"[a-f0-9]{64}", generation) or metadata != f"metadata/{generation}":
        raise ValueError("Phiên bản catalog hoặc đường dẫn metadata không hợp lệ")
    for product_id, path in rows:
        if path != f"images/{generation}/{product_id}.jpg":
            raise ValueError(f"Đường dẫn ảnh không khớp ID {product_id}: {path}")
    if check_splits:
        split_union = set()
        for category in GALLERY_CATEGORIES:
            path = data_dir / metadata / f"split.{category}.val.json"
            split_union.update(json.loads(path.read_bytes()))
        if ids != split_union:
            raise ValueError("ID catalog không khớp union ba gallery official-val")
    return generation, dict(rows)


def load_gallery(index_dir: Path, model_dir: Path, data_dir: Path, *, deep: bool = False):
    metadata = json.loads((index_dir / "metadata.json").read_bytes())
    if (metadata["schema_version"], metadata["model_id"], metadata["revision"],
        metadata["count"], metadata["dimension"], metadata["index_type"]) != (
        1, MODEL_ID, REVISION, COUNT, DIMENSION, "IndexFlatIP"
    ):
        raise ValueError("Metadata Branch A không tương thích")
    if not re.fullmatch(r"[a-f0-9]{64}", metadata["checkpoint_sha256"]):
        raise ValueError("Thiếu SHA-256 checkpoint nguồn")
    verify_hashes(model_dir, MODEL_FILES, metadata["model_sha256"])
    ids, index = load_index(index_dir, data_dir, metadata, deep=deep)
    return metadata, ids, index


def load_index(index_dir: Path, data_dir: Path, metadata: dict, *, deep: bool = False):
    import faiss
    import numpy as np

    verify_hashes(index_dir, INDEX_FILES, metadata["index_sha256"])
    ids = json.loads((index_dir / "image_ids.json").read_bytes())
    if not isinstance(ids, list) or len(ids) != COUNT or not all(map(valid_product_id, ids)):
        raise ValueError("ID mapping không hợp lệ")
    generation, rows = read_catalog(data_dir, check_splits=deep)
    if len(set(ids)) != COUNT or rows.keys() != set(ids) or metadata["catalog_generation"] != generation:
        raise ValueError("ID mapping hoặc phiên bản ảnh không khớp catalog")
    index = faiss.read_index(str(index_dir / "gallery.faiss"))
    if (not isinstance(index, faiss.IndexFlatIP) or index.d != DIMENSION
            or index.ntotal != COUNT or index.metric_type != faiss.METRIC_INNER_PRODUCT):
        raise ValueError("Index FAISS không hợp lệ")
    if deep:
        vectors = np.load(index_dir / "gallery_embeds.npy", allow_pickle=False)
        if (vectors.shape != (COUNT, DIMENSION) or vectors.dtype != np.float32
                or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0)
                or not np.array_equal(index.reconstruct_n(0, COUNT), vectors)):
            raise ValueError("Embedding hoặc thứ tự vector FAISS không hợp lệ")
    return tuple(ids), index


def ranked_matches(index, ids: tuple[str, ...], query, top_k: int, exclude_id: str | None):
    count = min(index.ntotal, top_k + (exclude_id is not None))
    if not count:
        return []
    scores, neighbors = index.search(query, count)
    return [(ids[row], float(score)) for row, score in zip(neighbors[0], scores[0])
            if row >= 0 and ids[row] != exclude_id][:top_k]
