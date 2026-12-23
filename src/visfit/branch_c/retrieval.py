"""Load verified Task C assets and rank the same candidate pool for each scorer."""

import hashlib
import io
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .encoder import MODEL, REVISION, WEIGHTS_SHA256
from .models import CSANet, CategorySubspaces


COSINE = "fashion_clip_cosine"
CATEGORY = "category_subspace"
CSA = "csanet_fashion_clip"
METHODS = (COSINE, CATEGORY, CSA)
CATEGORY_ORDER = (
    "accessories", "all-body", "bags", "bottoms", "hats", "jewellery",
    "outerwear", "scarves", "shoes", "sunglasses", "tops",
)
FEATURE_FINGERPRINT = "ae29a781341da58d7ef5371edbd251479585e45face69f5f4f43a068889f655a"
MODEL_SHA256 = {
    CATEGORY: "50e085c83cb538acf4778b06e558c44562f5438abc6fba33d3a7b87bbd54a8c4",
    CSA: "c682faf5a4b2f684cae9fe14f1d4e5e364dcddd0de4cf8fb69c9e6d119d4741a",
}


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class InvalidImage(ValueError):
    pass


class ImageTooLarge(ValueError):
    pass


def decode_image(raw: bytes, *, max_pixels: int | None = None):
    try:
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as image:
            if max_pixels is not None and image.width * image.height > max_pixels:
                raise ImageTooLarge("Ảnh vượt giới hạn số pixel.")
            return image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge("Ảnh vượt giới hạn số pixel.") from exc
    except (OSError, SyntaxError) as exc:
        raise InvalidImage("Không đọc được tệp ảnh.") from exc


@dataclass(frozen=True)
class Item:
    item_id: str
    label: str
    category: str
    image: Path
    image_sha256: str


@dataclass
class Catalog:
    items: dict[str, Item]
    indices: dict[str, int]
    bank: torch.Tensor
    category_ids: torch.Tensor
    categories: tuple[str, ...]
    example: tuple[str, ...]
    example_target: str | None

    @classmethod
    def load(cls, root: Path):
        manifest = read_json(root / "manifest.json")
        expected = {"model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256}
        if manifest["schema"] != 1 or manifest["encoder"] != expected:
            raise ValueError("Kho demo không dùng đúng hợp đồng Fashion-CLIP.")
        categories = tuple(manifest["category_order"])
        if categories != CATEGORY_ORDER:
            raise ValueError("Sai danh sách hoặc thứ tự danh mục.")
        if manifest.get("vector_source") == "benchmark":
            if manifest.get("feature_fingerprint") != FEATURE_FINGERPRINT:
                raise ValueError("Fingerprint kho mẫu khác lượt benchmark.")
        elif manifest.get("vector_source") != "encoded_with_pinned_encoder":
            raise ValueError("Manifest thiếu nguồn vector.")
        raw_vectors = (root / "vectors.npy").read_bytes()
        if sha256(raw_vectors) != manifest["vectors_sha256"]:
            raise ValueError("SHA-256 của vectors.npy không khớp.")
        vectors = np.load(io.BytesIO(raw_vectors), allow_pickle=False)
        if vectors.shape != (len(manifest["items"]), 512) or vectors.dtype != np.float32:
            raise ValueError("Kho vector sai shape hoặc dtype.")
        if not np.isfinite(vectors).all() or not np.allclose(
            np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0
        ):
            raise ValueError("Kho vector có giá trị lỗi hoặc chưa chuẩn hóa L2.")
        items = {}
        category_ids = []
        for row, record in enumerate(manifest["items"]):
            item_id, category = record["item_id"], record["category"]
            if not isinstance(item_id, str) or not item_id.strip() or item_id in items:
                raise ValueError(f"ID sản phẩm không hợp lệ hoặc bị trùng: {item_id}")
            if record["row"] != row or category not in categories:
                raise ValueError(f"Sai ánh xạ dòng hoặc danh mục: {item_id}")
            if sha256(vectors[row].tobytes()) != record["vector_sha256"]:
                raise ValueError(f"Vector không khớp ID: {item_id}")
            relative_image = Path(record["image"])
            image = (root / relative_image).resolve()
            if relative_image.is_absolute() or not image.is_relative_to(root.resolve()):
                raise ValueError(f"Đường dẫn ảnh nằm ngoài kho: {item_id}")
            image_raw = image.read_bytes()
            if sha256(image_raw) != record["image_sha256"]:
                raise ValueError(f"SHA-256 của ảnh không khớp ID: {item_id}")
            decode_image(image_raw)
            items[item_id] = Item(item_id, record["label"], category, image, record["image_sha256"])
            category_ids.append(categories.index(category))
        example_config = manifest.get("example")
        example = tuple(example_config["context_ids"]) if example_config else ()
        target = example_config["target_category"] if example_config else None
        if example_config and (not example or any(i not in items for i in example) or target not in categories):
            raise ValueError("Ví dụ mở sẵn sai ID hoặc danh mục.")
        return cls(items, {i: row for row, i in enumerate(items)}, torch.from_numpy(vectors),
                   torch.tensor(category_ids, dtype=torch.long), categories, example, target)

    def candidates(self, category: str | None, excluded: set[str]) -> list[str]:
        return [i for i, item in self.items.items() if i not in excluded and (category is None or item.category == category)]


@dataclass(frozen=True)
class Match:
    item: Item
    score: float


def load_checkpoint(root: Path, method: str, catalog: Catalog):
    dirname, epoch, fingerprint_key, model_class = {
        CATEGORY: ("category_subspace", 8, "fingerprint", CategorySubspaces),
        CSA: ("csanet", 10, "run_sha256", CSANet),
    }[method]
    folder = root / dirname
    checkpoint = folder / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint {dirname}/best.pt.")
    lock = read_json(folder / "selection_lock.json")
    summary = read_json(folder / "summary.json")
    config = read_json(folder / "config.json")
    raw = checkpoint.read_bytes()
    if (lock["scope"] != "full" or lock["selected_epoch"] != epoch
            or lock != summary["decision"] or not sha256(raw) == lock["best_sha256"] == MODEL_SHA256[method]):
        raise ValueError(f"Checkpoint {dirname} sai SHA-256, scope hoặc epoch khóa.")
    category_key = "categories" if method == CATEGORY else "category_order"
    if config["feature_fingerprint"] != FEATURE_FINGERPRINT or tuple(config[category_key]) != catalog.categories:
        raise ValueError(f"Fingerprint hoặc thứ tự danh mục không khớp cấu hình của {dirname}.")
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (data["epoch"] != epoch or data[fingerprint_key] != lock[fingerprint_key]
            or tuple(data["categories"]) != catalog.categories):
        raise ValueError(f"Checkpoint {dirname} sai epoch, fingerprint hoặc thứ tự danh mục.")
    model = model_class(len(catalog.categories))
    model.load_state_dict(data["model"], strict=True)
    return model.eval().requires_grad_(False)


@torch.inference_mode()
def outfit_scores(model, context, candidates, context_categories, candidate_categories, encoded=None):
    if model is None:
        return (context[:, None, :] * candidates[None, :, :]).sum(-1).mean(0)
    left = model.spaces(context)[:, None]
    right = model.spaces(candidates) if encoded is None else encoded
    pairs = model.pair(left, right[None], context_categories[:, None], candidate_categories[None])
    return pairs.mean(0)


class Recommender:
    def __init__(self, catalog: Catalog, checkpoints: Path):
        self.catalog = catalog
        self.models = {COSINE: None}
        self.gallery_spaces = {}
        self.errors = {}
        for method in (CATEGORY, CSA):
            try:
                model = load_checkpoint(checkpoints, method, catalog)
                with torch.inference_mode():
                    self.gallery_spaces[method] = model.spaces(catalog.bank)
                self.models[method] = model
            except (OSError, ValueError, RuntimeError, KeyError, pickle.UnpicklingError, EOFError) as exc:
                self.errors[method] = str(exc)

    def rank(self, methods, ids, uploads, target, top_k, *, excluded_ids=()):
        catalog = self.catalog
        rows = [catalog.indices[i] for i in ids]
        excluded = set(ids).union(excluded_ids)
        upload_hashes = {digest for _, _, digest in uploads}
        excluded.update(i for i, item in catalog.items.items() if item.image_sha256 in upload_hashes)
        candidate_ids = catalog.candidates(target, excluded)
        if not candidate_ids:
            return {method: [] for method in methods}
        if not rows and not uploads:
            raise ValueError("Hãy chọn hoặc tải ảnh cho ít nhất một món.")
        context = catalog.bank[rows]
        category_ids = catalog.category_ids[rows]
        if uploads:
            context = torch.cat((context, torch.stack([vector for vector, _, _ in uploads])))
            category_ids = torch.cat((category_ids, torch.tensor(
                [catalog.categories.index(category) for _, category, _ in uploads], dtype=torch.long
            )))
        candidates = [catalog.indices[i] for i in candidate_ids]
        results = {}
        for method in methods:
            model = self.models[method]
            encoded = None if model is None else self.gallery_spaces[method][candidates]
            scores = outfit_scores(model, context, catalog.bank[candidates], category_ids,
                                   catalog.category_ids[candidates], encoded)
            if not torch.isfinite(scores).all():
                raise ValueError(f"Điểm {method} chứa NaN/Inf.")
            order = sorted(zip(candidate_ids, scores.tolist()),
                           key=lambda pair: (pair[1] if method == CSA else -pair[1], pair[0]))
            results[method] = [Match(catalog.items[i], score) for i, score in order[:top_k]]
        return results
