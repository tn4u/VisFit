from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from visfit.config import BRANCH_C_GALLERY_DIR, BRANCH_C_MODEL_DIR, BRANCH_C_VALIDATION_GALLERY_DIR

from .encoder import ImageEncoder
from .retrieval import METHODS, Catalog, Recommender, decode_image, sha256


@dataclass(frozen=True)
class OutfitItem:
    category: str
    image: bytes | Path | None = None
    item_id: str | None = None


class OutfitService:
    """Instantiate once per worker. Returns JSON-compatible rankings."""

    def __init__(self, model_dir: Path = BRANCH_C_MODEL_DIR, *, gallery_dir: Path | None = None):
        if gallery_dir is None:
            gallery_dir = (BRANCH_C_VALIDATION_GALLERY_DIR if BRANCH_C_VALIDATION_GALLERY_DIR.is_dir()
                           else BRANCH_C_GALLERY_DIR)
        self.model_dir = model_dir
        self.gallery_dir = gallery_dir.resolve()
        self.catalog = Catalog.load(self.gallery_dir)
        self.recommender = Recommender(self.catalog, self.model_dir / "checkpoints")

    @cached_property
    def encoder(self):
        return ImageEncoder(self.model_dir / "fashion_clip")

    def recommend(self, outfit: Sequence[OutfitItem], target_category: str | None, model: str = "all", k: int = 5,
                  *, max_pixels: int | None = None, excluded_categories: Collection[str] = ()):
        if not outfit:
            raise ValueError("Cần ít nhất một món đang có.")
        if target_category is not None and target_category not in self.catalog.categories:
            raise ValueError(f"Danh mục cần tìm không hợp lệ: {target_category}")
        if type(k) is not int or k < 1:
            raise ValueError("k phải là số nguyên dương.")
        if model != "all" and model not in METHODS:
            raise ValueError(f"Mô hình không hợp lệ: {model}")
        methods = METHODS if model == "all" else (model,)
        unavailable = {name: self.recommender.errors[name] for name in methods if name in self.recommender.errors}
        if unavailable:
            raise RuntimeError("; ".join(f"{name} — {error}" for name, error in unavailable.items()))

        gallery_ids = []
        uploaded_rows = []
        images = {}
        excluded_ids = {item_id for item_id, item in self.catalog.items.items() if item.category in excluded_categories}
        for item in outfit:
            if item.category not in self.catalog.categories:
                raise ValueError(f"Danh mục món đang có không hợp lệ: {item.category}")
            if item.item_id is not None:
                excluded_ids.add(item.item_id)
            if item.image is None:
                known = self.catalog.items.get(item.item_id)
                if known is None or known.category != item.category:
                    raise ValueError(f"ID hoặc danh mục của món trong kho không khớp: {item.item_id}")
                gallery_ids.append(item.item_id)
            else:
                raw = item.image.read_bytes() if isinstance(item.image, Path) else item.image
                if not isinstance(raw, bytes):
                    raise TypeError("image phải là bytes hoặc pathlib.Path.")
                digest = sha256(raw)
                if digest not in images:
                    images[digest] = decode_image(raw, max_pixels=max_pixels)
                uploaded_rows.append((item.category, digest))

        uploads = []
        if images:
            vectors = dict(zip(images, self.encoder.encode(list(images.values()))))
            uploads = [(vectors[digest], category, digest) for category, digest in uploaded_rows]
        results = self.recommender.rank(methods, gallery_ids, uploads, target_category, k,
                                        excluded_ids=excluded_ids)
        return {
            name: [
                {
                    "rank": rank,
                    "item_id": match.item.item_id,
                    "category": match.item.category,
                    "label": match.item.label,
                    "image": match.item.image.relative_to(self.gallery_dir).as_posix(),
                    "score": match.score,
                }
                for rank, match in enumerate(matches, 1)
            ]
            for name, matches in results.items()
        }
