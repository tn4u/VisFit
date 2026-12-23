"""Shared search endpoint for both branches and bounded image uploads."""
from io import BytesIO
import logging
import os
from time import perf_counter

from anyio import to_thread
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from visfit import catalog
from visfit.branch_a_artifacts import load_gallery, ranked_matches
from visfit.config import (
    BRANCH_A_INDEX_DIR, BRANCH_A_MODEL_DIR, BRANCH_B_INDEX_DIR, BRANCH_B_MODEL_DIR,
    MAX_DESCRIPTION,
)

MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
log = logging.getLogger(__name__)
router = APIRouter()


class SearchError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class BranchSearch:
    """Process-owned resources. The caller serializes access with a capacity limiter."""

    def __init__(self, mode):
        self.mode = mode
        self.label = f"Branch {mode.upper()}"
        self._resources = None
        self._load_failed = False

    @property
    def not_ready(self):
        return (
            f"{self.label} chưa sẵn sàng. Xem README để cài model/index bằng "
            f"scripts/install_branch_{self.mode}.py, sau đó khởi động lại demo."
        )

    def _load(self):
        import torch

        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = os.getenv("VISFIT_DEVICE", "auto")
        if self.mode == "a":
            from visfit.branch_a_model import BranchAEncoder

            _, ids, index = load_gallery(BRANCH_A_INDEX_DIR, BRANCH_A_MODEL_DIR, catalog.DATA_DIR)
            encoder = BranchAEncoder(BRANCH_A_MODEL_DIR, device)
        else:
            from visfit.branch_b_artifacts import load_gallery as load_branch_b
            from visfit.branch_b_model import BranchBEncoder

            _, ids, index = load_branch_b(BRANCH_B_INDEX_DIR, BRANCH_B_MODEL_DIR, catalog.DATA_DIR)
            encoder = BranchBEncoder(BRANCH_B_MODEL_DIR, device)
        log.info("%s loaded on %s with %d images", self.label, encoder.device, index.ntotal)
        return encoder, ids, index

    def rank(self, image, top_k: int, reference_id: str | None, description: str | None):
        if self._load_failed:
            raise SearchError(503, self.not_ready)
        if self._resources is None:
            try:
                self._resources = self._load()
            except Exception as exc:
                self._load_failed = True
                log.exception("Could not initialize %s", self.label)
                raise SearchError(503, self.not_ready) from exc

        encoder, ids, index = self._resources
        try:
            if self.mode == "a":
                vector = encoder.encode([image])
            else:
                vector = encoder.encode([image], [description])
            return ranked_matches(index, ids, vector, top_k, reference_id)
        except (RuntimeError, ValueError) as exc:
            log.exception("%s inference failed", self.label)
            raise SearchError(503, f"{self.label} không chạy được. Kiểm tra model và tài nguyên máy chủ.") from exc


def find_similar(engine: BranchSearch, image_bytes: bytearray, reference_id: str | None,
                 top_k: int, description: str | None):
    if reference_id is not None:
        reference = catalog.get_product(reference_id)
        if reference is None:
            raise SearchError(404, "Không tìm thấy ảnh tham chiếu trong bộ sưu tập.")
        source = catalog.resolve_product_image(reference)
        if source is None:
            raise SearchError(404, "Không tìm thấy tệp ảnh tham chiếu trong bộ sưu tập.")
    else:
        source = BytesIO(image_bytes)

    try:
        from PIL import Image
    except ImportError as exc:
        raise SearchError(503, engine.not_ready) from exc
    try:
        with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > MAX_PIXELS:
                raise SearchError(413, "Ảnh không được vượt quá 20 megapixel.")
            rgb = image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise SearchError(413, "Ảnh không được vượt quá 20 megapixel.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise SearchError(422, "Không thể đọc ảnh. Hãy chọn ảnh JPG, PNG hoặc WEBP hợp lệ.") from exc
    finally:
        if isinstance(source, BytesIO):
            source.close()

    with rgb:
        matches = engine.rank(rgb, top_k, reference_id, description)
    products = catalog.get_products([product_id for product_id, _ in matches])
    if len(products) != len(matches):
        raise SearchError(503, f"Catalog đã thay đổi. Kiểm tra index {engine.label} rồi khởi động lại demo.")
    return [(products[product_id], score) for product_id, score in matches]


async def read_upload(request: Request):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD:
            raise SearchError(413, "Ảnh không được vượt quá 10 MB.")
        data.extend(chunk)
    return data


@router.post("/api/search", name="search_api")
async def search_api(request: Request):
    mode = request.query_params.get("mode")
    top_k = request.query_params.get("top_k")
    reference_id = request.query_params.get("reference_id")
    description = None
    try:
        if mode not in ("a", "b") or top_k not in ("5", "10", "20"):
            raise SearchError(422, "Chọn chế độ A/B và số kết quả 5, 10 hoặc 20.")
        if mode == "b":
            description = request.query_params.get("description", "").strip()
            if not description or len(description) > MAX_DESCRIPTION:
                raise SearchError(422, f"Nhập mô tả thay đổi từ 1 đến {MAX_DESCRIPTION} ký tự cho Branch B.")
        if reference_id is not None and not catalog.valid_product_id(reference_id):
            raise SearchError(422, "ID ảnh tham chiếu không hợp lệ.")
        data = await read_upload(request)
        if bool(data) == (reference_id is not None):
            raise SearchError(422, "Chọn một ảnh tải lên hoặc một ảnh từ bộ sưu tập.")
        state = request.app.state
        engine = state.branch_a if mode == "a" else state.branch_b
        start = perf_counter()
        matches = await to_thread.run_sync(
            find_similar, engine, data, reference_id, int(top_k), description, limiter=state.search_limiter
        )
    except SearchError as exc:
        return JSONResponse({"error": str(exc)}, status_code=exc.status)
    return {"elapsed_ms": round((perf_counter() - start) * 1000, 2), "results": [
        {"id": product.id, "display_name": product.display_name, "categories": product.categories,
         "image_url": str(request.url_for("catalog_image", product_id=product.id)),
         "detail_url": str(request.url_for("product_detail", product_id=product.id)),
         "score": score}
        for product, score in matches
    ]}
