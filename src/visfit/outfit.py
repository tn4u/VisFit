"""Branch C web adapter for outfit completion on the Polyvore gallery."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
from threading import Lock

from anyio import to_thread
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from visfit.catalog import get_product, resolve_product_image
from visfit.search_api import MAX_PIXELS, MAX_UPLOAD, SearchError

router = APIRouter()
log = logging.getLogger(__name__)
load_lock = Lock()
MAX_ITEMS = 4
MAX_OUTFIT_BODY = MAX_ITEMS * MAX_UPLOAD + 64 * 1024
DEFAULT_MODEL = "category_subspace"
MODELS = {
    DEFAULT_MODEL: "Category Subspace",
    "csanet_fashion_clip": "CSA-Net + Fashion-CLIP",
    "fashion_clip_cosine": "Fashion-CLIP cosine",
}
CATEGORY_NAMES = {
    "accessories": "Phụ kiện", "all-body": "Váy và đồ liền thân",
    "bags": "Túi", "bottoms": "Quần và chân váy", "hats": "Mũ",
    "jewellery": "Trang sức", "outerwear": "Áo khoác", "scarves": "Khăn",
    "shoes": "Giày", "sunglasses": "Kính mát", "tops": "Áo",
}
FASHIONIQ_CATEGORIES = {"dress": "all-body", "shirt": "tops", "toptee": "tops"}
OVERLAPPING_CATEGORIES = frozenset(FASHIONIQ_CATEGORIES.values())
TARGET_CATEGORIES = {key: name for key, name in CATEGORY_NAMES.items() if key not in OVERLAPPING_CATEGORIES}
NOT_READY = "Branch C chưa sẵn sàng. Kiểm tra gói Polyvore và model Branch C trong README."


@dataclass(frozen=True)
class OutfitInput:
    polyvore_id: str | None = None
    fashioniq_id: str | None = None
    category: str | None = None
    image: bytes | None = None


@lru_cache(maxsize=1)
def load_outfit_service():
    from visfit.branch_c import OutfitService

    return OutfitService()


def outfit_service():
    # Prevent concurrent first requests from constructing duplicate resources.
    with load_lock:
        try:
            return load_outfit_service()
        except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            log.exception("Could not load Branch C gallery")
            raise SearchError(503, NOT_READY) from exc


def fashioniq_source(product_id: str):
    product = get_product(product_id)
    image_path = resolve_product_image(product) if product else None
    if image_path is None:
        raise SearchError(404, "Không tìm thấy ảnh trong bộ sưu tập FashionIQ.")
    categories = tuple(dict.fromkeys(FASHIONIQ_CATEGORIES[category] for category in product.categories))
    return product, image_path, categories


def outfit_page_context(request: Request, reference_id: str | None = None):
    context = {
        "active_page": "search", "mode": "c", "category_names": CATEGORY_NAMES,
        "target_categories": TARGET_CATEGORIES,
        "outfit_models": MODELS, "default_model": DEFAULT_MODEL, "max_items": MAX_ITEMS,
        "fashioniq_reference": None,
    }
    if reference_id is not None:
        try:
            product, _, categories = fashioniq_source(reference_id)
        except SearchError as exc:
            raise HTTPException(status_code=exc.status) from exc
        context["reference"] = product
        context["fashioniq_reference"] = {
            "id": product.id, "label": product.display_name, "categories": categories,
            "image_url": str(request.url_for("catalog_image", product_id=product.id)),
        }
    try:
        catalog = outfit_service().catalog
    except SearchError as exc:
        return {**context, "outfit_error": str(exc)}
    items = {
        key: {
            "label": item.label, "category": item.category,
            "image_url": str(request.url_for("outfit_image", item_id=key)),
        }
        for key, item in catalog.items.items()
    }
    example_ids = catalog.example if catalog.example_target in TARGET_CATEGORIES else ()
    return {**context, "outfit_items": items, "example_ids": example_ids,
            "example_target": catalog.example_target,
            "category_counts": Counter(item.category for item in catalog.items.values()
                                       if item.category in TARGET_CATEGORIES)}


@router.api_route("/outfit-images/{item_id}", methods=["GET", "HEAD"], name="outfit_image")
def outfit_image(item_id: str):
    try:
        item = outfit_service().catalog.items.get(item_id)
    except SearchError as exc:
        raise HTTPException(status_code=exc.status) from exc
    if item is None or not item.image.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(item.image, headers={"Cache-Control": "public, max-age=3600"})


class OutfitBodyTooLarge(MultiPartException):
    pass


async def limited_outfit_stream(request: Request):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_OUTFIT_BODY:
            raise OutfitBodyTooLarge("Tổng dung lượng ảnh vượt giới hạn.")
        yield chunk


async def outfit_inputs(request: Request):
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
        raise SearchError(422, "Chọn món từ kho mẫu hoặc tải ảnh lên.")
    parser = MultiPartParser(request.headers, limited_outfit_stream(request),
                             max_files=MAX_ITEMS, max_fields=1, max_part_size=4096)
    parser.spool_max_size = MAX_OUTFIT_BODY
    try:
        form = await parser.parse()
    except OutfitBodyTooLarge as exc:
        raise SearchError(413, exc.message) from exc
    except (MultiPartException, MultipartParseError) as exc:
        raise SearchError(422, "Không thể đọc dữ liệu các món đồ.") from exc
    try:
        try:
            payload = json.loads(form.get("outfit", ""))
        except (ValueError, TypeError) as exc:
            raise SearchError(422, "Không thể đọc danh sách các món đồ.") from exc
        rows = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ITEMS:
            raise SearchError(422, f"Chọn từ 1 đến {MAX_ITEMS} món đồ.")
        target = payload.get("target")
        model = payload.get("model", DEFAULT_MODEL)
        top_k = payload.get("top_k", 5)
        if (not isinstance(target, str) or (target != "all" and target not in TARGET_CATEGORIES)
                or not isinstance(model, str) or model not in MODELS or top_k not in (5, 10, 20)):
            raise SearchError(422, "Chọn danh mục, phương pháp và số kết quả hợp lệ.")

        items = []
        seen_catalog_keys = set()
        expected_fields = {"outfit"}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise SearchError(422, "Thông tin món đồ không hợp lệ.")
            fields = set(row)
            category = row.get("category")
            category_valid = isinstance(category, str) and category in CATEGORY_NAMES
            if fields == {"item_id"} and isinstance(row["item_id"], str):
                catalog_key = ("polyvore", row["item_id"])
                item = OutfitInput(polyvore_id=row["item_id"])
            elif fields == {"fashioniq_id", "category"} and isinstance(row["fashioniq_id"], str) and category_valid:
                catalog_key = ("fashioniq", row["fashioniq_id"])
                item = OutfitInput(fashioniq_id=row["fashioniq_id"], category=category)
            else:
                catalog_key = None
                field_name = f"image-{index}"
                upload = form.get(field_name)
                if fields != {"category"} or not category_valid or not isinstance(upload, UploadFile):
                    raise SearchError(422, "Chọn ảnh và danh mục cho từng món tải lên.")
                raw = await upload.read(MAX_UPLOAD + 1)
                if len(raw) > MAX_UPLOAD:
                    raise SearchError(413, "Ảnh không được vượt quá 10 MB.")
                item = OutfitInput(category=category, image=raw)
                expected_fields.add(field_name)
            if catalog_key is not None:
                if catalog_key in seen_catalog_keys:
                    raise SearchError(422, "Mỗi món trong kho chỉ cần chọn một lần.")
                seen_catalog_keys.add(catalog_key)
            items.append(item)
        if len(form.multi_items()) != len(expected_fields) or set(form) != expected_fields:
            raise SearchError(422, "Danh sách món và ảnh tải lên không khớp.")
        return items, target, model, int(top_k)
    finally:
        await form.close()


def rank_outfit(items, target, model, top_k):
    service = outfit_service()
    from visfit.branch_c import OutfitItem
    from visfit.branch_c.retrieval import ImageTooLarge, InvalidImage

    outfit = []
    for source in items:
        if source.polyvore_id is not None:
            item = service.catalog.items.get(source.polyvore_id)
            if item is None:
                raise SearchError(404, "Không tìm thấy món đã chọn trong kho Polyvore.")
            outfit.append(OutfitItem(item.category, item_id=source.polyvore_id))
        elif source.fashioniq_id is not None:
            _, image_path, categories = fashioniq_source(source.fashioniq_id)
            if source.category not in categories:
                raise SearchError(422, "Danh mục không phù hợp với ảnh FashionIQ đã chọn.")
            outfit.append(OutfitItem(source.category, image=image_path))
        else:
            outfit.append(OutfitItem(source.category, image=source.image))
    try:
        category = None if target == "all" else target
        return service.recommend(outfit, category, model=model, k=top_k, max_pixels=MAX_PIXELS,
                                 excluded_categories=OVERLAPPING_CATEGORIES)[model]
    except ImageTooLarge as exc:
        raise SearchError(413, "Ảnh không được vượt quá 20 megapixel.") from exc
    except InvalidImage as exc:
        raise SearchError(422, "Không đọc được ảnh JPG, PNG hoặc WEBP đã tải.") from exc
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        log.exception("Branch C inference failed")
        raise SearchError(503, NOT_READY) from exc


@router.post("/api/outfit", name="outfit_api")
async def outfit_api(request: Request):
    try:
        items, target, model, top_k = await outfit_inputs(request)
        results = await to_thread.run_sync(rank_outfit, items, target, model, top_k,
                                           limiter=request.app.state.search_limiter)
    except SearchError as exc:
        return JSONResponse({"error": str(exc)}, status_code=exc.status)
    for row in results:
        row["image_url"] = str(request.url_for("outfit_image", item_id=row["item_id"]))
        del row["image"]
    return {"model": model, "results": results}
