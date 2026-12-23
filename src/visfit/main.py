from anyio import CapacityLimiter
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from visfit.branch_b_artifacts import read_examples
from visfit.catalog import get_product, get_products, list_products, resolve_product_image
from visfit.config import BRANCH_B_INDEX_DIR, CATEGORIES, MAX_DESCRIPTION, STATIC_DIR, TEMPLATES_DIR
from visfit.outfit import outfit_page_context, router as outfit_router
from visfit.search_api import BranchSearch, router as search_router

app = FastAPI(title="VisFit", docs_url=None, redoc_url=None, openapi_url=None)
app.state.branch_a = BranchSearch("a")
app.state.branch_b = BranchSearch("b")
app.state.search_limiter = CapacityLimiter(1)
app.include_router(search_router)
app.include_router(outfit_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)
templates.env.globals["categories"] = CATEGORIES
IMAGE_EXAMPLES = {"dress": "B005X4PL1G", "shirt": "245600258X", "toptee": "B0000DZQD6"}


@app.get("/", response_class=RedirectResponse)
def home(request: Request):
    # Keep existing links to a specific search or example working.
    search_link = any(key in request.query_params for key in ("mode", "reference_id", "example"))
    destination = request.url_for("search" if search_link else "collection")
    return RedirectResponse(destination.replace(query=request.url.query))


@app.get("/search", response_class=HTMLResponse, name="search")
def search(request: Request):
    mode = request.query_params.get("mode", "a")
    reference_id = request.query_params.get("reference_id")
    if mode == "c":
        context = outfit_page_context(request, reference_id)
        return templates.TemplateResponse(request=request, name="outfit.html", context=context)
    examples = read_examples(BRANCH_B_INDEX_DIR)
    example = examples.get(request.query_params.get("example")) if mode == "b" and reference_id is None else None
    if example:
        reference_id = example["reference_id"]
    reference = get_product(reference_id) if reference_id else None
    if reference_id is not None and reference is None:
        raise HTTPException(status_code=404)
    sample_ids = [*IMAGE_EXAMPLES.values(), *(row["reference_id"] for row in examples.values())]
    sample_products = {
        product_id: product for product_id, product in get_products(sample_ids).items()
        if resolve_product_image(product)
    }
    image_examples = {
        category: (sample_products[product_id], "")
        for category, product_id in IMAGE_EXAMPLES.items()
        if product_id in sample_products
    }
    description_examples = {
        category: (sample_products[row["reference_id"]], row["description"])
        for category, row in examples.items()
        if row["reference_id"] in sample_products
    }
    return templates.TemplateResponse(request=request, name="search.html", context={
        "active_page": "search", "mode": mode if mode in ("a", "b") else "a",
        "reference": reference, "max_description": MAX_DESCRIPTION,
        "description": example["description"] if example else "",
        "image_examples": image_examples, "description_examples": description_examples,
    })


@app.get("/collection", response_class=HTMLResponse, name="collection")
def collection(request: Request):
    category = request.query_params.get("category", "all")
    if category not in CATEGORIES:
        category = "all"
    try:
        page = max(1, int(request.query_params.get("page", "1")))
    except ValueError:
        page = 1
    catalog = list_products(category=category, page=page)
    return templates.TemplateResponse(request=request, name="collection.html", context={
        "active_page": "collection", "category": category, "catalog": catalog,
    })


@app.get("/collection/{product_id}", response_class=HTMLResponse, name="product_detail")
def product_detail(request: Request, product_id: str):
    product = get_product(product_id)
    if product is None:
        raise HTTPException(status_code=404)
    return templates.TemplateResponse(request=request, name="detail.html", context={
        "active_page": "collection", "product": product,
    })


@app.api_route("/catalog-images/{product_id}", methods=["GET", "HEAD"], name="catalog_image")
def catalog_image(product_id: str):
    product = get_product(product_id)
    path = resolve_product_image(product) if product else None
    if path is None:
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/about", response_class=HTMLResponse, name="about")
async def about(request: Request):
    return templates.TemplateResponse(request=request, name="about.html", context={"active_page": "about"})


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    if exc.status_code == 404:
        return templates.TemplateResponse(request=request, name="404.html", context={"active_page": ""}, status_code=404)
    return HTMLResponse("Không thể xử lý yêu cầu này.", status_code=exc.status_code, headers=exc.headers)
