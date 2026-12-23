"""Read the FashionIQ catalog with request-scoped, read-only connections."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3

from visfit.config import CATEGORIES, DATA_DIR

GALLERY_CATEGORIES = tuple(key for key in CATEGORIES if key != "all")
PAGE_SIZE = 24
PRODUCT_ID = re.compile(r"[A-Z0-9]{10}")

SCHEMA = """
CREATE TABLE products (
    id TEXT PRIMARY KEY NOT NULL,
    display_name TEXT NOT NULL,
    image_path TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL
);
CREATE TABLE product_categories (
    product_id TEXT NOT NULL REFERENCES products(id),
    category TEXT NOT NULL CHECK(category IN ('dress', 'shirt', 'toptee')),
    PRIMARY KEY (product_id, category)
) WITHOUT ROWID;
CREATE INDEX product_categories_by_category ON product_categories(category, product_id);
CREATE TABLE catalog_info (
    generation TEXT PRIMARY KEY NOT NULL,
    metadata_path TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Product:
    id: str
    display_name: str
    categories: tuple[str, ...]
    image_path: str
    source: str


@dataclass(frozen=True)
class CatalogPage:
    items: tuple[Product, ...] = ()
    total: int = 0
    page: int = 1
    total_pages: int = 0
    ready: bool = False


def valid_product_id(value: object) -> bool:
    return isinstance(value, str) and PRODUCT_ID.fullmatch(value) is not None


@contextmanager
def catalog_connection():
    database = DATA_DIR / "visfit.db"
    if not database.is_file():
        yield None
        return
    conn = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        # Pin one snapshot for requests that read both the count and a page.
        conn.execute("BEGIN")
        yield conn
    finally:
        conn.close()


def _products(rows) -> tuple[Product, ...]:
    return tuple(
        Product(row["id"], row["display_name"], tuple(row["categories"].split(",")),
                row["image_path"], row["source"])
        for row in rows
    )


PRODUCT_FIELDS = """
    p.id, p.display_name, p.image_path, p.source,
    (SELECT group_concat(category) FROM
        (SELECT category FROM product_categories WHERE product_id = p.id ORDER BY category)
    ) AS categories
"""


def list_products(category: str = "all", page: int = 1) -> CatalogPage:
    if category not in CATEGORIES:
        category = "all"
    with catalog_connection() as conn:
        if conn is None:
            return CatalogPage()
        if category == "all":
            total = conn.execute("SELECT count(*) FROM products").fetchone()[0]
            source, params, order = "products p", (), "p.id"
        else:
            total = conn.execute(
                "SELECT count(*) FROM product_categories WHERE category = ?", (category,)
            ).fetchone()[0]
            source = "product_categories pc JOIN products p ON p.id = pc.product_id WHERE pc.category = ?"
            params, order = (category,), "pc.product_id"
        total_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        page = min(max(page, 1), max(total_pages, 1))
        rows = conn.execute(
            f"SELECT {PRODUCT_FIELDS} FROM {source} ORDER BY {order} LIMIT ? OFFSET ?",
            (*params, PAGE_SIZE, (page - 1) * PAGE_SIZE),
        )
        return CatalogPage(_products(rows), total, page, total_pages, ready=True)


def get_product(product_id: str) -> Product | None:
    if not valid_product_id(product_id):
        return None
    with catalog_connection() as conn:
        if conn is None:
            return None
        items = _products(conn.execute(
            f"SELECT {PRODUCT_FIELDS} FROM products p WHERE p.id = ?", (product_id,)
        ))
        return items[0] if items else None


def get_products(product_ids: list[str]) -> dict[str, Product]:
    if not product_ids:
        return {}
    with catalog_connection() as conn:
        if conn is None:
            return {}
        placeholders = ", ".join("?" for _ in product_ids)
        rows = conn.execute(
            f"SELECT {PRODUCT_FIELDS} FROM products p WHERE p.id IN ({placeholders})", product_ids
        )
        return {product.id: product for product in _products(rows)}


def resolve_product_image(product: Product) -> Path | None:
    """Accept only the generated path for this ID, contained in DATA_DIR/images."""
    pattern = rf"images/[0-9a-f]{{64}}/{re.escape(product.id)}\.jpg"
    if not valid_product_id(product.id) or re.fullmatch(pattern, product.image_path) is None:
        return None
    root = DATA_DIR.resolve()
    expected = root / product.image_path
    try:
        resolved = expected.resolve(strict=True)
        if resolved == expected and resolved.is_file():
            return resolved
    except (OSError, RuntimeError):
        pass
    return None
