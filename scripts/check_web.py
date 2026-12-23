"""Catalog and web checks using a disposable FashionIQ-shaped fixture."""
from collections import Counter
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
from fastapi.testclient import TestClient
from PIL import Image
from visfit.catalog import PAGE_SIZE, get_product, list_products
from visfit.config import PROJECT_ROOT, STATIC_DIR, TEMPLATES_DIR
from visfit.main import app
from visfit.outfit import OutfitInput
from visfit.search_api import BranchSearch, SearchError
from scripts.prepare_catalog import ZIP_PREFIX, prepare_catalog

IDS = [f"TEST{number:06}" for number in range(PAGE_SIZE + 3)]
SPLITS = {"dress": IDS[:-2], "shirt": [IDS[0], IDS[-2]], "toptee": [IDS[0], IDS[-1]]}
JPEG = BytesIO()
Image.new("RGB", (12, 16), "#6254cb").save(JPEG, format="JPEG")
JPEG_BYTES = JPEG.getvalue()


class CatalogTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.data = root / "data"
        self.splits = root / "source"
        self.splits.mkdir()
        for category, ids in SPLITS.items():
            (self.splits / f"split.{category}.val.json").write_text(json.dumps(ids), encoding="utf-8")
        self.zip = root / "gallery.zip"
        self.write_zip()
        path_patch = patch("visfit.catalog.DATA_DIR", self.data)
        path_patch.start()
        self.addCleanup(path_patch.stop)
        examples_patch = patch("visfit.main.BRANCH_B_INDEX_DIR", self.data / "branch_b")
        examples_patch.start()
        self.addCleanup(examples_patch.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def write_zip(self, *, missing=None, broken=None):
        with ZipFile(self.zip, "w") as archive:
            for product_id in IDS:
                if product_id != missing:
                    data = b"invalid JPEG" if product_id == broken else JPEG_BYTES
                    archive.writestr(f"{ZIP_PREFIX}{product_id}.jpg", data)
            archive.writestr(f"{ZIP_PREFIX}OUTSIDE123.jpg", b"ignored non-gallery image")
            archive.writestr(f"{ZIP_PREFIX}../../escape.jpg", b"ignored unsafe path")

    def run_import(self):
        return prepare_catalog(self.zip, self.splits, self.data, expected_total=len(IDS))

    def test_import_exact_sets_and_repeat(self):
        catalog = self.run_import()
        self.assertEqual(catalog[:2], (len(IDS), sum(map(len, SPLITS.values()))))
        self.assertEqual(self.run_import(), catalog)
        with closing(sqlite3.connect(self.data / "visfit.db")) as conn:
            products = dict(conn.execute("SELECT id, image_path FROM products"))
            relations = set(conn.execute("SELECT product_id, category FROM product_categories"))
            self.assertEqual(relations, {(i, cat) for cat, ids in SPLITS.items() for i in ids})
            self.assertEqual(set(products), set(IDS))
            generation, metadata = conn.execute("SELECT * FROM catalog_info").fetchone()
            self.assertFalse(list(conn.execute("PRAGMA foreign_key_check")))
        self.assertEqual(len(list((self.data / "images" / generation).iterdir())), len(IDS))
        for product_id, path in products.items():
            self.assertEqual(path, f"images/{generation}/{product_id}.jpg")
            self.assertEqual((self.data / path).read_bytes(), JPEG_BYTES)
        for source in self.splits.iterdir():
            self.assertEqual(source.read_bytes(), (self.data / metadata / source.name).read_bytes())

    def test_failed_import_keeps_active_catalog_and_retry_repairs(self):
        self.write_zip(missing=IDS[0])
        with self.assertRaisesRegex(ValueError, f"thiếu 1 ảnh gallery: {IDS[0]}"):
            self.run_import()
        db = self.data / "visfit.db"
        self.assertFalse(db.exists())
        self.write_zip()
        good = self.run_import()
        original = db.read_bytes()
        self.write_zip(broken=IDS[-1])
        with self.assertRaisesRegex(ValueError, f"Ảnh hỏng {IDS[-1]}"):
            self.run_import()
        self.assertEqual(db.read_bytes(), original)
        self.assertFalse(list(self.data.glob(".catalog-import-*")))
        image_path = self.data / get_product(IDS[0]).image_path
        image_path.unlink()
        self.write_zip()
        self.assertEqual(self.run_import(), good)
        self.assertEqual(image_path.read_bytes(), JPEG_BYTES)

    def test_invalid_id_prevents_import(self):
        (self.splits / "split.dress.val.json").write_text('["../bad.jpg"]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ID không hợp lệ"):
            self.run_import()
        self.assertFalse(self.data.exists())

    def test_collection_filter_count_and_stable_pagination(self):
        self.run_import()
        home = self.client.get("/")
        self.assertEqual(home.url.path, "/collection")
        self.assertIn(f"{len(IDS)} trang phục", home.text)
        for category, expected in [("all", IDS), *SPLITS.items()]:
            actual = []
            for page in range(1, (len(expected) + PAGE_SIZE - 1) // PAGE_SIZE + 1):
                result = list_products(category, page)
                self.assertEqual(result.total, len(expected))
                actual.extend(p.id for p in result.items)
            self.assertEqual(actual, sorted(expected))
            self.assertTrue(all(count == 1 for count in Counter(actual).values()))
        response = self.client.get("/collection?category=dress")
        self.assertIn("category=dress&amp;page=2", response.text)
        self.assertEqual(response.text.count('class="product-card"'), PAGE_SIZE)
        self.assertIn('loading="lazy"', response.text)
        self.assertIn(f'/catalog-images/{IDS[0]}', response.text)
        last = self.client.get("/collection?category=dress&page=999999")
        self.assertIn("Trang 2 / 2", last.text)
        self.assertIn(IDS[-3], last.text)
        invalid = self.client.get("/collection?category=unknown&page=-1")
        self.assertIn("27 trang phục", invalid.text)
        self.assertIn("Trang 1 / 2", invalid.text)
        self.assertIn("Trang 1 / 2", self.client.get("/collection?page=bad").text)

    def test_detail_reference_and_safe_image_route(self):
        self.run_import()
        product_id = IDS[0]
        detail = self.client.get(f"/collection/{product_id}")
        self.assertEqual(detail.status_code, 200)
        self.assertIn("Váy · Áo sơ mi · Áo thun", detail.text)
        for mode in ("a", "b"):
            self.assertIn(f"/search?mode={mode}&amp;reference_id={product_id}", detail.text)
            search = self.client.get("/search", params={"mode": mode, "reference_id": product_id})
            self.assertEqual(search.status_code, 200)
            self.assertIn(f'data-mode="{mode}"', search.text)
            self.assertIn(f'data-reference-id="{product_id}"', search.text)
            self.assertIn(f'/catalog-images/{product_id}', search.text)
        image_url = f"/catalog-images/{product_id}"
        image = self.client.get(image_url)
        self.assertEqual(image.headers["content-type"], "image/jpeg")
        self.assertEqual(image.content, JPEG_BYTES)
        self.assertEqual(self.client.head(image_url).status_code, 200)

        for image_path in ("../outside.jpg", "images/../outside.jpg",
                           f"images/{'a' * 64}/{IDS[1]}.jpg"):
            with self.subTest(image_path=image_path):
                with closing(sqlite3.connect(self.data / "visfit.db")) as conn, conn:
                    conn.execute("UPDATE products SET image_path=? WHERE id=?", (image_path, product_id))
                self.assertEqual(self.client.get(image_url).status_code, 404)
        for path in ["/collection/UNKNOWN123", "/collection/invalid!", "/?reference_id=",
                     "/?reference_id=../outside", "/catalog-images/UNKNOWN123",
                     "/catalog-images/%2e%2e%2fvisfit.db"]:
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_empty_catalog_keeps_other_pages_available(self):
        for path, phrase in [
            ("/search", "Tìm trang phục tương tự"),
            ("/collection", "scripts/prepare_catalog.py"),
            ("/about", "523H0146"),
        ]:
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertIn(phrase, response.text)
        self.assertFalse((self.data / "visfit.db").exists())
        self.assertEqual(self.client.get(f"/catalog-images/{IDS[0]}").status_code, 404)
        for path in ("/admin", "/cart", "/unknown", "/docs"):
            result = self.client.get(path)
            self.assertEqual(result.status_code, 404)
            self.assertIn("Về trang tìm kiếm", result.text)
        for path in ("/static/css/visfit.css", "/static/js/search.js", "/static/img/visfit.svg"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(PROJECT_ROOT, Path(__file__).resolve().parent.parent)
        self.assertTrue(STATIC_DIR.is_dir() and TEMPLATES_DIR.is_dir())

    def test_branch_a_preserves_rank_and_uses_selected_source(self):
        self.run_import()
        engine = BranchSearch("a")
        desired = [(IDS[4], 0.92), (IDS[1], 0.83)]
        with patch.object(app.state, "branch_a", engine), patch.object(engine, "rank", return_value=desired) as rank:
            reference = self.client.post("/api/search", params={
                "mode": "a", "top_k": 5, "reference_id": IDS[0],
            })
            self.assertEqual(reference.status_code, 200)
            self.assertEqual(rank.call_args.args[1:], (5, IDS[0], None))
            results = reference.json()["results"]
            self.assertEqual([(row["id"], row["score"]) for row in results], desired)
            self.assertTrue(results[0]["detail_url"].endswith(f"/collection/{IDS[4]}"))
            self.assertTrue(results[0]["image_url"].endswith(f"/catalog-images/{IDS[4]}"))

            uploaded = BytesIO()
            Image.new("RGB", (24, 32)).save(uploaded, format="PNG")
            response = self.client.post("/api/search?mode=a&top_k=20", content=uploaded.getvalue())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(rank.call_args.args[0].size, (24, 32))
            self.assertEqual(rank.call_args.args[1:], (20, None, None))
            rank.return_value = []
            self.assertEqual(self.client.post("/api/search?mode=a&top_k=5", content=JPEG_BYTES).json()["results"], [])

    def test_branch_b_reference_upload_and_example(self):
        self.run_import()
        examples = self.data / "branch_b"
        examples.mkdir()
        description = "is darker and has shorter sleeves"
        (examples / "examples.json").write_text(json.dumps([
            {"category": "dress", "reference_id": IDS[0], "description": description},
        ]), encoding="utf-8")
        home = self.client.get("/?mode=b&example=dress")
        self.assertEqual(home.status_code, 200)
        self.assertEqual(home.url.path, "/search")
        self.assertIn(f'data-reference-id="{IDS[0]}"', home.text)
        self.assertIn(f">{description}</textarea>", home.text)
        self.assertIn('data-example-mode="b"', home.text)
        self.assertIn(f'data-description="{description}"', home.text)
        self.assertIn(f'/catalog-images/{IDS[0]}', home.text)
        engine = BranchSearch("b")
        desired = [(IDS[5], 0.71), (IDS[2], 0.67)]
        with patch.object(app.state, "branch_b", engine), patch.object(engine, "rank", return_value=desired) as rank:
            for source in ("catalog", "upload"):
                params = {"mode": "b", "top_k": 10, "description": f" {description} "}
                if source == "catalog":
                    params["reference_id"] = IDS[0]
                response = self.client.post("/api/search", params=params,
                                            content=JPEG_BYTES if source == "upload" else b"")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(rank.call_args.args[1:], (10, params.get("reference_id"), description))
                payload = response.json()
                self.assertGreaterEqual(payload["elapsed_ms"], 0)
                self.assertEqual([(row["id"], row["score"]) for row in payload["results"]], desired)

    def test_branch_c_mode_and_image_route(self):
        image = self.splits / "outfit.jpg"
        image.write_bytes(JPEG_BYTES)
        catalog = SimpleNamespace(
            items={
                "102071407": SimpleNamespace(label="Áo mẫu", category="tops", image=image),
                "104181464": SimpleNamespace(label="Giày mẫu", category="shoes", image=image),
            },
            example=("102071407",), example_target="shoes",
        )
        with patch("visfit.outfit.outfit_service", return_value=SimpleNamespace(catalog=catalog)):
            page = self.client.get("/search?mode=c")
            self.assertEqual(page.status_code, 200)
            self.assertIn("Gợi ý phối đồ", page.text)
            self.assertIn("Dùng bộ mẫu", page.text)
            self.assertIn('<option value="all" selected>Tất cả danh mục (1 món)</option>', page.text)
            targets = page.text.split('<select id="outfit-target">', 1)[1].split('</select>', 1)[0]
            self.assertIn('<option value="shoes">', targets)
            self.assertNotIn('<option value="tops">', targets)
            self.assertNotIn('<option value="all-body">', targets)
            self.assertIn("/outfit-images/102071407", page.text)
            self.assertEqual(self.client.get("/outfit-images/102071407").content, JPEG_BYTES)
            self.assertEqual(self.client.get("/outfit-images/unknown").status_code, 404)
            self.run_import()
            detail = self.client.get(f"/collection/{IDS[0]}")
            self.assertIn(f"/search?mode=c&amp;reference_id={IDS[0]}", detail.text)
            handoff = self.client.get("/search", params={"mode": "c", "reference_id": IDS[0]})
            self.assertEqual(handoff.status_code, 200)
            self.assertIn(f"/catalog-images/{IDS[0]}", handoff.text)
            self.assertIn('"categories": ["all-body", "tops"]', handoff.text)
            self.assertEqual(self.client.get("/search?mode=c&reference_id=missing").status_code, 404)
        with patch("visfit.outfit.outfit_service", side_effect=SearchError(503, "Kho chưa sẵn sàng")):
            self.assertIn("Kho chưa sẵn sàng", self.client.get("/search?mode=c").text)
        self.assertEqual(self.client.get("/search?mode=a").status_code, 200)

    def test_branch_c_multipart_contract(self):
        payload = {"target": "all", "top_k": 5, "items": [
            {"item_id": "102071407"}, {"category": "bottoms"}, {"fashioniq_id": IDS[0], "category": "tops"},
        ]}
        parts = {"outfit": (None, json.dumps(payload)), "image-1": ("item.jpg", JPEG_BYTES, "image/jpeg")}
        result = {"rank": 1, "item_id": "104181464", "category": "shoes", "label": "Giày mẫu",
                  "image": "images/104181464.jpg", "score": 0.28}
        with patch("visfit.outfit.rank_outfit", return_value=[result]) as rank:
            response = self.client.post("/api/outfit", files=parts)
            self.assertEqual(response.status_code, 200)
            rank.assert_called_once_with([
                OutfitInput(polyvore_id="102071407"), OutfitInput(category="bottoms", image=JPEG_BYTES),
                OutfitInput(fashioniq_id=IDS[0], category="tops"),
            ], "all", "category_subspace", 5)
            self.assertTrue(response.json()["results"][0]["image_url"].endswith("/outfit-images/104181464"))
        self.assertEqual(self.client.post("/api/outfit", files={"outfit": parts["outfit"]}).status_code, 422)
        for category in ("all-body", "tops"):
            disallowed = {**payload, "target": category, "items": [{"item_id": "102071407"}]}
            self.assertEqual(self.client.post("/api/outfit", files={"outfit": (None, json.dumps(disallowed))}).status_code, 422)
        payload["items"] = [{"item_id": "102071407"}] * 2
        self.assertEqual(self.client.post("/api/outfit", files={"outfit": (None, json.dumps(payload))}).status_code, 422)

    def test_search_input_and_unavailable_model(self):
        self.run_import()
        base = "/api/search?mode=a&top_k=5"
        cases = [
            ("/api/search?mode=z&top_k=5", JPEG_BYTES, 422),
            ("/api/search?mode=a&top_k=6", JPEG_BYTES, 422),
            ("/api/search?mode=b&top_k=5", JPEG_BYTES, 422),
            ("/api/search?mode=b&top_k=5&description=%20%20", JPEG_BYTES, 422),
            ("/api/search?mode=b&top_k=5&description=" + "x" * 501, JPEG_BYTES, 422),
            ("/api/search?mode=b&top_k=5&description=longer", b"bad image", 422),
            (base, b"", 422),
            (base, b"bad image", 422),
            (base + "&reference_id=../bad", b"", 422),
            (base + "&reference_id=UNKNOWN123", b"", 404),
            (base + f"&reference_id={IDS[0]}", JPEG_BYTES, 422),
        ]
        for url, body, status in cases:
            with self.subTest(url=url, status=status):
                response = self.client.post(url, content=body)
                self.assertEqual(response.status_code, status)
                self.assertIn("error", response.json())
        with patch("visfit.search_api.MAX_UPLOAD", 32):
            self.assertEqual(self.client.post(base, content=JPEG_BYTES).status_code, 413)
        with patch.object(app.state, "branch_a", BranchSearch("a")), patch(
            "visfit.search_api.BRANCH_A_INDEX_DIR", self.data / "missing-index"
        ), self.assertLogs("visfit.search_api", level="ERROR"):
            response = self.client.post(base, content=JPEG_BYTES)
            self.assertEqual(response.status_code, 503)
            self.assertIn("install_branch_a.py", response.json()["error"])
            self.assertEqual(self.client.get("/collection").status_code, 200)

    def test_missing_b_leaves_a_usable(self):
        self.run_import()
        engine_a = BranchSearch("a")
        with patch.object(app.state, "branch_a", engine_a), patch.object(app.state, "branch_b", BranchSearch("b")), patch(
            "visfit.search_api.BRANCH_B_INDEX_DIR", self.data / "missing-index"
        ), patch.object(engine_a, "rank", return_value=[(IDS[1], 0.8)]), self.assertLogs("visfit.search_api", level="ERROR"):
            result = self.client.post("/api/search?mode=b&top_k=5&description=longer", content=JPEG_BYTES)
            self.assertEqual(result.status_code, 503)
            self.assertIn("install_branch_b.py", result.json()["error"])
            self.assertEqual(self.client.get("/collection").status_code, 200)
            result_a = self.client.post("/api/search?mode=a&top_k=5", content=JPEG_BYTES)
            self.assertEqual(result_a.status_code, 200)
            self.assertEqual(result_a.json()["results"][0]["id"], IDS[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
