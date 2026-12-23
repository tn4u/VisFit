# Web demo: dữ liệu, model và kiểm tra

## Cài từ artifact.zip

`artifact.zip` là gói runtime cung cấp riêng cho web A/B/C. Gói giữ đường dẫn tương đối từ thư mục gốc repo; không tạo thêm thư mục `VisFit/` bên trong ZIP. Gói chứa toàn bộ ảnh, SQLite, metadata, embedding, FAISS, ID mapping, cấu hình, tokenizer và trọng số đang dùng cho A/B/C, gồm gallery C validation và kho mẫu dự phòng.

Gói hiện tại chứa **30.199 file runtime**, tổng dung lượng giải nén **1,88 GiB**; ZIP **1,51 GB** (1,41 GiB). SHA-256 của gói được lưu trong `docs/artifact_bundle.sha256` trên Git và trong file `artifact.zip.sha256` đi kèm bản local.

Sau khi clone đúng nhánh và nhận `artifact.zip`, đặt ZIP tại thư mục gốc repo. Chạy PowerShell tại đây, trước khi khởi động web:

```powershell
# Kiểm tra gói tải về trước khi giải nén
$expected = ((Get-Content .\docs\artifact_bundle.sha256 -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash .\artifact.zip -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw 'Checksum artifact.zip khong khop' }
Expand-Archive -LiteralPath .\artifact.zip -DestinationPath .
# Sau khi cài môi trường theo requirements/README.md:
.\.venv\Scripts\python.exe scripts/verify_artifacts.py
.\.venv\Scripts\python.exe run.py
```

`artifact_manifest.json` trong ZIP ghi kích thước và SHA-256 của từng file; công cụ kiểm tra không cần các thư viện suy luận. Có thể dùng Python hệ thống để chạy `python scripts/verify_artifacts.py` trước khi tạo `.venv`. Dừng server trước khi cài gói; nếu đã có artifact cũ, sao lưu các thư mục tương ứng trước khi thay thế. Lệnh trên dành cho clone chưa cài artifact.

Không đóng gói `.venv`, thư viện Python, cache, log, poster hoặc dữ liệu huấn luyện. Gói này phục vụ `run.py` FastAPI; không chứa toàn bộ dữ liệu thực nghiệm hay gallery In-shop lịch sử. Máy khác vẫn cần cài dependency và PyTorch CPU/CUDA phù hợp theo [hướng dẫn cài đặt](../requirements/README.md). File ZIP và dữ liệu giải nén được Git bỏ qua.

## Thư mục runtime

`src/visfit/config.py` xác định thư mục gốc bằng vị trí file. Không dùng đường dẫn ổ đĩa hoặc thư mục thực nghiệm làm mặc định.

```text
data/demo/
  visfit.db
  images/<generation>/
  metadata/<generation>/
  branch_c/                  # kho mẫu; dùng khi chưa cài validation
  branch_c_validation/       # gallery Polyvore Disjoint validation
indexes/fashioniq/
  branch_a/                  # gallery_embeds.npy, gallery.faiss, image_ids.json, metadata.json
  branch_b/                  # như A, thêm examples.json
models/
  branch_a/                  # vision config, processor, model.safetensors
  branch_b/                  # vision/, text_encoder/, recipe.json, adapter_final.pt
  branch_c/                  # fashion_clip/, checkpoints/
```

Khi chuyển máy, sao chép đầy đủ các thư mục runtime của cùng bản phát hành vào đúng vị trí trên rồi tạo lại `.venv`. Không sao chép `.git` hoặc môi trường ảo của dự án nguồn. Ảnh và metadata bên trong giữ nguyên cấu trúc tương đối. Runtime kiểm tra hash, phiên bản catalog, kích thước và ID mapping; không thay index A bằng B dù cùng 512 chiều.

Catalog A/B có 15.415 ID từ hợp ba gallery FashionIQ official-val. C validation có 14.657 món; chín danh mục kết quả cung cấp 11.764 ứng viên trước khi loại trùng đầu vào, trong đó Giày có 2.736 món. Web loại ảnh tham chiếu A/B; benchmark official-val B giữ ảnh tham chiếu và dùng gallery từng danh mục. Không đối chiếu trực tiếp thứ hạng trên web với Recall benchmark.

## Chuẩn bị từ nguồn

Các đường dẫn nguồn bên ngoài phải được truyền rõ qua tham số, không cần cây thư mục `test/` đi kèm repo. Chạy các lệnh từ thư mục gốc sau khi cài môi trường theo [hướng dẫn cài đặt](../requirements/README.md). Thay các biến bằng đường dẫn nguồn thực tế, không gõ nguyên ký hiệu giữ chỗ.

```powershell
# Gallery FashionIQ: ZIP ảnh và ba split official-val
.\.venv\Scripts\python.exe scripts/prepare_catalog.py --help
# Cài gói A/B đã build (catalog phải được nhập trước)
.\.venv\Scripts\python.exe scripts/install_branch_a.py --artifacts-dir $bundleA --model-dir (Join-Path $bundleA 'model')
.\.venv\Scripts\python.exe scripts/install_branch_b.py --artifacts-dir $bundleB --model-dir (Join-Path $bundleB 'model')
# Cài gói C và encoder snapshot đúng revision
.\.venv\Scripts\python.exe scripts/install_branch_c.py --package-dir $packageC --encoder-dir $encoderC
# Gallery C validation: ảnh nguồn + feature benchmark
.\.venv\Scripts\python.exe scripts/import_branch_c_validation.py --source $polyvoreSource --features $featuresC
```

Xem `--help` của từng công cụ cho đầy đủ tham số. `prepare_branch_b.py` và `verify_branch_b.py` nhận rõ các đường dẫn fulltrain, snapshot và dữ liệu official-val. Công cụ build index A từ nghiên cứu chưa được đóng gói trong repo này; dùng gói A đã kiểm chứng hoặc chuẩn bị từ mã nghiên cứu tương ứng. Không thể tự tạo lại checkpoint đã huấn luyện chỉ từ các file cấu hình.

Dừng server trước khi thay catalog hoặc model/index, khởi động lại sau khi hoàn tất. Gallery C validation có ưu tiên khi thư mục tồn tại; kho mẫu chỉ là dự phòng khi chưa cài gallery validation. Thiếu model/index thì tác vụ tương ứng báo chưa sẵn sàng.

## Kiểm tra

1. Chạy `scripts/check_web.py` và `python -m pip check` bằng Python trong `.venv`.
2. Mở bộ sưu tập, chi tiết, A/B/C và thử truy vấn thật trên các nhánh đã cài.
3. Kiểm tra chạy `run.py` từ thư mục ngoài repo, kèm CSS/JS, ảnh và API.

Mười hai ca trong `check_web.py` kiểm hợp đồng API, thứ hạng, ID mapping, nhập dữ liệu và xử lý lỗi bằng fixture. Chúng không thay cho kiểm chất lượng model trên tập đánh giá. Thư viện nghiên cứu ở `requirements/research.txt` có môi trường riêng; không cần cài chúng để chạy web.
