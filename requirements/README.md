# Cài đặt và chạy VisFit

VisFit cung cấp tìm ảnh thời trang tương tự (A), tìm theo ảnh và mô tả thay đổi (B), và gợi ý món phối cùng outfit (C). Web chạy bằng FastAPI, Jinja2, SQLite và FAISS, không cần XAMPP.

## Các bộ thư viện

| File | Mục đích |
| --- | --- |
| [web.txt](web.txt) | FastAPI và giao diện web |
| [import.txt](import.txt) | Đọc và nhập ảnh |
| [search.txt](search.txt) | Suy luận A/B/C, embedding và FAISS |
| [web-dev.txt](web-dev.txt) | Kiểm thử API; bao gồm web và import |
| [web-lock.txt](web-lock.txt) | Snapshot môi trường Windows CUDA đã kiểm tra |
| [research.txt](research.txt) | Môi trường nghiên cứu ban đầu |

## Chạy web local

Dùng Python 3.13 x64 (phiên bản đã kiểm tra). Các lệnh dưới đây chạy tại thư mục gốc repo, nơi có `run.py`, không phải trong thư mục `requirements/`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/web.txt
# Cài PyTorch phù hợp thiết bị; ví dụ máy chỉ dùng CPU:
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/search.txt
.\.venv\Scripts\python.exe run.py
```

Mở **http://127.0.0.1:8000**. Máy NVIDIA có thể dùng bộ PyTorch CUDA 12.8 thay cho CPU (`https://download.pytorch.org/whl/cu128`), như môi trường đã chạy demo. Đặt biến môi trường `VISFIT_DEVICE=cpu` nếu muốn A/B chạy CPU. FAISS và encoder C chạy CPU. Dừng bằng Ctrl+C.

**Cần giải nén `artifact.zip` vào thư mục gốc repo để tìm kiếm đầy đủ A/B/C.** Clone Git chỉ lấy mã nguồn và hướng dẫn, không kèm ảnh, SQLite, embedding hoặc trọng số. Gói ZIP được cung cấp riêng, hiện chưa có đường dẫn tải công khai trong repo. Xem [cách giải nén và kiểm tra artifact](../docs/web_demo.md#cài-từ-artifactzip).

## Cấu trúc hiện tại

| Vị trí | Nội dung |
| --- | --- |
| `src/visfit/` | FastAPI, catalog, API và suy luận A/B/C |
| `templates/`, `static/` | Giao diện Jinja2 và asset local |
| `scripts/` | Nhập dữ liệu, cài gói, kiểm tra |
| `data/demo/` | Catalog FashionIQ và gallery Polyvore |
| `indexes/fashioniq/branch_a/`, `branch_b/` | FAISS, embedding và ID mapping riêng của A/B |
| `models/branch_a/`, `branch_b/`, `branch_c/` | Gói model đã chọn |
| `notebooks/`, các file `src/` khác | Mã và notebook nghiên cứu |

`src/models/` là code định nghĩa model nghiên cứu; `models/` là trọng số và cấu hình runtime. Web FastAPI khởi động qua `run.py`. `models/a/` và `indexes/inshop/` là artifact lịch sử của demo A cũ.

A dùng vision Fashion-CLIP fine-tuned In-shop. B dùng vision pretrained, text Partial FT và Residual Adapter EOS bản official-train; không nối thêm XAA/DVR. C dùng Fashion-CLIP frozen và các bộ chấm Category Subspace, CSA-Net hoặc cosine. Mỗi nhánh giữ đúng model, preprocessing và gallery của mình.

## Kiểm tra

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/web-dev.txt
.\.venv\Scripts\python.exe scripts/check_web.py
.\.venv\Scripts\python.exe -m pip check
```

Bộ kiểm tra API dùng fixture và suy luận giả lập; truy vấn thật cần các artifact đã cài. Chạy một worker, model/index được nạp khi dùng lần đầu. Đường dẫn được xác định từ repo, độc lập với thư mục đang đứng; có thể chạy `python <thu-muc-repo>/run.py` từ nơi khác. Tạo lại môi trường ảo khi chuyển máy.

Các dependency nghiên cứu cũ vẫn ở `requirements/research.txt`; môi trường web dùng các file `requirements/web*.txt` và `requirements/search.txt`. `requirements/web-lock.txt` ghi môi trường Windows CUDA đã sử dụng, không thay thế bước chọn PyTorch CPU/CUDA phù hợp.

## Tài liệu

- [Hướng dẫn artifact và triển khai web](../docs/web_demo.md)
- [Tài liệu nghiên cứu ban đầu](../docs/research_overview.md) — giữ lại để tham khảo; phần shared-backbone và Streamlit mô tả kế hoạch/bản triển khai cũ.
- [Nhật ký tuần](../docs/visfit_weekly_log.md)
- [GitHub](https://github.com/tn4u/VisFit)

## Notebook Task B/C và nguồn tái lập

- [Notebook của Khanh](../notebooks/Khanh/README.md).
- [Notebook và kết quả của Tuấn](../notebooks/Tuan/README.md).
- [Quy trình Task B tuần 44/45](../notebooks/Tuan/Task_B/02_FashionIQ/README_taskb.md): development/internal-val và final official-val; residual adapter là biến thể lấy cảm hứng TME.
- [Bộ notebook Task C từ dev](../notebooks/Tuan/Task_C/04_Tai_lap_dev/README.md).

Xem [biên bản gộp main/dev](../docs/main_dev_merge.md) để tra đường dẫn mới và giới hạn kiểm tra.
