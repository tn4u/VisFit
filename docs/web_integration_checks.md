# Kiểm tra sau khi tích hợp web vào repo

Mã runtime được đưa vào `src/visfit/`; ảnh/SQLite nằm ở `data/demo/`, model ở `models/branch_*/` và index A/B ở `indexes/fashioniq/`. Bản demo nguồn được giữ nguyên. Model, preprocessing, tokenizer, pooling và thuật toán xếp hạng giữ nguyên implementation đã chạy.

## Các kiểm tra đã chạy

- Cú pháp: 26 file Python của runtime, entrypoint và công cụ đều phân tích được.
- `scripts/check_web.py`: 12/12 ca đạt trong môi trường `.venv` riêng của repo; cũng đạt khi gọi script từ thư mục ngoài repo.
- `python -m pip check`: không phát hiện dependency hỏng.
- Bảy công cụ nhập/cài/chuẩn bị/kiểm chứng artifact đều chạy được `--help` sau khi đổi import sang `visfit`.
- A/B: kiểm sâu SHA-256, 15.415 ID, shape/dtype, giá trị hữu hạn, chuẩn L2, vector FAISS và thứ tự ID bằng bộ kiểm chứng artifact hiện có.
- Server `run.py` đã khởi động từ thư mục ngoài repo. Các trang bộ sưu tập, chi tiết, tìm kiếm A/B/C, giới thiệu, CSS và ảnh trả HTTP 200.
- Dữ liệu và model runtime cùng `.venv` được Git bỏ qua; phần mã và hướng dẫn được đưa lên Git. Gói runtime được phân phối riêng dưới tên `artifact.zip`, kèm checksum và manifest từng file.

## Đối chiếu truy vấn thật

Chạy cùng đầu vào trên bản nguồn, bản tích hợp qua ASGI và server HTTP local. Cả sáu truy vấn dưới đây có **đủ năm kết quả, cùng thứ tự ID và cùng điểm số** giữa ba lượt chạy. A/B đã loại ID tham chiếu.

| Truy vấn | ID đứng đầu | Điểm |
| --- | --- | --- |
| A: ảnh `245600258X`, Top 5 | `B00CVT3DD4` | 0.9717986583709717 |
| B: ảnh `B005X4PL1G`, mô tả bên dưới, Top 5 | `B00B804Y3K` | 0.44457194209098816 |
| C: bộ mẫu gallery validation, Giày, Category Subspace | `194966233` | 0.4532616138458252 |
| C: cùng bộ mẫu và Giày, CSA-Net | `191678059` | 0.205602765083313 |
| C: cùng bộ mẫu và Giày, Fashion-CLIP cosine | `194396885` | 0.5614191889762878 |
| B → C: ảnh `B005X4PL1G` làm ngữ cảnh all-body, tất cả danh mục, Category Subspace | `140274413` | 0.7229920029640198 |

Mô tả B: `is shiny and silver with shorter sleeves and fit and flare`.

Kho C đang dùng Polyvore Disjoint validation, 14.657 món. Điểm của từng bộ chấm có ý nghĩa riêng; CSA-Net xếp khoảng cách tăng dần, hai bộ chấm còn lại xếp điểm giảm dần. Kết quả kiểm tra này xác nhận tính nhất quán khi tích hợp, không phải phép đo lại Recall, FITB hoặc AUC và không bao phủ mọi truy vấn.

Môi trường local: Python 3.13.7 x64, PyTorch 2.8.0+cu128, FastAPI 0.115.12, Transformers 5.23.0, FAISS CPU 1.13.2. `.venv` mới được tạo trong repo và nhận bản sao các dependency đã cài cùng ABI để chạy offline; không cần thư mục demo nguồn trong đường dẫn runtime. Khi chuyển máy, tạo lại môi trường theo README.

## Gói artifact.zip

- Gói chứa 30.199 file runtime, tổng 2.021.374.095 byte; ZIP 1.513.444.979 byte. Checksum của ZIP nằm trong `docs/artifact_bundle.sha256`.
- Đã đọc lại mọi file trong ZIP, kiểm CRC và đối chiếu SHA-256 với manifest.
- Đã xuất riêng mã web từ Git staging area, giải nén ZIP vào đó và kiểm tra lại đầy đủ 30.199 file bằng `scripts/verify_artifacts.py`; tất cả đều khớp.
- Bản khôi phục chạy từ thư mục khác với cùng môi trường Python đã cài: các trang, số lượng gallery và toàn bộ thứ hạng/điểm Top 5 của sáu truy vấn thật ở trên trùng hoàn toàn với bản nguồn.
- Công cụ kiểm tra đã được thử với file hợp lệ và file sửa nội dung nhưng giữ nguyên kích thước: nhận file hợp lệ và từ chối file bị thay đổi.
- Kiểm tra khôi phục dùng môi trường Python sẵn có; chưa kiểm tra cài dependency mới trên một máy khác.
