# Hướng dẫn làm việc với VisFit Demo

## Mục tiêu và phạm vi

- Các hướng dẫn ứng dụng web áp dụng cho src/visfit/, scripts/, templates/, static/ và run.py. Giữ nguyên mã nghiên cứu và notebook nếu không có yêu cầu riêng. Web hiện tại khởi động qua run.py.

- Xây dựng demo tìm kiếm thời trang bằng ảnh và ảnh kết hợp mô tả thay đổi.
- Dùng FastAPI, Jinja2, HTML/CSS/JavaScript, Bootstrap và SQLite. Giao diện tiếng Việt, asset giao diện phục vụ tại local.
- Các trang chính là Tìm kiếm, Bộ sưu tập, Chi tiết sản phẩm và Giới thiệu. Xem requirements/README.md và docs/web_demo.md để biết cách cài đặt, cấu trúc và điểm nối của web hiện tại.
- Các chức năng quản trị, tài khoản, giỏ hàng, thanh toán và đơn hàng đã được loại khỏi phạm vi demo.
- Thực hiện phần người dùng yêu cầu. Các quyết định trong file này có thể được điều chỉnh theo yêu cầu mới của người dùng.

## Đường dẫn và khả năng di chuyển

- Lấy PROJECT_ROOT và các thư mục dùng chung từ src/visfit/config.py. Xác định đường dẫn dựa trên vị trí file, độc lập với current working directory.
- Dùng đường dẫn tương đối trong cấu hình mặc định, database và metadata. Phục vụ ảnh qua URL của ứng dụng.
- Code runtime phải chạy được sau khi chuyển dự án sang thư mục hoặc máy khác. Tránh gắn đường dẫn ổ đĩa, tài khoản Windows hoặc thư mục thực nghiệm bên ngoài vào runtime.
- Công cụ nhập dữ liệu có thể nhận đường dẫn nguồn bên ngoài qua tham số. Chuẩn bị dữ liệu đích dưới data/demo/, index dưới indexes/fashioniq/ và checkpoint dưới models/.
- Tôn trọng .gitignore đối với môi trường ảo, dữ liệu, trọng số và artifact lớn. README phải hướng dẫn lấy và chuẩn bị các artifact cần để chạy.

## Catalog FashionIQ

- Catalog chung dự kiến gồm 15.415 image ID duy nhất từ union ba gallery official-val Dress, Shirt và Toptee.
- Giữ nguyên ID nguồn và toàn bộ quan hệ category. Một ảnh có thể thuộc nhiều category; tránh ghi đè hoặc nhân đôi sản phẩm khi import.
- SQLite lưu ID, tên hiển thị, đường dẫn ảnh tương đối, category và nguồn. Tên hiển thị có thể tạo từ category và ID. Các trường thương mại cần có dữ liệu thực trước khi hiển thị.
- Import phải chạy lại được, kiểm tra đủ ảnh và bảo đảm trạng thái nhất quán khi có lỗi giữa chừng.
- Phân biệt thứ tự bản ghi SQLite với thứ tự vector. Ánh xạ ID của index là nguồn xác định vector tương ứng.

## Hai pipeline truy hồi

- Branch A dùng Fashion-CLIP vision encoder fine-tuned trên In-shop, checkpoint best_fashionclip_inshop.pt. Tạo index A riêng trên catalog FashionIQ.
- Branch B dùng E2 + Residual Adapter EOS bản benchmark đã train đủ official-train. Ghép đúng vision encoder pretrained, text backbone Partial FT 10 epoch, tokenizer và adapter_final.pt 9 epoch của cùng lượt chạy.
- B lấy token-level last_hidden_state, tăng cường bằng adapter, chiếu EOS bằng projection của adapter, cộng với embedding ảnh tham chiếu và chuẩn hóa theo implementation nguồn. Cấu hình B đã chọn sử dụng head EOS, không gọi XAA hoặc DVR.
- Giữ nguyên kiến trúc, preprocessing, tokenizer và cách pooling của các pipeline đã kiểm chứng. Nạp checkpoint với strict=True và kiểm tra shape, NaN/Inf, normalization, ID mapping.
- Cả hai dùng embedding 512D chuẩn hóa L2 và FAISS IndexFlatIP. Nạp model/index một lần trong mỗi process phục vụ inference, quản lý truy cập GPU để giữ bộ nhớ ổn định.
- Khi chọn ảnh từ catalog làm query, loại chính ID đó trước khi lấy đủ top-K. Kết quả giữ đúng thứ tự truy hồi. Ghi cosine score là độ tương đồng.
- Điểm In-shop của A và điểm benchmark FashionIQ của B thuộc các protocol riêng. Mô tả rõ tập đánh giá và gallery khi đưa số liệu lên web hoặc tài liệu.

## Cách triển khai

- Đọc code hiện có và Git status trước khi sửa. Giữ thay đổi của người dùng và tái sử dụng interface, template, helper phù hợp.
- Viết code ngắn, dễ đọc; ưu tiên thay đổi nhỏ giải quyết đầy đủ yêu cầu. Chỉ thêm abstraction hoặc dependency khi có nhu cầu cụ thể.
- Dùng .venv và các phiên bản dependency tương thích đã ghi trong requirements. Cập nhật tệp dependency liên quan khi cần thêm gói, tránh nâng cấp hàng loạt.
- Các điểm nối hiện tại gồm src/visfit/catalog.py, templates/partials/product_card.html, templates/detail.html và static/js/search.js. Khi thay contract, cập nhật đồng thời caller, template và kiểm tra liên quan.
- Chỉ hiển thị sản phẩm và kết quả tìm kiếm từ dữ liệu thật. Các phần chưa kết nối hiển thị trạng thái rõ ràng. Dữ liệu giả lập trong kiểm tra phải được giới hạn trong fixture kiểm tra.
- Xác thực upload bằng nội dung ảnh, kiểm soát dung lượng, dùng tên lưu an toàn và dọn file tạm. Resolve ảnh catalog qua ID đã biết.
- README.md ở gốc giới thiệu tổng thể dự án. Lưu hướng dẫn cài đặt/khởi động trong requirements/README.md và chuẩn bị dữ liệu/model trong docs/web_demo.md.

## Kiểm tra trước khi bàn giao

Chạy các lệnh phù hợp từ thư mục gốc dự án trong PowerShell:

```powershell
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe scripts/check_web.py
.\.venv\Scripts\python.exe -m pip check
```

- Cập nhật kiểm tra hiện có khi trạng thái catalog hoặc hành vi ứng dụng thay đổi. Xác minh hành vi mới và các luồng cũ chịu ảnh hưởng.
- Với import/index, kiểm tra số lượng, ID alignment, khả năng chạy lại và xử lý lỗi. Với inference, đối chiếu một số đầu ra cố định với pipeline nguồn trong dung sai số học phù hợp.
- Với thay đổi giao diện, kiểm tra trên trình duyệt ở desktop và mobile, gồm điều hướng, input, preview, kết quả, empty/error/loading và 404.
- Kiểm tra chạy từ current working directory khác khi sửa cấu hình đường dẫn. Báo cáo phần đã chạy, kết quả và hạn chế còn thực tế.
