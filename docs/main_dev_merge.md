# Gộp main và dev

Trước khi gộp, main ở `75e2291` đã chứa web FastAPI và cách sắp xếp notebook theo tác giả. Dev ở `8a74f4045255d7aa2126c5a7e7653631dda6396b` còn sáu commit chưa có trong lịch sử main: tích hợp demo A trước đó, bộ XAA/DVR, dọn và bàn giao Task B, kiểm kê dependency, và bộ benchmark Polyvore Task C.

## Cách giữ nội dung

- Mười notebook `notebooks/taskb_*.ipynb` của dev đã có trong `notebooks/Tuan/Task_B/02_FashionIQ/`. Toàn bộ cell code trùng nhau khi bỏ qua output/metadata. Năm notebook khác markdown mở đầu: dev dùng mô tả ngắn và liên kết hướng dẫn, main giữ ghi chú chạy chi tiết hơn. Giữ bản main có output và ghi chú; markdown của dev được lưu nguyên nội dung trong `main_dev_merge.json`, không tạo lại mười notebook trùng mã ở gốc notebooks.
- `README_taskb.md`, `taskb_sources.json` và `taskb_artifacts.json` trùng nội dung với các bản trong cùng thư mục Task B, sau khi chuẩn hóa CRLF/LF. Giữ đường dẫn theo tác giả.
- Bốn notebook Task C được nhập nguyên byte vào `notebooks/Tuan/Task_C/04_Tai_lap_dev/`. Các bản có output và biên bản trước đó được giữ nguyên. Hai notebook khác mã ở các cell chuẩn bị/chạy nối; hai notebook còn lại cùng mã nhưng được giữ cùng bộ tái lập để có đủ quy trình.
- Hai encoder week5 đã được dev thay bằng preparation; main vẫn giữ chúng trong `01_Lich_su/` để truy vết, không coi là quy trình chính.
- README gốc giữ hướng dẫn FastAPI và thêm liên kết Task B/C đúng đường dẫn hiện tại. Web, checksum ZIP, cấu hình model/index và notebook Khanh không thay đổi.

`main_dev_merge.json` ghi commit nguồn, các notebook B đã đối chiếu và SHA-256 của bốn bản C được nhập. Đây là kiểm tra gộp mã và tổ chức tài liệu, không phải lượt huấn luyện hay đánh giá mô hình mới.

## Kiểm tra trước khi push

- Bốn notebook C khớp byte và SHA-256 với commit dev nguồn, JSON hợp lệ; 19 cell code được kiểm tra cú pháp Python (các lệnh bootstrap IPython một dòng được tách khỏi phép biên dịch Python).
- Mười notebook B được đối chiếu toàn bộ cell code; năm bản markdown mở đầu khác nhau được lưu trong JSON bàn giao.
- Bộ API web chạy đủ 12 ca và đều đạt. Mã runtime, dependency web, checksum artifact và toàn bộ notebook đã có của Khanh/Tuấn không bị đổi bởi lần gộp.
- Không còn xung đột Git; kiểm tra khoảng trắng đạt. Không chạy lại huấn luyện hoặc benchmark.
