# Task C: notebook tái lập từ dev

Bộ bốn notebook được giữ nguyên byte từ commit `8a74f4045255d7aa2126c5a7e7653631dda6396b` của nhánh dev, nhập khi gộp vào main. Đây là các bản nguồn đã dọn output; các bản đã chạy và kết quả lịch sử vẫn nằm trong `../01_Polyvore/`, `../02_Pilot/` và `../03_Ket_qua/`.

1. [Chuẩn bị Polyvore](taskc_01_prepare_polyvore.ipynb).
2. [Benchmark cosine và Category Subspaces](taskc_02_benchmark_polyvore.ipynb).
3. [Pilot CSA-Net](taskc_03_csanet_pilot.ipynb).
4. [Huấn luyện đầy đủ CSA-Net](taskc_04_csanet_full.ipynb).

So với bản có output, notebook 01 bỏ cell gọi tiếp script benchmark ngoài `/content`; notebook 03 khác cell mount Drive và ghi chú. Notebook 02 và 04 có cùng mã. Giữ nguyên cấu hình/kết quả nghiên cứu; lần gộp chỉ kiểm tra tĩnh, không chạy lại huấn luyện hoặc benchmark.

Notebook Colab dùng dữ liệu, feature, checkpoint và đường dẫn Drive riêng; `artifact.zip` của web không thay thế toàn bộ artifact nghiên cứu. Đọc các cell cấu hình, bootstrap và điều kiện chạy trước khi thực thi.
