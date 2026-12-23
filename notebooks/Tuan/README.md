# VisFit · Khổng Đức Tuấn · 523H0190

Hồ sơ nghiên cứu Task B và Task C. Căn cứ gồm báo cáo tuần 36, 40, 42–45, 47, 49, [GitHub dev](https://github.com/tn4u/VisFit/tree/8a74f4045255d7aa2126c5a7e7653631dda6396b) và bản lưu Colab cá nhân. Xem manifest.csv để tra nguồn, tác giả, SHA-256 và quyền truy cập.

## Task B · Truy hồi ảnh theo yêu cầu

- **01_Lich_su** lưu phần tiền xử lý FashionIQ của Tuấn, hai encoder, XAA, DVR, demo nội bộ và lần chuyển sang official-val. Điểm nội bộ và official-val dùng gallery khác nhau.
- **02_FashionIQ** chứa hướng dẫn và mã thí nghiệm. Bắt đầu với taskb_prepare, sau đó chạy taskb_xaa_dev → taskb_dvr_dev → taskb_final. Development dùng 16.204/1.796 mẫu. Final dùng 18.000 mẫu huấn luyện và 6.016 truy vấn official-val.
- Với nhánh Adapter, đọc tme_pilot → taskb_encoder_dev → taskb_adapter_trial → taskb_adapter_dev → taskb_adapter_full → taskb_adapter_mr. Retrieval-only Residual Adapter lấy cảm hứng từ TME. Notebook cuối lưu các lượt pilot 42/43/44 và đánh giá final. Dùng taskb_demo để xem truy hồi FAISS trong Colab.
- **04_Ket_qua/_Dung_chung** lưu split, cấu hình, khóa chọn và bảng tổng hợp theo thí nghiệm. Đường dẫn trong danh mục checkpoint và biên bản lịch sử tính từ bộ tổng kết gốc. Notebook Adapter + MR có một lỗi MR-off cũ cùng output xử lý tiếp theo. Đối chiếu kết quả ở MR_Final và trạng thái trong Nguon. Hash toàn notebook khác biên bản, mã khớp dev.

## Task C · Gợi ý món phối hợp

- **01_Polyvore** theo thứ tự 01 chuẩn bị Polyvore Outfits Disjoint → 02 Fashion-CLIP cosine và Category Subspaces → 03 pilot → 04 CSA-Net với Fashion-CLIP. Nếu chạy 02 riêng, bỏ qua cell cuối của 01 gọi lại 02.
- **02_Pilot** lưu cấu hình, mẫu và báo cáo pilot. **03_Ket_qua** lưu checkpoint, cấu hình, khóa chọn và bảng test của Category Subspaces (epoch 8) và CSA-Net (epoch 10). Dòng cosine có trong test.csv.

## Tái lập

Dùng Colab với các cell cài thư viện riêng và tài khoản có quyền đọc [Drive ĐATN](https://drive.google.com/drive/folders/1YhsjHQvojnPEMmrr3sVlN51szCOcJ4zK). Chuẩn bị dữ liệu, feature và checkpoint theo đường dẫn gốc trong manifest. Xem lại cờ thực thi trước khi chạy. Hồ sơ giữ kết quả đã lưu và chỉ được kiểm tra tĩnh trong lần đóng gói.

- **Task_C/04_Tai_lap_dev** chứa bộ notebook C nguyên bản từ dev, đã dọn output. Xem [hướng dẫn](Task_C/04_Tai_lap_dev/README.md). Các bản đã chạy ở `01_Polyvore` và kết quả ở `03_Ket_qua` vẫn được giữ nguyên.
