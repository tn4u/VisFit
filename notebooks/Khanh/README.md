# Notebook của Khanh – VisFit

Thư mục tổng hợp 36 notebook A/B, đổi tên theo công việc. Các notebook được chép nguyên nội dung từ repo, workspace daweek và Downloads; nguồn gốc vẫn giữ nguyên. Không chạy lại huấn luyện hoặc đánh giá trong lần tổng hợp này.

## Quy ước tên và tuần

- `wX_`: tuần X, đối chiếu nội dung báo cáo/nhật ký; không dùng ngày tải file để suy ra tuần.
- `A` / `B`: nhánh thuật toán; các số `01`, `02`, `03` chỉ thứ tự bước trong cùng pipeline.
- `Template`: bản chuẩn bị hoặc bản cấu hình khác còn được giữ vì code khác bản đã lưu output.
- Không có `wX_`: chưa đủ căn cứ xác định tuần. Đây vẫn là notebook liên quan, không phải đã bỏ sót.
- `Legacy`: protocol cũ. Không dùng lẫn số liệu với Clean Final hoặc official-val.

Có mâu thuẫn lịch sử: nhóm E1 được bản Word cũ ghi tuần 7, nhưng PDF đã nộp `42_10_523H0146_Baocaodoan.pdf` có tiêu đề và ô “Tuần thực hiện” là tuần 8 (header vẫn còn chữ tuần 7). Thư mục này dùng `w8_` theo nội dung chính của PDF và ghi chú trong manifest. Tên notebook A tuần 4 được giữ theo nhật ký và PDF tuần 4; không suy theo tên bản tải cũ ghi tuần 5.

## Danh mục

| Notebook | Tuần | Công việc | Output nguồn |
|---|---:|---|---|
| [w2_A_01_ParsingCrop_and_FashionCLIP_Embeddings.ipynb](w2_A_01_ParsingCrop_and_FashionCLIP_Embeddings.ipynb) | 2 | Khảo sát parsing, crop quần áo và trích xuất Fashion-CLIP Original/Cropped. | Có |
| [w3_A_01_FourBaseline_ImageEmbeddings.ipynb](w3_A_01_FourBaseline_ImageEmbeddings.ipynb) | 3 | Trích xuất embedding ResNet50, EfficientNet-B0, VGG16 và ViT-B/16. | Có |
| [w3_A_02_InShop_GroundTruth_and_QueryGallery.ipynb](w3_A_02_InShop_GroundTruth_and_QueryGallery.ipynb) | 3 | Ánh xạ In-shop, tạo query/gallery/ground truth và lọc query thiếu positive. | Có |
| [w4_A_01_FAISS_FiveEncoders_and_ParsingCrop_Ablation.ipynb](w4_A_01_FAISS_FiveEncoders_and_ParsingCrop_Ablation.ipynb) | 4 | So sánh năm encoder bằng FAISS và ablation ảnh gốc/parsing crop. | Có |
| [w4_A_02_FashionCLIP_InShop_FineTune_and_Evaluate.ipynb](w4_A_02_FashionCLIP_InShop_FineTune_and_Evaluate.ipynb) | 4 | Fine-tune Fashion-CLIP bằng metric learning; so pretrained/FT trên official In-shop. | Có |
| [w6_A_01_InShop_BBox_FineTune_Ablation.ipynb](w6_A_01_InShop_BBox_FineTune_Ablation.ipynb) | 6 | Thử fine-tune ảnh crop official bounding box và so với Original. | Có lỗi/ngắt chạy |
| [w8_B_E1_01_BranchAFT_ImageFeatures_Template.ipynb](w8_B_E1_01_BranchAFT_ImageFeatures_Template.ipynb) | 8 | Bản chuẩn bị: trích xuất đặc trưng ảnh FashionIQ bằng encoder Branch A FT. | Chưa lưu |
| [w8_B_E1_01_BranchAFT_ImageFeatures.ipynb](w8_B_E1_01_BranchAFT_ImageFeatures.ipynb) | 8 | Bản có output trích xuất reference patch và target embedding bằng Branch A FT. | Có |
| [w8_B_E1_02_Protocol_and_XAA_Train_Template.ipynb](w8_B_E1_02_Protocol_and_XAA_Train_Template.ipynb) | 8 | Bản chuẩn bị split theo target ID và training XAA cho E1. | Chưa lưu |
| [w8_B_E1_02_Protocol_and_XAA_Train.ipynb](w8_B_E1_02_Protocol_and_XAA_Train.ipynb) | 8 | Bản có output split Train/Internal Val/Clean Final và train XAA E1. | Có |
| [w8_B_E1_03_Clean_Final_Evaluation_Template.ipynb](w8_B_E1_03_Clean_Final_Evaluation_Template.ipynb) | 8 | Bản chuẩn bị evaluator Global/category-aware cho E1. | Chưa lưu |
| [w8_B_E1_03_Clean_Final_Evaluation.ipynb](w8_B_E1_03_Clean_Final_Evaluation.ipynb) | 8 | Bản có output final E1: Global R@10 khoảng 23,09%. | Có |
| [w9_B_TextDelta_01_Prepare_VisualFeatures.ipynb](w9_B_TextDelta_01_Prepare_VisualFeatures.ipynb) | 9 | Chuẩn bị visual delta, eligibility mask và kiểm tra protocol. | Chưa lưu |
| [w9_B_TextDelta_02_Frozen_and_PartialFT_Train.ipynb](w9_B_TextDelta_02_Frozen_and_PartialFT_Train.ipynb) | 9 | Huấn luyện bốn text encoder × hai chế độ frozen/Partial FT. | Chưa lưu |
| [w9_B_TextDelta_03_Final_Evaluation.ipynb](w9_B_TextDelta_03_Final_Evaluation.ipynb) | 9 | Đánh giá độc lập các checkpoint text-to-delta. | Chưa lưu |
| [w9_B_TextDelta_AllInOne_Template.ipynb](w9_B_TextDelta_AllInOne_Template.ipynb) | 9 | Bản all-in-one chuẩn bị visual delta, training và evaluation. | Chưa lưu |
| [w9_B_TextDelta_FourEncoders_Train.ipynb](w9_B_TextDelta_FourEncoders_Train.ipynb) | 9 | Bản textencoder có output huấn luyện và kiểm tra tám cấu hình. | Có lỗi/ngắt chạy |
| [w9_B_TextDelta_EvaluationOnly_Template.ipynb](w9_B_TextDelta_EvaluationOnly_Template.ipynb) | 9 | Bản evaluation-only đầy đủ chú thích/đường dẫn cấu hình. | Chưa lưu |
| [w9_B_TextDelta_EvaluationOnly.ipynb](w9_B_TextDelta_EvaluationOnly.ipynb) | 9 | Bản texteval có output đánh giá tám checkpoint. | Có |
| [w10_B_E2E3_01_PartialFT_TextFeatures_DetailedAudit.ipynb](w10_B_E2E3_01_PartialFT_TextFeatures_DetailedAudit.ipynb) | 10 | Trích xuất text Partial FT với kiểm tra provenance/alignment chi tiết. | Chưa lưu |
| [w10_B_E2E3_01_PartialFT_TextFeatures_Lean.ipynb](w10_B_E2E3_01_PartialFT_TextFeatures_Lean.ipynb) | 10 | Biến thể gọn của pipeline trích xuất text Partial FT, code khác bản DetailedAudit. | Chưa lưu |
| [w10_B_E2E3_02_XAA_Train.ipynb](w10_B_E2E3_02_XAA_Train.ipynb) | 10 | Huấn luyện độc lập XAA E2/E3 trên cùng split và text Partial FT. | Chưa lưu |
| [w10_B_E2E3_03_Clean_Final_Evaluation_Template.ipynb](w10_B_E2E3_03_Clean_Final_Evaluation_Template.ipynb) | 10 | Bản evaluator E2/E3 chưa điền đường dẫn và chưa lưu output. | Chưa lưu |
| [w10_B_E2E3_03_Clean_Final_Evaluation.ipynb](w10_B_E2E3_03_Clean_Final_Evaluation.ipynb) | 10 | Bản evaluator E2/E3 có output; E2 Global R@10 khoảng 32,42%. | Có |
| [w10_B_E0_Clean_Final_Evaluation_Template.ipynb](w10_B_E0_Clean_Final_Evaluation_Template.ipynb) | 10 | Bản evaluator E0 dùng đường dẫn chuẩn bị của pipeline kiểm soát. | Chưa lưu |
| [w10_B_E0_Clean_Final_Evaluation.ipynb](w10_B_E0_Clean_Final_Evaluation.ipynb) | 10 | Bản có output đánh giá lại E0; Global R@10 khoảng 32,07%. | Có |
| [w12_B_E2_FullDVR_XAA_Train_and_Evaluate.ipynb](w12_B_E2_FullDVR_XAA_Train_and_Evaluate.ipynb) | 12 | MR → SR → XAA trên E2; giữ bản đã lưu output. | Có |
| [w12_B_E2_MR_Only_XAA_Train_and_Evaluate.ipynb](w12_B_E2_MR_Only_XAA_Train_and_Evaluate.ipynb) | 12 | MR-only trước XAA trên E2; giữ bản đã lưu output. | Có |
| [w12_B_E2_AdapterEOS_then_FullDVR_XAA_Template.ipynb](w12_B_E2_AdapterEOS_then_FullDVR_XAA_Template.ipynb) | 12 | Bản chuẩn bị hai giai đoạn: train Adapter EOS, sau đó frozen adapter + Full DVR + XAA. | Chưa lưu |
| [w12_B_E2_AdapterEOS_then_FullDVR_XAA.ipynb](w12_B_E2_AdapterEOS_then_FullDVR_XAA.ipynb) | 12 | Bản có output hai giai đoạn Adapter EOS rồi Adapter + Full DVR + XAA; không phải full layerwise FashionERN TME. | Có |
| [B_E0_01_Pretrained_ImageFeatures.ipynb](B_E0_01_Pretrained_ImageFeatures.ipynb) | Chưa rõ | Đối chứng E0: trích xuất đặc trưng ảnh pretrained theo pipeline kiểm soát. | Chưa lưu |
| [B_E0_02_Controlled_XAA_Train.ipynb](B_E0_02_Controlled_XAA_Train.ipynb) | Chưa rõ | Đối chứng E0: train XAA trên split cố định; chưa xác định riêng tuần huấn luyện. | Chưa lưu |
| [B_E0_NoFT_Unified_XAA_Train_and_Evaluate.ipynb](B_E0_NoFT_Unified_XAA_Train_and_Evaluate.ipynb) | Chưa rõ | Biến thể Colab No-FT/unified có output train và final E0; khác pipeline E0 ba notebook. | Có |
| [B_Legacy_XAA_Baseline_Train.ipynb](B_Legacy_XAA_Baseline_Train.ipynb) | Chưa rõ | XAA baseline ban đầu với protocol cũ; không trộn số liệu với Clean Final/official-val. | Có |
| [B_Legacy_XAA_B0_Train_and_FAISS_Benchmark.ipynb](B_Legacy_XAA_B0_Train_and_FAISS_Benchmark.ipynb) | Chưa rõ | Baseline B0 với split-gallery cũ và benchmark FAISS Flat/HNSW. | Có |
| [B_Legacy_XAA_Interactive_Demo.ipynb](B_Legacy_XAA_Interactive_Demo.ipynb) | Chưa rõ | Demo notebook dùng XAA baseline cũ với ảnh + mô tả. | Có |

## Cách dùng và giới hạn

- Ưu tiên notebook có output khi cần đọc lại kết quả. Có output không mặc nhiên chứng minh toàn bộ notebook đã chạy hết; kiểm tra execution count và lỗi lưu trong chính notebook.
- Notebook BBox tuần 6 hiện lưu `KeyboardInterrupt`, phần log dừng sau epoch 1. Giữ nguyên để phản ánh đúng bản tải tìm thấy; không gọi đây là notebook đã chạy đầy đủ kết quả BBox trong báo cáo.
- Bản code trùng hoàn toàn được gom về bản có output phù hợp. Tất cả đường dẫn nguồn tương đương nằm trong `notebook_manifest.json` / `.csv`. Các biến thể khác code được giữ riêng, không tự ghép cell hay chèn output giữa các phiên chạy.
- Code, đường dẫn Kaggle/Colab, output và metadata trong notebook không được chỉnh. Muốn chạy lại phải gắn đúng dataset/checkpoint và cấu hình lại đường dẫn theo môi trường.
- Các bước local dùng script Python (ví dụ official-val/full-train Branch B, thử seed và build embedding cho web) không được biến thành notebook mới trong đợt này. Thư mục này tổng hợp notebook hiện có, không thay thế toàn bộ artifact của dự án.
- Notebook mang tên Tuấn và các notebook nhóm C/Polyvore chưa được đưa vào phạm vi A/B này. Danh sách nguồn đã loại nằm trong manifest.

## Đối chiếu nguồn

`primary_source` và `equivalent_code_sources` dùng nhãn gốc `repo:`, `daweek:`, `downloads:` hoặc `test:` thay vì gắn cứng đường dẫn máy. Các nhãn này chỉ giúp truy lại nguồn; notebook có thể đọc bình thường sau khi chuyển cả thư mục.

SHA-256 trong manifest là checksum của notebook đã chép. Mỗi notebook được kiểm tra đọc được JSON, có cấu trúc cell hợp lệ và trùng nguyên byte với nguồn. Đây là kiểm tra đóng gói, không phải chạy lại mô hình.
