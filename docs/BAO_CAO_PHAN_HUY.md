# BẢN THẢO BÁO CÁO – PHẦN CỦA HUY (H07)

> **Lưu ý:** Tài liệu này bám sát phân công tại mục 7 của [WORKLOG.md](../WORKLOG.md). Các phần cần số liệu thực nghiệm thật (`H01`, `H04`, `H05`) được đánh dấu `[CHỜ SỐ LIỆU THỰC NGHIỆM]` và chỉ điền sau khi chạy trên dataset thật.

---

## 1. Giới thiệu (Phần Huy: Mục tiêu & Ứng dụng)

### 1.1. Đặt vấn đề
Nhận dạng tiền tệ Việt Nam qua ảnh là bài toán phân loại ảnh thực tế, hỗ trợ người khiếm thị, máy kiểm đếm thông minh, hệ thống thanh toán tự động và các ứng dụng trợ lý thị giác trên thiết bị di động. Tiền polymer Việt Nam hiện hành có 6 mệnh giá phổ biến (`10.000`, `20.000`, `50.000`, `100.000`, `200.000`, `500.000` đồng) với đặc trưng khác biệt về màu sắc chủ đạo, hoa văn và kích thước, tuy nhiên trong điều kiện chụp thực tế ảnh thường chịu ảnh hưởng của ánh sáng yếu, chói sáng, nhiễu cảm biến, góc nghiêng và nền phức tạp.

### 1.2. Mục tiêu đề tài
- Xây dựng hệ thống nhận dạng mệnh giá tiền polymer Việt Nam từ ảnh đầu vào (phạm vi cơ bản: 1 tờ tiền/ảnh, không xét nhận diện tiền giả).
- Kết hợp các kỹ thuật xử lý ảnh số truyền thống (chuẩn hóa kích thước giữ tỉ lệ, lọc khử nhiễu không gian, cân bằng độ sáng/tương phản, phân vùng khi phù hợp) với mạng nơ-ron tích chập (CNN).
- Đánh giá định lượng ảnh hưởng của từng phương pháp tiền xử lý lên độ chính xác phân loại và độ bền vững của mô hình trước thay đổi ánh sáng/nhiễu.
- Xây dựng ứng dụng demo trực quan bằng Streamlit cho phép tải ảnh, quan sát các bước xử lý trung gian, xem mệnh giá dự đoán và độ tin cậy.

---

## 2. Tổng quan lý thuyết (Phần Huy: Ảnh số, Lọc không gian, Histogram)

### 2.1. Biểu diễn ảnh số và không gian màu
- **Ảnh số (Digital Image):** Biểu diễn dưới dạng ma trận 2 chiều (ảnh xám) hoặc tensor 3 chiều `H × W × C` (ảnh màu). Với ảnh màu 8-bit, mỗi điểm ảnh (pixel) tại kênh màu nhận giá trị nguyên trong `[0, 255]`.
- **Không gian màu RGB vs BGR:** OpenCV đọc ảnh mặc định theo thứ tự kênh `BGR`, do đó cần chuyển đổi sang `RGB` ngay ở bước đầu pipeline để đồng nhất với hiển thị và chuẩn hóa tensor đầu vào cho PyTorch.
- **Không gian màu `YCrCb` và `LAB`:** Tách riêng kênh độ sáng (`Y` hoặc `L`) khỏi các kênh sắc độ (`Cr, Cb` hoặc `a, b`). Điều này đặc biệt quan trọng với tiền Việt Nam vì màu sắc là đặc trưng phân biệt mệnh giá mạnh; xử lý cân bằng sáng trên kênh `Y`/`L` giúp tăng tương phản mà không làm biến dạng màu gốc của tờ tiền.

### 2.2. Chuẩn hóa kích thước giữ tỉ lệ (Resize with Padding)
Ảnh thu thập từ nhiều nguồn có kích thước và tỉ lệ khung hình khác nhau. Thay vì kéo giãn trực tiếp làm méo hình dạng tờ tiền, pipeline áp dụng phép co giãn đồng tỉ lệ theo cạnh giới hạn:

```text
scale = min(target_w / w, target_h / h)
new_w = round(w * scale), new_h = round(h * scale)
```

Sau đó thêm viền đệm (padding) đều hai phía để đưa về kích thước cố định `224 × 224` phục vụ huấn luyện theo batch.

### 2.3. Lọc không gian (Spatial Filtering)
- **Lọc Gaussian (`GaussianBlur`):** Nhân chập ảnh với hạt nhân (kernel) phân bố chuẩn 2D (ví dụ `5 × 5`). Bộ lọc làm mịn vùng chuyển tiếp và giảm hiệu quả nhiễu Gauss (nhiễu nhiệt cảm biến khi chụp thiếu sáng), đổi lại có thể làm mờ nhẹ biên chi tiết nếu kích thước kernel quá lớn.
- **Lọc Trung vị (`medianBlur`):** Thay giá trị tâm bằng trung vị các điểm ảnh trong cửa sổ `k × k` (ví dụ `k = 5`). Ưu điểm nổi bật là khử rất tốt nhiễu xung / nhiễu muối tiêu (salt-and-pepper) trong khi vẫn bảo toàn biên cạnh tốt hơn bộ lọc trung bình tuyến tính.

### 2.4. Cân bằng Histogram và CLAHE
- **Cân bằng Histogram toàn cục (`equalizeHist`):** Phân bố lại hàm mật độ xác suất mức xám (CDF) trên kênh `Y` của không gian `YCrCb` để kéo dãn dải tương phản toàn ảnh.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Chia ảnh thành các ô cục bộ (ví dụ `8 × 8`) và giới hạn ngưỡng cắt đỉnh histogram (`clipLimit = 2.0`) trên kênh `L` của `LAB`, giúp cải thiện chi tiết ở vùng tối mà tránh khuếch đại nhiễu quá mức ở vùng đồng nhất.

---

## 3. Bài toán và Dataset (Phần Huy: Nguồn, Nhãn, Thống kê)

- **Nguồn dữ liệu:** Lấy đủ 9 mệnh giá tiền tệ Việt Nam (`1.000` → `500.000` VNĐ) từ bộ dữ liệu công khai Kaggle *Vietnam Money CCCD Classification Dataset* (`archive.zip`, loại bỏ lớp không thuộc phạm vi là `cccd`).
- **Định dạng & kích thước:** Toàn bộ `15.345/15.345` ảnh đều hợp lệ, định dạng `.jpg`, 3 kênh màu (RGB), độ phân giải `512–640 × 512–640` pixel.
- **Quy trình lập manifest (`H01`):** Quét ảnh hợp lệ bằng `experiments/prepare_manifest.py`, kiểm tra file hỏng, gán `class_id` và `group_id` để phục vụ chia tập không rò rỉ dữ liệu ở bước `Q01`. Kết quả lưu tại `data/manifest.csv` và `results/dataset_stats_h01.json`.

| Mệnh giá (VNĐ) | `class_id` | Số ảnh hợp lệ | Tỉ lệ (%) |
|---|---:|---:|---:|
| 1.000 | 0 | 2.251 | 14,67% |
| 2.000 | 1 | 1.799 | 11,72% |
| 5.000 | 2 | 1.344 | 8,76% |
| 10.000 | 3 | 1.714 | 11,17% |
| 20.000 | 4 | 1.493 | 9,73% |
| 50.000 | 5 | 1.386 | 9,03% |
| 100.000 | 6 | 1.563 | 10,19% |
| 200.000 | 7 | 2.157 | 14,06% |
| 500.000 | 8 | 1.638 | 10,67% |
| **Tổng cộng** | — | **15.345** | **100,00%** |

- **Nhận xét dữ liệu:** Phân bố 9 lớp tương đối cân bằng (lớp ít nhất `5.000` có 1.344 ảnh, lớp nhiều nhất `1.000` có 2.251 ảnh, tỉ lệ max/min ≈ 1,67). Ảnh minh họa trước/sau cho cả 9 mệnh giá đã được xuất tại `results/h02_preprocessing_samples/`.

---

## 4. Phương pháp và Mô hình (Phần Huy: Tiền xử lý, CNN-A, Training)

### 4.1. Pipeline tiền xử lý (`src/preprocessing/transforms.py`)
Giao diện chuẩn hóa `preprocess(image_rgb, variant, image_size, segmentation_fn=None)` thực hiện tuần tự:
1. Kiểm tra ảnh RGB 3 kênh `uint8`.
2. (Tùy chọn) Gọi hàm phân vùng `segmentation_fn` nếu được kích hoạt.
3. Áp dụng biến thể tiền xử lý: `baseline` (không lọc), `gaussian`, `median`, `hist_eq`, hoặc `clahe`.
4. `resize_with_padding` về `(224, 224)` và lưu lại toàn bộ ảnh trung gian phục vụ trực quan hóa.
5. Chuyển sang tensor `(3, 224, 224)` bằng `to_normalized_tensor` (chia `255.0` và chuẩn hóa theo `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)` **đúng một lần**).

### 4.2. Kiến trúc mạng cơ sở CNN-A (`src/models/baseline.py`)
Mô hình `CNNBaseline` gồm 3 khối tích chập trích xuất đặc trưng nối tiếp `AdaptiveAvgPool2d` và bộ phân loại tuyến tính:

| Tầng | Cấu hình | Kích thước đầu ra |
|---|---|---|
| Input | Ảnh RGB chuẩn hóa | `(B, 3, 224, 224)` |
| Block 1 | `Conv2d(3→32, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `(B, 32, 112, 112)` |
| Block 2 | `Conv2d(32→64, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `(B, 64, 56, 56)` |
| Block 3 | `Conv2d(64→128, k=3, p=1)` + `ReLU` + `MaxPool2d(2)` | `(B, 128, 28, 28)` |
| Global Pool | `AdaptiveAvgPool2d((1, 1))` + `Flatten` | `(B, 128)` |
| Classifier | `Linear(128→64)` + `ReLU` + `Linear(64→9)` | `(B, 9)` |

### 4.3. Quy trình huấn luyện dùng chung (`src/training/trainer.py`)
- Cố định seed (`seed = 42`) cho `random`, `numpy`, `torch` để đảm bảo khả năng tái lập.
- Hàm mất mát: `CrossEntropyLoss`; bộ tối ưu: `Adam` (`lr = 1e-3`, `weight_decay = 1e-4`).
- Lưu checkpoint tốt nhất `best.pt` dựa trên `val_acc` cao nhất (phá vỡ hòa theo `val_loss` nhỏ nhất), đồng thời ghi lịch sử từng epoch ra `history.csv` và `history.json`.

---

## 5. Thí nghiệm, Kết quả và So sánh (Phần Huy: E01–E04, E07a)

- **Thực nghiệm so sánh tiền xử lý (`E01–E04`):** `[CHỜ SỐ LIỆU THỰC NGHIỆM – điền Accuracy, Precision, Recall, F1, Confusion Matrix và phân tích lỗi sau khi có data/split.csv từ Q01]`
- **Đánh giá độ bền ánh sáng & nhiễu (`E07a`):** `[CHỜ SỐ LIỆU THỰC NGHIỆM – chạy experiments/robustness_lighting_noise.py trên tập test sau khi chốt mô hình]`

---

## 6. Demo ứng dụng (Phần Huy: Giao diện Streamlit `app/app.py`)

Ứng dụng web xây dựng bằng Streamlit cho phép:
- Tải ảnh `.jpg`, `.jpeg`, `.png` và kiểm tra lỗi file ảnh hỏng.
- Chọn biến thể tiền xử lý (`baseline`, `gaussian`, `median`, `hist_eq`, `clahe`).
- Hiển thị song song ảnh gốc, kết quả dự đoán (mệnh giá + độ tin cậy) và lưới các ảnh xử lý trung gian.
- `[CHỜ ẢNH CHỤP DEMO THẬT – bổ sung ảnh chụp màn hình khi ghép xong src/inference.py của Q06]`
