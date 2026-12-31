# Nhận dạng tiền tệ Việt Nam qua ảnh

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

## 1. Giới thiệu

- **Môn học:** Xử lý ảnh số – HCMUTE
- **Đề tài 11:** Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh
- **Bài toán:** Phân loại ảnh (Image Classification)
- **Trạng thái:** Đang khởi tạo và triển khai

Đồ án hướng đến xây dựng hệ thống nhận dạng mệnh giá tiền Việt Nam từ ảnh, kết hợp các kỹ thuật xử lý ảnh truyền thống đã học với mạng nơ-ron tích chập (CNN). Ứng dụng dự kiến cho phép tải ảnh, hiển thị các bước xử lý trung gian, mệnh giá dự đoán và độ tin cậy của mô hình.

## 2. Mục tiêu và phạm vi

- Khảo sát và xây dựng bộ dữ liệu ảnh tiền Việt Nam.
- Áp dụng tiền xử lý, tăng cường ảnh và phân vùng khi phù hợp.
- Xây dựng CNN cơ sở (CNN-A) và CNN cải tiến (CNN-B).
- Đánh giá, so sánh mô hình và các phương pháp tiền xử lý.
- Xây dựng ứng dụng demo bằng Streamlit.

Các mệnh giá chính thức đã chốt sau khi khảo sát dataset (**9 lớp**, bỏ lớp `cccd`): **1.000, 2.000, 5.000, 10.000, 20.000, 50.000, 100.000, 200.000 và 500.000 đồng** (`15.345` ảnh `.jpg` RGB). Phạm vi cơ bản là một tờ tiền trong mỗi ảnh, không bao gồm nhận diện tiền giả.

## 3. Thành viên và phân công

| Thành viên | Trách nhiệm chính |
|---|---|
| Huy | Khảo sát dataset, tiền xử lý, CNN-A và training chung, thực nghiệm tiền xử lý, kiểm thử ánh sáng/nhiễu, giao diện Streamlit |
| Quân | Làm sạch và chia dataset, phân vùng, CNN-B, đánh giá mô hình, kiểm thử xoay/mờ, inference và tích hợp mô hình |

Cả hai cùng viết báo cáo, kiểm thử và review công việc của nhau. Chi tiết 16 nhiệm vụ, tiến độ, bàn giao và quy tắc phối hợp được quản lý tại [WORKLOG.md](WORKLOG.md).

## 4. Công nghệ dự kiến

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình |
| OpenCV, NumPy | Xử lý ảnh và dữ liệu |
| PyTorch | Xây dựng và huấn luyện CNN |
| scikit-learn | Đánh giá mô hình |
| Streamlit | Giao diện demo |
| Git, GitHub | Quản lý mã nguồn và phối hợp |

## 5. Pipeline dự kiến

```mermaid
flowchart TD
    A[Ảnh đầu vào] --> B[Đọc ảnh và chuẩn hóa kích thước]
    B --> C[Tiền xử lý và tăng cường ảnh]
    C --> D{Tách vùng phù hợp?}
    D -->|Có| E[Phân vùng và crop]
    D -->|Không| F[Giữ ảnh chưa tách vùng]
    E --> G[Chuẩn hóa tensor]
    F --> G
    G --> H[CNN phân loại]
    H --> I[Mệnh giá và độ tin cậy]
    I --> J[Hiển thị kết quả và ảnh trung gian]
```

Các bước tăng cường và phân vùng là phương án thử nghiệm, chỉ được giữ trong pipeline cuối nếu phù hợp với kết quả đánh giá.

## 6. Kiến thức xử lý ảnh áp dụng

| Nội dung bài giảng | Kỹ thuật dự kiến |
|---|---|
| Digital Image Fundamentals | Pixel, kênh màu, resize |
| Spatial Filtering | Gaussian, Median, cân bằng histogram |
| Frequency Domain | Lọc thông thấp (tùy chọn) |
| Morphological Image Processing | Erosion, Dilation, Opening, Closing |
| Image Segmentation | Canny, Otsu, tách vùng tờ tiền |
| OpenCV | Đọc ảnh, chuyển màu, lọc, mask và crop |

CNN và các công cụ học sâu là kiến thức bổ sung. Không bắt buộc sử dụng toàn bộ kỹ thuật nếu không phù hợp.

## 7. Cấu trúc thư mục

```text
Tien_Te_Viet_Nam/
├── app/                  # Giao diện ứng dụng
├── data/                 # Dataset local và thông tin dữ liệu
├── docs/                 # Tài liệu và bản thảo báo cáo
├── experiments/          # Các chương trình thực nghiệm
├── results/              # Bảng, biểu đồ và ảnh kết quả
├── src/
│   ├── evaluation/       # Đánh giá mô hình
│   ├── models/           # Kiến trúc CNN
│   ├── preprocessing/   # Tiền xử lý ảnh
│   ├── segmentation/    # Phân vùng ảnh
│   └── training/        # Huấn luyện mô hình
├── tests/                # Kiểm thử
├── .gitignore
├── README.md
├── WORKLOG.md            # Phân công và tiến độ
└── requirements.txt
```

## 8. Khởi tạo môi trường

Clone repository:

```powershell
git clone https://github.com/thanhhuylongtoan1597-ai/Tien_Te_Viet_Nam.git
cd Tien_Te_Viet_Nam
```

Tạo môi trường Python riêng:

```powershell
python -m venv .venv
```

Sau khi nhóm chốt phiên bản Python và cập nhật `requirements.txt`, cài thư viện bằng:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Hiện tại hướng dẫn chuẩn bị dataset, huấn luyện và chạy demo chưa hoàn thành; sẽ được bổ sung khi các module tương ứng được nghiệm thu.

## 9. Dataset và thực nghiệm

- Nguồn dataset, số lượng ảnh, phân bố lớp: Chưa xác định.
- Tỷ lệ train/validation/test dự kiến: 70/15/15.
- Augmentation chỉ áp dụng trên tập train; tránh rò rỉ dữ liệu giữa các tập.
- Chỉ số đánh giá dự kiến: Accuracy, Precision, Recall, F1-score, confusion matrix, loss và accuracy theo epoch.
- So sánh CNN-A, CNN-B, các biến thể tiền xử lý và độ bền với ánh sáng, nhiễu, góc xoay, độ mờ.
- Kết quả thực nghiệm: Chưa hoàn thành.

## 10. Quy trình làm việc chung

Mỗi nhiệm vụ được thực hiện trên một nhánh riêng từ `main` mới nhất. Ví dụ:

```powershell
git switch main
git pull origin main
git switch -c feature/h01-dataset
```

Sau khi hoàn thành, commit, push và tạo Pull Request để thành viên còn lại review trước khi merge. Không commit trực tiếp vào `main`. Không đưa dataset lớn, checkpoint lớn, môi trường ảo hoặc thông tin bí mật lên GitHub. Cập nhật trạng thái và minh chứng trong Worklog sau khi nghiệm thu.

## 11. Tiến độ dự kiến

- [ ] M1 – Khảo sát và chuẩn bị dataset
- [ ] M2 – Tiền xử lý, phân vùng và xây dựng mô hình
- [ ] M3 – Thực nghiệm và đánh giá
- [ ] M4 – Tích hợp ứng dụng demo
- [ ] M5 – Hoàn thiện báo cáo và nghiệm thu

Theo dõi chi tiết tại [Worklog của nhóm](WORKLOG.md).

## 12. Tài liệu và báo cáo

Đồ án bám sát slide bài giảng, yêu cầu đồ án cuối kỳ và phiếu chấm điểm của giảng viên. Báo cáo cuối dự kiến tối thiểu 40 trang không tính phụ lục, có hình minh họa, mô tả thuật toán, kết quả thực nghiệm và tài liệu tham khảo theo chuẩn IEEE.

Danh sách nguồn dataset, tài liệu tham khảo cụ thể và hướng dẫn tái lập kết quả sẽ được bổ sung trong quá trình triển khai.
