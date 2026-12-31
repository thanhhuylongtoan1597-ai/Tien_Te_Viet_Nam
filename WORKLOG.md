# WORKLOG – ĐỒ ÁN XỬ LÝ ẢNH SỐ

**Đề tài 11:** Ứng dụng nhận dạng tiền tệ Việt Nam qua ảnh  
**Nhóm:** Huy – Quân  
**Repository:** [Tien_Te_Viet_Nam](https://github.com/thanhhuylongtoan1597-ai/Tien_Te_Viet_Nam)  
**Phiên bản:** 2.0 – Kế hoạch phân công  


## 1. Mục tiêu và phạm vi

- Nhận dạng mệnh giá từ ảnh một tờ tiền Việt Nam; hiển thị ảnh gốc, ảnh trung gian, nhãn và độ tin cậy dự đoán.
- Chốt **9 lớp tiền tệ Việt Nam** sau khi khảo sát dataset: 1.000, 2.000, 5.000, 10.000, 20.000, 50.000, 100.000, 200.000 và 500.000 đồng (`15.345` ảnh hợp lệ).
- Công nghệ dự kiến: Python, OpenCV, NumPy, PyTorch, scikit-learn, Streamlit.
- Pipeline: đọc ảnh → chuẩn hóa → tăng cường/tách vùng nếu phù hợp → CNN → dự đoán → hiển thị.
- Không mở rộng sang nhận diện tiền giả hoặc nhiều tờ tiền trong phạm vi cơ bản.

## 2. Phân công và tiến độ

Mỗi người có 8 task chính; mỗi task có mức công sức tương đối từ 1–5 (không phải điểm của thầy). Tổng dự kiến mỗi người 30 đơn vị. Mức công sức sẽ được rà lại sau khi khảo sát dataset và chạy thử. Người còn lại review mọi task. Tất cả task dưới đây chưa có minh chứng nghiệm thu.

| ID | Người làm | Nhiệm vụ | Độ khó | Công sức | Trạng thái | PR / minh chứng |
|---|---|---|---|---:|---|---|
| H01 | Huy | Khảo sát, thu thập, gán nhãn, thống kê dataset | Trung bình | 3 | Chờ review | `data/manifest.csv` (`15.345/15.345` ảnh `.jpg` RGB hợp lệ, 9 lớp `1.000`–`500.000` VNĐ), `results/dataset_stats_h01.json`; chờ Quân xác nhận nhãn |
| Q01 | Quân | Làm sạch, chia dữ liệu, kiểm tra rò rỉ và augmentation | Trung bình | 3 | Chưa hoàn thành | — |
| H02 | Huy | Resize, chuẩn hóa, Gaussian, Median, cân bằng histogram | Khó | 5 | Chờ review | `src/preprocessing/`, `experiments/visualize_preprocessing.py`, 9 ảnh mẫu `results/h02_preprocessing_samples/`, pytest PASS |
| Q02 | Quân | Canny, Otsu, morphology, tách vùng tiền | Khó | 5 | Chưa hoàn thành | — |
| H03 | Huy | CNN-A cơ sở và quy trình huấn luyện dùng chung | Khó | 5 | Đang làm | `feature/h03-baseline-training` (`main` `684f866`): đã xong `CNNBaseline`, `CurrencyDataset`, `train_model`, smoke test PASS; chờ `split.csv` (`Q01`) để train thật |
| Q03 | Quân | CNN-B cải tiến và tích hợp vào quy trình huấn luyện | Khó | 5 | Chưa hoàn thành | — |
| H04 | Huy | Thực nghiệm so sánh tiền xử lý và phân tích lỗi | Khó | 4 | Chưa hoàn thành | — |
| Q04 | Quân | Thực nghiệm so sánh kiến trúc và tổng hợp metrics | Khó | 4 | Chưa hoàn thành | — |
| H05 | Huy | Đánh giá độ bền với ánh sáng và nhiễu | Trung bình | 3 | Đang làm | `feature/h05-robustness-lighting-noise` (`main` `684f866`): đã xong script sinh ảnh ánh sáng/nhiễu; chờ `split.csv` & model cuối |
| Q05 | Quân | Đánh giá độ bền với góc xoay và độ mờ | Trung bình | 3 | Chưa hoàn thành | — |
| H06 | Huy | Giao diện Streamlit và hiển thị ảnh trung gian | Trung bình | 3 | Đang làm | `feature/h06-streamlit-ui` (`main` `684f866`): đã xong `app/app.py` (chế độ xem trước); chờ `src/inference.py` (`Q06`) |
| Q06 | Quân | Module inference, tích hợp checkpoint và kiểm thử demo | Trung bình | 3 | Chưa hoàn thành | — |
| H07 | Huy | Viết báo cáo phần Huy, hình/bảng và chú thích | Trung bình | 4 | Đang làm | `feature/h07-report-draft` (`main` `684f866`): đã xong bản thảo lý thuyết `docs/BAO_CAO_PHAN_HUY.md`; chờ số liệu thực nghiệm |
| Q07 | Quân | Viết báo cáo phần Quân, tài liệu IEEE và thuật toán | Trung bình | 4 | Chưa hoàn thành | — |
| H08 | Huy | Review, kiểm thử tích hợp, chuẩn bị vấn đáp | Trung bình | 3 | Chưa hoàn thành | — |
| Q08 | Quân | Review, kiểm thử tái lập, chuẩn bị vấn đáp | Trung bình | 3 | Chưa hoàn thành | — |

**Tiến độ:** Huy 0/8 hoàn thành (6/8 đang làm – đã xong phần code nền & bản thảo); Quân 0/8; tổng 0/16. Cập nhật thủ công sau khi nghiệm thu.

## 3. Chi tiết nhiệm vụ và sản phẩm bàn giao

### H01 – Dataset (Huy)
- [x] Khảo sát nguồn dữ liệu thật, quyền sử dụng, số lớp, định dạng, kích thước, kênh màu, điều kiện chụp; ghi quy trình tự thu thập nếu có. *(Nguồn: Kaggle `Vietnam Money CCCD Classification Dataset`, lấy đủ 9 lớp `1000`–`500000`, bỏ `cccd`: 15.345 ảnh `.jpg` RGB, `512–640 × 512–640`.)*
- [x] Gán nhãn, thống kê phân bố lớp, ảnh mẫu, hạn chế dữ liệu (mất cân bằng, nền, ánh sáng, mặt trước/sau).
- Bàn giao: `data/manifest.csv`, `data/class_names.json`, mô tả nguồn và ảnh mẫu; Quân xác nhận nhãn và số lớp.

### Q01 – Chuẩn bị dataset (Quân)
- [ ] Kiểm tra ảnh lỗi, nhãn sai, ảnh trùng; chia train/validation/test dự kiến 70/15/15 theo lớp và nhóm ảnh gốc; thống kê số lượng thực tế.
- [ ] Augmentation chỉ trên train: xoay nhẹ, thay đổi sáng, nếu phù hợp; không biến đổi làm sai nhãn. Không để ảnh cùng nguồn chụp/ảnh tăng cường lọt sang tập khác.
- Bàn giao: `data/split.csv`, script chia dữ liệu và augmentation, seed, thống kê, ảnh minh họa. Huy kiểm tra chéo.

### H02 – Tiền xử lý (Huy)
- [x] Đọc ảnh, BGR→RGB, resize giữ tỉ lệ bằng padding; chốt kích thước cùng Quân; normalize tensor đúng một lần.
- [x] Cài Gaussian, Median, cân bằng histogram trên kênh sáng để giữ màu; giải thích kernel và tham số, chuẩn bị script `experiments/visualize_preprocessing.py` để lưu ảnh trước/sau khi có ảnh thật.
- Bàn giao: `src/preprocessing/`, các biến thể xử lý, ảnh trung gian và mô tả thuật toán; không ép dùng bộ lọc làm mất đặc trưng.

### Q02 – Phân vùng (Quân)
- [ ] Thử Canny hoặc Otsu; erosion, dilation, opening, closing để làm sạch mask; xác định vùng tờ tiền, crop nếu phù hợp.
- [ ] Có phương án dùng ảnh gốc khi tách vùng thất bại; giải thích ngưỡng, kernel và giới hạn.
- Bàn giao: `src/segmentation/`, ảnh biên/mask/crop, ví dụ thành công và thất bại; phối hợp Huy thống nhất đầu vào/ra.

### H03 – CNN-A và training (Huy)
- [x] Xây dựng CNN cơ sở Conv–ReLU–Pool, lớp phân loại K lớp; sơ đồ, kích thước tensor, số tham số.
- [ ] Viết quy trình train/validation dùng chung cho hai model, cấu hình epoch, batch size, optimizer, learning rate, seed; lưu checkpoint tốt nhất theo validation và log loss/accuracy. *(Đã xong code `src/training/`, smoke test PASS; chờ `split.csv` để train thực tế.)*
- Bàn giao: `src/models/baseline.py`, `src/training/`, config, checkpoint và log; kiểm tra một batch và train thực tế.

### Q03 – CNN-B (Quân)
- [ ] Xây dựng CNN cải tiến (thêm khối convolution, batch normalization hoặc dropout theo kết quả khảo sát); giải thích thay đổi và tham số.
- [ ] Tích hợp training chung, kiểm tra shape, chạy huấn luyện và lưu checkpoint/log; không thay đổi split để làm đẹp kết quả.
- Bàn giao: `src/models/improved.py`, sơ đồ, config, checkpoint, log; Huy chạy kiểm tra.

### H04 – Thực nghiệm tiền xử lý (Huy)
- [ ] So sánh CNN-A cơ sở với Gaussian, Median, histogram và crop/mask nếu phù hợp; giữ các điều kiện khác cố định.
- [ ] Ghi Accuracy, Precision, Recall, F1 (macro và theo lớp), confusion matrix, ảnh đúng/sai; giải thích ảnh hưởng của xử lý ảnh và chọn variant theo validation.
- Bàn giao: script trong `experiments/`, bảng, biểu đồ và nhận xét trong `results/`.

### Q04 – Thực nghiệm mô hình (Quân)
- [ ] So sánh CNN-A và CNN-B trên cùng preprocessing, sau đó CNN-B với variant được chọn; tổng hợp bảng so sánh giữa mô hình và tiền xử lý.
- [ ] Xây dựng module đánh giá dùng chung; lưu Accuracy, Precision, Recall, F1 macro/theo lớp, confusion matrix, thời gian suy luận, biểu đồ train/val loss và accuracy; phân tích lỗi.
- Bàn giao: `src/evaluation/`, bảng và biểu đồ thực nghiệm, ảnh đúng/sai. Chỉ đánh giá test chính thức sau khi chốt cấu hình bằng validation.

### H05 – Robustness ánh sáng/nhiễu (Huy)
- [ ] Tạo bộ kiểm tra thiếu sáng, thay đổi độ sáng, nhiễu ở mức cố định; lưu manifest và seed.
- [ ] So sánh baseline và pipeline cuối, ghi chỉ số và phân tích lỗi; không dùng ảnh kiểm tra để train.
- Bàn giao: ảnh mẫu, script, bảng kết quả theo điều kiện trong `results/`.

### Q05 – Robustness góc xoay/độ mờ (Quân)
- [ ] Tạo bộ kiểm tra xoay ảnh, làm mờ ở mức cố định; lưu manifest và seed.
- [ ] So sánh baseline và pipeline cuối trên cùng ảnh, ghi chỉ số và phân tích lỗi.
- Bàn giao: ảnh mẫu, script, bảng kết quả theo điều kiện trong `results/`.

### H06 – Giao diện (Huy)
- [ ] Streamlit cho phép upload JPG/PNG, hiển thị ảnh gốc, ảnh trung gian, mệnh giá và score; thông báo lỗi ảnh hỏng.
- [ ] Tích hợp hàm predict do Quân bàn giao; chạy thử với checkpoint thật.
- Bàn giao: `app/app.py`, ảnh demo, hướng dẫn sử dụng.

### Q06 – Inference (Quân)
- [ ] Viết hàm predict dùng đúng preprocessing, kích thước, class mapping và checkpoint; trả nhãn, score, ảnh trung gian.
- [ ] Kiểm tra ảnh hợp lệ, ảnh hỏng, thiếu sáng, nền phức tạp; cảnh báo khi score thấp nếu có ngưỡng đã kiểm chứng. Score không phải độ chính xác toàn bộ mô hình.
- Bàn giao: `src/inference.py`, cấu hình và đường dẫn checkpoint, hướng dẫn tích hợp, kết quả kiểm thử.

### H07 – Báo cáo (Huy)
- [ ] Viết phần được giao ở mục 7, giải thích thuật toán, tham số, kết quả thật và hạn chế; chuẩn hóa hình/bảng có số và chú thích.
- Bàn giao: bản thảo, hình, bảng, pseudo-code và nguồn trích dẫn của phần mình.

### Q07 – Báo cáo (Quân)
- [ ] Viết phần được giao ở mục 7, giải thích thuật toán, tham số, kết quả thật và hạn chế; tổng hợp trích dẫn IEEE, rà cấu trúc.
- Bàn giao: bản thảo, hình, bảng, pseudo-code và nguồn trích dẫn của phần mình.

### H08 – Nghiệm thu (Huy)
- [ ] Review task của Quân, kiểm tra pipeline từ ảnh đến kết quả, kiểm tra README và định dạng báo cáo; chuẩn bị vấn đáp phần mình.
- Bàn giao: checklist, PR review và ghi chú vấn đáp.

### Q08 – Nghiệm thu (Quân)
- [ ] Review task của Huy, chạy lại từ môi trường sạch, kiểm tra dữ liệu/checkpoint/metrics và trích dẫn; chuẩn bị vấn đáp phần mình.
- Bàn giao: checklist, PR review và ghi chú vấn đáp.

## 4. Kiến thức trong slide áp dụng

| Bài giảng | Huy | Quân |
|---|---|---|
| Lecture 01 – Introduction | Phân tích bài toán, pipeline | Phân tích đầu vào/ra, pipeline |
| Lecture 02 – Digital Image Fundamentals | Pixel, RGB, kích thước | Kênh màu, lấy mẫu, biến đổi hình học |
| Lecture 03 – Spatial Filtering | Histogram, Gaussian, Median | Giải thích lọc trước phát hiện biên |
| Lecture 04 – Frequency Domain | Lọc thông thấp (tùy chọn) | So sánh tác động lọc (tùy chọn) |
| Morphological Image Processing | Đánh giá ảnh sau hình thái | Co, giãn, mở, đóng |
| Image Segmentation | Đánh giá chất lượng vùng tách | Canny, Otsu, phân vùng |
| Giới thiệu OpenCV | Đọc ảnh, resize, lọc, chuyển màu | Mask, crop, biên, morphology |

CNN, PyTorch, Streamlit và các chỉ số đánh giá là kiến thức bổ sung; không coi là nội dung đã dạy trong slide. Không bắt buộc sử dụng tất cả kỹ thuật; lựa chọn dựa trên thực nghiệm.

## 5. Đối chiếu phiếu chấm điểm

| Tiêu chí | Điểm phiếu | Huy | Quân |
|---|---:|---|---|
| 1.1 Phân tích bài toán/pipeline | 20 | H01, H02 | Q01, Q02 |
| 1.2 Tiền xử lý/tăng cường | 20 | H02 | Q01, Q02 |
| 1.3 Kỹ thuật/mô hình chính | 30 | H03 | Q03 |
| 1.4 Cải tiến | 20 | H04 | Q02, Q03 |
| 1.5 Demo | 20 | H06 | Q06 |
| 2.1 Dataset | 20 | H01 | Q01 |
| 2.2 Thực nghiệm/metrics | 25 | H03, H04 | Q03, Q04 |
| 2.3 Phân tích đúng/sai | 20 | H04, H05 | Q04, Q05 |
| 2.4 So sánh baseline | 20 | H04 | Q04 |
| 2.5 Độ bền vững/ablation | 25 | H05 | Q05 |
| 3.1 Đủ nội dung | 25 | H07 | Q07 |
| 3.2 Quá trình nghiên cứu | 20 | H07 | Q07 |
| 3.3 Hình/bảng/thuật toán | 25 | H07 | Q07 |
| 3.4 Trích dẫn | 20 | H07 | Q07 |
| 3.5 Hình thức | 20 | H08 | Q08 |

Cả hai có sản phẩm riêng trong từng nhóm tiêu chí. Phiếu có 330 điểm trọng số và giới hạn 40 điểm/sinh viên/mục; bảng này không phải phân điểm cá nhân. Hỏi thầy cách ghi đồng thực hiện và quy đổi cho nhóm hai người.

## 6. Kế hoạch thực nghiệm

| Mã | Cấu hình | Chủ trì | Trạng thái |
|---|---|---|---|
| E01 | CNN-A + resize/normalize | Huy | Chưa hoàn thành |
| E02 | CNN-A + Gaussian hoặc Median (thử riêng) | Huy | Chưa hoàn thành |
| E03 | CNN-A + cân bằng histogram | Huy | Chưa hoàn thành |
| E04 | CNN-A + crop/mask nếu phù hợp | Huy, Quân hỗ trợ | Chưa hoàn thành |
| E05 | CNN-B + preprocessing như E01 | Quân | Chưa hoàn thành |
| E06 | CNN-B + variant tốt nhất trên validation | Quân | Chưa hoàn thành |
| E07a | Baseline và pipeline cuối: ánh sáng/nhiễu | Huy | Chưa hoàn thành |
| E07b | Baseline và pipeline cuối: xoay/mờ | Quân | Chưa hoàn thành |

Dùng cùng split, seed, kích thước và ngân sách huấn luyện hợp lý; ghi rõ mọi khác biệt. Chọn cấu hình bằng validation; khóa phương án trước khi đánh giá test. Không bịa số liệu. Nếu E04 không phù hợp, ghi lý do và kết quả khảo sát thay vì ép sử dụng.

## 7. Phân công báo cáo (dự kiến 48 trang, không tính phụ lục)

| Phần bắt buộc | Huy (trang) | Quân (trang) |
|---|---:|---:|
| 1. Giới thiệu | 2 – mục tiêu, ứng dụng | 1 – phạm vi |
| 2. Tổng quan lý thuyết | 4 – ảnh số, lọc, histogram | 4 – phân vùng, hình thái, CNN |
| 3. Bài toán và dataset | 3 – nguồn, nhãn, thống kê | 3 – làm sạch, split, augmentation |
| 4. Phương pháp/mô hình | 5 – tiền xử lý, CNN-A, training | 5 – tách vùng, CNN-B, inference |
| 5. Thí nghiệm/kết quả/so sánh | 5 – tiền xử lý, ánh sáng/nhiễu | 6 – mô hình, xoay/mờ, tổng hợp |
| 6. Demo ứng dụng | 3 – giao diện | 3 – tích hợp, kiểm thử |
| 7. Kết luận/hướng phát triển | 1 | 1 |
| 8. Tài liệu tham khảo IEEE | 1 | 1 |
| **Tổng dự kiến** | **24** | **24** |

Số trang là mục tiêu phân công, không phải yêu cầu riêng của thầy. Báo cáo cuối tối thiểu 40 trang, đủ 8 phần, đúng định dạng trường; hình/bảng có số và chú thích, có pseudo-code hoặc mô tả thuật toán, trích dẫn IEEE trong nội dung.

## 8. Quy tắc làm việc chung

1. Không commit trực tiếp vào `main` sau khi khởi tạo. Mỗi task tạo branch riêng từ main mới nhất, ví dụ `feature/h02-preprocessing`, `feature/q03-improved-model`.
2. Trước khi làm: `git switch main`, `git pull origin main`, tạo branch task. Nếu còn thay đổi chưa commit thì xử lý trước khi chuyển nhánh.
3. Commit rõ nghĩa, ví dụ `feat: add Gaussian preprocessing`; mỗi PR chỉ chứa thay đổi liên quan. Người còn lại review, chạy kiểm thử, đồng ý rồi mới merge.
4. Không sửa module của người kia khi chưa trao đổi. Các file dùng chung (config, requirements, README, worklog) phải thống nhất trước khi thay đổi; tránh chỉnh đồng thời cùng dòng.
5. Dùng chung phiên bản Python/thư viện, seed, class mapping, split, kích thước ảnh. Dataset gốc chỉ đọc; không đưa dataset lớn, weights lớn, cache, mật khẩu lên GitHub. Lưu dataset/checkpoint trên kho chung, ghi phiên bản và đường dẫn trong README.
6. Giao diện dự kiến: `preprocess(image_rgb, variant)` trả ảnh RGB đã resize và ảnh trung gian; `predict(image_rgb)` trả nhãn, score, ảnh trung gian. Normalize tensor đúng một lần. Chốt giao diện trước khi code.
7. Mỗi lần train ghi commit, phiên bản dữ liệu, tham số, log và checkpoint. Không dùng test để chọn mô hình hoặc tham số.
8. Cập nhật trạng thái sau mỗi buổi: **Chưa hoàn thành → Đang làm → Chờ review → Hoàn thành**. Chỉ đánh dấu hoàn thành khi có sản phẩm, minh chứng và người còn lại nghiệm thu. Nếu bị vướng, ghi nguyên nhân và kế hoạch xử lý.
9. Nếu một task vượt công sức dự kiến, hai người thống nhất chuyển bớt việc tương đương, cập nhật worklog; không tự ý bỏ tiêu chí bắt buộc.
10. Cả hai phải hiểu pipeline chung, giải thích được phần code mình làm, kiểm tra chéo trước khi nộp.

## 9. Cấu trúc repository

```text
Tien_Te_Viet_Nam/
├── data/                 # Dataset local, manifest và split
├── src/
│   ├── preprocessing/    # Huy
│   ├── segmentation/     # Quân
│   ├── models/           # Huy: baseline; Quân: improved
│   ├── training/         # Huy chủ trì, Quân tích hợp
│   ├── evaluation/       # Quân chủ trì, Huy sử dụng
│   └── inference.py      # Quân
├── app/                  # Huy chủ trì
├── experiments/          # Cả hai
├── results/              # Cả hai
├── tests/                # Cả hai
├── docs/                 # Tài liệu và bản thảo báo cáo
├── requirements.txt
├── .gitignore
├── README.md
└── WORKLOG.md
```

Lưu ý: `.gitignore` hiện dự kiến bỏ qua `data/*`. Nếu muốn commit manifest/split/nhãn nhỏ, thêm ngoại lệ `!data/manifest.csv`, `!data/split.csv`, `!data/class_names.json` sau dòng đó; không commit ảnh dataset lớn.

## 10. Mốc bàn giao

| Mốc | Huy | Quân | Điều kiện nghiệm thu | Trạng thái |
|---|---|---|---|---|
| M1 | H01 | Q01 | Chốt dataset, nhãn, split, cấu hình | Chưa hoàn thành |
| M2 | H02, H03 | Q02, Q03 | Module xử lý và hai model chạy được, có log | Chưa hoàn thành |
| M3 | H04, H05 | Q04, Q05 | Kết quả so sánh và robustness thật | Chưa hoàn thành |
| M4 | H06 | Q06 | Demo chạy toàn pipeline với checkpoint thật | Chưa hoàn thành |
| M5 | H07, H08 | Q07, Q08 | Báo cáo, source, README, nghiệm thu | Chưa hoàn thành |

H03 bàn giao training chung sớm để Q03 tích hợp; Q02 bàn giao variant tách vùng trước H04; Q06 bàn giao predict trước H06 tích hợp cuối. Hai người có thể phát triển song song bằng giao diện đã thống nhất.

## 11. Nhật ký bàn giao (thêm dòng khi thực hiện)

| Ngày | Task | Người bàn giao | File/PR/commit | Cách chạy và kết quả | Người review | Trạng thái |
|---|---|---|---|---|---|---|
| 2026-12-31 | H01–H03, H05–H07 (nền tảng) | Huy | `main` (`684f866`): `src/config.py`, `src/preprocessing/`, `src/models/baseline.py`, `src/training/`, `experiments/`, `app/app.py`, `docs/BAO_CAO_PHAN_HUY.md`, `tests/` | `.\.venv\Scripts\python.exe -m pytest -v`: 3/3 PASS | Chờ Quân (`Q01`–`Q03`, `Q06`) | Đang làm |
| 2026-12-31 | H01 & H02 (dữ liệu & ảnh mẫu thật) | Huy | `data/manifest.csv`, `data/class_names.json`, `results/dataset_stats_h01.json`, `results/h02_preprocessing_samples/`, `docs/BAO_CAO_PHAN_HUY.md` | `prepare_manifest.py`: 15.345/15.345 ảnh hợp lệ (9 lớp `1.000`–`500.000` VNĐ); xuất 9 ảnh so sánh trước/sau | Chờ Quân xác nhận nhãn (`Q01`) | Chờ review |

## 12. Checklist trước khi nộp

- [ ] Dataset thật, nguồn, nhãn, kích thước, định dạng, ảnh mẫu, thống kê lớp và split.
- [ ] Pipeline, mô hình, tham số, ảnh trước/sau và giải thích lựa chọn kỹ thuật.
- [ ] Baseline, cải tiến, so sánh preprocessing/mô hình, loss/accuracy, metrics, confusion matrix, ảnh đúng/sai, hạn chế và robustness.
- [ ] Demo upload ảnh, hiển thị ảnh trung gian, nhãn và score; README chạy được.
- [ ] Báo cáo tối thiểu 40 trang không tính phụ lục, đủ 8 phần, hình/bảng, pseudo-code, IEEE.
- [ ] Kiểm tra đủ 15 tiêu chí phiếu điểm; xác nhận cách ghi đóng góp với thầy.
- [ ] Hai thành viên review, cập nhật worklog và chuẩn bị vấn đáp.

## 13. Căn cứ lập kế hoạch

- Danh sách đề tài môn Xử lý ảnh số, đề tài 11, trang 3.
- `YeuCau_DoAn_XuLyAnh.pdf`, trang 1–3.
- Phiếu chấm điểm đồ án, 15 tiêu chí.
- Bảy slide bài giảng của môn và Worklog Word phiên bản 1.0.

**Xác nhận phân công:** Huy – Chưa xác nhận; Quân – Chưa xác nhận.
