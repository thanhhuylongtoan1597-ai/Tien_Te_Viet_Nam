# Hướng dẫn chuẩn bị dữ liệu (H01 -> Q01)

## 1. Cấu trúc thư mục ảnh local (không commit lên GitHub)

Đặt ảnh gốc theo từng thư mục mệnh giá bên trong `data/raw/`:

```text
data/raw/
├── 1000/
├── 2000/
├── 5000/
├── 10000/
├── 20000/
├── 50000/
├── 100000/
├── 200000/
└── 500000/
```

## 2. Tạo `data/manifest.csv` và thống kê lớp (H01)

Sau khi có ảnh trong `data/raw/`, chạy:

```powershell
python experiments/prepare_manifest.py --raw-dir data/raw --output data/manifest.csv
```

Script sẽ:
- Quét toàn bộ ảnh hợp lệ (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), kiểm tra ảnh đọc được bằng OpenCV/Pillow.
- Ghi `data/manifest.csv` với các cột: `image_path`, `label`, `class_id`, `width`, `height`, `channels`, `group_id`, `source`, `is_valid`.
- In bảng thống kê số lượng ảnh theo từng mệnh giá và lưu `results/dataset_stats_h01.json`.

## 3. Bàn giao cho Quân (Q01)

Quân dùng `data/manifest.csv` và `data/class_names.json` để làm sạch, lọc trùng, chia `train/val/test` (70/15/15) theo `label` và `group_id` (tránh rò rỉ dữ liệu), rồi xuất ra `data/split.csv` với cột `split` (`train`, `val`, `test`).
