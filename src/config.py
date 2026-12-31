"""Cấu hình dùng chung cho toàn bộ pipeline nhận dạng tiền tệ Việt Nam."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
SPLIT_PATH = DATA_DIR / "split.csv"
CLASS_NAMES_PATH = DATA_DIR / "class_names.json"

RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

DEFAULT_SEED = 42
DEFAULT_IMAGE_SIZE = (224, 224)  # (height, width) - thống nhất giữa Huy và Quân

# 9 mệnh giá tiền tệ Việt Nam (đồng): 3 mệnh giá giấy + 6 mệnh giá polymer
DEFAULT_CLASS_NAMES = [
    "1000",
    "2000",
    "5000",
    "10000",
    "20000",
    "50000",
    "100000",
    "200000",
    "500000",
]

# Chuẩn hóa tensor [0, 1] -> mean/std chuẩn ImageNet (chỉ normalize đúng 1 lần)
NORM_MEAN = (0.485, 0.456, 0.406)
NORM_STD = (0.229, 0.224, 0.225)
