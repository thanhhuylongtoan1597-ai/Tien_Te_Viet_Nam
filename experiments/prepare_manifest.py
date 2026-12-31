"""Script hỗ trợ H01: Quét thư mục ảnh gốc, kiểm tra ảnh hợp lệ, tạo data/manifest.csv và thống kê lớp."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_NAMES_PATH, DEFAULT_CLASS_NAMES, MANIFEST_PATH, RAW_DATA_DIR, RESULTS_DIR

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_class_names(path: Path = CLASS_NAMES_PATH) -> list[str]:
    """Đọc danh sách nhãn lớp từ file JSON."""
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "classes" in data:
            return list(data["classes"])
        if isinstance(data, list):
            return list(data)
    return list(DEFAULT_CLASS_NAMES)


def inspect_image(image_path: Path) -> tuple[bool, int, int, int]:
    """Kiểm tra ảnh có đọc được không và trả về (is_valid, width, height, channels)."""
    try:
        from PIL import Image
    except ImportError:
        return True, 0, 0, 0

    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            w, h = img.size
            channels = len(img.getbands())
        return True, w, h, channels
    except Exception:
        return False, 0, 0, 0


def build_manifest(
    raw_dir: Path,
    output_csv: Path,
    class_names: list[str],
    source_name: str = "local_raw",
) -> dict:
    """Quét ảnh trong raw_dir/<label>/ và ghi manifest.csv."""
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    rows: list[dict] = []
    class_counts: Counter[str] = Counter()
    invalid_files: list[str] = []

    if not raw_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh gốc: {raw_dir}")

    for class_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        label = class_dir.name
        if label not in class_to_id:
            continue

        for img_path in sorted(class_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            is_valid, width, height, channels = inspect_image(img_path)
            try:
                rel_path = img_path.relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                rel_path = img_path.as_posix()
            # group_id mặc định theo tên file gốc (trước dấu _) để hỗ trợ Q01 tránh rò rỉ dữ liệu
            group_id = img_path.stem.split("_")[0]

            if not is_valid:
                invalid_files.append(rel_path)

            rows.append(
                {
                    "image_path": rel_path,
                    "label": label,
                    "class_id": class_to_id[label],
                    "width": width,
                    "height": height,
                    "channels": channels,
                    "group_id": group_id,
                    "source": source_name,
                    "is_valid": int(is_valid),
                }
            )
            if is_valid:
                class_counts[label] += 1

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "label",
        "class_id",
        "width",
        "height",
        "channels",
        "group_id",
        "source",
        "is_valid",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    stats = {
        "raw_dir": str(raw_dir),
        "total_files": len(rows),
        "valid_files": sum(class_counts.values()),
        "invalid_files_count": len(invalid_files),
        "invalid_files": invalid_files,
        "class_distribution": {cls: class_counts.get(cls, 0) for cls in class_names},
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo data/manifest.csv và thống kê dataset cho H01.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR, help="Thư mục chứa các thư mục con theo nhãn.")
    parser.add_argument("--output", type=Path, default=MANIFEST_PATH, help="Đường dẫn file manifest.csv đầu ra.")
    parser.add_argument("--source", type=str, default="local_raw", help="Tên nguồn dữ liệu.")
    args = parser.parse_args()

    class_names = load_class_names()
    stats = build_manifest(args.raw_dir, args.output, class_names, source_name=args.source)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stats_path = RESULTS_DIR / "dataset_stats_h01.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Đã ghi manifest: {args.output} ({stats['valid_files']}/{stats['total_files']} ảnh hợp lệ)")
    print("Phân bố lớp:")
    for cls, count in stats["class_distribution"].items():
        print(f"  - {cls}: {count}")
    if stats["invalid_files_count"] > 0:
        print(f"Cảnh báo: có {stats['invalid_files_count']} ảnh lỗi (chi tiết trong {stats_path}).")


if __name__ == "__main__":
    main()
