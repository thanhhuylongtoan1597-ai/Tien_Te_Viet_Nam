"""Script hỗ trợ H02 & H07: Xuất ảnh so sánh trước/sau cho tất cả biến thể tiền xử lý."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RESULTS_DIR
from src.preprocessing import PREPROCESSING_VARIANTS, load_image_rgb, preprocess


def save_preprocessing_comparison(
    image_path: str | Path,
    output_dir: str | Path = RESULTS_DIR / "h02_preprocessing_samples",
) -> Path:
    """Chạy mọi biến thể tiền xử lý trên một ảnh và lưu lưới hình so sánh."""
    img_path = Path(image_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_rgb = load_image_rgb(img_path)
    results = [(variant, preprocess(image_rgb, variant=variant)[0]) for variant in PREPROCESSING_VARIANTS]

    cols = 3
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 8))
    axes_flat = axes.ravel()

    axes_flat[0].imshow(image_rgb)
    axes_flat[0].set_title("original_rgb")
    axes_flat[0].axis("off")

    for idx, (variant, proc_rgb) in enumerate(results, start=1):
        axes_flat[idx].imshow(proc_rgb)
        axes_flat[idx].set_title(variant)
        axes_flat[idx].axis("off")

    fig.suptitle(f"So sánh tiền xử lý H02: {img_path.name}", fontsize=13)
    fig.tight_layout()

    out_file = out_dir / f"{img_path.stem}_comparison.png"
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Xuất ảnh so sánh trước/sau cho H02.")
    parser.add_argument("image_path", type=Path, help="Đường dẫn tới một ảnh tiền mẫu.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR / "h02_preprocessing_samples",
        help="Thư mục lưu ảnh kết quả.",
    )
    args = parser.parse_args()

    out_file = save_preprocessing_comparison(args.image_path, args.output_dir)
    print(f"Đã lưu ảnh so sánh tại: {out_file}")


if __name__ == "__main__":
    main()
