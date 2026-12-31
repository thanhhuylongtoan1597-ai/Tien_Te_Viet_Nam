"""Script hỗ trợ H05: Tạo bộ ảnh kiểm tra độ bền với ánh sáng và nhiễu (seed cố định)."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SEED, RESULTS_DIR, SPLIT_PATH
from src.preprocessing import load_image_rgb


def adjust_brightness_contrast(
    image_rgb: np.ndarray,
    alpha: float = 1.0,
    beta: int = 0,
) -> np.ndarray:
    """Thay đổi độ tương phản (alpha) và độ sáng (beta) trên ảnh RGB."""
    return cv2.convertScaleAbs(image_rgb, alpha=alpha, beta=beta)


def add_gaussian_noise(
    image_rgb: np.ndarray,
    sigma: float = 15.0,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Thêm nhiễu Gaussian với độ lệch chuẩn sigma và seed cố định."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=image_rgb.shape)
    noisy = image_rgb.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper_noise(
    image_rgb: np.ndarray,
    amount: float = 0.02,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Thêm nhiễu muối tiêu (salt & pepper) theo tỷ lệ amount."""
    rng = np.random.default_rng(seed)
    out = image_rgb.copy()
    h, w = out.shape[:2]
    num_pixels = int(h * w * amount)
    half = num_pixels // 2

    # Salt (255)
    ys = rng.integers(0, h, size=half)
    xs = rng.integers(0, w, size=half)
    out[ys, xs] = 255

    # Pepper (0)
    ys = rng.integers(0, h, size=num_pixels - half)
    xs = rng.integers(0, w, size=num_pixels - half)
    out[ys, xs] = 0
    return out


CONDITIONS = {
    "low_light": lambda img, seed: adjust_brightness_contrast(img, alpha=0.55, beta=-25),
    "bright": lambda img, seed: adjust_brightness_contrast(img, alpha=1.25, beta=30),
    "gaussian_noise": lambda img, seed: add_gaussian_noise(img, sigma=20.0, seed=seed),
    "salt_pepper": lambda img, seed: add_salt_pepper_noise(img, amount=0.02, seed=seed),
}


def generate_robustness_images(
    split_csv: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Sinh bộ ảnh kiểm tra độ bền từ các mẫu split='test' và ghi manifest."""
    if not split_csv.exists():
        raise FileNotFoundError(f"Chưa có {split_csv} (cần Q01 bàn giao split.csv).")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict] = []

    with split_csv.open("r", encoding="utf-8") as f:
        test_rows = [r for r in csv.DictReader(f) if r.get("split") == "test" and r.get("is_valid", "1") != "0"]

    for idx, row in enumerate(test_rows):
        src_path = Path(row["image_path"])
        if not src_path.is_absolute():
            src_path = PROJECT_ROOT / src_path
        img_rgb = load_image_rgb(src_path)

        for cond_name, fn in CONDITIONS.items():
            cond_dir = output_dir / cond_name / row["label"]
            cond_dir.mkdir(parents=True, exist_ok=True)
            out_file = cond_dir / src_path.name

            transformed = fn(img_rgb, seed + idx)
            cv2.imwrite(str(out_file), cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR))

            manifest_rows.append(
                {
                    "image_path": out_file.relative_to(PROJECT_ROOT).as_posix(),
                    "label": row["label"],
                    "condition": cond_name,
                    "seed": seed + idx,
                    "source_image": row["image_path"],
                }
            )

    manifest_path = output_dir / "manifest_lighting_noise.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_path", "label", "condition", "seed", "source_image"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh bộ kiểm thử ánh sáng/nhiễu cho H05.")
    parser.add_argument("--split-csv", type=Path, default=SPLIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "robustness_lighting_noise")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    manifest_path = generate_robustness_images(args.split_csv, args.output_dir, seed=args.seed)
    print(f"Đã tạo bộ kiểm thử ánh sáng/nhiễu tại: {manifest_path}")


if __name__ == "__main__":
    main()
