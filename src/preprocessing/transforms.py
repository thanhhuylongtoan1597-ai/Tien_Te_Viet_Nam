"""Các hàm tiền xử lý ảnh truyền thống và chuẩn hóa tensor (H02).

Giao diện chính:
    preprocess(image_rgb, variant="baseline", ...) -> (processed_rgb, intermediates)
    to_normalized_tensor(image_rgb) -> torch.Tensor (3, H, W)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from src.config import DEFAULT_IMAGE_SIZE, NORM_MEAN, NORM_STD

PREPROCESSING_VARIANTS = ("baseline", "gaussian", "median", "hist_eq", "clahe")


def _validate_rgb_image(image_rgb: np.ndarray) -> np.ndarray:
    """Kiểm tra đầu vào là ảnh RGB 3 kênh hợp lệ."""
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("Ảnh đầu vào phải là numpy.ndarray.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Ảnh đầu vào phải có shape (H, W, 3), nhận được {image_rgb.shape}.")
    if image_rgb.size == 0:
        raise ValueError("Ảnh đầu vào rỗng.")
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
    return image_rgb


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Đọc ảnh từ đường dẫn và chuyển từ BGR sang RGB."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")

    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Không thể đọc ảnh (file hỏng hoặc sai định dạng): {path}")

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def resize_with_padding(
    image_rgb: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    pad_value: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Resize giữ nguyên tỉ lệ khung hình bằng cách thêm viền padding.

    Args:
        image_rgb: Ảnh RGB shape (H, W, 3).
        target_size: Kích thước đích (target_h, target_w).
        pad_value: Màu padding RGB (mặc định đen).
    """
    image_rgb = _validate_rgb_image(image_rgb)
    target_h, target_w = target_size
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size không hợp lệ: {target_size}")

    h, w = image_rgb.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)

    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    return cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )


def apply_gaussian(
    image_rgb: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
    sigma_x: float = 0.0,
) -> np.ndarray:
    """Lọc làm mịn Gaussian để giảm nhiễu Gauss trước khi trích xuất đặc trưng."""
    image_rgb = _validate_rgb_image(image_rgb)
    return cv2.GaussianBlur(image_rgb, kernel_size, sigmaX=sigma_x)


def apply_median(image_rgb: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Lọc trung vị (Median) giúp khử nhiễu muối tiêu mà vẫn giữ biên cạnh tốt."""
    image_rgb = _validate_rgb_image(image_rgb)
    return cv2.medianBlur(image_rgb, ksize)


def apply_histogram_equalization(image_rgb: np.ndarray) -> np.ndarray:
    """Cân bằng histogram trên kênh độ sáng Y (YCrCb) để giữ nguyên thông tin màu sắc."""
    image_rgb = _validate_rgb_image(image_rgb)
    ycrcb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2YCrCb)
    y_channel, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y_channel)
    merged = cv2.merge((y_eq, cr, cb))
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2RGB)


def apply_clahe(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Cân bằng histogram thích nghi cục bộ (CLAHE) trên kênh L (LAB) để giảm chói/gắt."""
    image_rgb = _validate_rgb_image(image_rgb)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_channel)
    merged = cv2.merge((l_eq, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess(
    image_rgb: np.ndarray,
    variant: str = "baseline",
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    segmentation_fn: Optional[Callable[[np.ndarray], tuple[np.ndarray, dict[str, np.ndarray]]]] = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Pipeline tiền xử lý chuẩn dùng chung cho training, thực nghiệm và inference.

    Args:
        image_rgb: Ảnh đầu vào định dạng RGB (H, W, 3).
        variant: Một trong các biến thể ("baseline", "gaussian", "median", "hist_eq", "clahe").
        image_size: Kích thước đầu ra (H, W) sau resize + padding.
        segmentation_fn: Hook tùy chọn từ module phân vùng của Quân (Q02). Nếu truyền vào,
            hàm nhận ảnh RGB và trả về (cropped_rgb, seg_intermediates).

    Returns:
        (processed_rgb, intermediates): Ảnh RGB đã xử lý và dict các ảnh trung gian.
    """
    if variant not in PREPROCESSING_VARIANTS:
        raise ValueError(
            f"Biến thể '{variant}' không hợp lệ. Chọn một trong: {PREPROCESSING_VARIANTS}"
        )

    img = _validate_rgb_image(image_rgb)
    intermediates: dict[str, np.ndarray] = {"original_rgb": img.copy()}

    # Nếu có module phân vùng (Q02) và được kích hoạt
    if segmentation_fn is not None:
        img, seg_intermediates = segmentation_fn(img)
        if seg_intermediates:
            intermediates.update(seg_intermediates)

    if variant == "gaussian":
        filtered = apply_gaussian(img)
        intermediates["gaussian_filtered"] = filtered
        working = filtered
    elif variant == "median":
        filtered = apply_median(img)
        intermediates["median_filtered"] = filtered
        working = filtered
    elif variant == "hist_eq":
        enhanced = apply_histogram_equalization(img)
        intermediates["hist_eq_y_channel"] = enhanced
        working = enhanced
    elif variant == "clahe":
        enhanced = apply_clahe(img)
        intermediates["clahe_l_channel"] = enhanced
        working = enhanced
    else:
        working = img

    resized = resize_with_padding(working, target_size=image_size)
    intermediates["resized_padded"] = resized
    return resized, intermediates


def to_normalized_tensor(
    image_rgb: np.ndarray,
    mean: tuple[float, float, float] = NORM_MEAN,
    std: tuple[float, float, float] = NORM_STD,
):
    """Chuyển ảnh RGB uint8 (H, W, 3) sang torch.Tensor (3, H, W) đã normalize đúng 1 lần."""
    import torch

    img = _validate_rgb_image(image_rgb)
    arr = img.astype(np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean_arr) / std_arr
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw))
