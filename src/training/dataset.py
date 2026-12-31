"""PyTorch Dataset đọc từ data/split.csv và áp dụng pipeline tiền xử lý H02."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from torch.utils.data import Dataset

from src.config import DEFAULT_IMAGE_SIZE, PROJECT_ROOT
from src.preprocessing import load_image_rgb, preprocess, to_normalized_tensor


class CurrencyDataset(Dataset):
    """Dataset dùng chung cho tập train / val / test từ file split.csv."""

    def __init__(
        self,
        split_csv: str | Path,
        split_name: str,
        class_names: list[str],
        variant: str = "baseline",
        image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
        segmentation_fn: Optional[Callable[[np.ndarray], tuple[np.ndarray, dict[str, np.ndarray]]]] = None,
        augment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        root_dir: str | Path = PROJECT_ROOT,
    ) -> None:
        if split_name not in {"train", "val", "test"}:
            raise ValueError(f"split_name phải là train/val/test, nhận được '{split_name}'")
        if augment_fn is not None and split_name != "train":
            raise ValueError("Chỉ được áp dụng augmentation trên tập train để tránh rò rỉ dữ liệu.")

        self.root_dir = Path(root_dir)
        self.split_name = split_name
        self.class_names = list(class_names)
        self.class_to_id = {name: idx for idx, name in enumerate(self.class_names)}
        self.variant = variant
        self.image_size = image_size
        self.segmentation_fn = segmentation_fn
        self.augment_fn = augment_fn

        csv_path = Path(split_csv)
        if not csv_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file split: {csv_path}")

        self.samples: list[tuple[Path, int]] = []
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("split") != split_name:
                    continue
                if row.get("is_valid", "1") == "0":
                    continue
                label = row["label"]
                if label not in self.class_to_id:
                    continue
                img_path = Path(row["image_path"])
                if not img_path.is_absolute():
                    img_path = self.root_dir / img_path
                self.samples.append((img_path, self.class_to_id[label]))

        if not self.samples:
            raise ValueError(f"Không có mẫu hợp lệ nào cho split='{split_name}' trong {csv_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, class_id = self.samples[index]
        img_rgb = load_image_rgb(img_path)

        if self.augment_fn is not None:
            img_rgb = self.augment_fn(img_rgb)

        processed_rgb, _ = preprocess(
            img_rgb,
            variant=self.variant,
            image_size=self.image_size,
            segmentation_fn=self.segmentation_fn,
        )
        tensor = to_normalized_tensor(processed_rgb)
        return tensor, class_id
