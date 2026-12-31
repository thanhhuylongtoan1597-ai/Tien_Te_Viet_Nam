"""Quy trình huấn luyện và validation dùng chung cho CNN-A (H03) và CNN-B (Q03)."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DEFAULT_CLASS_NAMES, DEFAULT_IMAGE_SIZE, DEFAULT_SEED


@dataclass
class TrainConfig:
    """Cấu hình huấn luyện chuẩn hóa dùng chung giữa các thực nghiệm."""

    model_name: str = "cnn_a"
    variant: str = "baseline"
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = DEFAULT_SEED
    device: str = "auto"


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Cố định seed cho Python, NumPy và PyTorch để đảm bảo tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            total_correct += (preds == targets).sum().item()
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("DataLoader rỗng, không thể chạy epoch.")

    return total_loss / total_samples, total_correct / total_samples


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir: str | Path,
    config: TrainConfig,
    class_names: Optional[list[str]] = None,
) -> dict:
    """Huấn luyện mô hình, lưu checkpoint tốt nhất theo validation và ghi log epoch."""
    set_seed(config.seed)
    device = _resolve_device(config.device)
    model = model.to(device)

    classes = list(class_names or DEFAULT_CLASS_NAMES)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device, optimizer=None)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
        }
        history.append(record)

        is_better = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": config.model_name,
                    "variant": config.variant,
                    "image_size": config.image_size,
                    "class_names": classes,
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "model_state_dict": model.state_dict(),
                },
                out_path / "best.pt",
            )

    torch.save(
        {
            "epoch": config.epochs,
            "model_name": config.model_name,
            "variant": config.variant,
            "image_size": config.image_size,
            "class_names": classes,
            "model_state_dict": model.state_dict(),
        },
        out_path / "last.pt",
    )

    (out_path / "config.json").write_text(
        json.dumps({**asdict(config), "class_names": classes}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_path / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (out_path / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(history)

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(out_path / "best.pt"),
        "history": history,
    }
