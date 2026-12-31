"""Kiến trúc CNN-A cơ sở (H03): Conv -> ReLU -> MaxPool -> Classifier."""

from __future__ import annotations

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số huấn luyện được của mô hình."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CNNBaseline(nn.Module):
    """Mạng CNN-A cơ sở gồm 3 khối Conv-ReLU-MaxPool và đầu phân loại tuyến tính."""

    def __init__(self, num_classes: int = 9, in_channels: int = 3) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError(f"num_classes phải > 0, nhận được {num_classes}")

        self.features = nn.Sequential(
            # Block 1: (B, 3, 224, 224) -> (B, 32, 112, 112)
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (B, 32, 112, 112) -> (B, 64, 56, 56)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: (B, 64, 56, 56) -> (B, 128, 28, 28)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)
