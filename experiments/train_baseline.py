"""Script chạy huấn luyện CNN-A (H03) trên tập dữ liệu đã chia trong data/split.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.prepare_manifest import load_class_names
from src.config import CHECKPOINTS_DIR, DEFAULT_IMAGE_SIZE, DEFAULT_SEED, SPLIT_PATH
from src.models import CNNBaseline, count_parameters
from src.preprocessing import PREPROCESSING_VARIANTS
from src.training import CurrencyDataset, TrainConfig, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện CNN-A cơ sở (H03).")
    parser.add_argument("--split-csv", type=Path, default=SPLIT_PATH)
    parser.add_argument("--variant", type=str, default="baseline", choices=PREPROCESSING_VARIANTS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--run-name", type=str, default="cnn_a_baseline")
    args = parser.parse_args()

    class_names = load_class_names()
    train_ds = CurrencyDataset(args.split_csv, "train", class_names, variant=args.variant)
    val_ds = CurrencyDataset(args.split_csv, "val", class_names, variant=args.variant)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = CNNBaseline(num_classes=len(class_names))
    print(f"CNN-A parameters: {count_parameters(model):,}")

    cfg = TrainConfig(
        model_name="cnn_a",
        variant=args.variant,
        image_size=DEFAULT_IMAGE_SIZE,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )
    out_dir = CHECKPOINTS_DIR / args.run_name
    summary = train_model(model, train_loader, val_loader, out_dir, cfg, class_names=class_names)
    print(
        f"Hoàn tất! Best epoch={summary['best_epoch']}, "
        f"val_acc={summary['best_val_acc']:.4f}, checkpoint={summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
