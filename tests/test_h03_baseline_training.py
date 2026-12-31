"""Unit tests cho H03 (CNN-A và quy trình training dùng chung)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "Cần torch và numpy để chạy test H03")
class TestH03BaselineAndTraining(unittest.TestCase):
    def test_cnn_baseline_forward_and_train_smoke(self) -> None:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from src.models import CNNBaseline, count_parameters
        from src.training import TrainConfig, train_model

        model = CNNBaseline(num_classes=9)
        self.assertGreater(count_parameters(model), 0)

        x = torch.randn(2, 3, 224, 224)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 9))

        ds = TensorDataset(torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3]))
        loader = DataLoader(ds, batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(epochs=1, batch_size=2, device="cpu")
            summary = train_model(model, loader, loader, Path(tmp), cfg)
            self.assertEqual(summary["best_epoch"], 1)
            self.assertTrue((Path(tmp) / "best.pt").exists())
            self.assertTrue((Path(tmp) / "history.csv").exists())


if __name__ == "__main__":
    unittest.main()
