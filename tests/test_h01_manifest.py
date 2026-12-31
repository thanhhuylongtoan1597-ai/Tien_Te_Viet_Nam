"""Unit tests cho H01 (tạo manifest dataset)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.prepare_manifest import build_manifest


class TestH01Manifest(unittest.TestCase):
    def test_build_manifest_creates_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            (raw_dir / "10000").mkdir(parents=True)
            (raw_dir / "20000").mkdir(parents=True)
            (raw_dir / "10000" / "note1_a.jpg").write_bytes(b"fake_jpg")
            (raw_dir / "20000" / "note2_b.png").write_bytes(b"fake_png")

            out_csv = root / "manifest.csv"
            stats = build_manifest(raw_dir, out_csv, class_names=["10000", "20000"])
            self.assertTrue(out_csv.exists())
            self.assertEqual(stats["total_files"], 2)

            with out_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["label"] for r in rows}, {"10000", "20000"})


if __name__ == "__main__":
    unittest.main()
