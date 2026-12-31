"""Unit tests cho H02 (tiền xử lý ảnh)."""

from __future__ import annotations

import importlib.util
import unittest

HAS_CV2 = importlib.util.find_spec("cv2") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


@unittest.skipUnless(HAS_CV2 and HAS_NUMPY, "Cần opencv-python và numpy để chạy test H02")
class TestH02Preprocessing(unittest.TestCase):
    def test_preprocess_all_variants(self) -> None:
        import numpy as np
        from src.preprocessing import PREPROCESSING_VARIANTS, preprocess

        dummy_rgb = np.full((120, 200, 3), 128, dtype=np.uint8)
        for variant in PREPROCESSING_VARIANTS:
            out_img, intermediates = preprocess(dummy_rgb, variant=variant, image_size=(224, 224))
            self.assertEqual(out_img.shape, (224, 224, 3))
            self.assertEqual(out_img.dtype, np.uint8)
            self.assertIn("original_rgb", intermediates)
            self.assertIn("resized_padded", intermediates)


if __name__ == "__main__":
    unittest.main()
