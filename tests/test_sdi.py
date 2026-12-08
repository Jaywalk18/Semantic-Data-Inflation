import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from sdi import Oracles, crop_region, quality_score, select_scale


class GenerationTests(unittest.TestCase):
    def test_quality_and_routing(self):
        image = np.zeros((112, 224, 3), dtype=np.uint8)
        self.assertAlmostEqual(quality_score(image, (0.4, 0.3, 0.3)), 0.4)
        for side, score, route in [(32, 1.0, "S1"), (64, 0.34, "S1"),
                                   (64, 0.35, "S2"), (224, 0.65, "S2"), (224, 0.66, "S3")]:
            self.assertEqual(select_scale(side, side, score), route)

    def test_hybrid_miss_skips_sam(self):
        oracles = Oracles(None, None, torch.device("cpu"), False)
        with patch.object(oracles, "detect", return_value=None), patch.object(oracles, "segment") as sam:
            self.assertEqual(oracles.spatial_cue(None, "S3"), (None, None))
            sam.assert_not_called()

    def test_crop_constraints(self):
        image = Image.new("RGB", (81, 57))
        mask = np.zeros((57, 81), dtype=bool)
        mask[:5, 65:] = True
        box = (0.2, 0.5, 3.8, 2.9)
        for seed in range(16):
            torch.manual_seed(seed)
            left, top, right, bottom = crop_region(image, mask=mask)
            self.assertGreaterEqual(2 * mask[top:bottom, left:right].sum(), mask.sum())
            left, top, right, bottom = crop_region(image, box=box)
            self.assertTrue(box[0] <= (left + right) / 2 <= box[2])
            self.assertTrue(box[1] <= (top + bottom) / 2 <= box[3])


if __name__ == "__main__":
    unittest.main()
