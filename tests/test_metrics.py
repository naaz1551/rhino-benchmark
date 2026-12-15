import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))

from metrics import (  # noqa: E402
    changed_pixel_percent_outside_mask,
    compute_all_metrics,
    mae_score,
    mask_area_percent,
    masked_mae,
)


class ImageMetricTests(unittest.TestCase):
    def test_mae_uses_mean_absolute_channel_difference(self):
        before = np.zeros((1, 2, 3), dtype=np.uint8)
        after = before.copy()
        after[0, 0, 0] = 3

        self.assertAlmostEqual(mae_score(before, after), 0.5)

    def test_mask_metrics_ignore_feather_band_and_detect_outside_changes(self):
        before = np.zeros((2, 2, 3), dtype=np.uint8)
        after = before.copy()
        after[0, 0] = 30
        after[1, 1, 0] = 1
        mask = np.array([[255, 0], [64, 0]], dtype=np.uint8)

        self.assertEqual(mask_area_percent(mask), 25.0)
        self.assertEqual(masked_mae(before, after, mask, inside=True), 30.0)
        self.assertAlmostEqual(masked_mae(before, after, mask, inside=False), 1 / 6)
        self.assertEqual(
            changed_pixel_percent_outside_mask(before, after, mask), 50.0
        )

    def test_compute_all_metrics_includes_mask_and_mae_kpis(self):
        before = np.zeros((16, 16, 3), dtype=np.uint8)
        after = before.copy()
        after[4:8, 4:8] = 20
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:8, 4:8] = 255

        with (
            patch("metrics.identity_score_facenet", return_value=0.8),
            patch("metrics.llm_quality_score", return_value={"score": 8}),
        ):
            scores = compute_all_metrics(before, after, mask)

        self.assertEqual(scores["mae"], 1.25)
        self.assertEqual(scores["mask_area_percent"], 6.25)
        self.assertEqual(scores["mae_inside_mask"], 20.0)
        self.assertEqual(scores["mae_outside_mask"], 0.0)
        self.assertEqual(scores["changed_pixel_percent_outside_mask"], 0.0)
        self.assertEqual(scores["metric_errors"], {})


if __name__ == "__main__":
    unittest.main()
