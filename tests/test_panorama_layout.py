import unittest
from unittest.mock import patch

import numpy as np

from backend import vision_ai


class PanoramaLayoutTests(unittest.TestCase):
    def test_missing_boundaries_are_reported(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        labels = np.zeros((100, 200), dtype=np.uint8)
        with patch.object(vision_ai, "_run_segformer_equirect", return_value=(labels, {})), \
             patch.object(vision_ai, "_layout_from_segformer", return_value=None), \
             patch.object(vision_ai, "get_device_info", return_value={"device": "cpu"}):
            result = vision_ai.analyze_panorama(
                image, detect_openings=False, detect_objects=False,
                detect_defects=False, use_depth=False,
            )
        self.assertEqual(result["layout_method"], "insufficient_evidence")
        self.assertEqual(result["floor_points"], [])
        self.assertTrue(result["notes"])


if __name__ == "__main__":
    unittest.main()
