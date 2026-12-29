import unittest
from unittest.mock import patch

import numpy as np

from backend.image_inspection import consolidate_objects, estimate_room, inspect_image, semantic_objects, tile_ranges


class ImageInspectionTests(unittest.TestCase):
    def test_tiles_cover_edges_and_overlap(self):
        coverage = np.zeros((686, 1600), dtype=np.uint8)
        for x1, y1, x2, y2 in tile_ranges(1600, 686):
            coverage[y1:y2, x1:x2] += 1
        self.assertTrue(np.all(coverage > 0))
        self.assertTrue(np.any(coverage > 1))
        self.assertEqual(list(tile_ranges(80, 40)), [(0, 0, 80, 40)])

    def test_semantic_objects_supplement_without_duplicate(self):
        labels = np.zeros((100, 200), np.uint8)
        labels[10:50, 10:60] = 1
        labels[20:70, 100:170] = 2
        existing = [{"type": "furniture", "label": "Cama", "u1": .05,
                     "v1": .1, "u2": .30, "v2": .5}]
        result = semantic_objects(labels, {"object_labels": {1: "Cama", 2: "Armario"}}, existing)
        self.assertEqual([x["label"] for x in result], ["Cama", "Armario"])

    @patch("backend.image_inspection.vision.get_device_info", return_value={"device": "cpu"})
    def test_image_mode_labels_assumed_geometry(self, _device):
        result = inspect_image(np.zeros((100, 200, 3), np.uint8),
                               detect_openings=False, detect_objects=False, detect_defects=False)
        self.assertEqual(result["projection"], "image")
        self.assertEqual(result["floor_points"], [])
        self.assertIsNone(result["ceil_point"])
        self.assertEqual(result["room_estimate"]["method"], "assumed")
        self.assertGreater(result["room_estimate"]["widthM"], 0)

    def test_room_estimate_is_bounded(self):
        room = estimate_room(None, None, 1600, 686)
        self.assertTrue(2.4 <= room["widthM"] <= 10)
        self.assertGreater(room["frontM"], 0)

    def test_storage_detections_are_consolidated(self):
        objects = [
            {"label": "Armario", "confidence": .9, "u1": .1, "v1": .2, "u2": .4, "v2": .8},
            {"label": "Estante", "u1": .12, "v1": .23, "u2": .38, "v2": .75},
            {"label": "Silla", "u1": .6, "v1": .4, "u2": .8, "v2": .9},
        ]
        self.assertEqual([x["label"] for x in consolidate_objects(objects)], ["Armario", "Silla"])


if __name__ == "__main__":
    unittest.main()
