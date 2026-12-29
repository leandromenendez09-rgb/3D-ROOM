import unittest

import cv2
import numpy as np

from backend.video_geometry import camera_matrix, ground_scale, pair_depth


class VideoGeometryTests(unittest.TestCase):
    def test_ground_scale(self):
        rng = np.random.default_rng(4)
        points = np.column_stack((rng.uniform(-1, 1, 100), np.full(100, .5), rng.uniform(1, 5, 100)))
        pixels = np.column_stack((rng.uniform(0, 640, 100), rng.uniform(350, 470, 100)))
        scale, count = ground_scale(points, pixels, 480, 1.5, rng)
        self.assertAlmostEqual(scale, 3, places=3)
        self.assertGreater(count, 80)

    def test_two_view_triangulation(self):
        rng = np.random.default_rng(17)
        k = camera_matrix(640, 480)
        ground = np.column_stack((rng.uniform(-1.4, 1.4, 100), np.full(100, 1.5), rng.uniform(3, 7, 100)))
        wall = np.column_stack((rng.uniform(-1.8, 1.8, 100), rng.uniform(-.9, 1, 100), np.full(100, 4.5)))
        points = np.vstack((ground, wall))
        def project(xyz):
            p = (k @ xyz.T).T
            return p[:, :2] / p[:, 2:3]
        a, b = project(points), project(points + [-.35, 0, 0])
        ka = [cv2.KeyPoint(float(x), float(y), 3) for x,y in a]
        kb = [cv2.KeyPoint(float(x), float(y), 3) for x,y in b]
        descriptors = rng.normal(size=(len(points), 128)).astype(np.float32)
        gray = np.zeros((480, 640), np.uint8)
        result = pair_depth(gray, gray, (ka, descriptors), (kb, descriptors.copy()), 1.5, rng)
        self.assertIsNotNone(result)
        self.assertGreater(result.get("ground_inliers", 0), 18)
        self.assertAlmostEqual(result["front"], 4.5, delta=1.2)
