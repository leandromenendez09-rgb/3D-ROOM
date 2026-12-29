import io
import unittest

import ezdxf

from backend.exporters import build_blender_script, build_dxf_bytes


class LayoutExportTests(unittest.TestCase):
    def test_furniture_footprint_and_rotation(self):
        model = {
            "cornersM": [{"x": -2, "z": -2}, {"x": 2, "z": -2},
                         {"x": 2, "z": 2}, {"x": -2, "z": 2}],
            "walls": [{"label": f"P{i+1}", "lengthM": 4, "openings": []} for i in range(4)],
            "extras": [{"type": "furniture", "label": "Cama", "x": 0, "z": 0,
                        "widthM": 1.5, "depthM": 2, "rotationRad": 1.57079632679}],
        }
        doc = ezdxf.read(io.StringIO(build_dxf_bytes(model).decode("utf-8")))
        furniture = list(doc.modelspace().query('LWPOLYLINE[layer=="MUEBLES"]'))
        self.assertEqual(len(furniture), 1)
        pts = list(furniture[0].get_points("xy"))
        self.assertAlmostEqual(max(x for x, y in pts)-min(x for x, y in pts), 2, places=4)
        compile(build_blender_script(model), "panoplan_blender.py", "exec")
