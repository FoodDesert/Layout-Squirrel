import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts.build_release import PLUGIN_NAME, build


path = Path(__file__).resolve().parents[1] / "ai_diffusion" / "layout_regions.py"
spec = importlib.util.spec_from_file_location("layout_regions_under_test", path)
layout = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = layout
spec.loader.exec_module(layout)


def region(index, depth):
    return {
        "tag_index": index, "shape": "ellipse", "box": [0.1, 0.2, 0.3, 0.4],
        "z_index": depth, "hint_colors": ["#dd9900"],
    }


class LayoutTests(unittest.TestCase):
    def test_quoted_commas(self):
        self.assertEqual(layout.parse_region_tags('"fox, orange fur", sky'), ["fox, orange fur", "sky"])

    def test_missing_and_duplicate_regions(self):
        for regions, reason in [([region(0, 0)], "Missing regions"),
                                ([region(0, 0), region(0, 1)], "appears more than once")]:
            with self.subTest(reason=reason), self.assertRaisesRegex(layout.LayoutError, reason):
                layout.validate_layout_response(json.dumps({"regions": regions}), ["fox", "sky"], 100, 200)

    def test_layout_order_coordinate_scaling_and_svg(self):
        data = json.dumps({"regions": [region(0, 9), region(1, 2)]})
        regions = layout.validate_layout_response(data, ["fox", "sky"], 100, 200)
        self.assertEqual([r.tag_index for r in regions], [1, 0])
        self.assertEqual(regions[0].box, (10, 40, 30, 80))
        self.assertEqual(regions[0].hint_colors, ("#dd9900",))
        svg = ElementTree.fromstring(layout.region_to_svg(regions[0], "sky & clouds", 100, 200))
        self.assertEqual(svg[0].text, "sky & clouds")


class ReleaseTests(unittest.TestCase):
    def test_archive_layout_and_licenses(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = build(Path(tmp))
            original = package.read_bytes()
            self.assertEqual(build(Path(tmp)).read_bytes(), original)
            with ZipFile(package) as release:
                self.assertIsNone(release.testzip())
                prefix = "custom_nodes/comfyui-tooling-nodes/"
                for path in ["__init__.py", "nodes.py", "requirements.txt", "LICENSE"]:
                    self.assertIn(prefix + path, release.namelist())
                node_code = release.read(prefix + "nodes.py")
                registration = release.read(prefix + "__init__.py")
                for node in ["LayoutSquirrelColorGuidance", "LayoutSquirrelLatentColorHint"]:
                    self.assertIn(f"ETN_{node}".encode(), node_code)
                    self.assertIn(f"nodes.{node}".encode(), registration)
                with ZipFile(io.BytesIO(release.read(PLUGIN_NAME))) as plugin:
                    self.assertIsNone(plugin.testzip())
                    self.assertIn("ai_diffusion.desktop", plugin.namelist())
                    self.assertIn("ai_diffusion/LICENSE", plugin.namelist())
                    self.assertIn("ai_diffusion/websockets/LICENSE", plugin.namelist())
                    self.assertIn("ai_diffusion/websockets/src/websockets/__init__.py", plugin.namelist())
                    for filename in plugin.namelist() + release.namelist():
                        self.assertFalse(filename.endswith((".pem", ".key", ".pyc", ".csv")), filename)
                        self.assertNotIn("/websockets/tests/", filename)
