"""The UI must work with no internet connection: MediaPipe and the fonts are served from
static/vendor (the CDN is only a fallback), with MIME types a browser accepts for an ES module
import and for WASM streaming compilation."""
import re
import unittest
from pathlib import Path

from _app_test_setup import app

HERE = Path(__file__).resolve().parent
INDEX = (HERE / "templates" / "index.html").read_text(encoding="utf-8")
MP = "/static/vendor/mediapipe/tasks-vision@0.10.14"


class OfflineAssetsTest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def _get(self, path):
        r = self.client.get(path)
        self.assertEqual(r.status_code, 200, path)
        return r

    def test_mediapipe_served_locally_with_module_mime_types(self):
        self.assertTrue(self._get(f"{MP}/vision_bundle.mjs").headers["Content-Type"].startswith("text/javascript"))
        self.assertTrue(self._get(f"{MP}/wasm/vision_wasm_internal.js").headers["Content-Type"].startswith("text/javascript"))
        self.assertEqual(self._get(f"{MP}/wasm/vision_wasm_internal.wasm").headers["Content-Type"], "application/wasm")
        self._get("/static/models/face_landmarker.task")

    def test_local_source_is_tried_before_the_cdn(self):
        version = re.search(r'_MP_VERSION = "([\d.]+)"', INDEX).group(1)
        self.assertIn(version, MP)   # the vendored folder matches the version the page asks for
        sources = INDEX[INDEX.index("const _MP_SOURCES"):]
        self.assertLess(sources.index("/static/vendor/mediapipe"), sources.index("cdn.jsdelivr.net"))

    def test_fonts_are_local(self):
        self.assertNotIn("fonts.googleapis.com", INDEX)
        css = self._get("/static/vendor/fonts/fonts.css").get_data(as_text=True)
        for name in re.findall(r"url\('([^']+)'\)", css):
            self.assertEqual(self._get(f"/static/vendor/fonts/{name}").headers["Content-Type"], "font/woff2")


if __name__ == "__main__":
    unittest.main()
